'use strict';
const $=id=>document.getElementById(id);
const studioTitle=document.title;
const studioText=value=>globalThis.studioLexicon?.t(value)??value;
const confirmStudio=message=>confirm(studioText(message));
const pickerLocale=()=>globalThis.studioLexicon?.isEn()?{lang:'en'}:{};
function wireTags(text){
  return text.replace(/@(image|video|audio)(\d+)/gi,(_,kind,index)=>
    '@'+({image:'图片',video:'视频',audio:'音频'})[kind.toLowerCase()]+index);
}
function displayTag(tag,english=globalThis.studioLexicon?.isEn()){
  return english?tag.replace(/@(图片|视频|音频)(\d+)/g,(_,kind,index)=>
    '@'+({图片:'image',视频:'video',音频:'audio'})[kind]+index):tag;
}
let current=null,mode='t2v',locked=false,busyRead=false,closed=false,preview='',seen='',frame='',pending=null,lastPending=null;
let workspace=null,restoredOutput='';
let lastRequest=0,lastFullStatus=0;
let savedSparkMode=null;
let temporaryAutoWindow=false;
const ids=['model','aspect','res','fps','seconds','steps','seed','ram','vram','audio','spark','sparkMode','topk','prompt'];
const customBudgets={vram:'customVram',ram:'customRam'};
function readSetting(id){
  const control=$(id);
  if(control.type==='checkbox')return control.checked;
  if(control.value==='custom'&&customBudgets[id])return $(customBudgets[id]).value;
  return control.value;
}
const supportsDrop=s=>s?.dropVersion>=1;
const supportsAudioRef=s=>mode==='r2v'&&s?.audioRefVersion>=1;
const audioDrop=s=>supportsAudioRef(s)&&supportsDrop(s);
const dropUpgrade='启用拖放前，请等任务结束，点右上角「退出」，再双击「启动工作台.cmd」。';
const dropInfo=file=>({size:file.size,ext:file.name.split('.').pop().toLowerCase()});
// Pick a runtime from the selected model and requested features. Keep
// advanced controls accessible while a custom Spark layout is selected.
function isFitq(s=current){return s?.fitq?.version===1&&$('model').value==='fitq135'}
function supportsAdvanced(s=current,requestMode=mode){
  const info=s?.upstream,role=$('model').value;
  return !!role&&role!=='fitq135'&&info?.version===1&&info.ready!==false&&
    (!info.modelRoles||info.modelRoles.includes(role))&&(!info.modes||info.modes.includes(requestMode));
}
const supportsEndFrame=s=>s?.endFrameVersion===1&&supportsDrop(s)&&supportsAdvanced(s,'i2v');
function imageLimit(s=current){
  const n=s?.maxReferenceImages;
  if(!Number.isInteger(n)||n<1)return 4;
  return Math.min(n,supportsAdvanced(s,'r2v')?50:4,s?.refResizeLimits?.[resizeId(s)]??50);
}
function requiresAutoSpark(s=current){
  return supportsAdvanced(s)&&(
    (mode==='i2v'&&!!lastPending)||(mode==='r2v'&&(refCount('image')>4||moreAudio.length>0))||
    $('windowMode').value!=='off'||$('sampler').value!=='euler'||$('stepCache').value!=='off'||
    $('resumeEnabled').checked||!!s?.loras?.some(x=>x.upstreamOnly&&x.path&&
      loraKey(x.path)===loraKey($('lora').value||'')));
}
function isUpstream(s=current){
  return supportsAdvanced(s)&&(!$('spark').checked||!['classic','grouped'].includes($('sparkMode').value)||requiresAutoSpark(s));
}
function supportsExpertChunk(s=current){
  if(s?.expertChunkVersion!==1||!$('model').value||$('model').value==='fitq135')return false;
  return s.expertChunkEngines?.[isUpstream(s)?'upstream':'compat']===true;
}
function supportsPrefetch(s=current){return s?.prefetchVersion===1&&isUpstream(s)}
function syncExpertChunk(s,busy){
  const prefetch=supportsPrefetch(s);
  $('prefetchField').hidden=!prefetch;
  $('prefetchSlots').disabled=!prefetch||busy;
  const supported=supportsExpertChunk(s);
  $('expertChunkField').hidden=!supported;
  $('expertChunk').disabled=!supported||busy;
  if(!supported)return;
  const rows=Number($('expertChunk').value);
  // Native config.h, moe_scratch_bytes_per_token, MAGI-2 482B with/without
  // non-asymmetric ConvRot. This is a workspace delta, not total peak usage.
  const delta=rows?rows-1024:1024;
  const range=[59504,92272].map(bytes=>Math.round(delta*bytes/1048576)).join('–')+' MiB';
  const estimate=!rows?'每多 1024 行，工作区显存约增 '+range:
    rows===1024?'工作区显存估算基准 · 1024 行':'工作区显存比 1024 行约多 '+range;
  const button=$('expertChunkEstimate');
  if(button.textContent!==studioText(estimate))button.textContent=estimate;
}
$('expertChunkEstimate').onclick=()=>{
  const note=$('expertChunkBasis');
  note.hidden=!note.hidden;
  $('expertChunkEstimate').setAttribute('aria-expanded',String(!note.hidden));
};
function blocksRefiner(s=current){return windowed(s)||isFitq(s)}
function windowed(s=current){return isUpstream(s)&&$('windowMode').value!=='off'}
const engineLimits=s=>({single:s?.upstream?.maxSingleSeconds||30,max:s?.upstream?.maxSeconds||120});
const isUniPC=sampler=>sampler==='unipc'||sampler==='unipc2_logsnr';
const supportsLogSnr=s=>s?.upstream?.samplers?.includes('unipc2_logsnr')===true;
function upstreamValues(s=current){
  if(isFitq(s))return {engine:'fitq',sparkMode:'classic',sampler:$('fitqSampler').value,mode:'t2v',frame:'',spark:false,animatedPreview:false,refiner:false};
  if(!isUpstream(s))return {sparkMode:$('sparkMode').value==='auto'?
    (s?.sparkVersion>=1?'grouped':'classic'):$('sparkMode').value};
  const sampler=$('sampler').value,windowMode=$('windowMode').value;
  const resumeEnabled=!!s.upstream.resume&&windowMode==='off'&&!isUniPC(sampler)&&$('resumeEnabled').checked;
  return {engine:'upstream',sparkMode:'grouped',sampler,windowMode,
    ...(windowMode==='manual'?{windowFrames:Number($('windowFrames').value),windowOverlap:Number($('windowOverlap').value)}:{}),
    ...(windowMode!=='off'&&mode==='t2v'&&sampler==='euler'?{windowJoin:$('windowJoin').value}:{}),
    stepCache:windowMode==='off'&&!resumeEnabled?$('stepCache').value:'off',
    resumeEnabled,...(resumeEnabled&&$('resumeId').value?{resumeId:$('resumeId').value}:{})};
}
const checkpointList=s=>Array.isArray(s?.upstream?.sources)?s.upstream.sources:[];
function selectedCheckpoint(s=current){return checkpointList(s).find(item=>item.id===$('resumeId').value)}
const modeName={t2v:'文生视频',i2v:'图生视频',r2v:'参考生成'};
// Match upstreamWindowSpan in upstream.mjs, including float32 frame snapping.
function windowSpan(fps,total){
  const raw=Math.fround(total/fps)*fps;
  const snapped=Math.abs(raw-total)<=1e-6?total:raw;
  return Math.ceil((snapped-1-(fps===25?1:0))/4)*4+1;
}
function upstreamIssue(s,p){
  if(p.engine==='fitq'){
    if(!s.models.fitq135?.ok||p.model!=='fitq135')return '请在「模型目录」连接 FITQ 1.35 bpw 主模型。';
    if(!s.fitq.ready)return s.fitq.reason||'FITQ 运行环境尚未就绪，请检查 Python 和所需组件。';
    return '';
  }
  if(p.model==='fitq135')return 'FITQ 运行组件不可用，请检查「模型目录」。';
  if(p.engine!=='upstream')return '';
  const info=s.upstream;
  if(!info.ready)return info.reason||'生成组件尚未就绪，请检查工作台文件。';
  if(info.modes&&!info.modes.includes(p.mode))return (modeName[p.mode]||'当前模式')+'不支持当前模型。';
  if(info.modelRoles&&!info.modelRoles.includes(p.model))return (mainLabels(s)[p.model]||'该模型')+' 暂不支持此采样设置。';
  const {single,max}=engineLimits(s);
  if(Number(p.seconds)>(p.windowMode==='off'?single:max))return '时长超出所选分窗方式的支持范围。';
  if(p.windowMode==='manual'){
    const frames=p.windowFrames,overlap=p.windowOverlap,total=Math.round(Number(p.seconds)*Number(p.fps));
    if(!Number.isInteger(frames)||frames<33||frames%4!==1)return '每窗至少 33 帧，按 4 帧递增，如 33、49、65 或 97。';
    if(frames>=windowSpan(Number(p.fps),total))return '整段约 '+total+' 帧。请缩短每窗帧数、增加时长或改用单窗。';
    if(!$('windowOverlap').value.trim()||!Number.isInteger(overlap)||overlap<0||overlap%4||overlap>=frames)
      return '重叠帧数填 0 表示自动，手动值应是 4 的倍数且小于每窗帧数。';
  }
  if(p.resumeEnabled&&Number(p.steps)<2)return '保存断点需要至少 2 个采样步。';
  if(p.resumeId){
    const item=selectedCheckpoint(s);
    if(!item)return '这条断点已不可用，请重新选择。';
    const fields=['model','mode','res','aspect','seconds','fps','seed','steps','sampler','spark','audio','topk'];
    if(fields.some(k=>item[k]!=null&&String(item[k])!==String(p[k])))return '参数与选中的断点不一致，请先套用断点参数或选择从头生成。';
  }
  return '';
}
let savedRefiner=null,compatTopk=null,savedStepCache=null;
let beforeFitq=null,explicitSpark=null;
function syncFitq(s,busy){
  const info=s?.fitq;
  const active=isFitq(s);
  if(active){
    if(!beforeFitq)beforeFitq={mode,spark:$('spark').checked};
    if(mode!=='t2v')selectMode('t2v');
    $('spark').checked=false;
    engineMessage('fitqHint',info.ready?'FITQ 仅支持文生视频，可用加速 LoRA、生成音频和补帧。':info.reason||'请在「模型目录」检查 FITQ 运行环境。');
    $('fitqHint').classList.toggle('warn',!info.ready);
  }else{
    if(beforeFitq){
      $('spark').checked=beforeFitq.spark;
      if(beforeFitq.mode!=='t2v')selectMode(beforeFitq.mode);
      beforeFitq=null;
    }
  }
  $('imageMode').disabled=active;
  $('fitqSampler').disabled=busy||!active;
  $('fitqOptions').hidden=!active;
  $('sparkToggle').hidden=active;
  $('sparkTopkField').hidden=active;
}

function engineMessage(id,message){
  const el=$(id);el.hidden=!message;
  if(el.textContent!==message)el.textContent=message;
}
function syncEngine(s){
  const info=s?.upstream;
  const lockedNow=locked||closed||transfer.busy()||!!pickingOutput||!!pickingRef||savingOutput||s?.job?.state==='running';
  syncFitq(s,lockedNow);
  const supported=supportsLogSnr(s);
  for(const opt of $('sampler').options)if(opt.value==='unipc2_logsnr')opt.disabled=opt.hidden=!supported;
  if(info&&!supported&&$('sampler').value==='unipc2_logsnr')$('sampler').value='euler';
  const advanced=supportsAdvanced(s),fitq=isFitq(s),sparkMode=$('sparkMode');
  if(requiresAutoSpark(s)){
    if(sparkMode.value!=='auto')explicitSpark=sparkMode.value;
    sparkMode.value='auto';
  }else if(explicitSpark!==null){
    sparkMode.value=explicitSpark;explicitSpark=null;
  }
  const enabled=isUpstream(s),multi=windowed(s);
  syncExpertChunk(s,lockedNow);
  $('upstreamOptions').hidden=!advanced;
  $('sparkModeField').hidden=fitq;
  $('sparkTopkField').classList.remove('wide');
  engineMessage('modelHint',!s||fitq||advanced?'':info?.ready===false?
    '高级采样组件不可用，已启用基础采样。请检查 bin 目录。':
    s.models?.[$('model').value]?.ok?'当前模型使用单窗生成，支持最长 30 秒。分窗、采样步缓存和断点适用于 W4A8、INT8 等模型。':'');
  // Preserve the user's Refiner and preview choices across temporary window changes.
  if((multi||fitq)&&savedRefiner===null){
    savedRefiner=$('refiner').checked;
    if(savedRefiner&&rememberedFps)$('fps').value=rememberedFps;
    $('refiner').checked=false;
  }else if(!multi&&!fitq&&savedRefiner!==null){
    $('refiner').checked=savedRefiner;
    if(savedRefiner){rememberedFps=$('fps').value;$('fps').value='12.5'}
    savedRefiner=null;
  }
  if(!enabled){
    for(const option of $('topk').options)option.hidden=option.disabled=false;
    if(compatTopk!==null){$('topk').value=compatTopk;compatTopk=null}
  }
  put('audioRefLimit',audioLimit(s)>1?
    '最多 10 段，每段 2–30 秒、最多 50 MiB，合计不超过 60 秒。点击编号插入提示词。':
    enabled?'限 1 段，2–30 秒，最多 50 MiB。':'兼容引擎限 1 段，最长 30 秒，最多 50 MiB。');
  if(!advanced)return;
  if(enabled){
    const keep=$('topk'),allowed=info.sparkTopk||[0.25,0.3,0.4,0.5];
    if(!allowed.includes(Number(keep.value))){
      compatTopk??=keep.value;
      keep.value=String(allowed[0]);
    }
    for(const opt of keep.options)opt.hidden=opt.disabled=!allowed.includes(Number(opt.value));
  }
  for(const id of ['windowMode','windowFrames','windowOverlap','sampler'])$(id).disabled=lockedNow;
  const manual=$('windowMode').value==='manual',unipc=isUniPC($('sampler').value);
  const logSnr=$('sampler').value==='unipc2_logsnr',atEight=Number($('steps').value)===8;
  $('logSnrAdvice').hidden=!logSnr;
  $('applyLogSnrSteps').hidden=!logSnr||atEight;
  $('applyLogSnrSteps').disabled=lockedNow||!logSnr||atEight;
  const stepHint=atEight?'已设为 8 步。建议先用单窗短片测试。':'建议先用单窗短片测试 8 步。';
  engineMessage('logSnrHint',logSnr?stepHint+(multi?'分窗会固定衔接帧，不会按窗口自动分配提示词。':''):'');
  $('manualWindow').hidden=!manual;
  const joinable=multi&&mode==='t2v'&&$('sampler').value==='euler';
  const joinMode=$('windowJoin').value;
  $('joinBox').hidden=!joinable;
  $('windowJoin').disabled=!joinable||lockedNow;
  const notes={"joint": "每一步都让相邻窗口共同计算重叠区域。", "warm": "前半程固定部分重叠帧，后半程共同采样。", "pin": "沿用前窗的重叠帧，逐窗生成。", "legacy": "保留引擎默认行为，跳过时间标题识别。"};
  const promptHint=!manual&&joinMode==='joint'?
    '实际分成多窗时，无需点「一键分段」。按连续时间段（如 0—3秒：动作）分配动作和对白，每段只交给一窗。无时间轴时按窗数依次分配段落和整句，引号内对白不拆。单句场景共享，段数不足时其余窗接续。JSON 和 || 分段沿用原规则。':
    joinMode==='legacy'?'':'自动识别单独成行的连续时间段（如 0—2秒），也可用 || 手动分段。';
  engineMessage('joinHint',joinable?notes[joinMode]+promptHint:'');
  $('singleOptions').hidden=multi;
  const allowSave=!multi&&!unipc&&!!info.resume;
  const saveToggle=$('resumeEnabled');
  const list=checkpointList(s),select=$('resumeId');
  const entries=list.map(item=>[item.id,[item.created?new Date(item.created).toLocaleString('zh-CN'):'已保存',
    item.model?mainLabels(s)[item.model]||item.model:'',item.step+' / '+item.steps+' 步'].filter(Boolean).join(' · ')]);
  const revision=JSON.stringify(entries);
  if(select.dataset.list!==revision){
    const previous=select.value;
    select.replaceChildren(new Option('从头生成', ''),...entries.map(([id,label])=>new Option(label,id)));
    if(entries.some(([id])=>id===previous))select.value=previous;
    else if(previous)saveToggle.checked=false;
    select.dataset.list=revision;
  }
  const save=allowSave&&saveToggle.checked;
  $('resumeToggle').hidden=!allowSave;
  $('resumeEnabled').disabled=lockedNow||!allowSave;
  if(save){
    savedStepCache??=$('stepCache').value;
    $('stepCache').value='off';
  }else if(savedStepCache!==null){
    $('stepCache').value=savedStepCache;
    savedStepCache=null;
  }
  $('stepCache').disabled=lockedNow||multi||save;
  const caches=$('sampler').value==='res_2s'?['off','reuse']:info.stepCache;
  for(const opt of $('stepCache').options)opt.hidden=opt.disabled=!!caches&&!caches.includes(opt.value);
  if(caches&&!caches.includes($('stepCache').value))$('stepCache').value='off';
  const {single,max}=engineLimits(s);
  const manualHint='每窗从 33 帧起，按 4 帧递增。重叠填 0 为自动。';
  const methodHint=manual?manualHint:temporaryAutoWindow?'手动窗长已覆盖整段视频，本次改用自动分窗。':'自动模式根据显存估算，仅在需要时分窗。';
  const pin=$('sampler').value==='euler'||logSnr?'':'此采样器分窗时固定衔接帧。';
  engineMessage('windowHint',multi?methodHint+pin+'分窗最长 '+max+' 秒，支持动态预览，暂停 Refiner、断点和采样步缓存。':
    '单窗最长 '+single+' 秒。生成更长视频时请选择自动或手动分窗。');
  const cache=$('stepCache').value;
  const cacheNote=save?'保存断点时关闭采样步缓存。':cache==='off'?'':'缓存可减少重复计算，可能改变画面并增加显存占用。';
  const noResume=logSnr?'UniPC2 LogSNR 不支持保存断点和续跑。':unipc?'UniPC 不支持保存断点和续跑。':'';
  engineMessage('cacheHint',noResume+cacheNote);
  $('resumeFields').hidden=!allowSave||(!save&&!list.length);
  select.disabled=lockedNow||!list.length||!allowSave;
  const item=allowSave?selectedCheckpoint(s):null;
  $('resumeActions').hidden=!item;
  $('discardResume').disabled=lockedNow;
  $('restoreResume').disabled=lockedNow;
  $('restoreResume').hidden=!item?.model;
  const size=item?.bytes?' · '+(item.bytes/1048576).toFixed(1)+' MB':'';
  const saved=item?[modeName[item.mode],item.seconds?item.seconds+' 秒':'',item.fps?item.fps+' fps':'',item.seed!=null?'种子 '+item.seed:''].filter(Boolean).join(' · ')+size:'';
  engineMessage('resumeHint',item?(saved?saved+'。':'')+'请使用原提示词、素材及 LoRA。断点不保存提示词和素材。':
    save?'仅保留最近一个完整采样步，成功后自动清理。取消或失败时会在工作台缓存中保留断点。':
    '可选择一条已保存的断点，继续中断的任务。');
}
$('applyLogSnrSteps').onclick=()=>{
  if($('applyLogSnrSteps').hidden||$('applyLogSnrSteps').disabled||!supportsAdvanced()||$('sampler').value!=='unipc2_logsnr')return;
  $('steps').value='8';
  $('steps').dispatchEvent(new Event('input',{bubbles:true}));
};
for(const id of ['windowMode','sampler','stepCache','windowJoin'])$(id).onchange=refreshControls;
for(const id of ['windowFrames','windowOverlap'])$(id).oninput=refreshControls;
$('resumeEnabled').onchange=()=>{if(!$('resumeEnabled').checked)$('resumeId').value='';refreshControls()};
$('resumeId').onchange=()=>{if($('resumeId').value)$('resumeEnabled').checked=true;refreshControls()};
$('restoreResume').onclick=()=>{
  const item=selectedCheckpoint();
  if(!item||$('restoreResume').disabled)return;
  if(!Array.from($('model').options).some(opt=>opt.value===item.model)){
    notify('请先在「模型目录」连接断点使用的主模型。');return;
  }
  if(item.fps===25&&$('refiner').checked){notify('该断点使用 25 fps，请先关闭 Refiner。');return}
  if(item.mode&&Object.hasOwn(modeName,item.mode))selectMode(item.mode);
  for(const id of ['model','res','aspect','seconds','fps','steps','seed','sampler','topk']){
    if(item[id]!=null)$(id).value=String(item[id]);
  }
  if(typeof item.spark==='boolean')$('spark').checked=item.spark;
  if(typeof item.audio==='boolean')$('audio').checked=item.audio;
  $('resumeEnabled').checked=true;refreshControls();
};
$('discardResume').onclick=async()=>{
  const item=selectedCheckpoint();
  if(!item||$('discardResume').disabled||
     !confirmStudio('删除这条断点后将无法从第 '+item.step+' 步续跑。已保存的视频会保留。'))return;
  let error='';
  locked=true;refreshControls();
  try{
    await api('/api/magi/resume',{action:'discard',id:item.id});
    $('resumeId').value='';
  }catch(e){error=e.message}
  finally{
    locked=false;while(busyRead)await new Promise(resolve=>setTimeout(resolve,40));
    await refresh(true);if(error)notify(error);
  }
};
let wantDual=true;
try{wantDual=localStorage.getItem('tela.useDualDisk')!=='off'}catch{}
function rememberDual(value){
  wantDual=value;
  try{localStorage.setItem('tela.useDualDisk',wantDual?'on':'off')}catch{}
}
$('dualDisk')?.addEventListener('change',()=>{
  rememberDual($('dualDisk').checked);
  refreshControls();
});
function supportsDisk(s,role){
  if(!s?.models?.[role]?.ok||!s.dualDisk?.[role])return false;
  if(isFitq(s))return role==='fitq135';
  if(role==='fitq135')return false;
  return !isUpstream(s)||!s.upstream.modelRoles||s.upstream.modelRoles.includes(role);
}
function diskEnabled(){
  const role=$('model').value;
  return !!(wantDual&&supportsDisk(current,role)&&current.dualDisk[role].ready);
}
const transfer=(()=>{
  const dialog=$('transferDialog'),drive=$('transferDrive'),cycle=$('transferCycle');
  const url='/api/magi/transfer',key='tela.transferInProgress';
  const modelName=role=>mainLabels(current)[role]||current?.models?.[role]?.name||role.toUpperCase();
  const gib=n=>!Number.isFinite(n)?'—':n>0&&n<2**30?(n/2**20).toFixed(1)+' MiB':(n/2**30).toFixed(1)+' GiB';
  const diskName=d=>d.drive+' 盘 · 磁盘 '+d.disk;
  let planSet=null,mode='stripe',job=null,posting=false,stopping=false,watch,ticket=0,scanId=0,owned='',finished='';
  try{owned=sessionStorage.getItem(key)||''}catch{}
  const running=()=>job?.state==='running';
  const busy=()=>posting||running();
  const target=()=>planSet?.drives.find(d=>d.drive===drive.value);
  const choice=()=>target()?.plans.find(p=>p.mode===mode&&p.cycle===(mode==='full'?1:Number(cycle.value)));
  const percent=()=>job.state==='done'?100:job.totalBytes>0?Math.max(0,Math.min(99,Math.floor(job.doneBytes/job.totalBytes*100))):0;
  const phase=()=>({done:'传输完成',cancelled:'已取消传输',error:'传输失败'})[job.state]||
    (stopping?'正在取消':({copy:'正在写入',verify:'正在校验'})[job.phase]||'正在准备');
  function hint(message='',warn=false){
    const el=$('transferHint');
    if(el.textContent!==message)put('transferHint',message);
    el.classList.toggle('warn',warn);
  }
  function layout(view){
    $('transferOptions').hidden=view!=='options';
    $('transferProgress').hidden=view!=='job';
    $('transferStart').hidden=view!=='options';
    $('transferCancel').hidden=view!=='job'||!running();
    $('transferRetry').hidden=view!=='retry'&&!(view==='job'&&!running());
    put('transferRetry',view==='job'?'返回设置':'重新检测');
    put('transferBack',view==='job'&&running()?'后台传输':'关闭');
    hint();
  }
  function renderPlan(){
    if(!planSet||$('transferOptions').hidden)return;
    const d=target(),p=choice(),stripe=mode==='stripe';
    const other=planSet.drives.filter(x=>x.drive!==planSet.primary);
    const blocked=other.length===0?'未找到其他本地磁盘。':other.every(x=>x.reason)?other[0].reason:'';
    const unavailable=blocked||d?.reason||p?.reason||(!d?'请选择目标盘。':!p?'此磁盘不支持当前传输方式。':'');
    const occupied=!current||closed?'工作台未连接。':locked||current.job?.state==='running'?'当前任务结束后即可开始传输。':
      planSet.busy?'工作台正忙，请在空闲后重新检测。':'';
    $('transferPlan').hidden=!p;
    if(p){
      const left=d.free-p.need;
      put('transferFree',gib(d.free));put('transferNeed',gib(p.need));
      put('transferLeft',left<0?'不足':gib(left));
      $('transferLeft').className=left<26*2**30?'warn':'ok';
      put('transferFolder',p.folder);
      put('transferReuse','目标大小 '+gib(p.size)+' · 已有 '+p.existing+' / '+p.count+' 个权重文件'+(p.existing?'，校验后复用':''));
    }
    const reuse=p&&p.need===0;
    const action=stripe?(reuse?'校验并启用双盘':'开始建立缓存'):(reuse?'校验完整副本':'开始完整复制');
    put('transferStart',posting?'正在提交…':action);
    $('transferStart').disabled=posting||!!unavailable||!!occupied;
    for(const id of ['transferScan','transferDrive','transferCycle','transferStripe','transferFull'])$(id).disabled=posting;
    if(!d)cycle.disabled=true;
    hint(occupied||unavailable||(!reuse?'写入后至少保留 26 GiB 可用空间。':''),!!occupied||!!blocked||!!(unavailable&&d));
  }
  function selectMode(value){
    mode=value;
    const stripe=mode==='stripe',d=target();
    $('transferStripe').setAttribute('aria-pressed',String(stripe));
    $('transferFull').setAttribute('aria-pressed',String(!stripe));
    const layout=planSet.indexed?planSet.count+' 个权重文件和'+(planSet.role==='fitq135'?'清单':'索引'):planSet.count===1?'单个主模型文件':'全部主模型文件';
    put('transferModeHint',stripe?'请选择另一块物理硬盘，同一块硬盘的两个分区不能加速。校验通过后自动启用双盘读取。':
      '复制'+layout+'。完成后仍用原模型，如需使用副本，请在「模型目录」切换。');
    $('transferCycleLabel').hidden=!stripe;
    const plans=(d?.plans||[]).filter(p=>p.mode==='stripe');
    cycle.replaceChildren(...plans.map(p=>{
      const opt=new Option('1/'+p.cycle+' · '+gib(p.size),String(p.cycle));
      opt.disabled=!!p.reason;
      opt.title=p.reason||'';
      return opt;
    }));
    if(plans.length)cycle.value=String((plans.find(p=>!p.reason)||plans[0]).cycle);
    else cycle.replaceChildren(new Option('先选择目标盘',''));
    renderPlan();
  }
  function renderJob(){
    layout('job');
    const active=running(),ok=job.state==='done',stripe=job.mode==='stripe';
    const phaseLabel=phase(),n=percent();
    put('transferIntro',modelName(job.role)+' · '+(stripe?'双盘加速 1/'+job.cycle:'完整复制')+' · 目标 '+job.drive+' 盘');
    $('transferProgress').dataset.state=job.state;
    if($('transferPhase').textContent!==phaseLabel)put('transferPhase',phaseLabel);
    $('transferPhase').className=ok?'ok':job.state==='error'?'warn':'';
    put('transferPercent',n+'%');
    $('transferMeter').value=n;
    const count=job.count||'—';
    put('transferDetail','已完成 '+(job.completed||0)+' / '+count+' 个权重文件'+(job.totalBytes?' · 写入与校验 '+gib(job.doneBytes)+' / '+gib(job.totalBytes):''));
    put('transferLocation',job.folder||'');
    const result=active?'关闭弹窗后传输继续，请保持工作台运行。':
      ok?(stripe?'缓存校验通过，已启用双盘并行读取。':'主模型副本已校验。若要使用副本，请在「模型目录」选择上面的文件夹。'):
      job.message||'原模型已保留，可重新检测后继续。';
    put('transferResult',result);
    $('transferResult').className=job.state==='error'?'warn':'';
    $('transferCancel').disabled=stopping;
  }
  function receive(next){
    clearTimeout(watch);ticket++;
    job=next;
    if(!job){stopping=false;return}
    if(running()){
      owned=job.id;
      try{sessionStorage.setItem(key,owned)}catch{}
      watch=setTimeout(poll,1200);
    }else{
      finished=job.id;owned='';stopping=false;
      try{sessionStorage.removeItem(key)}catch{}
      if(job.state==='done'&&job.mode==='stripe')rememberDual(true);
      // A full status request started before the transfer finished may still carry the old cache.
      const sync=()=>{if(!closed)busyRead?setTimeout(sync,100):refresh(true)};
      setTimeout(sync,0);
    }
    if(dialog.open){scanId++;renderJob()}
  }
  async function poll(){
    if(closed||!running())return;
    const id=++ticket;
    try{
      const data=await api(url);
      if(id!==ticket)return;
      receive(data.job||{...job,state:'error',message:'未找到传输任务，请重新检测缓存。'});
      if(current)refreshControls();
    }catch{
      if(id!==ticket)return;
      hint('连接中断，正在重新获取传输进度…',true);
      watch=setTimeout(poll,3000);
    }
  }
  function status(s){
    if(s.transferVersion!==1||posting||running())return;
    if(planSet?.busy&&s.job?.state!=='running')planSet.busy=false;
    const j=s.transfer;
    if(j&&j.id!==job?.id&&j.id!==finished&&(j.state==='running'||j.id===owned))receive(j);
  }
  async function scan(){
    if(busy())return;
    const role=$('model').value,request=++scanId;
    job=null;planSet=null;
    layout('loading');put('transferIntro','分批写入并校验，原盘文件保留。');
    hint('正在检测本机磁盘和已有文件…');
    if(current)refreshControls();
    try{
      const data=await api(url+'?role='+encodeURIComponent(role));
      if(request!==scanId||!dialog.open)return;
      if(data.job?.state==='running'){receive(data.job);refreshControls();return}
      planSet=data;
      layout('options');
      const source=data.drives.find(d=>d.drive===data.primary);
      put('transferSource',modelName(role)+(data.count?' · '+(data.indexed?data.count+' 个分片':'单文件'):'')+' · 主盘 '+data.primary+' · 磁盘 '+data.disk+(source?' · 可用 '+gib(source.free):''));
      put('transferSourcePath',data.source);
      const opts=data.drives.map(d=>{
        const label=diskName(d)+(d.drive===data.current?' · 当前缓存':'')+(d.reason?' · '+d.reason:' · 可用 '+gib(d.free));
        const opt=new Option(label,d.drive);opt.disabled=!!d.reason;return opt;
      });
      drive.replaceChildren(new Option('请选择目标盘',''),...opts);
      drive.value=data.current&&opts.some(o=>o.value===data.current&&!o.disabled)?data.current:'';
      selectMode('stripe');
    }catch(e){
      if(request!==scanId||!dialog.open)return;
      layout('retry');hint(e.message,true);
    }
  }
  async function launch(){
    renderPlan();
    const d=target(),p=choice();
    if(!d||!p||busy()||$('transferStart').disabled)return;
    posting=true;renderPlan();refreshControls();
    let error='';
    try{
      const data=await api(url+'/start',{role:planSet.role,drive:d.drive,mode:p.mode,cycle:p.cycle});
      receive(data.job);
    }catch(e){error=e.message}
    finally{
      posting=false;
      if(current)refreshControls();
      if(error){
        if(dialog.open){layout('retry');hint(error,true)}
        else notify(error);
        void refresh(true);
      }
    }
  }
  async function cancel(){
    if(!running()||stopping)return;
    const id=job.id;
    stopping=true;renderJob();
    try{
      const data=await api(url+'/cancel',{id});
      if(running()&&job.id===id)receive(data.job);
    }catch(e){
      if(running()&&job.id===id){stopping=false;renderJob();hint(e.message,true)}
    }
    if(current)refreshControls();
  }
  $('manageDisk').onclick=()=>{
    if(closed||posting)return;
    dialog.showModal();
    if(job)renderJob();else void scan();
  };
  $('transferClose').onclick=$('transferBack').onclick=()=>dialog.close();
  dialog.addEventListener('close',()=>{
    scanId++;planSet=null;
    if(!running())job=null;
    if(current)refreshControls();
  });
  $('transferScan').onclick=$('transferRetry').onclick=scan;
  $('transferStripe').onclick=()=>selectMode('stripe');
  $('transferFull').onclick=()=>selectMode('full');
  drive.onchange=()=>selectMode(mode);
  cycle.onchange=renderPlan;
  $('transferStart').onclick=launch;
  $('transferCancel').onclick=cancel;
  return {busy,status,summary:()=>job?modelName(job.role)+' · '+job.drive+' 盘 · '+phase()+(running()?' '+percent()+'%':''):'',
    update:()=>{if(dialog.open&&planSet&&!job)renderPlan()}};
})();
function renderDisk(s,doing){
  const row=$('dualDiskRow'),box=$('dualDisk');
  if(!row||!box)return;
  const role=$('model').value,info=s.dualDisk?.[role],summary=transfer.summary();
  const available=supportsDisk(s,role);
  row.hidden=!available&&!summary;
  if(row.hidden)return;
  $('dualDiskLabel').hidden=!available;
  $('manageDisk').hidden=s.transferVersion!==1&&!summary;
  $('manageDisk').disabled=locked||closed||(!summary&&transfer.busy())||!!pickingRef||!!pickingOutput||savingOutput;
  put('manageDiskText',summary?(transfer.busy()?'查看传输':'查看结果'):'管理缓存');
  box.checked=diskEnabled();
  box.disabled=locked||doing||transfer.busy()||!info?.ready;
  const status=summary||(info.ready?(box.checked?info.primary+' + '+info.drive+'  ·  '+info.gb+' GiB 缓存':'仅从 '+info.primary+' 盘读取主模型'):'单盘 · '+info.reason);
  const hint=$('dualDiskHint');
  if(hint.textContent!==status)hint.textContent=status;
  hint.classList.toggle('on',box.checked);
  transfer.update();
}
function reserveValues(){
  if(!current?.reserveVersion||$('vram').value!=='auto'||isFitq())return {};
  const reserveMode=$('reserveMode').value;
  if(reserveMode==='custom')return {reserveMode,customReserveMiB:$('customReserveMiB').value};
  return {reserveMode};
}
function refreshReserve(s,p,busy){
  const field=$('reserveField'),select=$('reserveMode'),input=$('customReserveMiB');
  const available=p.vram==='auto'&&p.engine!=='fitq';
  const supported=s.reserveVersion>=1&&!!globalThis.magiReserve;
  field.hidden=!available;
  select.disabled=!available||!supported||busy;
  const custom=available&&supported&&p.reserveMode==='custom';
  $('reserveCustom').hidden=!custom;
  input.disabled=select.disabled||!custom;
  const amount=available&&supported?globalThis.magiReserve.fixedMiB(p):0;
  const issue=amount===null?globalThis.magiReserve.invalid:'';
  input.setAttribute('aria-invalid',String(!!issue));
  const warn=!!issue||amount>0&&amount<2048;
  const message=!supported?'请在任务结束后重启工作台，启用显存预留选项。':
    issue||(custom?'可填 1280–4096 MiB。':'')+
    (!amount?'根据分辨率、时长、参考素材和预览自动调整。':
     warn?'预留已含预览。余量较小，显存不足时请改用自动。':
     '固定总预留，已含预览。实际剩余显存可能更多。');
  $('reserveHint').classList.toggle('warn',warn);
  if($('reserveHint').textContent!==studioText(message))put('reserveHint',studioText(message));
  return issue;
}
function values(){
  const media=mode==='r2v'?{refs:refs.map(({kind,path,file})=>file?{kind,drop:dropInfo(file)}:{kind,path})}:
    mode==='i2v'&&lastPending?{frame,lastFrameDrop:dropInfo(lastPending)}:{frame};
  const lora=current?.loraVersion>=1?{lora:$('lora').value,loraStrength:$('lora').value?Number($('loraStrength').value):1}:{};
  const animation=current?.previewVersion===1?{animatedPreview:$('animatedPreview').checked,previewStep:Number($('previewStep').value)}:{};
  const sound=!audioRef||!supportsAudioRef(current)?{}:audioRef.file?
    {audioRefDrop:dropInfo(audioRef.file)}:{audioRef:audioRef.path};
  if(mode==='r2v'&&resizeId())media.refResize=resizeId();
  if(mode==='r2v'&&moreAudio.length&&audioRef)sound.extraAudioRefs=moreAudio.map(r=>r.file?{drop:dropInfo(r.file)}:r.path);
  const expert=supportsExpertChunk()?{expertChunk:Number($('expertChunk').value)}:{};
  if(supportsPrefetch()){
    const slots=$('prefetchSlots').value;
    expert.prefetchSlots=slots==='auto'?'auto':Number(slots);
  }
  return {mode,...media,...sound,...lora,...animation,...expert,...reserveValues(),...(diskEnabled()?{dualDisk:true}:{}),refiner:!!current?.refinerVersion&&$('refiner').checked,...Object.fromEntries(ids.map(id=>[id,readSetting(id)])),...upstreamValues()};
}
// Match the final render dimensions. Never pass paths, the prompt, or file
// objects to the estimator. Dropped references count the same as picked ones.
const geometry=globalThis.magiGeometry;
function budgetSettings(p){
  const [width,height]=geometry.size(p.res,p.aspect);
  const media=p.mode==='r2v'?p.refs||[]:[];
  const seconds=Number(p.seconds),fps=Number(p.fps);
  return {model:p.model,mode:p.mode,res:p.res,aspect:p.aspect,width,height,seconds,fps,
    reserveMode:p.reserveMode,customReserveMiB:p.customReserveMiB,
    frames:Math.round(seconds*fps),steps:Number(p.steps),images:media.filter(x=>x.kind==='image').length,
    hasLastFrame:p.mode==='i2v'&&!!(p.lastFrameDrop||p.lastFrame||p.hasLastFrame),
    videos:media.filter(x=>x.kind==='video').length,audioRef:p.mode==='r2v'&&!!(p.audioRef||p.audioRefDrop),extraAudioCount:p.extraAudioRefs?.length||0,
    audio:!!p.audio,lora:!!p.lora,animatedPreview:!!p.animatedPreview,previewStep:p.animatedPreview?Number(p.previewStep):0,
    spark:!!p.spark,sparkMode:p.sparkMode,topk:Number(p.topk)};
}
function suggestedBudget(s,settings){
  const animated=settings.animatedPreview&&s.budgetVersion>=3;
  const budget=animated?s.previewBudget:s.autoBudget;
  if(s.budgetVersion>=4){
    if(Number.isFinite(s.gpu?.freeMB)&&typeof globalThis.magiBudgetPlan==='function'){
      return globalThis.magiBudgetPlan(s.gpu,settings);
    }
    // A cached page may have missed the policy script. Leave the baseline
    // guard in place, but don't present an idle estimate as the job budget.
    return {deferred:true,vram:budget?.vram,autoIssue:animated?s.previewIssue:s.autoIssue};
  }
  return {...budget,autoIssue:animated?s.previewIssue:s.autoIssue};
}
function showReserve(freeMiB,reserveMiB,job){
  const active=job?.state==='running';
  const measured=active&&!job.check&&!job.secondStep?job.budgets?.reserveMiB:0;
  const target=active?measured:reserveMiB;
  const show=!active&&freeMiB>0&&reserveMiB>0;
  $('reserveSummary').hidden=!target;
  put('reserveSummary',target?'目标预留 '+target+' MiB':'');
  $('reserveMeter').hidden=!show;
  if(show){
    const usable=Math.max(0,freeMiB-reserveMiB);
    put('reserveFree','预留后可用 '+(usable/1024).toFixed(2)+' GiB');
    put('reserveTarget','目标预留 '+reserveMiB+' MiB');
    $('reserveFill').style.width=Math.min(100,reserveMiB/freeMiB*100)+'%';
  }
}
function showRetry(job){
  const msg=job?.state==='running'&&!job.cancelled&&!job.check&&typeof job.retryHint==='string'?job.retryHint.trim():'';
  $('retryHint').hidden=!msg;
  if($('retryHint').textContent!==msg)put('retryHint',msg);
}
function put(id,v){$(id).textContent=v}
function jobLogText(job){
  const lines=job.lines.filter(line=>line!==job.budgetLine);
  // Keep the window plan readable after the server's 65-line log rolls over.
  const earlier=job.cueReports?.filter(line=>!lines.includes(line))||[];
  return earlier.concat(lines).join('\n')||job.stage;
}
function notify(text){$('notice').hidden=!text;put('notice',text||'')}
const loraKey=path=>path.replaceAll('/','\\').toLowerCase();
const loraLeaf=path=>path.split(/[\\/]/).pop();
let loraSnapshot=null;
const loraOptions=new Map();
function updateLoraList(s){
  const select=$('lora'),previous=select.value;
  const preferred=loraKey(s.paths?.lora||'');
  loraOptions.clear();
  for(const item of s.loras||[]){
    if(item?.path&&typeof item.path==='string')loraOptions.set(loraKey(item.path),item);
  }
  const options=[new Option('关闭','')];
  const items=[...loraOptions.values()];
  items.sort((a,b)=>Number(loraKey(b.path)===preferred)-Number(loraKey(a.path)===preferred));
  for(const item of items){
    const name=item.name||loraLeaf(item.path);
    const option=new Option(item.upstreamOnly?name+' · 专家层':name,item.path);
    option.title=item.path;
    options.push(option);
  }
  // Never silently render without an adapter that was selected before a rescan.
  const match=loraOptions.get(loraKey(previous));
  if(previous&&!match){
    const unavailable=new Option('已失效 · '+loraLeaf(previous),previous);
    unavailable.disabled=true;options.push(unavailable);
  }
  select.replaceChildren(...options);
  select.value=match?.path||previous;
  loraSnapshot=s;
}
function refreshLora(s){
  const supported=s?.loraVersion>=1;
  $('loraBox').hidden=!supported;
  if(!supported){
    if(s){loraSnapshot=null;loraOptions.clear();$('lora').value=''}
    return '';
  }
  if(loraSnapshot!==s)updateLoraList(s);
  const select=$('lora'),strength=$('loraStrength'),path=select.value;
  const item=loraOptions.get(loraKey(path)),amount=Number(strength.value);
  const disabled=locked||s.job?.state==='running'||closed;
  const wrongEngine=item?.upstreamOnly&&!isUpstream(s);
  const invalidStrength=!!path&&(!Number.isFinite(amount)||amount<0.01||amount>2);
  const issue=path&&!item?'所选 LoRA 已失效，请重新选择或关闭。':
    wrongEngine?'当前主模型不支持这个专家层 LoRA，请选择 W4A8、INT8 等模型，或更换 LoRA。':
    invalidStrength?'LoRA 强度应在 0.01 到 2 之间。':'';
  select.disabled=disabled||(!path&&!loraOptions.size);
  select.title=path||'关闭';
  $('loraScale').hidden=!path;
  strength.disabled=!path||disabled;
  strength.setAttribute('aria-invalid',String(!!item&&invalidStrength));
  $('loraMinus').disabled=disabled||amount<=0.01;
  $('loraPlus').disabled=disabled||amount>=2;
  const suggestSix=!!item&&([4,6].includes(item.steps)||(!item.steps&&/(^|[^a-z0-9])[46][-_ ]*steps?(?=$|[^a-z0-9])/i.test(loraLeaf(item.path))));
  const atSix=Number($('steps').value)===6;
  const help=issue||(!loraOptions.size?'在「管理文件」中连接本机的 MAGI-2 加速 LoRA。':
    suggestSix?(atSix?'已使用建议的 6 步。':'工作台建议 6 步，当前步数未改动。'):
    item?'采样步数保持不变，请按 LoRA 说明设置。':'');
  $('loraHint').classList.toggle('warn',!!issue);
  if($('loraHint').textContent!==help)put('loraHint',help);
  $('applyLoraSteps').hidden=!suggestSix||atSix||!!wrongEngine;
  $('applyLoraSteps').disabled=disabled||!suggestSix||!!issue;
  return issue;
}
function changeStrength(direction){
  const input=$('loraStrength');
  if(input.disabled)return;
  const strength=Number.isFinite(input.valueAsNumber)?input.valueAsNumber:1;
  const next=Math.round((strength+direction*0.05)*100)/100;
  input.value=String(Math.min(2,Math.max(0.01,next)));
  input.dispatchEvent(new Event('input',{bubbles:true}));
}
const refs=[];
const refNames={image:'图片',video:'视频',audio:'音频'};
const tooManyReferences=limit=>resizeId()&&current.refResizeLimits[resizeId()]===limit?
  '当前缩放档位最多允许 '+limit+' 张图片。请切换档位、关闭缩放或移除多余图片。':'当前模型最多可选 '+limit+' 张图片和 1 段视频。请移除多余素材或更换模型。';
const refPattern=/@(图片|视频|image|video)(\d+)/gi;
const refEmpty='请至少选择一张图片或一段视频。';
const promptPlaceholder=$('prompt').placeholder,defaultPromptHint=$('promptHint').textContent;
let pickingRef=null,refMessage='',audioRef=null,audioMessage='';
let previousAudio=null,referenceOutput=true,moreAudio=[];
// Each reference object lives as long as its selection, never cache by filename.
const probeCache=new WeakMap();
let probeQueue=Promise.resolve();
async function inspectMedia(ref){
  if(ref.file){
    return new Promise((resolve,reject)=>{
      const image=ref.kind==='image',el=document.createElement(image?'img':ref.kind);
      const url=URL.createObjectURL(ref.file);
      const timer=setTimeout(()=>finish(),12000);
      function finish(meta){
        clearTimeout(timer);el.onerror=el.onload=el.onloadedmetadata=null;
        el.removeAttribute('src');URL.revokeObjectURL(url);
        if(meta)resolve(meta);else reject(Error('metadata'));
      }
      el.onerror=()=>finish();
      if(image)el.onload=()=>finish(el.naturalWidth?{width:el.naturalWidth,height:el.naturalHeight}:null);
      else{
        el.preload='metadata';el.muted=true;
        el.onloadedmetadata=()=>finish(Number.isFinite(el.duration)&&el.duration>0&&(ref.kind==='audio'||el.videoWidth>0)?
          {duration:el.duration,width:el.videoWidth,height:el.videoHeight}:null);
      }
      el.src=url;
    });
  }
  const res=await fetch('/api/magi/refs',{method:'POST',redirect:'error',signal:AbortSignal.timeout(18000),
    headers:{'Content-Type':'application/json','X-Tela-Paths':'1'},
    body:JSON.stringify({action:'probe',kind:ref.kind,path:ref.path})});
  if(!res.ok)throw Error('metadata');
  return res.json();
}
function probeItem(ref){
  if(probeCache.has(ref))return probeCache.get(ref);
  const item={waiting:true};
  probeCache.set(ref,item);
  probeQueue=probeQueue.then(async()=>{
    if(!refs.includes(ref)&&!sounds().includes(ref)){probeCache.delete(ref);return}
    try{item.info=await inspectMedia(ref)}
    catch{item.failed=true}
    finally{item.waiting=false}
    refreshControls();
  }).catch(()=>{});
  return item;
}
function resizeId(s=current){
  return s?.refResizeLimits&&$('autoResize').checked?$('refResize').value:undefined;
}
function predict(s){
  const meter=$('tokenMeter'),en=!!globalThis.studioLexicon?.isEn();
  meter.hidden=mode!=='r2v'||!s?.refResizeLimits||!isUpstream(s);
  const list=sounds(),audio=list.map(r=>probeCache.get(r)?.info?.duration);
  if(mode==='r2v'&&s?.refResizeLimits&&s?.job?.state!=='running'&&!s.h3&&!locked)
    for(const item of [...refs,...list])probeItem(item);
  const missing=audio.some(d=>d==null);
  const duration=audio.reduce((a,b)=>a+(b||0),0);
  const summary= !list.length?'':(en?list.length+' / '+audioLimit(s)+' clips':list.length+' / '+audioLimit(s)+' 段')+
    (missing?(list.some(r=>probeCache.get(r)?.failed)?(en?' · Check duration at preflight':' · 时长待预检'):' · …'):
    ' · '+duration.toFixed(1)+' / '+(audioLimit(s)>1?60:30)+(en?' s':' 秒'));
  $('audioSummary').hidden=!summary;
  if($('audioSummary').textContent!==summary)put('audioSummary',summary);
  if(meter.hidden)return;
  const meta=refs.map(r=>probeCache.get(r));
  const waiting=meta.some(r=>!r||r.waiting),unknown=meta.some(r=>r?.failed);
  const pictures=refs.flatMap((r,i)=>r.kind==='image'&&meta[i]?.info?[meta[i].info]:[]);
  const video=meta[refs.findIndex(r=>r.kind==='video')]?.info;
  const id=resizeId(s);
  let result;
  try{result=magiReference.estimate(pictures,video,list.length,id&&pictures.length<=s.refResizeLimits[id]?id:null,wireTags($('prompt').value))}
  catch{result=null}
  const partial=waiting||unknown||!result;
  const n=result?.vision||0,fmt=v=>v.toLocaleString('en-US');
  const level=partial?'pending':n>16384?'over':n>=14746?'near':'ok';
  meter.dataset.level=level;
  const set=(key,val)=>{if($(key).textContent!==val)put(key,val)};
  set('tokenTotal',(partial?(waiting?'…':'—'):'≈ '+fmt(n))+' / 16,384');
  $('tokenBar').value=partial?0:Math.min(16384,n);
  set('tokenVisual',partial?'':(en?'Images ':'图片 ')+fmt(result.images)+(en?' · Video ':' · 视频 ')+fmt(result.video)+(en?' · Labels ':' · 标记 ')+result.header);
  set('tokenText',!result?'':(en?'Separate · Text ≈ ':'单独计算 · 正文约 ')+fmt(result.text)+(en?' · Audio tags ≈ ':' · 音频占位约 ')+result.audio);
  const note=waiting?'正在读取参考素材信息…':unknown||!result?'部分素材信息无法读取，暂不能预测总量。':
    level==='over'?'预计超出视觉上限，请缩小或减少参考图，或缩短参考视频。':
    result.adjusted?'为预留上下文空间，将适当缩小参考图。':
    level==='near'?'预计接近视觉上限，建议为视频和素材标记预留空间。':'';
  $('tokenNote').hidden=!note;
  set('tokenNote',studioText(note));
}
function audioLimit(s=current){
  return s?.multiAudioVersion===1&&supportsAdvanced(s,'r2v')?10:1;
}
function sounds(){return audioRef?[audioRef,...moreAudio]:[]}
function validateAddedAudio(items){
  if(items.some(r=>r.kind!=='audio'))throw Error(audioFormats);
  if(items.length&&audioLimit()>1&&sounds().length+items.length>10)throw Error('最多可添加 10 段参考音频。');
  if(audioLimit()===1&&items.length>1)throw Error('兼容引擎只支持 1 段参考音频。');
}
function addSounds(items){
  validateAddedAudio(items);
  const all=audioLimit()>1?[...sounds(),...items]:items;
  moreAudio=all.slice(1);
  setAudioRef(all[0]);
}
function removeSound(i){
  const list=sounds();
  if(!list[i])return;
  const p=$('prompt');
  p.value=p.value.replace(/@(音频|audio)(\d+)/gi,(tag,kind,n)=>
    Number(n)===i+1?'':Number(n)>i+1&&Number(n)<=list.length?'@'+kind+(Number(n)-1):tag);
  list.splice(i,1);moreAudio=list.slice(1);
  setAudioRef(list[0]||null);refreshControls();
}
function drawSounds(){
  const box=$('moreAudio'),list=sounds(),en=!!globalThis.studioLexicon?.isEn();
  const signature=JSON.stringify([en,list.map(r=>[r.path||r.file?.name,probeCache.get(r)?.info?.duration])]);
  if(box.renderKey===signature)return;
  box.renderKey=signature;
  function name(el,ref){
    const raw=ref?.file?.name||ref?.path||'',d=ref&&probeCache.get(ref)?.info?.duration;
    el.title=raw;el.textContent=raw.split(/[\\/]/).pop()+(d?' · '+d.toFixed(1)+(en?' s':' 秒'):'');
  }
  name($('audioRefName'),audioRef);
  $('audioRefTag').textContent=displayTag('@音频1');
  box.replaceChildren(...moreAudio.map((r,i)=>{
    const row=document.createElement('div'),b=document.createElement('button'),label=document.createElement('span'),del=document.createElement('button');
    row.className='row audioExtra';b.type=del.type='button';b.className='tag';del.className='link';
    const tag='@音频'+(i+2);b.textContent=displayTag(tag);b.onclick=()=>insertRef(tag);
    label.className='audioName';label.translate=false;name(label,r);
    del.textContent=studioText('移除');del.onclick=()=>removeSound(i+1);
    row.append(b,label,del);return row;
  }));
}


function restoreAudio(){
  if(previousAudio===null)return;
  referenceOutput=$('audio').checked;
  $('audio').checked=previousAudio;
  previousAudio=null;
}
function enableRefAudio(enabled){
  if(previousAudio===null)previousAudio=$('audio').checked;
  $('audio').checked=enabled;
}
const audioFormats='支持 WAV、MP3、FLAC、OGG、M4A、AAC 或 OPUS 音频。';
function setAudioRef(item){
  if(item&&item.kind!=='audio')throw Error(audioFormats);
  audioRef=item;
  audioMessage='';
  $('audioRefPath').value='';
  if(item)enableRefAudio(true);
  else restoreAudio();
  dropFeedback('');
  workspace?.save();
}
function audioRefIssue(s){
  if(mode!=='r2v')return '';
  if(!audioRef&&!$('audioRefPath').value.trim())return /@(?:音频|audio)\d+/i.test($('prompt').value)?'请检查提示词中的参考音频编号。':'';
  if(!supportsAudioRef(s))return '当前服务不支持参考音频，请移除音频或重启工作台。';
  if($('audioRefPath').value.trim()||!audioRef)return '请点击「添加」确认音频路径，或清空输入框。';
  if(sounds().length>audioLimit(s))return '兼容引擎只支持 1 段参考音频。';
  const issue=magiReference.audioIssue(sounds().map(r=>probeCache.get(r)?.info?.duration),isUpstream(s));
  if(issue)return issue;
  for(const [,n] of $('prompt').value.matchAll(/@(?:音频|audio)(\d+)/gi))
    if(!/^[1-9]\d?$/.test(n)||Number(n)>sounds().length)return '请检查提示词中的参考音频编号。';
  if(sounds().some(r=>r.file)&&!audioDrop(s))return '当前服务不支持拖入音频，请重新选择文件。';
  if(!$('audio').checked)return '使用参考音频需勾选「生成音频」。如果只需画面，请移除参考音频。';
  return '';
}
function refreshAudioRef(s){
  const supported=supportsAudioRef(s),box=$('audioRefBox');
  const path=$('audioRefPath').value.trim();
  box.hidden=mode!=='r2v'||(!supported&&!audioRef&&!path);
  $('clearRefs').textContent=supported?'清空图片和视频':'清空素材';
  box.disabled=!s||locked||!!pickingRef||closed||!!pickingOutput||s.job?.state==='running';
  if(box.hidden)return '';
  const multi=audioLimit(s)>1;
  $('pickAudioRef').disabled=!supported||(multi&&sounds().length>=10);
  $('pickAudioRef').textContent=audioRef&&!multi?'重选音频':'＋ 选择音频';
  $('audioRefChoice').hidden=!audioRef;
  $('audioRefPathRow').hidden=!!audioRef&&!multi;
  $('addAudioRef').disabled=!path||!supported;
  $('audioRefDropHint').hidden=!audioDrop(s)||sounds().length>=audioLimit(s);
  drawSounds();
  const issue=audioRefIssue(s),feedback=audioMessage||issue;
  $('audioRefFeedback').hidden=!feedback;
  if($('audioRefFeedback').textContent!==feedback)put('audioRefFeedback',feedback);
  return issue;
}
function addAudioPath(){
  if($('audioRefBox').disabled||!supportsAudioRef(current))return;
  try{addSounds([parseRef($('audioRefPath').value)])}
  catch(e){audioMessage=e.message}
  refreshControls();
}
function refCount(kind){return refs.filter(r=>r.kind===kind).length}
function refLabel(index){
  const kind=refs[index].kind;
  return '@'+refNames[kind]+refs.slice(0,index+1).filter(r=>r.kind===kind).length;
}
function selectMode(next){
  if(next==='r2v'&&!(current?.r2vVersion>=1))return;
  dropFeedback('');
  if(next!==mode&&audioRef){
    if(next==='r2v')enableRefAudio(referenceOutput);
    else restoreAudio();
  }
  mode=next;
  for(const b of $('mode').children){
    b.classList.toggle('on',b.dataset.val===mode);
    b.setAttribute('aria-pressed',String(b.dataset.val===mode));
  }
  $('imageBox').hidden=mode!=='i2v';
  $('refBox').hidden=mode!=='r2v';
  $('prompt').placeholder=mode==='r2v'?'描述想要的画面，可用 @图片1 指定主体、@视频1 指定动作。':promptPlaceholder;
  put('promptHint',mode==='r2v'?'点击素材标签可插入提示词，也可直接描述画面。':defaultPromptHint);
}
function referenceIssue(s){
  if(!(s?.r2vVersion>=1))return '当前服务不支持参考生成。';
  if(!supportsDrop(s)&&refs.some(r=>r.file))return '当前服务不支持拖入的素材，请移除或重选文件。';
  if(pickingRef)return '请在 Windows 中选择文件。按 Alt + Tab 切换窗口，或按 Esc 取消。';
  const needed=[['Wan VAE',s.image],['Python',s.python],['FFmpeg',s.ffmpeg],['FFprobe',s.runtimeInfo?.ffprobe]];
  const unavailable=needed.filter(([,ok])=>!ok).map(([name])=>name);
  if(unavailable.length)return '参考生成需要 '+unavailable.join('、')+'。请在「模型目录」检查组件和运行环境。';
  if($('refPath').value.trim())return '请点击「添加」确认路径，或清空输入框。';
  if(!refs.length)return refEmpty;
  if(refCount('image')>imageLimit(s))return tooManyReferences(imageLimit(s));
  const labels=refs.map((_,i)=>refLabel(i));
  for(const [tag] of $('prompt').value.matchAll(refPattern)){
    if(!labels.includes(wireTags(tag)))return '提示词中的 '+tag+' 没有对应素材，请检查编号。';
  }
  return '';
}
function refreshReferences(s){
  if(!s){$('refBox').disabled=$('refMode').disabled=true;return ''}
  const supported=s.r2vVersion>=1;
  $('refMode').hidden=!supported;$('refMode').disabled=!supported||isFitq(s);
  $('refBox').disabled=!supported||locked||pickingRef||!!pickingOutput||s.job?.state==='running';
  if(mode!=='r2v')return '';
  if(!supported){selectMode('t2v');return ''}
  const count=refCount('image'),limit=imageLimit(s);
  $('refScale').hidden=!s.refResizeLimits;
  $('refResize').disabled=!resizeId(s);
  $('scaleHint').hidden=!resizeId(s);
  const sizeHint=resizeId(s)==='1080p'?'横图限 1920×1080，竖图限 1080×1920。':'长边不超过 '+$('refResize').value+' 像素。';
  const scaleText=studioText(sizeHint)+studioText('等比缩小副本，小图不放大，原图不变。');
  if($('scaleHint').textContent!==scaleText)put('scaleHint',scaleText);
  const hint=resizeId(s)?'当前最多可选 '+limit+' 张图片和 1 段视频。':'当前模型最多支持 '+limit+' 张图片和 1 段视频。可只选视频。';
  if($('refLimitsHint').textContent!==studioText(hint))put('refLimitsHint',hint);
  put('refImageCount',count+'/'+limit);
  put('refVideoCount',refCount('video')+'/1');
  $('pickRefImage').disabled=count>=limit;
  $('pickRefVideo').disabled=refCount('video')>=1;
  $('addRefPath').disabled=!$('refPath').value.trim();
  const issue=referenceIssue(s);
  const feedback=count>limit?tooManyReferences(limit):refMessage||(issue===refEmpty?'':issue);
  $('refFeedback').hidden=!feedback;
  if($('refFeedback').textContent!==feedback)put('refFeedback',feedback);
  return issue;
}
function insertRef(tag){
  tag=displayTag(tag);
  const p=$('prompt');
  const start=p.selectionStart,end=p.selectionEnd;
  const insert=(start&&/\S/.test(p.value[start-1])?' ':'')+tag+' ';
  if(p.value.length-end+start+insert.length>p.maxLength){
    refMessage='提示词已达到字数上限，请先删减内容。';refreshControls();return;
  }
  p.focus();p.setRangeText(insert,start,end,'end');
  p.dispatchEvent(new Event('input',{bubbles:true}));
}
function drawRefs(){
  dropFeedback('');
  $('clearRefs').hidden=$('refList').hidden=!refs.length;
  $('refList').replaceChildren(...refs.map((ref,i)=>{
    const {kind,path,file}=ref;
    const li=document.createElement('li'),name=document.createElement('span'),tag=refLabel(i);
    const button=(text,title,handler)=>{
      const b=document.createElement('button');
      b.type='button';b.textContent=text;b.title=title;b.setAttribute('aria-label',title);b.onclick=handler;
      return b;
    };
    name.setAttribute('translate','no');
    name.textContent=file?file.name:path.split(/[\\/]/).pop();
    name.title=file?file.name:path;
    if(file&&kind==='image'){
      const thumb=document.createElement('img');
      thumb.alt='';thumb.loading='lazy';thumb.decoding='async';
      thumb.onerror=()=>{thumb.hidden=true};
      ref.preview??=URL.createObjectURL(file);
      thumb.src=ref.preview;
      name.prepend(thumb);
    }
    li.append(button(tag,'插入 '+tag,()=>insertRef(tag)),name,
      button('重选','重选 '+tag,()=>pickRef(kind,i)),
      button('×','移除 '+tag,()=>removeRef(i)));
    return li;
  }));
  refreshControls();
  workspace?.save();
}
function releaseRef(ref){
  if(ref.preview){URL.revokeObjectURL(ref.preview);delete ref.preview}
}
function removeRef(index){
  // Keep existing prompt tags attached to the same files after a deletion.
  const before=refs.slice(),labels=before.map((_,i)=>refLabel(i));
  if(index===undefined){refs.splice(0).forEach(releaseRef);$('refPath').value=''}
  else releaseRef(refs.splice(index,1)[0]);
  const p=$('prompt'),old=p.value;
  const updated=old.replace(refPattern,tag=>{
    const i=labels.indexOf(wireTags(tag));
    if(i<0)return tag;
    const next=refs.indexOf(before[i]);
    return next<0?'':displayTag(refLabel(next),/^@[a-z]/i.test(tag));
  });
  if(updated!==old)p.value=updated;
  refMessage=updated===old?'':'已同步更新提示词中的素材标签。';
  drawRefs();
}
function mediaKind(name){
  if(/\.(png|jpe?g|webp)$/i.test(name))return 'image';
  if(/\.(mp4|mov|mkv|webm|m4v|avi)$/i.test(name))return 'video';
  if(supportsAudioRef(current)&&/\.(wav|mp3|flac|ogg|m4a|aac|opus)$/i.test(name))return 'audio';
  throw Error('支持 PNG、JPG、JPEG、WebP 图片和 MP4、MOV、MKV、WebM、M4V、AVI 视频。'+(supportsAudioRef(current)?audioFormats:''));
}
function parseRef(value){
  const path=value.trim().replace(/^"(.*)"$/,'$1');
  if(!/^[a-z]:[\\/][^\\/]/i.test(path)||/[\x00-\x1f"<>|*?:]/.test(path.slice(2)))
    throw Error('请使用带盘符的本机绝对路径。');
  return {kind:mediaKind(path),path};
}
function addRefs(items,limit=imageLimit()){
  if(items.some(r=>r.kind==='audio'))throw Error('请在「参考音频」中添加音频。');
  for(const kind of ['image','video']){
    if(refCount(kind)+items.filter(r=>r.kind===kind).length>(kind==='image'?limit:1))
      throw Error(tooManyReferences(limit));
  }
  refs.push(...items);
}
function addPasted(paths){
  if($('refBox').disabled)return;
  try{
    addRefs(paths.map(parseRef));
    $('refPath').value='';refMessage='';drawRefs();
  }catch(e){refMessage=e.message;refreshControls()}
}
async function pickRef(kind,index){
  const sound=kind==='audio';
  if(sound?$('audioRefBox').disabled||!supportsAudioRef(current):$('refBox').disabled||mode!=='r2v')return;
  if(pickingRef)return;
  const controller=new AbortController();
  pickingRef=controller;
  if(sound)audioMessage='请在系统窗口选择一段参考音频。按 Esc 取消。';
  else refMessage='';
  $('cancelRefPick').hidden=false;
  refreshControls();
  let expired=false;
  const timer=setTimeout(()=>{expired=true;controller.abort()},120000);
  try{
    const res=await fetch('/api/magi/refs',{method:'POST',redirect:'error',signal:controller.signal,
      headers:{'Content-Type':'application/json','X-Tela-Paths':'1'},
      body:JSON.stringify({action:'pick',...pickerLocale(),kind,multiple:(kind==='image'||(sound&&audioLimit()>1))&&index===undefined})});
    const raw=await res.text();
    controller.signal.throwIfAborted();
    const result=raw.trim()?JSON.parse(raw):null;
    if(!res.ok)throw Error(result?.error||'无法打开素材选择窗口。');
    const paths=result?.paths??(result?.path?[result.path]:[]);
    if(sound)audioMessage='';
    if(!paths.length||mode!=='r2v'||closed)return;
    const selected=paths.map(parseRef);
    if(selected.some(ref=>ref.kind!==kind))throw Error('请选择'+refNames[kind]+'文件。');
    if(sound){addSounds(selected);return}
    if(index===undefined)addRefs(selected);
    else{releaseRef(refs[index]);refs[index]=selected[0]}
    drawRefs();
  }catch(e){
    const reason=controller.signal.aborted?(expired?'选择超时。可直接拖入素材或粘贴路径。':'已取消选择。'):e.message;
    if(sound)audioMessage=reason;
    else refMessage=reason;
  }
  finally{clearTimeout(timer);pickingRef=null;$('cancelRefPick').hidden=true;refreshControls()}
}
// Local drafts can retain browser Files. Only a check or render sends their contents.
let legacyFrame=false;
function dropFeedback(message,problem=false){
  $('dropFeedback').hidden=!message;
  $('dropFeedback').classList.toggle('warn',problem);
  put('dropFeedback',message);
}
const lastUnavailable='当前模型暂不支持尾帧，请更换模型或移除尾帧。';
function frameIssueFor(s){
  if(mode!=='i2v')return '';
  if(lastPending&&!supportsEndFrame(s))return lastUnavailable;
  if(lastPending&&!pending)return '请添加首帧，或点击交换将尾帧移到首帧。';
  if(pending&&!legacyFrame&&!supportsDrop(s))return '当前服务不支持拖入的首帧，请重新选择图片。';
  return '';
}
function refreshDrop(s){
  const enabled=supportsDrop(s),canRef=enabled&&s.r2vVersion>=1,canEnd=supportsEndFrame(s);
  const busy=!s||locked||!!pickingRef||closed||s.job?.state==='running';
  $('image').disabled=$('pickFrame').disabled=busy;
  $('lastImage').disabled=$('pickLastFrame').disabled=busy||!canEnd;
  $('clearFrame').hidden=!pending&&!frame;
  $('clearLastFrame').hidden=!lastPending;
  $('clearFrame').disabled=$('clearLastFrame').disabled=busy;
  $('swapFrames').disabled=busy||!canEnd||(!pending&&!lastPending);
  const previous=s?.r2vVersion>=1&&!enabled;
  $('dropHint').hidden=isFitq(s)||busy||(!previous&&(!canRef||mode!=='t2v'));
  const hint=previous?dropUpgrade:'拖入图片或视频，自动切换到「参考生成」。';
  if($('dropHint').textContent!==studioText(hint))put('dropHint',hint);
  $('frameDropHint').hidden=!canEnd;
  $('refDropHint').hidden=!canRef;
  const issue=frameIssueFor(s);
  const message=issue||(!canEnd&&s?'当前模型仅支持首帧。':'');
  $('frameFeedback').hidden=!message;
  if($('frameFeedback').textContent!==studioText(message))put('frameFeedback',message);
  return issue;
}
function dropProblem(){
  if(isFitq())return 'FITQ 仅支持文生视频。请选择支持参考生成的主模型后再添加素材。';
  if($('modelDialog').open||$('transferDialog').open||pickingRef||pickingOutput)return '请先完成文件选择并关闭弹窗。';
  if(locked||current?.job?.state==='running')return '请在当前任务结束后添加素材。';
  if(!current||closed)return '当前未连接本机工作台。';
  if(!supportsDrop(current))return dropUpgrade;
  if(mode==='i2v')return $('image').disabled?'当前无法更换首帧。':'';
  if(!(current.r2vVersion>=1)||$('refMode').hidden||$('refMode').disabled||(mode==='r2v'&&$('refBox').disabled))
    return '当前无法添加参考素材。';
  return '';
}
function browserMedia(file){
  const kind=mediaKind(file.name);
  if(kind==='audio'&&!audioDrop(current))throw Error('当前服务不支持拖入参考音频。');
  const limit=kind==='image'?25:kind==='audio'?50:512;
  if(!file.size)throw Error(kind==='audio'?'请选择非空的音频文件。':'请选择非空的图片或视频文件。');
  if(file.size>limit*1024*1024)throw Error('单个'+refNames[kind]+'不能超过 '+limit+' MiB。');
  return {kind,file};
}
function showFrame(file,last){
  const thumb=$(last?'lastThumb':'thumb'),name=$(last?'lastImageLabel':'imageLabel');
  if(thumb.src)URL.revokeObjectURL(thumb.src);
  if(file)thumb.src=URL.createObjectURL(file);
  else thumb.removeAttribute('src');
  thumb.hidden=name.hidden=!file;
  name.textContent=name.title=file?.name||'';
}
function changeFrames(first,end){
  if(first!==pending){
    pending=first;frame='';legacyFrame=!!first&&!supportsDrop(current);
    showFrame(first,false);
  }else if(!first&&frame){
    frame='';legacyFrame=false;showFrame(null,false);
  }
  if(end!==lastPending){
    lastPending=end;
    showFrame(end,true);
  }
  dropFeedback('');refreshControls();workspace?.save();
}
function checkFrame(file){
  if(browserMedia(file).kind!=='image')throw Error('请为首帧和尾帧选择图片文件。');
}
function setFrame(file,last=false){
  checkFrame(file);
  if(last)changeFrames(pending,file);
  else changeFrames(file,lastPending);
}
$('pickFrame').onclick=()=>$('image').click();
$('pickLastFrame').onclick=()=>$('lastImage').click();
$('clearFrame').onclick=()=>{
  if(!$('clearFrame').disabled)changeFrames(null,lastPending);
};
$('clearLastFrame').onclick=()=>{
  if(!$('clearLastFrame').disabled)changeFrames(pending,null);
};
$('swapFrames').onclick=()=>{
  if(!$('swapFrames').disabled)changeFrames(lastPending,pending);
};
function lastDropTarget(event){
  if(event.target?.closest?.('#lastSlot'))return true;
  if(event.target?.closest?.('#firstSlot'))return false;
  return supportsEndFrame(current)&&!!pending&&!lastPending;
}
function acceptDrop(data,last=false){
  const problem=dropProblem();
  if(problem)throw Error(problem);
  const files=Array.from(data.files);
  if(!files.length||Array.from(data.items||[]).some(item=>item.webkitGetAsEntry?.()?.isDirectory))
    throw Error('请直接拖入素材文件，不支持文件夹。');
  if(mode==='i2v'){
    if((files.length>1||last)&&!supportsEndFrame(current))throw Error(lastUnavailable);
    if(files.length>2)throw Error('图生视频最多使用一张首帧和一张尾帧。更多图片请使用「参考生成」。');
    if(files.length===2){
      // Validate both files before replacing either endpoint.
      files.forEach(checkFrame);
      changeFrames(files[0],files[1]);
    }else setFrame(files[0],last);
    return;
  }
  // Only R2V accepts audio. Validate the batch before changing mode or any selected files.
  if(files.length>imageLimit()+1+(audioDrop(current)?audioLimit():0))throw Error(tooManyReferences(imageLimit()));
  const items=files.map(browserMedia);
  const audio=items.filter(r=>r.kind==='audio'),visual=items.filter(r=>r.kind!=='audio');
  validateAddedAudio(audio);
  addRefs(visual);
  if(audio.length)addSounds(audio);
  const switchMode=mode==='t2v';
  if(switchMode)selectMode('r2v');
  refMessage='';drawRefs();
  if(switchMode)dropFeedback('已切换到「参考生成」，添加了 '+files.length+' 个素材。');
}
function isFileDrag(data){
  return !!data&&(data.files?.length||Array.from(data.types||[]).includes('Files')||
    Array.from(data.items||[]).some(item=>item.kind==='file'));
}
function hideDrop(){
  $('dropOverlay').hidden=true;
  $('firstSlot').classList.remove('target');
  $('lastSlot').classList.remove('target');
}
function showDrop(event){
  if(!isFileDrag(event.dataTransfer))return;
  event.preventDefault();
  const frameMode=mode==='i2v',last=frameMode&&lastDropTarget(event);
  const both=frameMode&&Array.from(event.dataTransfer.items||[]).filter(item=>item.kind==='file').length===2;
  const problem=dropProblem()||((last||both)&&!supportsEndFrame(current)?lastUnavailable:'');
  event.dataTransfer.dropEffect=problem?'none':'copy';
  $('firstSlot').classList.toggle('target',!problem&&frameMode&&(both||!last));
  $('lastSlot').classList.toggle('target',!problem&&(both||last));
  const label=problem||(frameMode?(both?'松开以设置首帧和尾帧':last?'松开以设置尾帧':'松开以设置首帧'):
    audioDrop(current)?'松开以添加参考图片、视频或音频':
    mode==='r2v'?'松开以添加参考图片或视频':'松开以切换到「参考生成」并添加素材');
  if($('dropLabel').textContent!==label)put('dropLabel',label);
  $('dropOverlay').classList.toggle('blocked',!!problem);
  $('dropOverlay').hidden=false;
}
document.addEventListener('dragenter',showDrop,true);
document.addEventListener('dragover',showDrop,true);
document.addEventListener('dragleave',event=>{if(!event.relatedTarget)hideDrop()},true);
document.addEventListener('dragend',hideDrop,true);
window.addEventListener('blur',hideDrop);
document.addEventListener('drop',event=>{
  hideDrop();
  if(!isFileDrag(event.dataTransfer))return;
  event.preventDefault();
  try{acceptDrop(event.dataTransfer,lastDropTarget(event))}
  catch(e){dropFeedback(e.message,true)}
},true);
window.addEventListener('pagehide',event=>{
  pickingOutput?.abort();
  pageAway=true;endPreview();
  hideDrop();
  if(event.persisted)return;
  refs.forEach(releaseRef);
  for(const id of ['thumb','lastThumb'])if($(id).src)URL.revokeObjectURL($(id).src);
});
function duration(ms){
  const seconds=Math.max(0,Math.round(ms/1000));
  const pad=n=>String(n).padStart(2,'0');
  return (seconds>=3600?Math.floor(seconds/3600)+':':'')+pad(Math.floor(seconds/60)%60)+':'+pad(seconds%60);
}
function updateClock(job){
  const now=job.end||Date.now(),p=job.progress;
  put('elapsed',(job.end?'用时 ':'已用 ')+duration(now-job.start));
  let eta='';
  if(job.state==='running'&&p?.phase==='sample'&&p.completed<p.steps){
    if(p.completed<2)eta=p.window?'正在统计采样耗时':'完成两步后估算剩余时间';
    else if(p.lastStep>p.sampleStart){
      const routed=p.timing?.sparse;
      const mean=routed?.steps>=2&&p.dispatch?.routed&&p.dispatch.step===p.completed
        ?routed.ms/routed.steps:(p.lastStep-p.sampleStart)/p.completed;
      const remaining=mean*(p.steps-p.completed)-(now-p.lastStep);
      eta=remaining>1000?'采样预计还需 '+duration(remaining):'等待本步完成';
    }
  }
  put('eta',eta);
}
function showVovrProgress(job){
  const track=$('taskTrack'),v=job.vovr||{};
  const active=job.state==='running',done=job.state==='done';
  const stopped=job.state==='cancelled'||job.cancelled||v.state==='cancelled';
  const total=Math.max(0,Number(v.total)||0),frames=Math.min(total,Math.max(0,Number(v.frames)||0));
  const value=Number(v.pct)||0;
  const pct=done?100:Math.floor(Math.min(99,Math.max(0,value||100*frames/(total||1))));
  const determinate=done||total>0||pct>0;
  const state=done?'done':stopped?'stopped':!active?'error':determinate?'sample':'busy';
  const title=stopped?'已停止':done?'超清完成':!active?'超清未完成':'VOVR 2× '+(determinate?pct+'%':'');
  document.title=title+' · '+studioTitle;
  const detail=done?'超清版已单独保存，可切换查看前后画面。':
    stopped||!active?'输入视频已保留。':total>0?frames+' / '+total+' 帧':'超清版将单独保存。';
  $('taskProgress').hidden=false;
  $('percent').hidden=!determinate;
  $('percent').className=done?'done':'';
  put('percent',pct+'%');put('stepDetail',detail);
  for(const id of ['sparkTiming','sparkReadout','weightCache'])$(id).hidden=true;
  track.dataset.state=state;
  track.setAttribute('aria-label','VOVR 超清进度');
  track.setAttribute('aria-valuetext',detail);
  if(determinate)track.setAttribute('aria-valuenow',String(pct));
  else track.removeAttribute('aria-valuenow');
  $('taskFill').style.width=state==='busy'?'':pct+'%';
  $('taskLayer').style.width='0%';
  updateClock(job);
}
function showProgress(job){
  if(job.kind==='vovr')return showVovrProgress(job);
  const track=$('taskTrack'),p=job.progress;
  const rtx=job.rtx?.state?job.rtx:null;
  const done=rtx?rtx.state==='done':job.state==='done'||job.state==='checked';
  const active=job.state==='running',sampling=!rtx&&p?.phase==='sample'&&p.completed<p.steps;
  const stopped=job.state==='cancelled'||job.cancelled||rtx?.state==='cancelled';
  const frames=rtx?.total>0;
  const state=done?'done':stopped?'stopped':!active?'error':sampling||frames?'sample':'busy';
  const completed=rtx?(frames?100*(rtx.frame||0)/rtx.total:0):p?.steps?100*p.completed/p.steps:0;
  const w=sampling&&p.window;
  const canWindow=job.engine==='upstream'&&['auto','manual'].includes(job.benchmark?.window);
  // The engine reports a synchronized step after one unit per window.
  // Use its work order for both sequential and blended schedules. A local
  // layer reset or a completed-step event must not move the bar backwards.
  const fraction=w?(w.unit-p.completed*w.total+w.layer/w.layers)/w.total:
    sampling&&p.layers?p.layer/p.layers:0;
  const submitted=sampling?100*Math.max(0,Math.min(1,fraction))/p.steps:0;
  const cap=canWindow&&!rtx?99.9:99;
  const total=Math.min(cap,completed+submitted);
  const percent=done?100:canWindow&&!rtx?Number(total.toFixed(total<0.1?2:1)):Math.floor(total);
  const tabState=stopped?'已停止':done?(rtx?'补帧完成':job.check?'预检通过':'生成完成'):!active?'任务未完成':frames?'补帧 '+percent+'%':sampling?'采样 '+percent+'%':job.check?'预检中':job.stage;
  document.title=tabState+' · '+studioTitle;
  let detail='';
  if(done&&p)detail='已完成 '+p.steps+' 步采样';
  else if(!active||stopped)detail=(stopped?'已停止':'未完成')+(p?' · 已完成 '+p.completed+' / '+p.steps+' 步':'');
  else if(w){
    detail=(w.phase==='mix'?'融合窗口 ':'窗口 ')+w.win+' / '+w.total+' · 第 '+w.step+' / '+p.steps+' 步 · 已提交 '+w.layer+' / '+w.layers+' 层';
  }else if(sampling&&canWindow&&!p.layer){
    detail=p.completed?'已完成 '+p.completed+' / '+p.steps+' 步':'等待首层提交';
  }else if(sampling)detail='第 '+(p.completed+1)+' / '+p.steps+' 步'+(p.layers?' · 已提交 '+p.layer+' / '+p.layers+' 层':'');
  else if(p&&p.completed===p.steps)detail='已完成 '+p.steps+' 步采样';
  else if(p?.phase==='start')detail='等待引擎回报进度';
  else if(p)detail='等待采样 · 共 '+p.steps+' 步';
  else if(job.check)detail='仅检查模型和参数';
  else if(!current.progressVersion)detail='本次任务没有逐步数据';
  $('taskProgress').hidden=job.state==='blocked';
  $('percent').hidden=!(done||state==='sample');
  $('percent').className=done?'done':'';
  put('percent',percent+'%');
  if(job.secondStep)detail=job.check?'精修模型与一步 LoRA':done?'精修版已独立保存':active?'第二步 · 高清精修':'原片仍可使用';
  if(rtx){
    if(stopped||rtx.state==='error')detail='可以继续使用源片，或稍后重试补帧。';
    else if(done)detail='已单独保存补帧版，可切换查看补帧前后的画面。';
    else detail=frames?'自动切镜检测 · 已跳过 '+rtx.cuts+' 处切镜':'补帧时会保留原视频和音轨。';
  }
  put('stepDetail',detail);
  const report=!rtx&&p?.dispatch,weights=p?.weights;
  const times=[];
  for(const [kind,name] of [['warmup','预热'],['sparse','Spark'],['dense','全注意力']]){
    const stats=p?.timing?.[kind];
    if(stats?.steps)times.push(name+' '+stats.steps+' 步，平均 '+(stats.ms/stats.steps/1000).toFixed(1)+' 秒/步');
  }
  $('sparkTiming').hidden=!times.length;
  put('sparkTiming',times.join(' · '));
  $('sparkReadout').hidden=!report;
  if(report){
    const {step,mode,path,routed,layers,ms}=report;
    const labels={warmup:'全注意力预热',off:'Spark 已关闭',full:'全注意力',unsupported:'当前形状或硬件使用全注意力'};
    const route=path==='dense'?labels[mode]:'Spark '+(path==='spark_fp8'?'FP8':'INT8')+
      (mode==='grouped'?' 重排 ':' 原版顺序 ')+routed+' / '+layers+' 层';
    put('sparkReadout','第 '+step+' 步已完成 · '+route+' · '+(ms/1000).toFixed(1)+' 秒');
  }
  $('weightCache').hidden=!weights;
  if(weights){
    const gib=mib=>(mib/1024).toFixed(1)+' GiB';
    put('weightCache','本次采样权重 · 显存 '+gib(weights.vram)+' · 锁页内存 '+gib(weights.pinned)+' · 分批读取 '+gib(weights.streamed));
  }
  track.dataset.state=state;
  track.setAttribute('aria-label',rtx?'RTX 补帧进度':job.check?'模型预检':sampling?'采样进度':'生成进度');
  track.setAttribute('aria-valuetext',state==='sample'&&canWindow&&!rtx?detail:job.stage+' '+detail);
  if(done||state==='sample')track.setAttribute('aria-valuenow',String(percent));
  else track.removeAttribute('aria-valuenow');
  $('taskFill').style.width=state==='busy'?'':(done?100:Math.min(cap,completed))+'%';
  $('taskLayer').style.width=(state==='sample'?Math.max(0,Math.min(cap-completed,submitted)):0)+'%';
  updateClock(job);
}
async function api(url,body,upload=false,signal){
  const drop=!upload&&body instanceof Blob;
  const headers={'Content-Type':drop||upload?body.type:'application/json'};
  if(body&&url.startsWith('/api/magi/transfer/'))headers['X-Tela-Transfer']='1';
  if(drop)headers['X-Tela-Drop']='1';
  const res=await fetch(url,body?{method:'POST',redirect:'error',signal,headers,body:drop||upload?body:JSON.stringify(body)}:{cache:'no-store'});
  const result=await res.json();
  if(!res.ok)throw new Error(result.error||'请求失败');
  return result;
}
// Keep the final MP4 and the transient sample frames independent.
let live=null,pageAway=false;
const previewChoice={enabled:false,step:2};
function showMedia(){
  const sampling=live&&!live.history;
  const canvas=!!(sampling&&live.clip);
  $('previewCanvas').hidden=$('previewBadge').hidden=!canvas;
  $('windowPreviewBar').hidden=!(canvas&&live.clip.stage);
  if(!$('windowPreviewBar').hidden){
    const full=live.clip.stage==='full',local=live.local&&!full;
    $('previewTimeline').setAttribute('aria-pressed',String(!local));
    $('previewCurrent').setAttribute('aria-pressed',String(local));
    $('previewCurrent').disabled=full;
  }
  $('backPreview').hidden=!live?.history;
  $('player').hidden=$('save').hidden=!!sampling||!preview;
  $('empty').hidden=canvas||!$('player').hidden;
  if(sampling){
    if(!$('player').paused)$('player').pause();
    if(!canvas)put('caption',live.message);
  }else if(!preview){
    put('caption',current?.job?.state==='running'?current.job.stage:'生成的视频会显示在这里');
  }
}
function pausePreview(){
  if(live?.timer){clearInterval(live.timer);live.timer=null}
}
function endPreview(){
  if(!live)return;
  pausePreview();
  live.request?.abort();
  live=null;
  $('previewCanvas').width=$('previewCanvas').height=0;
  put('previewBadge','');showMedia();
}
function playPreview(){
  if(!live?.clip||live.timer||live.history||document.hidden)return;
  const clip=live.clip;
  const {rgb,image,ctx,frames,stage,offset,count}=clip;
  const local=live.local&&stage&&stage!=='full';
  const begin=local?offset:0,end=local?offset+count:frames;
  const rgba=image.data,pixels=rgba.length/4;
  function draw(){
    let src=clip.index*pixels*3;
    for(let dst=0;dst<rgba.length;dst+=4){
      rgba[dst]=rgb[src++];rgba[dst+1]=rgb[src++];rgba[dst+2]=rgb[src++];
    }
    ctx.putImageData(image,0,0);
    clip.index=clip.index+1<end?clip.index+1:begin;
  }
  draw();
  if(end-begin>1)live.timer=setInterval(draw,200);
}
function choosePreviewRange(local){
  if(!live?.clip?.stage||live.history||live.clip.stage==='full')return;
  pausePreview();
  live.local=local;
  live.clip.index=local?live.clip.offset:0;
  showMedia();playPreview();
}
$('previewTimeline').onclick=()=>choosePreviewRange(false);
$('previewCurrent').onclick=()=>choosePreviewRange(true);
async function fetchPreview(session,{url,step,width,height,frames,mode,rev,win,total,stage,offset,count}){
  session.request?.abort();
  const request=session.request=new AbortController();
  session.latest=rev??step;
  session.lastUrl=url;
  try{
    const multi=rev!=null;
    if(![width,height,frames].every(n=>Number.isInteger(n)&&n>0)||width>448||height>448||frames>(multi?48:12)||
       !['turbo','latent'].includes(mode))throw Error('预览参数无效');
    if(multi&&(![rev,win,total,offset,count].every(Number.isSafeInteger)||rev<1||win<1||win>total||
       total<2||total>1024||offset<0||count<1||offset+count>frames||width>192||height>192||
       !['seq','mix','full'].includes(stage)||mode!=='latent'))throw Error('预览参数无效');
    const size=width*height*frames*3;
    const res=await fetch(url,{mode:'same-origin',redirect:'error',cache:'no-store',signal:request.signal});
    if(!res.ok||Number(res.headers.get('Content-Length'))>size)throw Error('预览已过期');
    const rgb=new Uint8Array(await res.arrayBuffer());
    if(request.signal.aborted||session!==live||request!==session.request)return;
    if(rgb.length!==size)throw Error('预览数据不完整');
    const canvas=$('previewCanvas'),ctx=canvas.getContext('2d',{alpha:false});
    const image=ctx.createImageData(width,height);
    image.data.fill(255);
    pausePreview();
    canvas.width=width;canvas.height=height;
    session.clip={rgb,ctx,image,frames,stage:multi?stage:null,offset,count,index:multi&&session.local&&stage!=='full'?offset:0};
    const label=!multi?'':stage==='full'?'全部 '+total+' 窗 · ':
        (stage==='mix'?'融合窗口 ':'窗口 ')+win+' / '+total+' · ';
    put('previewBadge',label+'第 '+step+' 步 · '+(mode==='latent'?'粗略预览':'仅供预览'));
    showMedia();playPreview();
  }catch(e){
    if(request.signal.aborted||session!==live||request!==session.request)return;
    // A missed frame must never stop generation or mask progress.
    session.message='本步预览暂不可用，生成仍在进行。';
    showMedia();
  }finally{
    if(request===session.request)session.request=null;
  }
}
function syncPreview(s){
  const supported=s?.previewVersion===1&&!isFitq(s),job=s?.job;
  const running=job?.state==='running',sampling=running&&!job.check&&!job.cancelled&&!job.rtx?.state&&job.kind!=='rtx'&&job.kind!=='vovr';
  const activeStep=sampling?job.previewStep||0:0;
  const toggle=$('animatedPreview'),select=$('previewStep');
  $('previewOption').hidden=!supported;
  toggle.checked=supported&&(sampling?activeStep>0:previewChoice.enabled);
  toggle.disabled=!supported||running||locked||closed;
  select.disabled=toggle.disabled||!toggle.checked;
  $('previewSettings').hidden=!toggle.checked;
  if(supported){
    put('previewHint',windowed(s)?'分窗时可切换拼接预览和当前窗口。每隔 2 步更新低分辨率抽帧。':
      isUpstream(s)?'显示低分辨率采样预览，实际以成片为准。':'每隔 2 步更新，最后一步也会预览。');
    const steps=sampling&&job.progress?.steps||Number($('steps').value);
    const max=Math.min(64,Math.max(activeStep,Number.isInteger(steps)&&steps>0?steps:2));
    if(select.options.length!==max)select.replaceChildren(...Array.from({length:max},(_,i)=>new Option(i+1,i+1)));
    select.value=String(Math.min(max,activeStep||previewChoice.step));
  }
  if(!supported||!activeStep||closed||pageAway){endPreview();return}
  if(live?.id!==job.id){
    endPreview();
    live={id:job.id,local:false,latest:0,message:'等待第 '+activeStep+' 步的动态预览…'};
    showMedia();
  }
  if(document.hidden||live.history){pausePreview();return}
  const info=job.preview;
  const order=info?.rev??info?.step;
  if(info?.url&&Number.isInteger(info.step)&&info.step>=activeStep&&Number.isSafeInteger(order)&&
     (order>live.latest||(info.rev==null&&order===live.latest&&info.url!==live.lastUrl))){
    fetchPreview(live,info);
  }
  playPreview();
}
$('animatedPreview').onchange=()=>{previewChoice.enabled=$('animatedPreview').checked;refreshControls()};
$('previewStep').onchange=()=>{previewChoice.step=Number($('previewStep').value);refreshControls()};
$('backPreview').onclick=()=>{
  if(!live)return;
  live.history=false;showMedia();syncPreview(current);
};
function display(url,manual=false){
  if(manual&&live){live.history=true;pausePreview()}
  if(preview!==url){preview=url;$('player').src=url;$('save').href=url;rtxMessage='';vovrMessage=''}
  markComparison();
  showMedia();refreshPostProcessing();markHistory();
  if(manual){restoredOutput='';workspace?.save()}
}
const mainLabels=s=>s?.modelLabels||{w4:'W4A8',i8:'INT8'};
let historyRevision=0,historyFiles=[],historyFormats='',historyLimit=8;
$('moreHistory').onclick=()=>{historyLimit+=16;drawHistory()};
function markHistory(){
  Array.from($('history').children).forEach((b,i)=>b.setAttribute('aria-pressed',String(historyFiles[i]?.url===preview)));
}
function drawHistory(){
  const labels=mainLabels(current);
  historyFormats=JSON.stringify(labels);
  $('historyBox').hidden=!historyFiles.length;
  const remaining=historyFiles.length-historyLimit;
  $('moreHistory').hidden=remaining<=0;
  if(remaining>0)put('moreHistory','查看更多作品（还有 '+remaining+' 条）');
  $('history').replaceChildren(...historyFiles.slice(0,historyLimit).map(f=>{
    const b=document.createElement('button');
    const role=/^MAGI2_(.+?)_\d+_[a-f0-9]{6}(?:_refined)?(?:_rtx2x)?(?:_vovr2x)?\.mp4$/i.exec(f.name)?.[1];
    const format=Object.hasOwn(labels,role)?labels[role]:role?.toUpperCase()||'MAGI-2';
    b.textContent=new Date(f.mtime).toLocaleString('zh-CN')+' · '+format+(/_refined(?:_rtx2x)?(?:_vovr2x)?\.mp4$/i.test(f.name)?' · 精修版':'')+
      (/_rtx2x(?:_vovr2x)?\.mp4$/i.test(f.name)?' · RTX 2×':'')+(/_vovr2x\.mp4$/i.test(f.name)?' · VOVR 2×':'')+' · '+(f.size/1048576).toFixed(1)+' MB';
    b.title=f.name;
    b.onclick=()=>display(f.url,true);return b;
  }));
  markHistory();
}
async function historyList(){
  const revision=++historyRevision;
  const r=await api('/api/outputs');
  if(revision!==historyRevision)return;
  const files=r.files.filter(f=>/^MAGI2_.*\.mp4$/i.test(f.name));
  // An RTX result may have a much older source outside the eight recent slots.
  outputUrls=new Set(files.map(f=>f.url));
  historyFiles=files;
  drawHistory();
  if(restoredOutput&&outputUrls.has(restoredOutput))display(restoredOutput);
  else if(!preview&&historyFiles[0])display(historyFiles[0].url);
  else refreshPostProcessing();
  restoredOutput='';
}
let outputUrls=new Set(),rtxMessage='';
const sourceRates=new Map();
const formatRate=fps=>Number(fps.toFixed(3))+' fps';
function rtxPair(){
  const match=/^\/files\/MAGI2_([a-z0-9]+)_\d+_[0-9a-f]{6}(_refined)?(_rtx2x)?\.mp4(?:\?folder=[a-z0-9-]+)?$/i.exec(preview);
  if(!match||!Object.hasOwn(mainLabels(current),match[1]))return null;
  const source=preview.replace(/_rtx2x\.mp4(?=\?|$)/i,'.mp4');
  const result=source.replace(/\.mp4(?=\?|$)/i,'_rtx2x.mp4');
  const rtx=current?.job?.rtx;
  const rate=rtx?.sourceUrl===source&&rtx.fps>0?rtx.fps/2:sourceRates.get(source);
  return {source,result,rate,after:!!match[3],refined:!!match[2]};
}
async function readSourceRate(pair){
  const {source,after}=pair,url=preview;
  if(sourceRates.has(source)||pair.rate||!outputUrls.has(url))return;
  sourceRates.set(source,0);
  // Only probe the displayed local result. A late response must not relabel another movie.
  try{
    const {fps}=await api('/api/magi/rtx',{action:'probe',url});
    if(!Number.isFinite(fps)||fps<=0||!outputUrls.has(url))return;
    sourceRates.set(source,after?fps/2:fps);
    if(rtxPair()?.source===source){refreshPostProcessing();showActualSize()}
  }catch{} // Frame doubling still uses the worker's own probe.
}
function rtxSettings(id){
  return current?.rtx?.version===1&&current.rtx.ready&&$(id).checked?{rtx:true}:{};
}
function refreshRtx(){
  const info=current?.rtx;
  $('rtxBox').hidden=info?.version!==1||closed;
  if($('rtxBox').hidden)return;
  const job=current.job,rtx=job?.rtx,manual=$('rtxStart');
  const blocked=locked||transfer.busy()||job?.state==='running'||current.output?.busy||!!pickingRef||!!pickingOutput||savingOutput;
  const refined=!!current.refiner&&$('refiner').checked;
  $('rtxAuto').disabled=$('rtxRefiner').disabled=blocked||!info.ready;
  $('rtxRefinerOption').hidden=!refined;
  put('rtxAutoLabel',refined?'原片生成后自动补帧':'生成后自动补帧');
  const pair=live&&!live.history?null:rtxPair();
  const available=pair&&outputUrls.has(preview);
  const both=available&&outputUrls.has(pair.source)&&outputUrls.has(pair.result);
  $('rtxCompare').hidden=!both;
  manual.hidden=!!both;
  manual.disabled=!!(blocked||!available||pair?.after||both||!info.ready);
  if(both){
    put('rtxBefore',pair.refined?'精修版':'补帧前');
    $('rtxBefore').setAttribute('aria-pressed',String(!pair.after));
    $('rtxAfter').setAttribute('aria-pressed',String(pair.after));
  }
  if(available&&info.ready&&!blocked)readSourceRate(pair);
  const rate=pair?.rate;
  put('rtxRate',rate?formatRate(rate)+' → '+formatRate(rate*2):pair?.after?'已补帧 · 2×':'原帧率 × 2');
  let note='',warning=false;
  if(!info.ready){
    note=info.reason||'未找到 NVIDIA RTX 补帧环境。';
    if(!info.python&&!note.includes('TELA_RTX_PYTHON'))note+=' 可将 TELA_RTX_PYTHON 设为装有 nvidia-vfx 的 Python 路径，重启工作台后生效。';
    warning=true;
  }else if(rtxMessage){note=rtxMessage;warning=true}
  else if(rtx?.state==='error'&&pair?.source===rtx.sourceUrl){
    note=rtx.error||'补帧未完成，源片已保留。';warning=true;
  }else if(!blocked){
    if(vovrPair()?.after)note='超清版无法补帧，请先切回超清前的视频。';
    else if(!available)note='从下方「本地作品」选择一条成片即可直接补帧。';
    else if(pair.after&&!both)note='当前视频已补帧，不能重复处理。';
  }
  $('rtxNote').hidden=!note;$('rtxNote').classList.toggle('warn',warning);
  if($('rtxNote').textContent!==note)put('rtxNote',note);
}
$('rtxBefore').onclick=()=>{const pair=rtxPair();if(pair&&outputUrls.has(pair.source))display(pair.source,true)};
$('rtxAfter').onclick=()=>{const pair=rtxPair();if(pair&&outputUrls.has(pair.result))display(pair.result,true)};
$('rtxStart').onclick=async()=>{
  const pair=rtxPair();
  if(!current||closed||locked||$('rtxStart').disabled||!pair||pair.after||outputUrls.has(pair.result))return;
  locked=true;rtxMessage='';refreshControls();
  try{await api('/api/magi/rtx',{url:pair.source})}
  catch(e){rtxMessage=e.message}
  finally{
    while(busyRead)await new Promise(resolve=>setTimeout(resolve,40));
    locked=false;await refresh(true);
  }
};
// Preserve the complete source suffix (including Refiner and RTX) and folder key.
let vovrMessage='';
function vovrPair(){
  if(live&&!live.history||!/^\/files\/MAGI2_[a-z0-9]+_\d+_[a-f0-9]{6}(?:_refined)?(?:_rtx2x)?(?:_vovr2x)?\.mp4(?:\?folder=[a-z0-9-]+)?$/i.test(preview))return null;
  const source=preview.replace(/_vovr2x\.mp4(?=\?|$)/i,'.mp4');
  const result=source.replace(/\.mp4(?=\?|$)/i,'_vovr2x.mp4');
  return {source,result,after:source!==preview};
}
function refreshVovrSize(){
  const player=$('player'),pair=vovrPair();
  const w=player.videoWidth,h=player.videoHeight;
  $('vovrSize').hidden=!pair||player.hidden||!w||!h||player.readyState<1;
  if(!$('vovrSize').hidden){
    const dim=pair.after?w+' × '+h:w+' × '+h+' → '+(2*w)+' × '+(2*h);
    if($('vovrSize').textContent!==dim)put('vovrSize',dim);
  }
}
function refreshVovr(){
  const info=current?.vovr;
  $('vovrBox').hidden=info?.version!==1||info.installed===false||closed;
  if($('vovrBox').hidden)return;
  const job=current.job,task=job?.kind==='vovr'?job.vovr:null;
  const running=job?.state==='running',converting=running&&!!task;
  const pair=vovrPair(),start=$('vovrStart'),stop=$('vovrStop');
  const available=pair&&outputUrls.has(preview);
  const both=available&&outputUrls.has(pair.source)&&outputUrls.has(pair.result);
  const busy=locked||transfer.busy()||running||current.output?.busy||!!pickingRef||!!pickingOutput||savingOutput;
  start.hidden=!!(both||converting);
  start.disabled=!!(!available||pair?.after||both||busy||!info.ready);
  stop.hidden=!converting;
  stop.disabled=!converting||!!job?.cancelled;
  $('vovrCompare').hidden=!both||converting;
  if(both){
    $('vovrBefore').setAttribute('aria-pressed',String(!pair.after));
    $('vovrAfter').setAttribute('aria-pressed',String(pair.after));
  }
  refreshVovrSize();
  let note='宽高各放大 2 倍，超清版单独保存。',warning=false;
  if(converting)note='正在处理视频，输入文件会保留。';
  else if(both)note='超清版已单独保存，可切换查看前后画面。';
  else if(!info.ready){note=info.reason||'VOVR 组件未就绪，请检查离线包。';warning=true}
  else if(vovrMessage){note=vovrMessage;warning=true}
  else if(task?.state==='error'&&pair?.source===task.sourceUrl){
    note=task.error||'超清处理失败，请检查显存、驱动和磁盘空间。';warning=true;
  }else if(pair?.after)note='这是超清版，无法再次放大。';
  else if(busy)note='当前操作结束后即可使用一键超清。';
  else if(!available)note='请先生成视频，或从「本地作品」选择一条成片。';
  const hint=$('vovrNote');
  hint.classList.toggle('warn',warning);
  if(hint.textContent!==studioText(note))put('vovrNote',note);
}
function refreshPostProcessing(){refreshRtx();refreshVovr()}
$('vovrBefore').onclick=()=>{const pair=vovrPair();if(pair&&outputUrls.has(pair.source))display(pair.source,true)};
$('vovrAfter').onclick=()=>{const pair=vovrPair();if(pair&&outputUrls.has(pair.result))display(pair.result,true)};
$('vovrStop').onclick=()=>{
  if(current?.job?.kind==='vovr'&&current.job.state==='running'&&!current.job.cancelled)$('cancel').click();
};
$('vovrStart').onclick=async()=>{
  const pair=vovrPair();
  if(!current?.vovr?.ready||closed||locked||$('vovrStart').disabled||!pair||pair.after||
     !outputUrls.has(pair.source)||outputUrls.has(pair.result)||current.job?.state==='running'||transfer.busy())return;
  locked=true;vovrMessage='';refreshControls();
  try{await api('/api/magi/vovr',{url:pair.source})}
  catch(e){
    if(vovrPair()?.source===pair.source)vovrMessage=e.message;
    historyList().catch(()=>{});
  }finally{
    while(busyRead)await new Promise(resolve=>setTimeout(resolve,40));
    locked=false;await refresh(true);
  }
};
let pickingOutput=null,openingOutput=false,savingOutput=false,resettingOutput=false,outputRevision=0;
function outputMessage(message='',error=false){
  $('outputMessage').hidden=!message;
  $('outputMessage').className=error?'warn':'';
  put('outputMessage',message);
}
function outputBusy(s){
  return !s?.output||s.output.busy||s.job?.state==='running'||locked||!!pickingRef||closed;
}
function refreshOutput(s){
  const out=s?.output,busy=outputBusy(s),picking=!!pickingOutput;
  if(busy)pickingOutput?.abort();
  $('outputFolder').hidden=!out;
  if(!out)return;
  const editing=!$('outputEditor').hidden;
  $('openOutput').disabled=openingOutput||savingOutput||closed;
  $('changeOutput').disabled=busy||savingOutput||picking;
  $('changeOutput').hidden=editing;
  $('changeOutput').setAttribute('aria-expanded',String(editing));
  $('changeOutput').title=busy?'请在任务结束后更改目录。':'';
  if($('outputPath').textContent!==out.path){
    put('outputPath',out.path);$('outputPath').title=out.path;
  }
  put('outputTag',!out.available?'目录不可用':out.isDefault?'默认目录':'当前目录');
  $('outputTag').classList.toggle('warn',!out.available);
  $('outputInput').disabled=$('resetOutput').disabled=$('saveOutput').disabled=busy||picking||savingOutput;
  $('resetOutput').title=out.defaultPath;
  $('pickOutput').disabled=busy||savingOutput;
  put('pickOutput',picking?'取消选择':'选择目录');
  $('cancelOutput').disabled=savingOutput;
}
function closeOutputEditor(){
  $('outputEditor').hidden=true;
  resettingOutput=false;
  outputMessage();refreshOutput(current);
  $('changeOutput').focus({preventScroll:true});
}
$('openOutput').onclick=async()=>{
  if(!current?.output||$('openOutput').disabled)return;
  openingOutput=true;outputMessage('正在打开输出文件夹…');refreshOutput(current);
  try{
    const result=await api('/api/output-folder',{action:'open'});
    outputMessage(result.path?'已请求资源管理器打开文件夹。若窗口未显示，可复制上方路径。':'请退出工作台后重新启动，以启用目录打开修复。',!result.path);
  }catch(e){outputMessage(e.message,true)}
  finally{openingOutput=false;refreshOutput(current)}
};
$('changeOutput').onclick=()=>{
  if(outputBusy(current)||savingOutput)return;
  $('outputInput').value=current.output.path;
  $('outputEditor').hidden=false;
  resettingOutput=false;
  outputMessage();refreshOutput(current);
  $('outputInput').focus();$('outputInput').select();
};
$('outputInput').oninput=()=>{resettingOutput=false;outputMessage()};
$('resetOutput').onclick=()=>{
  $('outputInput').value=current.output.defaultPath;
  resettingOutput=true;
  outputMessage('点击「确认保存」后恢复默认目录。');
};
$('cancelOutput').onclick=()=>{
  if(pickingOutput)pickingOutput.abort();
  else if(!savingOutput)closeOutputEditor();
};
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&!e.isComposing&&(pickingOutput||$('outputEditor').contains(e.target))){
    e.preventDefault();$('cancelOutput').click();
  }
});
$('pickOutput').onclick=async()=>{
  if(pickingOutput){pickingOutput.abort();return}
  if(outputBusy(current)||savingOutput)return;
  const controller=pickingOutput=new AbortController();
  const timer=setTimeout(()=>controller.abort(),120000);
  outputMessage('请在系统窗口选择文件夹，按 Esc 可取消。');
  refreshControls();
  try{
    const {path}=await api('/api/output-folder',{action:'pick',...pickerLocale(),start:$('outputInput').value},false,controller.signal);
    if(controller.signal.aborted||!path){outputMessage('已取消选择，原路径未改动。');return}
    $('outputInput').value=path;
    resettingOutput=false;
    outputMessage('点击「确认保存」后使用此目录。');
  }catch(e){
    if(controller.signal.aborted)outputMessage('已取消选择，原路径未改动。');
    else outputMessage(e.message,true);
  }finally{
    clearTimeout(timer);pickingOutput=null;refreshControls();
  }
};
$('saveOutput').onclick=async()=>{
  if(outputBusy(current)||pickingOutput||savingOutput)return;
  const path=resettingOutput?'':$('outputInput').value.trim().replace(/^"(.*)"$/,'$1');
  if(!resettingOutput&&!/^[a-z]:[\\/]/i.test(path)){
    outputMessage('请填写带盘符的完整目录，或点击「恢复默认」。',true);
    $('outputInput').focus();return;
  }
  savingOutput=true;outputMessage('正在保存…');refreshControls();
  try{
    const output=await api('/api/output-folder',{action:'save',path});
    outputRevision++;
    historyLimit=8;outputUrls.clear();sourceRates.clear();rtxMessage='';vovrMessage='';
    if(current){current.output=output;if(current.refiner)current.refiner.sources=[]}
    closeOutputEditor();
    $('historyBox').hidden=true;
    historyList().catch(e=>outputMessage('目录已保存，作品列表刷新失败。'+e.message,true));
    await refresh(true);
    outputMessage('输出目录已保存。');
  }catch(e){outputMessage(e.message,true)}
  finally{savingOutput=false;refreshControls()}
};
function refreshSpark(s){
  const enabled=$('spark').checked, supported=s?.sparkVersion>=1;
  const mode=$('sparkMode'),keep=$('topk');
  if(isUpstream(s)){
    const automatic=requiresAutoSpark(s);
    mode.disabled=!enabled||automatic||locked||closed||s?.job?.state==='running';
    keep.disabled=!enabled;
    $('sparkUpgrade').hidden=true;
    $('sparkHint').hidden=!enabled;
    if(enabled)put('sparkHint',automatic?'当前素材或采样设置需要自动分块。':
      '自动管理 Spark 分块。需要全注意力时请关闭 Spark 加速。');
    return;
  }
  if(s&&!supported){
    savedSparkMode??=mode.value;
    mode.value='classic';
    if(keep.value==='0.3')keep.value='0.25';
  }else if(supported&&savedSparkMode){
    mode.value=savedSparkMode;
    savedSparkMode=null;
  }
  mode.disabled=!enabled||!supported||locked||closed||s?.job?.state==='running';
  keep.disabled=!enabled;
  $('spark30').disabled=!supported;
  $('sparkUpgrade').hidden=!s||supported||!enabled;
  $('sparkHint').hidden=!enabled||!s;
  if(!enabled||!s)return;
  const steps=Number($('steps').value);
  const warmup=Math.ceil(steps/5);
  let help;
  if(keep.value==='1')help='保留 100% 时，所有采样步都使用全注意力。';
  else if(mode.value==='classic')help='视频特征按原始顺序分块，所有采样步沿用原版设置。';
  else if(!Number.isInteger(steps)||steps<1||steps>64)help='请输入 1 至 64 个采样步。';
  else if(warmup===steps)help='唯一的采样步用于预热，全程使用全注意力。';
  else help='前 '+warmup+' 步使用全注意力预热。之后按相似度对视频特征分组，每步最后一层仍使用全注意力。';
  if($('sparkHint').textContent!==help)put('sparkHint',help);
}
let longWindowSeconds=null;
function refreshDuration(s){
  if(!s)return;
  const select=$('seconds'),hint=$('durationHint');
  const limits=engineLimits(s);
  const max=isUpstream(s)?(windowed(s)?limits.max:limits.single):
    Number.isInteger(s.maxSeconds)&&s.maxSeconds>0?Math.min(s.maxSeconds,30):0;
  if(select.dataset.limit!==String(max)){
    let previous=Number(select.value);
    if(!supportsAdvanced(s)&&previous>max&&max===limits.single&&$('windowMode').value!=='off')
      longWindowSeconds=previous;
    if(windowed(s)&&longWindowSeconds!==null){
      if(previous===limits.single)previous=longWindowSeconds;
      longWindowSeconds=null;
    }
    const choices=max?Array.from({length:max},(_,i)=>i+1):[1,2,3,5,8,10];
    const selected=choices.includes(previous)?previous:previous>max&&max?max:5;
    select.replaceChildren(...choices.map(n=>new Option(n+' 秒',String(n),n===5,n===selected)));
    select.dataset.limit=String(max);
  }
  const message=!max?'当前服务最长 10 秒。等任务结束后，退出并重新启动工作台即可选择 30 秒。':
    select.value==='30'&&$('fps').value==='12.5'?'按模型帧数对齐后约为 30.16 秒。需要正好 30 秒时可选 25 fps，但会占用更多显存。':
    Number(select.value)>10?'长视频需要更多显存和时间。建议先用较低分辨率和 12.5 fps 试跑。':'';
  if(hint.textContent!==message)hint.textContent=message;
  hint.hidden=!message;
}
let rememberedFps=null, boundSource='', sourceListKey='', modelListKey='';
try{
  const prev=sessionStorage.getItem('magi2-refiner-fps');
  if(['25','12.5'].includes(prev)){rememberedFps=prev;$('refiner').checked=true}
}catch{}
let comparison=null;
function markComparison(){
  const j=current?.job;
  const hd=j?.refinedUrl||(j?.secondStep&&j.state==='done'&&(j.rtx?.sourceUrl||j.url));
  if(j?.secondStep&&j.baseUrl&&hd)comparison={base:j.baseUrl,hd};
  else if(!['rtx','vovr'].includes(j?.kind)||!comparison||
    ![comparison.base,comparison.hd].includes(j.sourceUrl||j.rtx?.sourceUrl))comparison=null;
  const available=!!comparison;
  $('refineCompare').hidden=!available;
  $('showBase').setAttribute('aria-pressed',String(available&&comparison.base===preview));
  $('showHD').setAttribute('aria-pressed',String(available&&comparison.hd===preview));
}
function syncRefine(s){
  const info=s?.refiner,job=s?.job,running=job?.state==='running';
  const enabled=$('refiner').checked,active=!!(enabled&&info),busy=locked||transfer.busy()||running||closed||!!pickingOutput||savingOutput;
  $('refineBox').hidden=!info||blocksRefiner(s);
  $('refiner').disabled=busy||!info||blocksRefiner(s);
  $('refineBox').classList.toggle('active',active);
  $('refineGuide').hidden=$('refineOptions').hidden=!active;
  $('fps').disabled=active;
  if(active)$('fps').value='12.5';
  $('render').textContent=active?'第一步 · 生成原片':'生成视频';
  $('compare').disabled=transfer.busy()||active||isFitq(s)||!s?.models?.w4?.ok;
  markComparison();
  if(!active)return;
  const selector=$('refinerSource'),model=$('refinerModel'),all=info.sources;
  const modelKey=JSON.stringify(info.models);
  if(modelListKey!==modelKey){
    const prior=model.value;
    const models=Object.entries(info.models).filter(([,file])=>file);
    model.replaceChildren(...(models.length?models.map(([name])=>new Option(name==='INT8'?'INT8 ConvRot · 7 GB':'BF16 · 13.5 GB',name)):[new Option('未连接','')]));
    if(info.models[prior])model.value=prior;
    modelListKey=modelKey;
  }
  model.title=info.models[model.value]||'';
  $('refinerAdapter').options[0].textContent=info.lora?'一步蒸馏 · 1.18 GB':'一步蒸馏 · 未连接';
  $('refinerAdapter').title=info.lora||'';
  const key=all.map(x=>x.id).join(',')+'|'+s.output?.path;
  if(sourceListKey!==key){
    const prior=selector.value;
    selector.replaceChildren(...(all.length?all.map((x,i)=>new Option((i===0?'最新 · ':'')+new Date(x.created).toLocaleString('zh-CN')+' · '+x.width+' × '+x.height+' · '+x.seconds+' 秒',x.id)):[new Option('等待第一步生成原片','')]));
    if(all.some(x=>x.id===prior))selector.value=prior;
    sourceListKey=key;
  }
  if(job?.sourceId&&boundSource!==job.id&&all.some(x=>x.id===job.sourceId)){
    selector.value=job.sourceId;boundSource=job.id;
  }
  const src=all.find(x=>x.id===selector.value),video=$('sourceStill');
  if(src&&video.getAttribute('src')!==src.url)video.src=src.url;
  if(!src&&video.hasAttribute('src')){video.removeAttribute('src');video.load()}
  video.hidden=$('viewSource').hidden=$('discardSource').hidden=!src;
  selector.title=src?.name||'';
  selector.disabled=busy||!src;
  put('sourceInfo',src?'种子 '+src.seed+' · '+(src.audio?'有音频':'无音频')+' · 缓存 '+(src.latentBytes/1048576).toFixed(1)+' MB':'可使用启用 Refiner 后生成的原片。');
  const a=geometry.aspects.indexOf(src?.aspect||$('aspect').value);
  const trained=info.trainedSizes[src?.res||$('res').value]?.[a];
  const size=src&&$('refinerScale').value==='2x'?[2*src.width,2*src.height]:trained;
  const text=size?size.join(' × ')+' · 25 fps':'25 fps';
  const noise=Number($('refinerNoise').value);
  const error=info.issue||(!s.turbo||!s.ffmpeg?'请连接 Turbo VAE 和 FFmpeg。':'')||
    (!Number.isInteger(noise)||noise<1||noise>600?'重绘强度需为 1 到 600 的整数。':'');
  $('refineHint').classList.toggle('warn',!!error);
  put('refineHint',error||(src?'将输出 '+text:'精修模型就绪，开始精修时加载。'));
  const predicted=info.trainedSizes[$('res').value]?.[geometry.aspects.indexOf($('aspect').value)];
  put('refineSummary',$('refinerScale').value==='trained'?(predicted?predicted.join(' × ')+' · 25 fps':'请重启工作台更新精修尺寸'):'精确 2 倍 · 25 fps');
  const runningHere=running&&job.secondStep;
  for(const key of ['refinerNoise','refinerScale','refinerModel','discardSource'])$(key).disabled=busy;
  const supported=s.refinerBudgetVersion>=1;
  const choice=readSetting('vram');
  const proposed=choice==='auto'&&src&&size?suggestedBudget(s,{secondStep:true,width:size[0],height:size[1],
    seconds:Number(src.seconds),fps:25,model:model.value}):null;
  const vram=choice==='auto'?proposed?.vram:Number(choice);
  const issue=!supported?'':choice!=='auto'&&(!/^\d+$/.test(choice)||!Number.isSafeInteger(vram)||vram<1)
    ?'请填写正整数显存预算，或选择自动。'
    :vram>s.limits?.vram?'显存预算超过当前可用量，请调低预算。':'';
  const guard=s.guard||proposed?.autoIssue||issue;
  const hint=$('refineBudgetHint');
  hint.hidden=!supported||(!runningHere&&(!!guard||!Number.isFinite(vram)));
  if(!hint.hidden)put('refineBudgetHint',runningHere?job.budgetLine||'正在核对精修资源…':proposed?.deferred?'启动精修时会按目标尺寸计算分块预算。':
    '分块参考 '+vram+' GiB'+(proposed?.reserveMiB?' · 目标预留 '+proposed.reserveMiB+' MiB':'')+'。实际占用随画幅和精修模型变化。');
  $('checkRefine').disabled=busy||!!s.checkGuard||!!info.issue||!s.turbo||!s.ffmpeg;
  $('startRefine').disabled=busy||!src||!!error||!!guard;
  $('checkRefine').hidden=$('startRefine').hidden=!!runningHere;
  $('stopRefine').hidden=!runningHere;
  put('refineStatus',job?.secondStep&&(!job.sourceId||job.sourceId===src?.id)?job.stage:
    src?(guard||'原片可以反复精修。'):'');
}
async function handleRefiner(action){
  if(locked||closed||transfer.busy())return;
  if(action==='discard'&&!confirmStudio('清除这条原片的采样缓存后，无法再次精修。原片和已输出的高清版都会保留。'))return;
  let error='';
  locked=true;refreshControls();
  try{
    const memory=action==='refine'&&current?.refinerBudgetVersion>=1?{vram:readSetting('vram')}:{};
    const interpolation=action==='refine'?rtxSettings('rtxRefiner'):{};
    await api('/api/magi/refiner',{action,...memory,...interpolation,source:$('refinerSource').value,precision:$('refinerModel').value,
      scale:$('refinerScale').value,noise:action==='check'?220:Number($('refinerNoise').value)});
  }catch(e){error=e.message}
  finally{
    locked=false;while(busyRead)await new Promise(r=>setTimeout(r,40));
    await refresh(true);if(error)notify(error);
  }
}
$('refiner').onchange=()=>{
  if($('refiner').checked){rememberedFps=$('fps').value;$('fps').value='12.5'}
  else{if(rememberedFps)$('fps').value=rememberedFps;rememberedFps=null;put('refineSummary','约 2 倍 · 25 fps')}
  try{if(rememberedFps)sessionStorage.setItem('magi2-refiner-fps',rememberedFps);else sessionStorage.removeItem('magi2-refiner-fps')}catch{}
  refreshControls();
};
for(const id of ['refinerNoise','refinerModel','refinerScale'])$(id).oninput=refreshControls;
$('refinerSource').onchange=()=>{refreshControls();$('viewSource').click()};
$('viewSource').onclick=()=>{const item=current.refiner.sources.find(x=>x.id===$('refinerSource').value);if(item)display(item.url,true)};
$('showBase').onclick=()=>{if(comparison)display(comparison.base,true)};
$('showHD').onclick=()=>{if(comparison)display(comparison.hd,true)};
$('checkRefine').onclick=()=>handleRefiner('check');
$('startRefine').onclick=()=>handleRefiner('refine');
$('discardSource').onclick=()=>handleRefiner('discard');
$('stopRefine').onclick=()=>$('cancel').click();
function showActualSize(){
  refreshVovrSize();
  const player=$('player');
  if(!preview||player.hidden||!player.videoWidth||live&&!live.history)return;
  const pair=rtxPair();
  const fps=pair?.rate?'  ·  '+formatRate(pair.rate*(pair.after?2:1)):
    /_refined\.mp4(?:\?|$)/i.test(preview)?'  ·  25 fps':
    current?.refiner?.sources?.some(x=>x.url===preview)?'  ·  12.5 fps':'';
  put('size',player.videoWidth+' × '+player.videoHeight+fps+(vovrPair()?.after?'  ·  VOVR 2×':pair?.after?'  ·  RTX 2×':''));
}
$('player').addEventListener('loadedmetadata',showActualSize);
function refreshModels(s){
  if(!s?.pathsVersion||!s.models)return;
  const labels=mainLabels(s),keys=Object.keys(labels),select=$('model');
  const ready=keys.filter(k=>s.models[k]?.ok);
  const options=ready.map(k=>{
    const item=s.models[k];
    return [k,(item.label||labels[k])+' · '+(item.expected>1?item.expected+' 分片':'单文件'),s.paths?.[k]||item.file||''];
  });
  if(!options.length)options.push([keys[0]||'w4','请先连接主模型','']);
  const key=JSON.stringify(options);
  if(select.dataset.items!==key){
    const prior=select.value;
    select.replaceChildren(...options.map(([role,text,file])=>{
      const option=new Option(text,role);
      option.disabled=!s.models[role]?.ok;
      option.title=file;
      return option;
    }));
    select.value=ready.includes(prior)?prior:options[0][0];
    select.dataset.items=key;
  }
  select.disabled=!ready.length||locked||transfer.busy()||s.job?.state==='running';
  select.title=s.paths?.[select.value]||'在「模型目录」中选择主模型';
  // Initial status and the output history load independently.
  if(JSON.stringify(labels)!==historyFormats)drawHistory();
}
function refreshControls(){
  refreshOutput(current);
  refreshModels(current);
  syncEngine(current);
  syncPreview(current);
  refreshDuration(current);
  refreshSpark(current);
  const refIssue=refreshReferences(current);
  const audioIssue=refreshAudioRef(current);
  predict(current);
  const frameIssue=refreshDrop(current);
  const loraIssue=refreshLora(current);
  window.modelLibrary.refresh(current,locked||transfer.busy()||!!pickingRef||!!pickingOutput||savingOutput);
  syncRefine(current);
  refreshPostProcessing();
  const p=values();
  const settings=budgetSettings(p);
  const engineIssue=current?upstreamIssue(current,p):'';
  engineMessage('engineIssue',engineIssue);
  if(p.resumeId)$('render').textContent='从断点继续';
  const targetSize=settings.width+' × '+settings.height;
  put('aspectSize',targetSize);
  put('size',targetSize+'  ·  '+p.fps+' fps');
  showActualSize();
  put('length',studioText(p.prompt.length+' 字')+(p.prompt&&$('tokenMeter').hidden?' · ≈ '+magiReference.textEstimate(p.prompt)+' Token':''));
  syncPromptSplit?.();
  const s=current;
  if(!s)return;
  const job=s.job,doing=job?.state==='running',m=s.models[p.model]||{};
  renderDisk(s,doing);
  $('progressUpgrade').hidden=!!s.progressVersion;
  if(!job){
    document.title=studioTitle;
    $('taskProgress').hidden=$('percent').hidden=true;
    put('stage','尚未提交任务');put('elapsed','');
  }
  put('weight',m.ok?(m.label||m.name||mainLabels(s)[p.model]):'主模型');
  put('shards',m.found==null?'未连接':(m.expected===1?'单文件':m.found+' / '+m.expected+' 分片')+' · '+(m.total/1e9).toFixed(1)+' GB');
  $('shards').className='mono '+(m.ok?'ok':'warn');
  const connected=Object.entries(mainLabels(s)).filter(([role])=>s.paths?.[role]||s.pathErrors?.[role]);
  const pathNames={...Object.fromEntries(connected),encoder:'Text Encoder',tokenizer:'Tokenizer',turbo:'Turbo VAE',ear:'音频 VAE',stats:'音频统计',wan:mode==='r2v'?'Wan VAE':'首帧 VAE'};
  if(s.loraVersion>=1&&s.paths?.lora)pathNames.lora='加速 LoRA 首选文件';
  const more=s.refinerVersion&&$('refiner').checked?['Refiner · '+(s.refiner.models[$('refinerModel').value]||'未连接'),
    '一步 LoRA · '+(s.refiner.lora||'未连接'),'精修 Python · '+(s.runtimeInfo.refinerPython||'未连接')]:[];
  if(isFitq(s))more.push('FITQ Python · '+(s.fitq.python||'未连接'));
  put('paths',s.paths?Object.entries(pathNames).map(([k,name])=>name+' · '+(s.pathErrors?.[k]||s.paths[k]||'未指定')).concat(more).join('\n'):
    [m.idx,s.root,s.encoderFile].filter(Boolean).join('\n'));
  const tags=[['Qwen3.5',s.encoder],['Turbo VAE',s.turbo],['音频 VAE',s.audio],[pathNames.wan,s.image],['FFmpeg',s.ffmpeg]];
  if(mode==='r2v')tags.push(['FFprobe',s.runtimeInfo?.ffprobe]);
  if(s.pathsVersion)tags.push(['CUDA 12',s.cudaReady],isFitq(s)?['FITQ Python',s.fitq.python]:['Python',s.python]);
  $('links').replaceChildren(...tags.map(([label,state])=>{
    const span=document.createElement('span');span.className=state?'ok':'warn';
    span.textContent=(state?'✓ ':'缺少 ')+label;return span;
  }));
  for(const [id,custom] of Object.entries(customBudgets)){
    const input=$(custom);
    const enhanced=s.budgetVersion>=2;
    for(const option of $(id).options){
      const legacy=option.value==='auto'||(id==='vram'?[8,12,16,20]:[16,32,48,64]).includes(Number(option.value));
      option.disabled=option.hidden=!enhanced&&!legacy;
    }
    input.hidden=$(id).value!=='custom';
    input.disabled=input.hidden||doing||locked;
    input.max=s.limits?.[id]||'';
  }
  const upstream=p.engine==='upstream',fitq=p.engine==='fitq';
  const reserveIssue=refreshReserve(s,p,doing||locked);
  // Both native engines use the same Studio reserve target. Upstream then
  // measures workspace needs after encoding before sizing the weight cache.
  const planned=p.vram==='auto'&&!doing&&!fitq?suggestedBudget(s,settings):null;
  const reserve=planned?.reserveMiB;
  const autoIssue=!s.guard&&planned?.autoIssue;
  const vram=p.vram==='auto'?planned?.vram:Number(p.vram);
  const ram=p.ram==='auto'?s.autoBudget?.ram:Number(p.ram);
  const invalid=[p.vram,p.ram].some(v=>v!=='auto'&&(!/^\d+$/.test(v)||Number(v)<1||!Number.isSafeInteger(Number(v))));
  const pendingReason=transfer.busy()?'主模型传输中，完成后即可生成。':
    invalid?'显存和内存预算请填写正整数 GiB，或选择自动。':'';
  const manualIssue=!s.limits?'需要更新工作台以使用资源预算。':
    p.vram!=='auto'&&vram>s.limits.vram?'显存预算超过当前可用量，请调低或选择自动。':
    p.ram!=='auto'&&ram>s.limits.ram?'内存预算超过当前可用量，请调低或选择自动。':'';
  const reason=(upstream||fitq)?(reserveIssue||pendingReason||s.checkGuard||s.gpuIssue||manualIssue||autoIssue):
    reserveIssue||pendingReason||s.guard||autoIssue||
    (!s.limits||!Number.isFinite(vram)||!Number.isFinite(ram)?'请在当前任务结束后重新打开工作台，以启用新版预算设置。':'')||
    (ram>s.limits.ram?'内存预算超过当前可用量，请调低至 '+s.limits.ram+' GiB 以内。':'')||
    (vram>s.limits.vram?'显存预算超过当前可用量，请调低至 '+s.limits.vram+' GiB 以内。':'');
  const checkReason=s.budgetVersion>=2?(reserveIssue||pendingReason||s.checkGuard):reason;
  const small=s.budgetVersion>=2&&!s.gpuIssue&&((s.gpu?.totalMB<=16*1024&&s.gpu?.totalMB>0)||vram<=6||ram<=12);
  $('smallCard').hidden=!small||doing;
  $('trySmall').disabled=locked||doing;
  const lowReserve=!reason&&((p.vram!=='auto'&&s.gpu?.freeMB/1024-vram<6)||(p.ram!=='auto'&&s.free-ram<14));
  const warn=lowReserve?(upstream?'手动预算接近当前可用量，系统可用空间较少，建议选择自动。':'手动预算给采样、解码或系统留下的空间较少，生成可能失败。'):
    !reason&&(vram<8||ram<16)?'预算偏低，可能较慢或内存不足。通过预检不代表一定能生成。':'';
  $('budgetWarning').hidden=doing||!warn;
  put('budgetWarning',warn);
  const automatic=p.vram==='auto'||p.ram==='auto';
  const pin=p.ram==='auto'&&!upstream&&!fitq?s.autoBudget?.pin:null;
  showReserve(s.gpu?.freeMB,s.guard?0:reserve,job);
  showRetry(job);
  const amount=planned?.deferred?'显存将在启动时估算':(p.vram==='auto'?'预计启动预算 ':'显存权重上限 ')+vram+' GiB';
  const estimate=(upstream||fitq)?(upstream&&p.vram!=='auto'?'显存总预算 ':'显存 ')+(p.vram==='auto'?'自动':vram+' GiB')+' · 内存 '+(p.ram==='auto'?'自动':ram+' GiB'):
    amount+' · 内存 '+ram+' GiB'+(pin?' · 锁页上限 '+pin+' GiB':'');
  put('budgetPreview',doing&&job.kind==='vovr'?'超清处理期间不加载主模型。':doing?(job.budgetLine||'正在核对任务预算…'):reason?autoIssue||'资源检查通过后显示预算。':estimate);
  const cacheHint=!s.cacheVersion?'等任务结束后，退出并重新启动工作台以启用新版权重缓存。':
    pin?'内存充足时会多缓存模型权重。锁页上限包含传输缓冲，启动前会复核可用内存。':
    automatic?'自动预算会在启动前按空闲量重算。':'';
  const hint=doing&&job.kind==='vovr'?'':doing?'实际分配和缓存调整见运行日志。':
    fitq?'FITQ 使用独立的 Python 运行环境。请在运行日志中查看资源分配。':
    upstream&&p.vram!=='auto'?'手动显存总预算包含计算工作区和权重缓存。手动模式不自动重试。':
    upstream?'先预留桌面和预览空间，再根据计算工作区大小分配权重缓存。'+
      (p.windowMode==='off'&&!p.resumeEnabled?'采样前若权重分配失败，会尝试分批读取并重试一次。':'分窗或断点任务不自动重试。'):
    p.vram==='auto'&&p.reserveMode&&p.reserveMode!=='auto'?'采样前按计算所需空间调整权重缓存。实际缓存量见运行日志。':
    p.vram==='auto'&&s.budgetVersion>=4?'预留随分辨率、帧数、素材、预览和加速设置调整。首步完成前若显存不足，工作台会尝试减少缓存重试一次。':
    cacheHint+(reserve?'采样前按计算所需空间调整权重缓存。实际缓存量见运行日志。':
      s.budgetVersion>=2?'手动显存预算限制权重缓存，计算和解码另需显存。':'当前服务使用旧版预算。请等任务结束后退出并重新启动工作台。');
  if($('budgetHint').textContent!==hint)put('budgetHint',hint);
  $('budgetLine').hidden=!job?.budgetLine;
  put('budgetLine',job?.budgetLine||'');
  $('prefetchReport').hidden=!job?.prefetchReport;
  if(job?.prefetchReport)put('prefetchReport',job.prefetchReport);
  const actual=job?.effectiveExpertChunk;
  $('expertChunkReport').hidden=!(actual>0);
  if(actual>0)put('expertChunkReport','专家分块 · '+(job.expertChunk?'请求 '+job.expertChunk+' 行':'自动')+' · 实际 '+actual+' 行');
  const missingAudio=p.audio&&(!s.audio||(!fitq&&!s.python));
  const missing=!m.ok||!s.encoder||!s.turbo||!s.ffmpeg||s.cudaReady===false||missingAudio||(mode==='i2v'&&(!s.image||!s.python));
  const restricted=locked||doing||!!engineIssue||!!pickingOutput||!!pickingRef||savingOutput||!!refIssue||!!audioIssue||!!frameIssue||!!loraIssue||missing||!s.checker||!p.prompt.trim()||(mode==='i2v'&&!pending&&!frame);
  $('check').disabled=restricted||!!checkReason;
  $('render').disabled=restricted||!!reason||!s.native;
  $('cancel').hidden=!doing;$('render').hidden=$('check').hidden=doing;
  $('indicator').className=s.native&&!s.gpuIssue?'ready':'';
  put('health',transfer.busy()?'模型传输中':doing?'任务进行中':s.gpuIssue?'显卡不可用于生成':s.native?'原生引擎已就绪':'待编译原生引擎');
  if(!locked)notify(doing?'':reason);
  const tip=missing?(missingAudio?'缺少音频组件或 Python。请检查「模型目录」，也可取消生成音频。':'请在「模型目录」检查所需模型和运行环境。'):!s.native?'CUDA 引擎尚未就绪。可在空闲时预检模型结构。':p.audioRef||p.audioRefDrop?'预检会在本机 CPU 编码参考音频，需安装 PyTorch 和 safetensors。':'预检只读取模型结构和参数，不运行推理。';
  put('tip',engineIssue||refIssue||audioIssue||frameIssue||loraIssue||
    ((upstream||fitq)&&!missing?'预检检查文件和生成参数，不运行推理。':tip));
  if(job){
    put('stage',job.stage);
    put('log',jobLogText(job));
    if(doing)$('log').scrollTop=$('log').scrollHeight;
    if(job.state==='error')$('details').open=true;
    // One job can first expose the source and then publish a second, doubled file.
    const published=job.url||job.rtx?.sourceUrl;
    if(published&&seen!==job.id+published){
      if(job.kind==='vovr'&&job.state==='done'&&job.sourceUrl===vovrPair()?.source){
        outputUrls.add(job.sourceUrl);outputUrls.add(published);
      }
      seen=job.id+published;restoredOutput='';display(published);
      workspace?.published(published);historyList().catch(()=>{});
    }
    if(!preview&&!live)put('caption',doing?job.stage:'生成的视频会显示在这里');
    showProgress(job);
  }
}
async function refresh(force=false,jobOnly=false){
  if(busyRead||closed)return;
  busyRead=true;
  try{
    if(jobOnly&&current?.progressVersion){
      const {job}=await api('/api/magi/job');
      if(job?.state==='running'&&job.id===current.job?.id){
        current.job=job;refreshControls();return;
      }
    }
    // A status request started before a save can still contain the previous directory.
    const revision=outputRevision;
    const status=await api('/api/magi/status'+(force?'?refresh=1':''));
    if(revision!==outputRevision&&current?.output)status.output=current.output;
    current=status;
    transfer.status(status);
    lastFullStatus=Date.now();
    const g=current.gpu;
    put('gpu',g.name||'GPU 信息不可用');
    put('util',[Number.isFinite(g.utilization)?'GPU '+g.utilization+'%':'',Number.isFinite(g.temperatureC)?g.temperatureC+' °C':''].filter(Boolean).join('  ·  ')||'—');
    const gpuDetails=[g.count>1?'共 '+g.count+' 张显卡，使用 GPU '+g.index:'',
      Number.isFinite(g.computeCap)?'计算能力 '+g.computeCap.toFixed(1)+(g.inferred?'（按型号推断）':''):'',
      g.driver&&g.driver!=='N/A'?'驱动 '+g.driver:'',g.driverHint].filter(Boolean).join(' · ');
    $('gpuDetails').hidden=!gpuDetails;
    put('gpuDetails',gpuDetails);
    const hasMemory=g.available&&g.totalMB>0&&Number.isFinite(g.usedMB);
    put('memory',hasMemory?(g.usedMB/1024).toFixed(1)+' / '+(g.totalMB/1024).toFixed(1)+' GiB':'—');
    $('meter').style.width=(hasMemory?Math.min(100,100*g.usedMB/g.totalMB):0)+'%';
    put('free',current.free.toFixed(1)+' GiB');
    await workspace?.restore();
    refreshControls();
  }catch(e){
    current=null;syncExpertChunk(null,true);$('modelHint').hidden=$('upstreamOptions').hidden=$('fitqOptions').hidden=true;syncPreview(null);refreshOutput(null);refreshPostProcessing();showReserve(0,0);showRetry(null);put('budgetPreview','连接恢复后重新估算预算。');notify('本地服务不可用。'+e.message);
    $('refBox').disabled=$('refMode').disabled=true;refreshDrop(null);refreshAudioRef(null);
    document.title='连接中断 · '+studioTitle;put('health','连接中断');
    $('check').disabled=$('render').disabled=true;
    $('taskProgress').hidden=$('percent').hidden=true;put('stage','等待重新获取任务状态');put('elapsed','');
  }
  finally{busyRead=false;lastRequest=Date.now()}
}
async function start(action){
  if(!current||locked||closed||transfer.busy()||pickingRef||pickingOutput||savingOutput||current.job?.state==='running')return;
  locked=true;refreshControls();
  let error='';
  try{
    const p=values();
    const issue=upstreamIssue(current,p);
    if(issue)throw Error(issue);
    if(!p.prompt.trim())throw Error('请填写提示词');
    const soundIssue=audioRefIssue(current);
    if(soundIssue)throw Error(soundIssue);
    const loraIssue=refreshLora(current);
    if(loraIssue)throw Error(loraIssue);
    const files=[];
    if(p.mode==='r2v'){
      const issue=referenceIssue(current);
      if(issue)throw Error(issue);
      p.prompt=wireTags(p.prompt);
      for(const ref of refs)if(ref.file)files.push(ref.file);
    }else if(p.mode==='i2v'){
      const issue=frameIssueFor(current);
      if(issue)throw Error(issue);
      if(!pending&&!frame)throw Error('请选择首帧图片。');
      if(pending&&supportsDrop(current)){
        p.frame='';p.frameDrop=dropInfo(pending);files.push(pending);
        if(lastPending)files.push(lastPending);
      }else if(pending){
        if(!legacyFrame)throw Error('当前服务不支持拖入的首帧，请重新选择图片。');
        const file=pending;
        const upload=await api('/api/upload?name='+encodeURIComponent('frame.'+file.name.split('.').pop()),file,true);
        p.frame=upload.name;
        if(file===pending){frame=p.frame;pending=null}
      }
    }
    // The receiver consumes the optional audio payload after every visual file.
    if(p.audioRefDrop)files.push(audioRef.file);
    if(p.extraAudioRefs)for(const item of moreAudio)if(item.file)files.push(item.file);
    const request={...p,action,...(action==='render'?rtxSettings('rtxAuto'):{})};
    const body=files.length?new Blob([new TextEncoder().encode(JSON.stringify(request)+'\n'),...files],
      {type:'application/x-tela-media'}):request;
    await api('/api/magi/run',body);
  }catch(e){error=e.message}
  finally{locked=false;await refresh();if(error)notify(error)}
}
$('mode').onclick=e=>{
  if(!e.target.dataset.val||e.target.disabled)return;
  if(e.target.dataset.val!==mode)pickingRef?.abort();
  selectMode(e.target.dataset.val);refreshControls();
};
$('lora').onchange=refreshControls;
$('loraStrength').oninput=refreshControls;
$('loraStrength').onkeydown=e=>{
  if(e.key==='ArrowUp'||e.key==='ArrowDown'){
    e.preventDefault();changeStrength(e.key==='ArrowUp'?1:-1);
  }
};
$('loraMinus').onclick=()=>changeStrength(-1);
$('loraPlus').onclick=()=>changeStrength(1);
$('applyLoraSteps').onclick=()=>{
  if($('applyLoraSteps').hidden||$('applyLoraSteps').disabled)return;
  $('steps').value='6';
  $('steps').dispatchEvent(new Event('input',{bubbles:true}));
};
$('pickAudioRef').onclick=()=>pickRef('audio');
$('audioRefTag').onclick=()=>{if(mode==='r2v'&&audioRef)insertRef('@音频1')};
$('removeAudioRef').onclick=()=>removeSound(0);
document.getElementById('languageMenu')?.addEventListener('click',()=>queueMicrotask(()=>{
  if(current){drawSounds();predict(current);refreshControls()}
}));
$('autoResize').onchange=$('refResize').onchange=()=>{refMessage='';refreshControls();workspace?.save()};
$('addAudioRef').onclick=addAudioPath;
$('audioRefPath').oninput=()=>{audioMessage='';refreshControls()};
$('audioRefPath').onkeydown=e=>{
  if(e.key==='Enter'&&!e.isComposing&&e.target.value.trim()){e.preventDefault();addAudioPath()}
};
$('audio').addEventListener('change',()=>{if(mode==='r2v'&&audioMessage){audioMessage='';refreshControls()}});
$('pickRefImage').onclick=()=>pickRef('image');
$('cancelRefPick').onclick=()=>pickingRef?.abort();
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&pickingRef){e.preventDefault();pickingRef.abort()}
});
$('pickRefVideo').onclick=()=>pickRef('video');
$('clearRefs').onclick=()=>removeRef();
$('addRefPath').onclick=()=>addPasted([$('refPath').value]);
$('refPath').oninput=()=>{refMessage='';refreshControls()};
$('refPath').onkeydown=e=>{
  if(e.key==='Enter'&&!e.isComposing&&e.target.value.trim()){
    e.preventDefault();addPasted([e.target.value]);
  }
};
$('refPath').onpaste=e=>{
  const paths=e.clipboardData?.getData('text/plain').split(/[\r\n]+/).filter(p=>p.trim());
  if(paths?.length>1){e.preventDefault();addPasted(paths)}
};
const syncPromptSplit=globalThis.studioPromptSplit?.bind({
  field:$('prompt'),button:$('splitPrompt'),undo:$('undoSplit'),
  row:$('splitResult'),feedback:$('splitFeedback'),
  windowMode:()=>windowed()?'实际分成多窗时，每窗按顺序取一段。':
    supportsAdvanced(current)?'请选择自动或手动分窗。':'当前模式仅支持单窗。'
});
$('prompt').addEventListener('input',()=>{refMessage=''});
for(const id of ['image','lastImage'])$(id).onchange=()=>{
  const input=$(id),file=input.files[0];
  input.value='';
  if(!file||input.disabled||mode!=='i2v')return;
  try{setFrame(file,id==='lastImage')}catch(e){dropFeedback(e.message,true)}
};
$('example').onclick=()=>{if(!$('prompt').value.trim()||confirmStudio('用示例替换现有提示词？')){
  const reference=refCount('image')?'保留 @图片1 中主体的外观。':'保持主体外观一致。';
  const movement=refCount('video')?'参考 @视频1 的动作节奏和镜头运动。':'镜头缓慢向前推进。';
  const sample=mode==='r2v'?reference+(refCount('image')>1?'采用 @图片2 的场景和色调。':'')+movement+'傍晚，柔和的光线穿过树梢，背景里传来风声。':
    '清晨的海边，一只白色海鸟掠过潮湿的沙滩。镜头贴近海面向右跟随，薄雾散开，阳光在水面闪动。只听见浪花退去和远处的鸟鸣。';
  $('prompt').value=studioText(sample);
  refMessage='';refreshControls()}};
$('random').onclick=()=>{$('seed').value=crypto.getRandomValues(new Uint32Array(1))[0]};
// A change of duration or fps can make the manual span cover the whole clip.
// Keep both numeric values and restore manual mode when the duration grows.
function fitWindowToDuration(){
  const mode=$('windowMode');
  const fps=Number($('fps').value),total=Math.round(Number($('seconds').value)*fps);
  const frames=Number($('windowFrames').value);
  if(!total||!fps||!Number.isInteger(frames)||frames<33||frames%4!==1)return;
  const tooShort=frames>=windowSpan(fps,total);
  if(mode.value==='manual'&&tooShort){
    mode.value='auto';
    temporaryAutoWindow=true;
  }else if(mode.value==='auto'&&temporaryAutoWindow&&!tooShort){
    mode.value='manual';
    temporaryAutoWindow=false;
  }
}
$('windowMode').addEventListener('input',()=>{temporaryAutoWindow=false});
for(const id of ['seconds','fps'])$(id).addEventListener('input',fitWindowToDuration);
$('seconds').addEventListener('input',()=>{longWindowSeconds=null});
$('topk').addEventListener('input',()=>{compatTopk=null});
for(const id of [...ids,'expertChunk','prefetchSlots','reserveMode','customReserveMiB',...Object.values(customBudgets)])$(id).addEventListener('input',()=>{$('compareNote').hidden=true;refreshControls()});
$('trySmall').onclick=()=>{
  $('res').value='360p';$('seconds').value='1';$('fps').value='12.5';fitWindowToDuration();
  $('compareNote').hidden=true;refreshControls();
};
$('compare').onclick=()=>{
  const preset={model:'w4',res:'480p',seconds:'10',fps:'25',steps:'16',aspect:'16:9',ram:'32',topk:'0.4'};
  for(const [id,v] of Object.entries(preset))$(id).value=v;
  $('spark').checked=$('audio').checked=true;
  fitWindowToDuration();$('compareNote').hidden=false;refreshControls();
};
$('check').onclick=()=>start('check');
$('render').onclick=()=>start('render');
$('cancel').onclick=async()=>{if(!confirmStudio('停止本工作台这一次操作？'))return;try{await api('/api/magi/cancel',{id:current.job.id});await refresh()}catch(e){notify(e.message)}};
$('exit').onclick=async()=>{
  if(!confirmStudio('退出本工作台并停止它启动的任务？'))return;
  if(workspace&&!await workspace.flush()&&!confirmStudio('草稿未能完整保存，仍要退出吗？'))return;
  try{await api('/api/shutdown',{});closed=true;endPreview();syncEngine(current);refreshOutput(current);refreshPostProcessing();put('health','已退出');notify('工作台已关闭，可以关闭此页面。');$('check').disabled=$('render').disabled=true}
  catch(e){notify(e.message)}
};
$('refresh').onclick=()=>refresh(true);
$('latest').onclick=()=>historyList().catch(e=>notify(e.message));
window.modelLibrary.bind(async()=>{
  while(busyRead)await new Promise(resolve=>setTimeout(resolve,40));
  await refresh(true);
});
// Only editable values belong in the draft. Job IDs, progress, transfer
// operations, dialogs, output-directory edits and temporary URLs never do.
const draftFields=[...ids,'expertChunk','prefetchSlots','reserveMode','customReserveMiB',...Object.values(customBudgets),'windowMode','windowFrames','windowOverlap','windowJoin',
  'sampler','fitqSampler','stepCache','resumeEnabled','resumeId','lora','loraStrength','refiner',
  'refinerSource','refinerModel','refinerScale','refinerNoise','rtxAuto','rtxRefiner','refPath','audioRefPath','autoResize','refResize'];
const draftPanels=['samplingPanel','details','pathsPanel'];
function captureWorkspace(keep){
  const fields={};
  for(const id of draftFields){
    const el=$(id);
    fields[id]=el.type==='checkbox'?el.checked:el.value;
  }
  function item(ref){
    return ref.file?{kind:ref.kind,media:keep(ref.file)}:{kind:ref.kind,path:ref.path};
  }
  return {mode,fields,panels:draftPanels.filter(id=>$(id).open),historyLimit,
    published:current?.job?.url||current?.job?.rtx?.sourceUrl||'',
    output:outputUrls.has(preview)?preview:'',animation:{...previewChoice},rememberedFps,
    first:pending?keep(pending):null,last:lastPending?keep(lastPending):null,
    refs:refs.map(item),sound:audioRef?item(audioRef):null,moreAudio:moreAudio.map(item),
    previousAudio,referenceOutput,explicitSpark,savedStepCache,savedRefiner,compatTopk,longWindowSeconds,temporaryAutoWindow};
}
function applyWorkspace(data,resolveFile){
  const fields=data.fields||{};
  let missing=false;
  function assign(id){
    const el=$(id),v=fields[id];
    if(el.type==='checkbox'){if(typeof v==='boolean')el.checked=v;return}
    if(typeof v!=='string'||v.length>12000)return;
    if(id==='sampler'&&v==='unipc2_logsnr'&&!supportsLogSnr(current)){missing=true;return}
    if(el.tagName==='SELECT'&&!Array.from(el.options).some(opt=>opt.value===v)){
      if(v)missing=true;
      return;
    }
    el.value=v;
  }
  // Build model-, sampler- and checkpoint-dependent selectors in order.
  refreshModels(current);
  updateLoraList(current);
  const dynamic=['seconds','resumeId','refinerSource','refinerModel'];
  for(const id of draftFields)if(!dynamic.includes(id))assign(id);
  if(typeof data.animation?.enabled==='boolean')previewChoice.enabled=data.animation.enabled;
  if(Number.isInteger(data.animation?.step)&&data.animation.step>=1&&data.animation.step<=64)
    previewChoice.step=data.animation.step;
  rememberedFps=['12.5','25'].includes(data.rememberedFps)?data.rememberedFps:null;
  if(['classic','grouped'].includes(data.explicitSpark))explicitSpark=data.explicitSpark;
  if(typeof data.savedRefiner==='boolean')savedRefiner=data.savedRefiner;
  if(Array.from($('stepCache').options).some(o=>o.value===data.savedStepCache))savedStepCache=data.savedStepCache;
  if(Array.from($('topk').options).some(o=>o.value===data.compatTopk))compatTopk=data.compatTopk;
  if(Number.isInteger(data.longWindowSeconds)&&data.longWindowSeconds<=120)longWindowSeconds=data.longWindowSeconds;
  temporaryAutoWindow=data.temporaryAutoWindow===true&&$('windowMode').value==='auto';
  const desired=['i2v','r2v','t2v'].includes(data.mode)?data.mode:'t2v';
  // Audio validation uses reference mode, including when returning to a
  // different tab with a previously selected reference still attached.
  selectMode(data.sound?'r2v':desired);
  function restoreItem(item){
    const ref=item.media?browserMedia(resolveFile(item.media)):parseRef(item.path);
    if(ref.kind!==item.kind)throw Error('media');
    return ref;
  }
  const unavailable=new Set();
  const previousRefs=Array.isArray(data.refs)?data.refs:[];
  if(previousRefs.length>51)missing=true;
  for(const item of previousRefs.slice(0,51)){
    // If an image is missing, never shift a later tag onto a different image.
    if(unavailable.has(item?.kind))continue;
    // Preserve the user's full selection across model changes. Validate the active limit at submission.
    try{addRefs([restoreItem(item)],50)}catch{missing=true;unavailable.add(item?.kind)}
  }
  if(data.sound){
    try{
      const sound=restoreItem(data.sound);
      if(sound.kind!=='audio')throw Error('audio');
      audioRef=sound;
      moreAudio=[];
      for(const item of (Array.isArray(data.moreAudio)?data.moreAudio:[]).slice(0,9)){
        const next=restoreItem(item);
        if(next.kind!=='audio')throw Error('media');
        moreAudio.push(next);
      }
      referenceOutput=data.referenceOutput!==false;
    }catch{missing=true}
  }
  selectMode(desired);
  if(audioRef&&mode==='r2v'&&typeof data.previousAudio==='boolean')previousAudio=data.previousAudio;
  assign('audio');
  syncEngine(current);refreshDuration(current);syncRefine(current);
  assign('seconds');
  if($('resumeEnabled').checked)assign('resumeId');
  if($('refiner').checked){assign('refinerSource');assign('refinerModel')}
  if(data.first){
    try{setFrame(resolveFile(data.first))}catch{missing=true}
  }
  if(data.last){
    try{setFrame(resolveFile(data.last),true)}catch{missing=true}
  }
  if(refs.length)drawRefs();
  for(const id of draftPanels)$(id).open=Array.isArray(data.panels)&&data.panels.includes(id);
  if(Number.isSafeInteger(data.historyLimit)&&data.historyLimit>=8){
    historyLimit=Math.min(data.historyLimit,10000);
    drawHistory();
  }
  const published=current.job?.url||current.job?.rtx?.sourceUrl;
  if(typeof data.output==='string'&&data.output&&(!published||published===data.published)){
    if(published)seen=current.job.id+published;
    if(outputUrls.has(data.output))display(data.output);
    else if(!historyFiles.length)restoredOutput=data.output;
  }
  return missing;
}
if(globalThis.studioDraft){
  workspace=studioDraft.create({capture:captureWorkspace,apply:applyWorkspace,ask:confirmStudio});
  const track=new Set([...draftFields,'animatedPreview','previewStep']);
  for(const event of ['input','change'])document.addEventListener(event,e=>{
    if(track.has(e.target.id))workspace.save();
  });
  const actions=['example','random','loraPlus','loraMinus','applyLoraSteps','trySmall','compare','restoreResume','moreHistory'];
  for(const id of actions)$(id).addEventListener('click',()=>workspace.save());
  $('mode').addEventListener('click',()=>workspace.save());
  for(const id of draftPanels)$(id).addEventListener('toggle',()=>workspace.save());
}
refresh();historyList().catch(()=>{});
setInterval(()=>{
  if(closed)return;
  const running=current?.job?.state==='running';
  const age=Date.now()-lastRequest;
  if(running&&!document.hidden)updateClock(current.job);
  if(running&&current.progressVersion){
    // Job snapshots are in memory. Avoid launching nvidia-smi on every tick.
    if(age>(document.hidden?14500:700))refresh(false,document.hidden||Date.now()-lastFullStatus<12000);
  }else if(!document.hidden&&age>(running?1800:15000))refresh();
},1000);
document.addEventListener('visibilitychange',()=>{if(document.hidden)pausePreview();else refresh()});
window.addEventListener('pageshow',event=>{if(event.persisted){pageAway=false;refresh()}});
