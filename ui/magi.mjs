import './public/budget.js';
import {prepareImages,probeReference} from './ref-resize.mjs';
const {refResizeLimits,validateRefResize,videoEstimate,audioIssue}=globalThis.magiReference;
import {dualStatus,setDual,dualLine} from './dual-disk.mjs';
import {normalizeUpstream,upstreamArgs,upstreamInfo,compatImageLimit,imageLimit,maxReferenceImages,useExtendedInput} from './upstream.mjs';
import {fitqInfo,normalizeFitq,fitqRun,fitqProgress} from './fitq.mjs';
import {checkpointStore} from './resume.mjs';
import path from 'node:path';
import fs from 'node:fs';
import os from 'node:os';
import crypto from 'node:crypto';
import {spawn,execFile} from 'node:child_process';
import {readLines,beginProgress,progressEvent} from './progress.mjs';
import {autoReserveKey,previewEnv,previewSession,previewSettings} from './preview.mjs';
import {library,pickLocal,pickReference,referencePath,validateLora} from './library.mjs';
import {receiveDrop} from './drop.mjs';
import {gpuIssue} from './gpu.mjs';
import {rtxInfo,rtxSource,videoInfo,wantsRtx,interpolate} from './rtx.mjs';
import {vovrInfo,vovrSource,runVovr} from './vovr.mjs';
import {jobKey,findRefiner,settings,workerArgs,refineTask,keepSource,sources,removeSource,outputTask,cleanup} from './refiner.mjs';

// Set to 1 only when the native binary accepts the MAGI-2 reference flags.
export const r2vVersion=1;
export const audioRefVersion=1;
export const loraVersion=1;
const maxSeconds=30;
import {modelLabels as names} from './quant.mjs';
const {dimensions,aspects,size:frameSize}=globalThis.magiGeometry;
const trainedSizes=Object.fromEntries(Object.entries(dimensions).map(([k,list])=>[k,list.map(([w,h])=>{
  const dst=settings({refiner:true,fps:12.5},w,h);
  return [dst.width,dst.height];
})]));
const fail = m=>{throw new Error(m)};
const one = (x, options)=> options.includes(x) ? x : fail('不支持的参数 '+String(x).slice(0,40));
const file = f=>{try{return fs.statSync(f).isFile()}catch{return false}};
const gb=1024**3;
const expertChunkKey='TELA_STUDIO_MOE_CHUNK_ROWS';
const prefetchKey='TELA_MAGI2_PREFETCH_SLOTS';
function prefetchSetting(value='auto',engine){
  if(['2','4','6','8'].includes(value))value=Number(value);
  if(!['auto',2,4,6,8].includes(value))fail('磁盘预读缓冲区只支持自动或 2、4、6、8 个。');
  if(value!=='auto'&&engine!=='upstream')fail('当前引擎不支持手动磁盘预读，请选择自动。');
  return value;
}
function expertRows(value=0,engine){
  if(![0,1024,2048,4096,8192].includes(value))fail('专家分块只支持自动、1024、2048、4096 或 8192 行。');
  if(value&&engine==='fitq')fail('FITQ 不支持手动专家分块，请选择自动。');
  return value;
}
// The two Windows engines have the same version tag. Check their own .rdata
// strings separately and skip the much larger embedded CUDA binaries.
function hasNativeOption(exe,size,envKey){
  const fd=fs.openSync(exe,'r');
  try{
    const hdr=Buffer.alloc(4096),n=fs.readSync(fd,hdr,0,hdr.length,0);
    if(n<64||hdr.readUInt16LE(0)!==0x5a4d)return false;
    const pe=hdr.readUInt32LE(60);
    if(pe+24>n||hdr.readUInt32LE(pe)!==0x4550)return false;
    const count=hdr.readUInt16LE(pe+6),table=pe+24+hdr.readUInt16LE(pe+20);
    for(let i=0;i<count;i++){
      const row=table+i*40;
      if(row+40>n)return false;
      if(hdr.toString('latin1',row,row+8)!=='.rdata\0\0')continue;
      const start=hdr.readUInt32LE(row+20),end=start+hdr.readUInt32LE(row+16);
      if(end>size)return false;
      const buffer=Buffer.allocUnsafe(128*1024),marker=Buffer.from(envKey+'\0','ascii');
      for(let pos=start;pos<end;pos+=buffer.length-marker.length+1){
        const length=Math.min(end-pos,buffer.length);
        if(fs.readSync(fd,buffer,0,length,pos)!==length)return false;
        if(buffer.subarray(0,length).includes(marker))return true;
      }
    }
    return false;
  }finally{fs.closeSync(fd)}
}
function nativeSupport(envKey){
  const cache=new Map();
  return exe=>{
    try{
      const st=fs.statSync(exe,{bigint:true});
      if(!st.isFile())return false;
      const key=[st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs].join('/');
      const saved=cache.get(exe);
      if(saved?.key===key)return saved.supported;
      const supported=hasNativeOption(exe,Number(st.size),envKey);
      cache.set(exe,{key,supported});
      return supported;
    }catch{return false}
  };
}
function budget(value){
  if(value==='auto')return value;
  if(typeof value==='string'&&/^\d+$/.test(value))value=Number(value);
  if(!Number.isSafeInteger(value)||value<1)fail('请填写正整数 GiB，或选择自动预算。');
  return value;
}
// Do not accept a raw reserveMiB from a client. Only the planner may
// write the native reserve, and the default keeps old clients unchanged.
function reserveSettings(input){
  const selected=globalThis.magiReserve.fixedMiB(input);
  if(selected===null)fail(globalThis.magiReserve.invalid);
  if(!selected)return {};
  return input.reserveMode==='custom'?{reserveMode:'custom',customReserveMiB:selected}:{reserveMode:input.reserveMode};
}
const auto={vram:'auto',ram:'auto'};
export function normalizeRefs(refs,prompt='',limit=maxReferenceImages){
  if(!Array.isArray(refs)||refs.length<1||refs.length>limit+1)
    fail('参考生成至少需要一项素材，最多 '+limit+' 张图片和 1 段视频。');
  const totals={image:0,video:0};
  const items=Array.from(refs,r=>{
    const kind=r?.kind;
    if(kind!=='image'&&kind!=='video')fail('画面参考只接受图片或视频，请单独添加参考音频。');
    const local=referencePath(kind,r?.path);
    if(++totals[kind]>(kind==='image'?limit:1))fail('最多可选 '+limit+' 张参考图片和 1 段参考视频。');
    return {kind,path:local};
  });
  for(const [,name,n] of prompt.matchAll(/@(图片|视频)(\d+)/g)){
    if(!/^[1-9]\d?$/.test(n)||Number(n)>totals[name==='图片'?'image':'video'])
      fail('提示词中的参考素材编号超出已选择的范围，请检查 @图片 和 @视频 标签。');
  }
  return items;
}
function checkMedia(input,mode,prompt){
  if(input.frameDrop!==undefined||input.lastFrameDrop!==undefined)fail('请分别选择首帧和尾帧图片。');
  if(input.lastFrame!==undefined&&input.lastFrame!==''){
    if(mode!=='i2v')fail('尾帧仅支持图生视频。');
    if(input.engine!=='upstream')fail('当前模型暂不支持尾帧，请更换模型或移除尾帧。');
    if(typeof input.lastFrame!=='string'||!/^[-\w.]+\.(?:png|jpe?g|webp)$/i.test(input.lastFrame))
      fail('请重新选择尾帧图片。');
  }
  if(input.extraAudioRefs!==undefined){
    if(!input.audioRef||input.engine!=='upstream'||!Array.isArray(input.extraAudioRefs)||input.extraAudioRefs.length>9)
      fail('多段参考音频需要新版引擎，最多 10 段。');
    for(const file of input.extraAudioRefs)referencePath('audio',file);
  }
  if(input.audioRefDrop!==undefined)fail('请在工作台内拖入参考音频。');
  if(input.audioRef!==undefined){
    if(mode!=='r2v')fail('参考音频仅支持参考生成。');
    if(input.audio!==true)fail('使用参考音频时请勾选「生成音频」。');
    referencePath('audio',input.audioRef);
  }
  if(mode==='r2v'){
    if(input.frame||input.ref)fail('参考生成不能同时指定首帧。');
    for(const [,n] of prompt.matchAll(/@音频(\d+)/g)){
      if(!input.audioRef||!/^[1-9]\d?$/.test(n)||Number(n)>1+(input.extraAudioRefs?.length||0))
        fail('请检查提示词中的参考音频编号。');
    }
    return normalizeRefs(input.refs,prompt,imageLimit(input));
  }
  if(input.refs!==undefined&&(!Array.isArray(input.refs)||input.refs.length))
    fail('请切换到「参考生成」使用参考素材。');
  return [];
}
function acceleration(input){
  const value=input.lora??'';
  if(value==='')return {lora:'',loraStrength:1};
  if(typeof value!=='string'||value.length>2048||!/^[a-z]:[\\/][^\\/]/i.test(value)||
     /[\x00-\x1f\x7f"<>|*?:]/.test(value.slice(2))||!value.toLowerCase().endsWith('.safetensors')||
     value.split(/[\\/]/).some(part=>part==='..'||part==='.'))fail('请选择已识别的本机加速 LoRA 文件。');
  const raw=input.loraStrength===undefined?1:input.loraStrength;
  const strength=Number(raw);
  if(!['number','string'].includes(typeof raw)||!Number.isFinite(strength)||strength<0.01||strength>2)
    fail('加速 LoRA 强度应为 0.01 到 2。');
  return {lora:path.win32.normalize(value),loraStrength:strength};
}
export function normalize(input) {
  if(useExtendedInput(input))input={...input,engine:'upstream',sparkMode:'grouped'};
  const prompt=String(input.prompt??'').trim();
  if (!prompt || prompt.length>12000 || prompt.includes('\0')) fail('请输入 1 至 12000 个字符的提示词');
  const model=one(input.model,Object.keys(names)), mode=one(input.mode,['t2v','i2v','r2v']);
  const refs=checkMedia(input,mode,prompt);
  validateRefResize(input.refResize,mode,refs);
  const res=one(input.res,Object.keys(dimensions)), aspect=one(input.aspect,aspects);
  const [width,height]=frameSize(res,aspect);
  const steps=Number(input.steps), seed=Number(input.seed);
  if (!Number.isInteger(steps)||steps<1||steps>64) fail('采样步数应为 1 到 64 的整数');
  if (!Number.isInteger(seed)||seed<0||seed>4294967295) fail('种子应在 0 到 4294967295 之间');
  const seconds=typeof input.seconds==='number'||typeof input.seconds==='string'?Number(input.seconds):NaN;
  if(input.engine!==undefined)one(input.engine,['compat','upstream','fitq']);
  const expertChunk=expertRows(input.expertChunk,input.engine);
  const prefetchSlots=prefetchSetting(input.prefetchSlots,input.engine);
  const limit=input.engine==='upstream'?120:maxSeconds;
  if(!Number.isInteger(seconds)||seconds<1||seconds>limit)fail('生成时长应为 1 到 '+limit+' 秒的整数。');
  const sound=input.audioRef===undefined?{}:{audioRef:referencePath('audio',input.audioRef)};
  if(input.extraAudioRefs?.length)sound.extraAudioRefs=input.extraAudioRefs.map(f=>referencePath('audio',f));
  const params={model,mode,res,aspect,width,height,prompt,steps,seed,...sound,...(input.refResize?{refResize:input.refResize}:{}),...acceleration(input),...previewSettings(input,steps),seconds,refine:settings(input,width,height),
    fps:one(Number(input.fps),[12.5,25]),vram:budget(input.vram),ram:budget(input.ram),...reserveSettings(input),
    audio:input.audio===true,spark:input.spark===true,expertChunk,...(input.engine==='upstream'?{prefetchSlots}:{}),
    sparkMode:one(input.sparkMode===undefined?'classic':input.sparkMode,['grouped','classic']),
    topk:one(Number(input.topk??0.25),[0.25,0.3,0.4,0.5,1]),frame:String(input.frame||''),...(input.lastFrame?{lastFrame:input.lastFrame,hasLastFrame:true}:{}),refs};
  if(input.engine==='fitq')return normalizeFitq(input,params);
  if(model==='fitq135')fail('FITQ 1.35 bpw 模型运行参数不匹配，请重新选择主模型。');
  return input.engine==='upstream'?normalizeUpstream(input,params):params;
}
export function nativeArgs(p,files,budgets=p) {
  // This MAGI-2 build treats an explicit "auto" as zero. Only pass resolved GiB.
  if(![budgets.vram,budgets.ram].every(n=>Number.isInteger(n)&&n>0)) fail('启动前请先确认显存和内存预算。');
  const a=['render','--offline','--preview','off','--checkpoint',files.index,'--text-encoder',files.encoder,
    '--tokenizer',files.tokenizer,'--turbo-vae',files.turbo,'--size',p.width+'x'+p.height,
    '--frames',String(Math.round(p.fps*p.seconds)),'--fps',String(p.fps),'--seed',String(p.seed),'--steps',String(p.steps),
    '--vram-budget',budgets.vram+'gb','--ram-budget',budgets.ram+'gb','--spark',p.spark?'on':'off',
    '--prompt','@'+files.prompt,'-o',files.output];
  if(p.spark) a.push('--spark-mode',p.sparkMode??'classic','--spark-topk',String(p.topk));
  if(p.audio) a.push('--audio-vae',files.ear,'--audio-latent-stats',files.stats);
  const {lora,loraStrength}=acceleration(p);
  if(lora)a.push('--lora',lora+':'+loraStrength+':branch');
  // RenderSpec normally embeds the command line, including local paths.
  if(lora||p.mode==='r2v')a.push('--metadata','none');
  if(p.hasLastFrame||p.lastFrame)fail('当前模型暂不支持尾帧，请更换模型或移除尾帧。');
  const refs=checkMedia({...p,engine:'compat'},p.mode,p.prompt);
  if(p.mode==='i2v') a.push('--video-vae',files.wan,'--ref',files.image);
  if(p.mode==='r2v'){
    if(!files.wan)fail('参考生成需要 Wan VAE。');
    a.push('--video-vae',files.wan);
    let n=0;
    for(const ref of refs)if(ref.kind==='image')a.push('--r2v-image-'+(++n),ref.path);
    const video=refs.find(r=>r.kind==='video');
    if(video)a.push('--r2v-video',video.path);
    if(p.audioRef){
      if(!files.audioRef||path.extname(files.audioRef)!=='.safetensors')fail('参考音频尚未编码。');
      a.push('--r2v-audio',files.audioRef);
    }
  }
  return a;
}
export function validateVideoProbe(data){
  const stream=data?.streams?.find(s=>s?.codec_type==='video');
  if(!stream||!(stream.width>0&&stream.height>0))fail('参考视频没有可用的视频画面。');
  const raw=stream.duration==null||stream.duration==='N/A'?data.format?.duration:stream.duration;
  const seconds=Number(raw);
  if(!Number.isFinite(seconds)||seconds<=0)fail('无法确认参考视频时长，请换用有时长信息的短片。');
  if(seconds<2||seconds>30)fail('参考视频时长需在 2–30 秒之间，建议使用短片。');
  return seconds;
}
function resolveReference({kind,path:local}){
  // Re-check the resolved location so a junction cannot smuggle in a UNC path.
  let resolved;
  try{resolved=fs.realpathSync.native(local)}
  catch{fail('找不到所选参考素材，请检查路径后重选。')}
  const source=referencePath(kind,resolved);
  let info;
  try{info=fs.statSync(source)}catch{}
  if(!info?.isFile()||!info.size)fail('参考素材必须是可读取的非空本机文件。');
  if(kind==='audio'&&info.size>50*1024**2)fail('参考音频不能超过 50 MiB。');
  return {kind,path:source};
}
// Raw reference audio stays on the host. Only a private per-job EAR latent is
// handed to the native engine, including during a preflight of the same request.
export function audioReferenceTask(root,source,{files,runtime}){
  const cache=path.resolve(root,'cache');
  const worker=path.join(root,'tools','audio_ref.py');
  if(!file(worker))fail('找不到参考音频编码工具，请检查工作台是否完整。');
  const input=resolveReference({kind:'audio',path:source}).path;
  fs.mkdirSync(cache,{recursive:true});
  if(fs.lstatSync(cache).isSymbolicLink()||path.relative(fs.realpathSync.native(cache),cache)!=='')
    fail('缓存目录已重定向，无法安全暂存音频。');
  const dir=fs.mkdtempSync(path.join(cache,'audio-ref-'));
  const output=path.join(dir,'audio.safetensors');
  const args=['-I','-B',worker,'--input',input,'--ear',files.ear,'--stats',files.stats,'--ffmpeg',runtime.ffmpeg,'--output',output];
  let done=false;
  function cleanup(){
    if(done)return;
    if(fs.existsSync(dir)){
      if(fs.lstatSync(dir).isSymbolicLink()||path.relative(fs.realpathSync.native(dir),dir)!=='')
        fail('临时音频目录已变更。');
      try{fs.unlinkSync(output)}catch(e){if(e.code!=='ENOENT')throw e}
      fs.rmdirSync(dir);
    }
    done=true;
    process.off('exit',onExit);
  }
  function onExit(){try{cleanup()}catch{}}
  process.once('exit',onExit);
  return {output,cleanup,async encode(run,j,env){
    await run(j,env,runtime.python,args,true,[input,output,files.ear,files.stats,runtime.ffmpeg].map(path=>({path})));
    const stat=fs.existsSync(output)&&fs.lstatSync(output);
    if(!stat||!stat.isFile()||!stat.size||stat.size>1024**2)fail('参考音频编码结果缺失或不完整。');
  }};
}
function requireReferenceEngine(){
  if(r2vVersion<1)fail('当前引擎暂未启用参考生成，请使用配套的新版工作台。');
}
export function referenceProgress(job,line){
  const p=job.progress;
  if(!p||job.state!=='running'||job.cancelled||!['start','load','encode'].includes(p.phase))return false;
  const prior=p.references;
  if(prior?.rows)return false;
  const source=/^\[magi2\.r2v\] source=([1-9]\d?)\/([1-9]\d?) kind=(image|video) frames=(\d{1,6}) size=(\d{1,6})x(\d{1,6})$/.exec(line);
  if(source){
    const [,i,n,kind,frames,w,h]=source;
    if(+n>maxReferenceImages+1||+i>+n||+i<=(prior?.source||0)||(prior&&+n!==prior.total))return false;
    p.references={...prior,source:+i,total:+n,kind,frames:+frames,width:+w,height:+h};
    p.phase='encode';
    job.stage='正在编码参考素材 '+i+' / '+n+' · '+(kind==='image'?'图片':'视频')+(+w&&+h?' · '+w+' × '+h:'');
    return true;
  }
  const summary=/^\[magi2\.r2v\] images=(0|[1-9]\d?) videos=([01]) rows=([1-9]\d{0,8})$/.exec(line);
  if(!summary)return false;
  const [images,videos,rows]=summary.slice(1).map(Number),total=images+videos;
  if(!total||images>maxReferenceImages||(prior&&prior.total!==total))return false;
  p.references={source:total,total,images,videos,rows};
  p.phase='encode';
  job.stage='参考素材已编码 · '+[images&&images+' 张图片',videos&&videos+' 段视频'].filter(Boolean).join(' · ');
  return true;
}
// MEMORYSTATUSEX has two DWORDs followed by seven 64-bit counters. Read the
// commit headroom without importing torch or inspecting the user's models.
const commitQuery=[
  'import ctypes as c',
  's=(c.c_ulonglong*8)()',
  's[0]=c.sizeof(s)',
  'ok=c.windll.kernel32.GlobalMemoryStatusEx(c.byref(s))',
  'print(min(s[2],s[4]) if ok else 0)'
].join(';');
export async function hostHeadroom(python){
  if(process.platform!=='win32'||!python)return 0;
  return new Promise(resolve=>{
    execFile(python,['-I','-B','-S','-c',commitQuery],
      {windowsHide:true,timeout:2500,maxBuffer:1024,env:{...previewEnv(process.env),CUDA_VISIBLE_DEVICES:'-1'}},
      (err,out)=>resolve(!err&&Number.isFinite(Number(out))?Number(out)/gb:0));
  });
}
const hasPinLimit=env=>Object.keys(env).some(k=>/^TELA_HOST_PIN_LIMIT_MB$/i.test(k));
// Only select a high-memory tier with room for the rest of the render.
export function cacheTier(free,total,headroom,env){
  if(![free,total,headroom].every(Number.isFinite)||total<120)return null;
  if(hasPinLimit(env))return null;
  const available=Math.min(free,headroom);
  if(available>=100)return {ram:80,pin:48};
  if(available>=92)return {ram:72,pin:40};
  return null;
}
function activity(gpu,queue){
  if(queue>0) return {reason:'ComfyUI 有任务正在运行或排队。本次未启动，也不会自动重试。'};
  if(queue!==null && queue!==0) return {reason:'无法确认 ComfyUI 队列状态，暂缓启动。'};
  if(!gpu?.available || !Number.isFinite(gpu.utilization)||gpu.utilization<0)
    return {reason:gpu?.error||'无法确认显卡状态，暂缓启动。'};
  if(gpu.utilization>=25)return {reason:'显卡正在使用，请等当前任务结束后再试。'};
  return null;
}
const retryKey='TELA_MAGI2_AUTO_RETRY';
const studioPinCap='TELA_STUDIO_PIN_CAP_MIB';
const videoBudget=globalThis.magiBudgetPlan;
function reserveLabel(b){
  return b?.reserveMiB?' · 目标预留 '+b.reserveMiB+' MiB':'';
}
export function resourcePlan(gpu,free,queue,p=auto,host=null,check=false) {
  const busy=activity(gpu,queue);
  if(busy)return busy;
  if(!check){
    const problem=gpuIssue(gpu);
    if(problem)return {reason:problem};
    if(!Number.isFinite(gpu.freeMB)||!Number.isFinite(free))return {reason:'无法确认可用显存和内存，暂缓启动。'};
  }
  // A dry run only parses the numeric options, with CUDA hidden. Its budget
  // does not reserve resources and never authorizes the next live render.
  const video=Number.isFinite(gpu.freeMB)?gpu.freeMB/1024:0;
  if(!Number.isFinite(free))free=0;
  const limits={vram:Math.floor(video),ram:Math.floor(free)};
  if(p.engine==='upstream'||p.engine==='fitq'){
    for(const key of ['vram','ram']){
      const amount=budget(p[key]);
      if(!check&&(limits[key]<1||(amount!=='auto'&&amount>limits[key])))
        return {reason:(key==='vram'?'显存':'内存')+'可用量不足，请释放资源或降低手动预算。'};
    }
    const budgets={vram:p.vram,ram:p.ram};
    if(!check&&p.engine==='upstream'&&p.vram==='auto'){
      const planned=videoBudget(gpu,p);
      if(planned.vram<1)return {reason:planned.autoIssue};
      // The upstream planner subtracts this reserve after encoding. Passing
      // the already reduced GiB figure here would charge it a second time.
      budgets.reserveMiB=planned.reserveMiB;
      const tier=p.ram==='auto'&&host?cacheTier(free,host.total,host.headroom,host.env):null;
      if(tier)budgets.pin=tier.pin;
    }
    if(!check&&p.engine==='fitq'){
      const available=videoBudget(gpu,p).vram;
      if(available<1)return {reason:'预留桌面空间后，显存不足以启动文本编码器。'};
      Object.defineProperty(budgets,'encodeMiB',{value:1024*Math.min(available,p.vram==='auto'?available:p.vram)});
    }
    return {reason:'',budgets,limits};
  }
  const automatic=p.vram==='auto';
  const videoPlan=automatic&&Number.isFinite(gpu.freeMB)?videoBudget(gpu,check?{}:p):null;
  const vram=!automatic?p.vram:check?Math.max(1,videoPlan?.vram||0):videoPlan.vram;
  const tier=!check&&p.ram==='auto'&&host?cacheTier(free,host.total,host.headroom,host.env):null;
  const normal=Math.max(1,Math.floor(Math.min(free*2/3,Math.max(free/3,free-14))));
  const ram=p.ram==='auto'?Math.max(normal,tier?.ram||0):p.ram;
  if(!check&&automatic&&vram<1&&limits.ram>=1&&limits.vram>=1){
    const reason='目标预留 '+videoPlan.reserveMiB+' MiB 后可用显存不足 1 GiB，请先释放显存。';
    // This is Auto-specific. The UI must still allow a valid manual budget.
    return {reason,autoIssue:reason,budgets:{...videoPlan,ram,...(tier?{pin:tier.pin}:{})},limits};
  }
  if(!check&&automatic&&vram<1)return {reason:limits.vram<1?'空闲显存不足 1 GiB，无法安排最小预算。':'可用内存不足 1 GiB，无法安排最小预算。'};
  if(![ram,vram].every(n=>Number.isSafeInteger(n)&&n>0))return {reason:'请填写正整数 GiB，或选择自动预算。'};
  if(!check&&vram>limits.vram)return {reason:limits.vram<1?'空闲显存不足 1 GiB，无法安排最小预算。':'显存预算超过当前可用量，请调低至 '+limits.vram+' GiB 以内。'};
  if(!check&&ram>limits.ram)return {reason:limits.ram<1?'可用内存不足 1 GiB，无法安排最小预算。':'内存预算超过当前可用量，请调低至 '+limits.ram+' GiB 以内。'};
  return {reason:'',budgets:{vram,ram,...(automatic&&!check?{reserveMiB:videoPlan.reserveMiB}:{}),...(tier?{pin:tier.pin}:{})},limits};
}
const refinerVram='TELA_REFINER_VRAM_GIB',refinerReserve='TELA_REFINER_RESERVE_MIB';
function setDevice(env,uuid){
  if(!uuid)return;
  // Windows environment keys are case-insensitive, Node's JS object is not.
  for(const key of Object.keys(env))if(key.toUpperCase()==='CUDA_VISIBLE_DEVICES')delete env[key];
  env.CUDA_VISIBLE_DEVICES=uuid;
}
export function refinerEnv(env,budgets,check=false){
  const child=previewEnv(env);
  for(const key of Object.keys(child)){
    if([jobKey,retryKey,studioPinCap,expertChunkKey,prefetchKey,refinerVram,refinerReserve,'TELA_STUDIO_PROGRESS'].includes(key.toUpperCase()))delete child[key];
  }
  setDevice(child,check?'-1':budgets?.deviceUUID);
  if(!check){
    if(!Number.isSafeInteger(budgets?.vram)||budgets.vram<1)fail('请先确认精修显存预算。');
    // Worker uses this to reduce tile sizes. It is not a memory allocation cap.
    child[refinerVram]=String(budgets.vram);
    if(budgets.reserveMiB)child[refinerReserve]=String(budgets.reserveMiB);
  }
  return child;
}
export function renderEnv(env,budgets,previewStep=0,engine='compat',expertChunk=0,prefetchSlots='auto'){
  const childEnv={...previewEnv(env,previewStep),TELA_STUDIO_PROGRESS:'1'};
  for(const k of Object.keys(childEnv))if([jobKey,retryKey,studioPinCap,expertChunkKey,prefetchKey,refinerVram,refinerReserve].includes(k.toUpperCase()))delete childEnv[k];
  if(expertRows(expertChunk,engine))childEnv[expertChunkKey]=String(expertChunk);
  const slots=prefetchSetting(prefetchSlots,engine);
  if(engine==='upstream')childEnv[prefetchKey]=String(slots);
  setDevice(childEnv,budgets.deviceUUID);
  if(Number.isSafeInteger(budgets.reserveMiB)&&budgets.reserveMiB>0)childEnv[autoReserveKey]=String(budgets.reserveMiB);
  if(budgets.streaming&&budgets.reserveMiB)childEnv[retryKey]='1';
  // An explicit host override bypasses Windows commit and DXGI limits in
  // upstream. Its Studio cap can only reduce the native Tier-1 allowance.
  if(budgets.pin&&!hasPinLimit(childEnv))
    childEnv[engine==='upstream'?studioPinCap:'TELA_HOST_PIN_LIMIT_MB']=String(budgets.pin*1024);
  return childEnv;
}
const vramPhases=Object.freeze({
  encoded:'文字和素材编码完成',workspace:'计算工作区已预分配',
  mapped:'主模型显存已映射',uploaded:'权重已上传',
  pinned:'锁页缓存已建立',ready:'准备采样',
  reuse:'复用已注册的锁页缓存',pinlimit:'新增锁页内存受限，剩余权重分批读取',
  trim:'回退部分缓存',retry:'降低权重预算重试'
});
const cacheActions=Object.freeze({
  hold:'显存小幅波动，保留缓存',
  rebalance:'将按显存缺口重新分配权重预算'
});
// Reservation is a plan. Only the uploader reports the active disk buffers.
export function prefetchSummary(line,j){
  if(line.startsWith('[magi2.readahead]')){
    const m=/^\[magi2\.readahead\] requested=(auto|[2468]) reserved_slots=([0-8]) pin_budget_mib=(\d{1,12}) slot_bytes=(\d{1,15}) disk_pieces=(\d{1,12})$/.exec(line);
    if(!m)return '';
    const plan='磁盘预读 · '+(m[1]==='auto'?'自动':'请求 '+m[1]+' 个')+' · 计划预留 '+m[2]+' 个 · 单个 '+Math.ceil(Number(m[4])/1048576)+' MiB';
    if(j.prefetchPlan===plan)return '';
    j.prefetchPlan=plan;
    return plan;
  }
  if(!line.startsWith('[lab.buffers]'))return null;
  const m=/^\[lab\.buffers\] disk_slots=([0-8]) disk_pinned=([01]) disk_pin_bytes=(\d{1,15})(?: |$)/.exec(line);
  if(!m)return '';
  j.effectivePrefetchSlots=Number(m[1]);
  j.prefetchPinned=m[2]==='1';
  j.prefetchPinMiB=Math.round(Number(m[3])/1048576);
  const report='磁盘预读 · 实际 '+m[1]+' 个 · '+(j.prefetchPinned?'锁页系统内存 '+j.prefetchPinMiB+' MiB':j.effectivePrefetchSlots?'普通系统内存':'未启用');
  if(j.prefetchReport===report)return '';
  j.prefetchReport=report;
  return report;
}
// Only format window and cue numbers. Never expose the native log prefix or prompt text.
function cueSummary(line){
  if(/\bcue-owners mode=shared$/.test(line))return '自动分窗 · 各窗共用整段提示词';
  const m=/\bcue-owners mode=(timed|ordered) window=(\d{1,4})\/(\d{1,4}) start_ms=(\d{1,6}) end_ms=(\d{1,6}) first=(\d{1,4}) last=(\d{1,4})$/.exec(line);
  if(!m)return '';
  const [index,total,start,end,first,last]=m.slice(2).map(Number);
  if(total<2||total>1024||index<1||index>total||end<=start||first>last||(!first&&last))return '';
  const cues=first?'第 '+first+(first===last?'':'–'+last)+' 段':'仅延续前窗';
  return (m[1]==='timed'?'按时间':'按顺序')+' · 第 '+index+'/'+total+' 窗 · '+start/1000+'–'+end/1000+' 秒 · '+cues;
}
function cacheSummary(line){
  const limits=/^\[magi2\.cache\] target_mib=(\d{1,20}) trigger_mib=(\d{1,20}) floor_mib=(\d{1,20})$/.exec(line);
  if(limits)return '显存预留目标 '+limits[1]+' MiB · 缓存回退触发线 '+limits[2]+' MiB · 安全底线 '+limits[3]+' MiB';
  const action=/^\[magi2\.cache\] action=([a-z]+) free_mib=(\d{1,20}) released_mib=(\d{1,20}) gain_mib=(\d{1,20})$/.exec(line);
  if(!action||!Object.hasOwn(cacheActions,action[1]))return;
  const [,name,free]=action;
  return cacheActions[name]+' · 空闲显存 '+free+' MiB';
}
// Only expose known phase names and integer MiB counters. A retry is a
// diagnostic step, not an allocation error or a sampling progress event.
function vramSummary(line,automatic,upstream){
  const text=/^\[magi2\.vram\] phase=text encoder_mib=(\d{1,8}) remaining_mib=(\d{1,8}) before_mib=(\d{1,8}) free_mib=(\d{1,8})$/.exec(line);
  if(text)return 'Text Encoder · 权重和工作区 '+text[1]+' → '+text[2]+' MiB · 空闲显存 '+text[3]+' → '+text[4]+' MiB';
  const sample=/^\[magi2\.vram\] phase=([a-z]+) free_mib=(\d{1,8}) weights_mib=(\d{1,8}) pinned_mib=(\d{1,8})$/.exec(line);
  if(sample&&Object.hasOwn(vramPhases,sample[1])){
    const [,phase,free,weights,pinned]=sample;
    const label=upstream&&phase==='retry'?'调整计算分块或权重缓存':vramPhases[phase];
    return label+' · 空闲显存 '+free+' MiB · 显存权重 '+weights+' MiB · 锁页内存 '+pinned+' MiB';
  }
  const info=/^\[magi2\.auto\] reserve_mib=(\d{1,8}) free_mib=(\d{1,8}) workspace_mib=(\d{1,8}) weight_budget_mib=(\d{1,8})$/.exec(line);
  if(info){
    const [,reserve,free,workspace,weightBudget]=info;
    return (automatic?'自动':'手动')+' · 空闲显存 '+free+' MiB · 计算工作区 '+workspace+
      ' MiB · 目标预留 '+reserve+' MiB · '+(automatic?'权重预算 ':'权重上限 ')+weightBudget+' MiB';
  }
}
// Keep the engine line verbatim (after path redaction) and add a short
// explanation. A recoverable CUDA allocation must not turn success into failure.
export function memoryDiagnostic(line,upstream=false){
  const text=line.trim();
  if(upstream&&/\b(?:cudaHostAlloc|cudaMallocHost|cudaHostRegister|cuMemHostAlloc|cuMemHostRegister)\b/i.test(text)&&
     /out of memory|allocation failed|memory allocation error|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY/i.test(text))
    return {priority:2,message:'系统锁页内存分配失败。请先释放内存或调低内存预算。'};
  if(upstream){
    const plan=/\bmagi2: workspace requires (\d{1,6}\.\d{2}) GiB VRAM but only (\d{1,6}\.\d{2}) GiB is usable\b/.exec(text);
    if(plan){
      const frames=Number(/; pass --window-frames (\d{1,6})\b/.exec(text)?.[1]);
      const advice=frames>=33&&frames%4===1
        ?'请改用自动分窗，或将每窗帧数设为 '+frames+' 帧。'
        :'请降低分辨率、缩短视频或释放显存后重试。';
      return {priority:2,message:'采样工作区需要 '+plan[1]+' GiB 显存，当前可用 '+plan[2]+' GiB。'+advice};
    }
  }
  const reserved=/magi2: sampling VRAM insufficient, need (\d+) MiB more, free (\d+) MiB after display reserve/i.exec(text);
  if(reserved)return {priority:2,message:'扣除显示和预览余量后可用 '+reserved[2]+' MiB，采样还差 '+reserved[1]+' MiB。请关闭动态预览、缩短视频、降低分辨率或减少参考素材。'};
  const sampling=/magi2: sampling VRAM insufficient, need (\d+) MiB more, free (\d+) MiB/i.exec(text);
  if(sampling)return {priority:2,message:'采样时显存不足，空闲 '+sampling[2]+' MiB，还差 '+sampling[1]+' MiB。请调低显存预算给计算留空间，或缩短视频、降低分辨率。'};
  const decode=/magi2: decode VRAM insufficient, need (\d+) MiB, available (\d+) MiB/i.exec(text);
  if(decode)return {priority:2,message:'解码时显存不足，需要 '+decode[1]+' MiB，可用 '+decode[2]+' MiB。请降低分辨率或缩短视频后重试。'};
  if(/magi2: reference VRAM insufficient/i.test(text))return {priority:2,message:'已尝试缩小参考编码分块，当前空闲显存仍然不足。请先释放其他程序占用的显存。'};
  if(/magi2: sampling VRAM insufficient during weight placement\b/i.test(text))
    return {priority:1,message:'主模型权重分批读取后仍低于显存安全线，请先释放其他程序占用的显存。'};
  if(/magi2: sampling VRAM insufficient (?:for|during)/i.test(text))return {priority:2,message:'已尝试减小采样分块和权重缓存，当前显存仍无法分配计算空间。请先释放显存或缩短片段。'};
  const tile=/^\[magi2\.decode\] tile_px=(\d+)\b/.exec(text);
  if(tile&&Number(tile[1])>0)return {priority:0,message:'视频解码使用 '+tile[1]+' 像素分块，降低显存峰值。'};
  if(/(?:^|\s)GPU \d+(?: \([^\r\n]*\))? out of memory\b|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|cuda[^\r\n]{0,250}(?:out of memory|allocation failed|memory allocation error)|out of memory[^\r\n]{0,100}cuda|CUBLAS_STATUS_ALLOC_FAILED/i.test(text))
    return {priority:1,message:'显卡分配内存失败。请调低显存预算，或用 352p、1 秒、12.5 fps 试跑。'};
  return null;
}
async function queueSize(){
  try{
    const r=await fetch('http://127.0.0.1:8188/prompt',{signal:AbortSignal.timeout(1800),redirect:'error'});
    const n=(await r.json()).exec_info?.queue_remaining;
    return r.ok&&Number.isInteger(n)&&n>=0?n:-1;
  }catch(e){return e.cause?.code==='ECONNREFUSED'?null:-1}
}
export function createStudio({root,config,gpuStatus,occupied=()=>false,log,outputs}) {
  const join=(...a)=>path.join(root,...a);
  const native=join('bin','tela.exe'), checker=join('bin','tela-check.exe');
  const nextNative=join('bin','tela-next.exe');
  const acceptsExpertRows=nativeSupport(expertChunkKey);
  const acceptsPrefetch=nativeSupport(prefetchKey);
  function requirePrefetch(exe,slots){
    if(slots&&slots!=='auto'&&(exe!==nextNative||!acceptsPrefetch(exe)))
      fail('当前引擎不支持手动磁盘预读，请选择自动。');
  }
  function requireExpertRows(exe){
    if(!acceptsExpertRows(exe))fail('当前引擎不支持手动专家分块，请更新引擎或选择自动。');
  }
  const checkpoints=checkpointStore(root);
  function resume(body){
    if(busy()||occupied())fail('正在执行任务，请稍后清理断点。');
    if(body?.action!=='discard')fail('未知的断点操作。');
    return checkpoints.discard(body.id);
  }
  const paths=library(root,config);
  const preview=previewSession();
  const maps={ear:join('cache','ear.tmap'),wan:join('cache','wan.tmap')};
  let job=null,proc=null,probing,receiving=null;
  function processEnv({runtime,files},destination){
    const env={...previewEnv(process.env),TELA_STUDIO_EAR:files.ear,TELA_STUDIO_WAN:files.wan,
      TELA_MODELS:join('models'),TELA_CACHE:join('cache'),TELA_OUTPUT_DIR:destination.dir,
      TELA_OFFLINE:'1',TELA_PRELOAD_CODECS:'0',TELA_FFMPEG:runtime.ffmpeg,TELA_FFPROBE:runtime.ffprobe,
      HF_HUB_OFFLINE:'1',NO_COLOR:'1',CUDA_CACHE_PATH:join('cache','cuda'),TEMP:join('cache'),TMP:join('cache')};
    // Windows resolves environment keys without regard to case.
    for(const k of Object.keys(env))if(['PATH',expertChunkKey,prefetchKey].includes(k.toUpperCase()))delete env[k];
    env.PATH=[...runtime.binDirs,process.env.PATH].filter(Boolean).join(path.delimiter);
    return env;
  }
  async function managePaths(input,signal){
    if(busy()||occupied())fail('有任务正在运行，完成后再更改模型目录。');
    if(input.action==='view')return paths.view();
    if(input.action==='pick')return pickLocal(input,signal);
    if(input.action==='scanRefiner'||input.action==='saveRefiner')
      return paths.refinerFolders(input.prefs?.roots,input.action==='saveRefiner');
    if(input.action==='scan')return paths.preview(input.prefs||{});
    if(input.action==='save')return paths.save(input.prefs||{});
    fail('未知的路径操作');
  }
  async function manageRefs(input,signal){
    if(busy()||occupied())fail('有任务正在运行，完成后再选择参考素材。');
    requireReferenceEngine();
    if(input?.action==='probe'){
      const ref=resolveReference({kind:input.kind,path:referencePath(input.kind,input.path)});
      return probeReference(paths.snapshot().runtime,ref,{signal});
    }
    if(input?.action!=='pick')fail('未知的参考素材操作');
    return pickReference(input.kind,input.multiple,signal,input.lang);
  }
  // A child may emit 'error' before its 'close' event. Keep ownership of
  // the GPU slot until the process has actually released its resources.
  function busy(){return !!receiving||!!proc||job?.state==='running'}
  const hostInfo=headroom=>({total:os.totalmem()/gb,headroom,env:process.env});
  async function status(force=false){
    if(!probing) probing=Promise.all([gpuStatus(),queueSize()]).finally(()=>{probing=null});
    const [gpu,queue]=await probing;
    const free=os.freemem()/gb;
    const plan=resourcePlan(gpu,free,queue,auto,hostInfo(free));
    const animated=resourcePlan(gpu,free,queue,{...auto,previewStep:1},hostInfo(free));
    const snapshot=paths.snapshot(force&&!busy());
    return {...snapshot.info,dualDisk:dualStatus(root,snapshot.files,force),upstream:{...upstreamInfo(file(nextNative)),sources:checkpoints.list()},fitq:fitqInfo(root,snapshot.runtime),rtx:rtxInfo(root,snapshot.runtime,gpu),refinerVersion:1,refinerFoldersVersion:1,refiner:{...findRefiner(root,config,snapshot).info,trainedSizes,sources:sources(root,outputs?.target?.())},
      native:file(native),checker:file(checker),free,gpu,queue,job,vovr:vovrInfo(root,gpu),progressVersion:1,cacheVersion:1,sparkVersion:1,r2vVersion,audioRefVersion,refResizeLimits,multiAudioVersion:file(nextNative)?1:0,loraVersion,dropVersion:1,pickerVersion:1,
      endFrameVersion:file(nextNative)?1:0,maxReferenceImages:file(nextNative)?maxReferenceImages:compatImageLimit,
      prefetchVersion:acceptsPrefetch(nextNative)?1:0,
      expertChunkVersion:1,expertChunkEngines:{upstream:acceptsExpertRows(nextNative),compat:acceptsExpertRows(native)},
      maxSeconds,previewVersion:1,output:outputs?.view(),guard:plan.autoIssue?'':plan.reason,autoBudget:plan.budgets,limits:plan.limits,
      autoIssue:plan.autoIssue,previewBudget:animated.budgets,previewIssue:animated.autoIssue,
      budgetVersion:4,reserveVersion:1,refinerBudgetVersion:1,gpuIssue:gpu?.available?gpuIssue(gpu):'未检测到可用显卡',checkGuard:activity(gpu,queue)?.reason||''};
  }
  async function guard(p,check=false,worker=false) {
    const before=os.freemem()/gb;
    const allowTier=!p.engine||p.engine==='compat'||(p.engine==='upstream'&&p.vram==='auto');
    const headroom=allowTier&&!worker&&!check&&p.ram==='auto'&&cacheTier(before,os.totalmem()/gb,before,process.env)
      ?await hostHeadroom(paths.snapshot().runtime.python):0;
    const [gpu,q]=await Promise.all([gpuStatus(),queueSize()]);
    const plan=resourcePlan(gpu,os.freemem()/gb,q,p,hostInfo(headroom),check);
    if(plan.reason) fail(plan.reason);
    if(!check&&gpu.deviceUUID)Object.defineProperty(plan.budgets,'deviceUUID',{value:gpu.deviceUUID});
    return plan.budgets;
  }
  const append=(j,line)=>{
    const text=line.replace(/\x1b\[[\d;?]*[a-zA-Z]/g,'').trim().slice(-600);
    if(!text) return;
    j.lines.push(text);
    if(j.lines.length>65) j.lines.shift();
    log('magi2',text);
  };
  function probeVideo(j,env,exe,source){
    if(j.cancelled)fail('已取消');
    const args=['-v','error','-protocol_whitelist','file','-select_streams','V:0',
      '-show_entries','stream=codec_type,width,height,duration:format=duration','-of','json','-i',source];
    return new Promise((resolve,reject)=>{
      const child=execFile(exe,args,{cwd:root,env:{...env,CUDA_VISIBLE_DEVICES:'-1'},windowsHide:true,
        timeout:15000,maxBuffer:65536,encoding:'utf8'},(err,out)=>{
        if(proc===child)proc=null;
        if(j.cancelled)return reject(Error('本次操作已取消'));
        if(err)return reject(Error('FFprobe 未能读取参考视频，请检查视频格式或换用短片。'));
        let data;
        try{data=JSON.parse(out)}catch{return reject(Error('FFprobe 未返回有效的视频信息。'))}
        try{
          const duration=validateVideoProbe(data),{width,height}=data.streams.find(s=>s.codec_type==='video');
          resolve({duration,width,height});
        }catch(e){reject(e)}
      });
      proc=child;
    });
  }
  function run(j,env,exe,args,cpu=false,refs=[],task=null){
    if(j.cancelled) fail('已取消');
    return new Promise((resolve,reject)=>{
      const isNative=exe===native||exe===nextNative;
      const fitq=args.includes(join('tools','fitq','worker.py'));
      const live=!cpu&&isNative;
      const worker=exe!==native&&args.includes(join('tools','refine','worker.py'));
      if(live&&j.expertChunk)requireExpertRows(exe);
      if(live&&exe===nextNative){
        requirePrefetch(exe,j.prefetchSlots);
        for(const key of ['prefetchPlan','prefetchReport','effectivePrefetchSlots','prefetchPinned','prefetchPinMiB'])delete j[key];
      }
      const childEnv=live?renderEnv(env,j.budgets,j.previewStep,j.engine,j.expertChunk,j.prefetchSlots):worker?refinerEnv(env,j.budgets,cpu):{...env,CUDA_VISIBLE_DEVICES:'-1',
        ...(isNative?{TELA_STUDIO_PROGRESS:'1'}:{})};
      if(exe===nextNative)childEnv.TELA_STUDIO_VIDEO_ONLY='1';
      delete childEnv.TELA_STUDIO_TIMED_BEATS;
      if(live&&exe===nextNative&&j.benchmark?.windowJoin)childEnv.TELA_STUDIO_TIMED_BEATS='1';
      if(fitq){
        if(!cpu)setDevice(childEnv,j.budgets.deviceUUID||env.CUDA_VISIBLE_DEVICES);
        if(!cpu&&!j.budgets.deviceUUID&&env.CUDA_VISIBLE_DEVICES===undefined)delete childEnv.CUDA_VISIBLE_DEVICES;
        Object.assign(childEnv,{TMPDIR:join('cache'),XDG_CACHE_HOME:join('cache','fitq'),TORCH_HOME:join('cache','fitq','torch'),
          TORCH_EXTENSIONS_DIR:join('cache','fitq','extensions'),TRITON_CACHE_DIR:join('cache','fitq','triton'),
          COMFYUI_FITQ_DIR:join('tools','fitq','vendor'),FITQ_CACHE_DIR:join('cache','fitq')});
      }
      if(cpu){
        setDevice(childEnv,'-1');
        for(const k of Object.keys(childEnv))if([autoReserveKey,retryKey,studioPinCap].includes(k.toUpperCase()))delete childEnv[k];
      }
      if(live&&task)childEnv[jobKey]=task.id;
      const disk=setDual(childEnv,root,j,live||(fitq&&!cpu),args);
      if(disk)append(j,disk.ready?'已核对 '+disk.count+' 个缓存文件 · '+disk.primary+' 盘 + '+disk.drive+' 盘 · 缓存占比 1/'+disk.cycle:'单盘读取 · '+disk.reason);
      const child=spawn(exe,args,{env:childEnv,cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
      proc=child;
      // Dry runs may echo CLI options in JSON. Keep reference paths out of
      // the job snapshot and the persistent studio log.
      const pathsToHide=refs.map(r=>r.path);
      if(worker)for(const key of ['--model','--turbo','--source','--input','--output','--ffmpeg'])
        if(args.includes(key))pathsToHide.push(args[args.indexOf(key)+1]);
      if(worker&&args.includes('--lora'))pathsToHide.push(args[args.indexOf('--lora')+1]);
      else if(args.includes('--lora'))pathsToHide.push(args[args.indexOf('--lora')+1].split(/:[^:]+:branch$/)[0]);
      const privatePaths=pathsToHide.flatMap(p=>[p,p.replaceAll('\\','/'),JSON.stringify(p).slice(1,-1)]);
      const b=j.benchmark;
      const autoCues=live&&exe===nextNative&&b?.window==='auto'&&b.mode==='t2v'&&b.sampler==='euler'&&b.windowJoin==='joint';
      if(autoCues)delete j.cueReports;
      let allocation=null,upstreamBlocked=false;
      const receive=(line,stderr)=>{
        for(const local of privatePaths)line=line.replaceAll(local,'[本机参考素材]');
        if(/\bcue-owners\b/.test(line)){
          const message=autoCues&&stderr&&cueSummary(line);
          if(message){
            const reports=j.cueReports??=[];
            if(reports.length<1024&&!reports.includes(message)){reports.push(message);append(j,message)}
          }
          return;
        }
        if(stderr&&disk?.ready&&line.startsWith('[magi2.dual]')){
          const message=dualLine(line,j);
          if(message!==null){log('magi2',line);if(message)append(j,message);return}
        }
        if(live&&stderr&&exe===nextNative){
          const message=prefetchSummary(line,j);
          if(message!==null){log('magi2',line);if(message)append(j,message);return}
        }
        // Cache telemetry is neither an error nor a recovery signal. Consume
        // malformed lines too, before the generic retry and logging paths.
        if(/\[magi2\.cache\b/i.test(line)){
          const summary=live&&stderr&&cacheSummary(line);
          if(summary){
            log('magi2',line);
            append(j,summary);
          }
          return;
        }
        if(live&&stderr){
          // A recovered allocation warning must not turn a later disk,
          // codec or input error into a request to rerun the generator.
          const ioError=/no space left|disk (?:is )?full|error writing|permission denied|access denied|invalid (?:input|model|file)|cannot (?:write|open)|failed to (?:write|open)|ffmpeg.*(?:failed|error)|磁盘空间不足|拒绝访问/i.test(line);
          if(allocation&&(ioError||/^(?:@TELA_(?:PROGRESS|WINDOW) |\[magi2\.(?:decode|encode|memory|vram|chunks|spark|r2v|auto)\])/.test(line)))allocation=null;
          // Attention timing and decode notices can precede progress events.
          // A prior validation or I/O error also rules out a safe replay.
          if(exe===nextNative&&(ioError||/^\s*(?:@TELA_WINDOW |@TELA_PROGRESS (?:layer|step|decode|save) |\[magi2\.(?:attn|spark)\] step=[1-9]|\[magi2\.decode\])/.test(line)||
             /\b(?:invalid|unsupported|malformed|corrupt|truncated)\b/i.test(line)))upstreamBlocked=true;
          const autoJoin=/\bbalanced frames=(\d+) overlap=(\d+) previous=(\d+) windows=(\d+)$/.exec(line);
          if(autoJoin&&j.benchmark?.windowJoin){
            j.autoJoin={frames:Number(autoJoin[1]),overlap:Number(autoJoin[2]),previous:Number(autoJoin[3]),windows:Number(autoJoin[4])};
            append(j,`自动分窗 · ${autoJoin[3]} 帧调整为 ${autoJoin[1]} 帧 · 重叠设置 ${autoJoin[2]} 帧 · ${autoJoin[4]} 窗`);
            return;
          }
          const timer=/\btimed-script cues=(\d+) windows=(\d+)$/.exec(line);
          const joinInfo=/\bwindows=(\d+) prompts=(\d+) sequential=(\d+) joint=(\d+)$/.exec(line);
          if(timer&&j.benchmark?.windowJoin){
            j.timedCues=Number(timer[1]);
            append(j,'时间提示词 · '+timer[1]+' 段动作分配至 '+timer[2]+' 窗');
            return;
          }
          if(joinInfo&&j.benchmark?.windowJoin){
            j.joinPlan={windows:Number(joinInfo[1]),prompts:Number(joinInfo[2]),sequential:Number(joinInfo[3]),joint:Number(joinInfo[4])};
          }
          const parts=/^\[magi2\.chunks\] tokens=(\d+) experts=(\d+) rows=(\d+)$/.exec(line);
          if(parts){
            append(j,'采样共 '+parts[3]+' 行 · 计算分块 '+parts[1]+' 行 · 专家分块 '+parts[2]+' 行');
            j.effectiveExpertChunk=Number(parts[2]);
            if(j.expertChunk&&j.expertChunk!==j.effectiveExpertChunk)
              append(j,'专家分块 · 请求 '+j.expertChunk+' 行，实际 '+j.effectiveExpertChunk+' 行（受显存或任务规模限制）');
            return;
          }
          const batch=/^\[magi2\.decode\] batch_frames=(\d+) total_frames=(\d+)$/.exec(line);
          if(batch){append(j,'视频解码 · 每批最多 '+batch[1]+' 帧 · 共 '+batch[2]+' 帧');return}
          const enc=/^\[magi2\.encode\] tile_px=(\d+)$/.exec(line);
          if(enc){append(j,'参考素材编码 · '+enc[1]+' 像素分块');return}
          if(line==='[magi2] Text Encoder switched to layer streaming'){append(j,'Text Encoder 已改为逐层读取');return}
        }
        if(/^\s*\[magi2\.(?:vram|auto)\]/.test(line)){
          if(live&&stderr){
            const summary=vramSummary(line.trim(),!!j.budgets.reserveMiB,exe===nextNative);
            if(summary){
              // Keep raw counters in the engine log without using two slots
              // for every phase in the Studio's bounded list of messages.
              log('magi2',line.trim());
              append(j,summary);
            }
          }
          return;
        }
        if(fitq)fitqProgress(j,line);
        if(live&&exe===nextNative){
          const att=/^\[magi2\.attn\] step=(\d+)\/(\d+) dense=(\d+) fp8=(\d+) int8=(\d+) fp4=(\d+) ms=(\d+)$/.exec(line.trim());
          if(att){
            append(j,'第 '+att[1]+'/'+att[2]+' 步 · 稠密 '+att[3]+' · Spark FP8 '+att[4]+' / INT8 '+att[5]+' / FP4 '+att[6]+' · '+(Number(att[7])/1000).toFixed(1)+' 秒');
            return;
          }
        }
        if(worker&&!cpu&&(memoryDiagnostic(line)||/显存不足|CUDA.*内存不足/i.test(line))){
          allocation={priority:1,message:'精修显存不足。请尝试 INT8、较低的显存预算或更短的原片。'};
        }
        if(worker&&line.startsWith('[refiner] ')&&!j.cancelled){
          j.stage=line.slice(10).trim();
          if(!/^(精修 \d+ \/ 30 层|解码 \d+ \/ \d+ 帧)$/.test(j.stage)||/精修 (1|10|20|30) /.test(j.stage))append(j,line);
          return;
        }
        const match=/^\[magi2\.lora\] matched=(\d+) skipped=(\d+)$/.exec(line.trim());
        if(match){append(j,'LoRA 已匹配 '+match[1]+' 个分支，跳过 '+match[2]+' 个张量');return}
        if(live&&refs.length&&referenceProgress(j,line)){
          append(j,line);return;
        }
        if(live&&stderr&&progressEvent(j,line))return;
        append(j,line);
        const note=live&&stderr&&memoryDiagnostic(line,exe===nextNative);
        if(note&&(!note.priority||!allocation||note.priority>=allocation.priority)){
          if(note.message!==allocation?.message&&(!note.priority||!j.budgets.reserveMiB))append(j,note.message);
          if(note.priority>0)allocation=note;
        }
      };
      readLines(child.stdout,line=>receive(line,false));
      readLines(child.stderr,line=>receive(line,true),live&&j.previewStep?head=>preview.begin(j,head):undefined);
      child.once('error',reject);
      child.once('close',code=>{
        if(proc===child)proc=null;
        if(!j.cancelled&&code===0&&disk?.ready&&!j.diskIO?.secondary)append(j,'本次没有从缓存盘读取权重');
        if(j.cancelled) reject(new Error('本次操作已取消'));
        else if(code!==0) {
          const error=(code>>>0)===0xc0000135?'缺少运行库依赖。请检查 CUDA 12 DLL 和 Microsoft VC++ 运行库。':fitq?'FITQ 运行失败，请展开运行日志。':worker?'精修未完成，请展开运行日志查看原因。':path.basename(exe)+' 退出码 '+code+'，请查看日志';
          if(allocation)append(j,error);
          const failure=new Error(allocation?.message||error);
          // Only a confirmed allocation failure or exhausted placement on live stderr can
          // trigger recovery. Never react to a tile notice or a successful exit.
          // The upstream CLI returns 1 for caught errors. A signal, Windows
          // exception or forced process exit must never restart the job.
          const ordinaryExit=exe===nextNative?code===1:code!==null&&code!==0;
          failure.retryVram=live&&!upstreamBlocked&&ordinaryExit&&allocation?.priority===1;
          reject(failure);
        }
        else resolve();
      });
    });
  }
  async function finishRtx(j,snapshot,destination,selected){
    const runtime=snapshot.runtime;
    const sourceUrl=j.url;
    preview.clear(j);
    j.previewStep=0;
    const guardRtx=async env=>{
      // Release the generator before initializing NVIDIA VFX. Utilization
      // sometimes covers its last second, so allow the counter to settle.
      for(let i=0;i<4;i++){
        if(j.cancelled)fail('补帧已取消。');
        const [gpu,q]=await Promise.all([gpuStatus(),queueSize()]);
        const info=rtxInfo(root,runtime,gpu);
        if(!info.ready)fail(info.reason);
        if(occupied())fail('已有任务运行中，请等它结束。');
        const problem=activity(gpu,q);
        if(problem){
          if(j.kind!=='rtx'&&i<3&&gpu.utilization>=25&&(q===null||q===0)){
            await new Promise(r=>setTimeout(r,700));continue;
          }
          fail(problem.reason);
        }
        if(!(gpu.freeMB>=2048))fail('可用显存不足 2 GiB，请稍后再补帧。');
        const child={...previewEnv(env),PYTHONDONTWRITEBYTECODE:'1',TMPDIR:join('cache')};
        setDevice(child,gpu.deviceUUID||String(gpu.index??0));
        return child;
      }
    };
    try{
      const source=selected||rtxSource(outputs,sourceUrl);
      await interpolate({root,j,source,runtime,env:processEnv(snapshot,destination),
        track:child=>{proc=child},guard:guardRtx,append});
    }catch(e){
      j.state=j.cancelled?'cancelled':'error';
      j.url=sourceUrl;
      j.rtx={state:j.state,sourceUrl,url:'',error:e.message};
      j.stage=e.message+' 输入视频已保留。';append(j,j.stage);
    }
  }
  async function rtx(body){
    const probe=body?.action==='probe';
    if(!probe&&body?.action!==undefined)fail('不支持的补帧操作。');
    if(!probe&&(busy()||occupied()))fail('已有任务运行中，请等它结束。');
    const source=rtxSource(outputs,body?.url,probe);
    const snapshot=paths.snapshot();
    if(probe){
      const {fps}=await videoInfo(snapshot.runtime.ffprobe,source.input);
      return {fps};
    }
    const destination=outputs.writable();
    const j={id:crypto.randomUUID(),kind:'rtx',state:'running',stage:'检查补帧资源',check:false,
      start:Date.now(),lines:[],previewStep:0,url:source.sourceUrl};
    job=j;
    void finishRtx(j,snapshot,destination,source).finally(()=>{j.end=Date.now()});
    return j;
  }
  // Manual post-processing shares Studio's job lock with rendering and RTX.
  // Only a URL from the active output root can be submitted by the browser.
  async function vovr(body){
    if(proc)fail('上一个模型进程尚未退出，请稍后再超分。');
    if(busy()||occupied())fail('已有任务运行中，请等它结束。');
    if(!body||Object.keys(body).length!==1||typeof body.url!=='string')
      fail('请选择一条工作台生成的视频。');
    const source=vovrSource(outputs,body.url);
    const destination=outputs.writable();
    const stage='检查 VOVR 超分资源';
    const j={id:crypto.randomUUID(),kind:'vovr',state:'running',stage,check:false,
      sourceUrl:source.url,url:source.url,start:Date.now(),lines:[],previewStep:0,
      progress:{phase:'vovr'},
      vovr:{state:'running',sourceUrl:source.url,url:'',pct:0,frames:0,total:0,stage,error:''}};
    job=j;
    const guardVovr=async()=>{
      if(j.cancelled)fail('超分已取消。');
      const [gpu,queue]=await Promise.all([gpuStatus(),queueSize()]);
      if(j.cancelled)fail('超分已取消。');
      if(proc)fail('上一个模型进程尚未退出，请稍后再超分。');
      if(occupied())fail('已有任务运行中，请等它结束。');
      const info=vovrInfo(root,gpu);
      if(!info.ready)fail(info.reason);
      const problem=activity(gpu,queue);
      if(problem)fail(problem.reason);
      if(!(gpu.freeMB>=2048))fail('可用显存不足 2 GiB，请稍后再超分。');
      if(outputs.resolveFile(destination.key,source.name)!==source.file)
        fail('找不到视频，请刷新历史作品。');
      return gpu;
    };
    const track=child=>{
      proc=child;
      child?.once?.('close',()=>{if(proc===child)proc=null});
      if(child&&j.cancelled)child.kill();
    };
    async function finishVovr(){
      const fallback='超分未完成，请检查可用空间和运行环境。';
      try{
        // Generation, refinement and interpolation have no resident model
        // service. Their model processes release memory on exit.
        append(j,'已确认工作台的生成、精修和补帧进程均已退出，正在检查超分资源。');
        const result=await runVovr({root,source,job:j,track,append,guard:guardVovr});
        if(j.cancelled)fail('超分已取消。');
        const expected=source.name.slice(0,-4)+'_vovr2x.mp4';
        if(result?.name!==expected||result.url!==destination.url(expected)||
           !outputs.resolveFile(destination.key,expected))fail(fallback);
        j.state=j.vovr.state='done';
        j.url=j.vovr.url=result.url;
        j.vovr.pct=100;
        j.stage=j.vovr.stage='VOVR 2× 超分完成';
      }catch(e){
        j.state=j.vovr.state=j.cancelled?'cancelled':'error';
        j.url=source.url;
        j.vovr.url='';
        j.vovr.error=j.cancelled?'超分已取消。':e?.code?fallback:e?.message||fallback;
        j.stage=j.vovr.stage=j.vovr.error+' 输入视频已保留。';
      }finally{
        j.end=Date.now();
        append(j,j.stage);
      }
    }
    void finishVovr();
    return j;
  }
  async function execute(j,p,f,initialBudgets,snapshot,drop) {
    let task=null,sound=null,scaled=null,closeCheckpoint,complete=false;
    const engine=p.engine?nextNative:native;
    try{
      const env=processEnv(snapshot,f.destination);
      if(p.refine)append(j,'第一步 · 12.5 fps · 生成原片并保留精修数据');
      if(p.mode==='r2v'){
        const video=p.refs.find(r=>r.kind==='video');
        const track=child=>{proc=child};
        let videoTokens=0;
        if(video){
          j.stage='核对参考视频时长';
          const meta=await probeVideo(j,env,snapshot.runtime.ffprobe,video.path);
          const seconds=meta.duration;
          videoTokens=videoEstimate(meta);
          append(j,'参考视频 · '+seconds.toFixed(2)+' 秒，仅使用画面');
        }
        if(p.audioRef&&p.engine==='upstream'){
          j.stage='核对参考音频时长';
          const durations=[];
          for(const source of [p.audioRef,...(p.extraAudioRefs||[])]){
            if(j.cancelled)fail('本次操作已取消');
            const info=await probeReference(snapshot.runtime,{kind:'audio',path:source},{env,track});
            durations.push(info.duration);
          }
          const issue=audioIssue(durations);
          if(issue)fail(issue);
          append(j,'参考音频 · '+durations.length+' 段 · '+durations.reduce((a,b)=>a+b,0).toFixed(2)+' 秒');
        }
        if(p.refResize&&p.refs.some(r=>r.kind==='image')){
          scaled=await prepareImages({cache:join('cache'),refs:p.refs,id:p.refResize,runtime:snapshot.runtime,
            env,job:j,track,report:line=>append(j,line),video:videoTokens});
          p.refs=scaled.refs;
        }
      }
      if(p.engine==='fitq'){
        j.stage=j.check?'FITQ · 核验模型与环境':'准备文生视频';
        j.budgets=j.check?initialBudgets:await guard(p);
        j.budgetLine='FITQ · 显存 '+(p.vram==='auto'?'自动':p.vram+' GiB')+' · 内存 '+(p.ram==='auto'?'自动':p.ram+' GiB');
        if(!j.check)fs.writeFileSync(f.prompt,p.prompt,{encoding:'utf8',flag:'wx'});
        await fitqRun({root,engine,j,p,f,snapshot,env,run,append});
        if(j.check){j.stage='FITQ 预检通过，未运行推理';j.state='checked';return}
        if(!file(f.output)||fs.statSync(f.output).size<128)fail('没有找到完整的 FITQ 视频文件');
        j.url=f.destination.url(path.basename(f.output));
        if(p.rtx){await finishRtx(j,snapshot,f.destination);return}
        j.state='done';j.stage='FITQ 生成完成';return;
      }
      if(j.check){
        j.stage='核验模型结构';
        if(!/\.gguf$/i.test(f.index))await run(j,env,checker,[f.index],true);
        else if(!file(native))fail('GGUF 预检需要原生引擎。');
        append(j,'主模型 · '+(snapshot.info.models[p.model].label||names[p.model]));
      }
      const mapsNeeded=[...(p.audio?['ear']:[]),...(p.mode==='i2v'||p.mode==='r2v'?['wan']:[])];
      if(mapsNeeded.length){
        j.stage='读取 VAE 位置表';
        await run(j,env,snapshot.runtime.python,['-I','-B',join('tools','map_vae.py'),...mapsNeeded,
          ...mapsNeeded.flatMap(k=>['--'+k+'-file',snapshot.files[k]])],true);
        for(const k of mapsNeeded) await run(j,env,checker,[maps[k]],true);
      }
      if(!p.engine&&p.mode==='r2v'&&p.audioRef){
        j.stage='正在编码参考音频 · CPU';
        sound=audioReferenceTask(root,p.audioRef,snapshot);
        await sound.encode(run,j,env);
        f.audioRef=sound.output;
        append(j,'参考音频已编码，输出将生成新音轨。');
      }
      if(p.lora)append(j,'加速 LoRA · '+path.basename(p.lora)+' · 强度 '+p.loraStrength+' · '+p.steps+' 步');
      if(j.check&&!file(native)) {
        j.stage='模型结构通过，CUDA 引擎尚未就绪';j.state='checked';return;
      }
      fs.writeFileSync(f.prompt,p.prompt,{encoding:'utf8',flag:'wx'});
      j.budgets=j.check?initialBudgets:await guard(p);
      if(p.resumeEnabled){
        j.stage='核对采样断点与输入';
        closeCheckpoint=await checkpoints.prepare(j,p,f,snapshot.files);
        if(f.resume)append(j,'将从最近完整断点恢复采样。');
      }
      const args=p.engine==='upstream'?upstreamArgs(p,f,j.budgets):nativeArgs(p,f,j.budgets);
      if(process.platform==='win32'&&engine.length+args.reduce((size,arg)=>size+String(arg).length+3,4)>32766)
        fail('参考素材路径过长，请缩短文件路径或直接拖入图片。');
      const media=drop?.framePath?[{path:drop.framePath}]:[...p.refs];
      if(sound)media.push({path:sound.output});
      if(p.engine){
        for(const name of [p.audioRef,...(p.extraAudioRefs||[]),f.index,f.prompt,f.encoder,f.tokenizer,f.turbo,f.ear,f.wan,f.stats,f.image,f.lastImage,f.output,f.resumeDir])
          if(name)media.push({path:name});
      }else if(drop?.framePath&&!p.lora)args.push('--metadata','none');
      const label=k=>j.budgets[k]==='auto'?'自动（引擎分配）':j.budgets[k]+' GiB'+(p[k]==='auto'?'（自动）':'（手动）');
      const vramLabel=p.engine==='upstream'&&p.vram!=='auto'?'显存总预算 ':p.engine?'显存 ':p.vram!=='auto'?'显存权重上限 ':j.check?'显存 ':'初始可用显存 ';
      j.budgetLine=(j.check?'预检':'生成')+'预算 · '+vramLabel+label('vram')+reserveLabel(j.budgets)+' · 内存 '+label('ram');
      if(j.budgets.pin)j.budgetLine+=' · 锁页上限 '+j.budgets.pin+' GiB';
      append(j,j.budgetLine);
      if(p.sampler==='unipc2_logsnr')append(j,'UniPC2 LogSNR · '+p.steps+' 步 · 视频偏移 7 · 音频偏移 3');
      if(p.windowJoin)append(j,'分窗衔接 · '+({joint:'逐步联合采样',warm:'先固定再联合',pin:'固定前窗'})[p.windowJoin]);
      if(j.expertChunk)append(j,'专家分块 · 请求 '+j.expertChunk+' 行');
      if(j.check){
        j.stage='核验原生引擎参数';
        await run(j,env,engine,[...args,'--dry-run'],true,media);
        j.stage=sound?'预检通过，已在 CPU 编码参考音频，未生成视频':'预检通过，未运行推理';j.state='checked';return;
      }
      beginProgress(j,p.steps);
      if(p.mode==='r2v')j.progress.references={source:0,total:p.refs.length};
      if(p.refine)task=refineTask(root,j);
      try{
        await run(j,env,engine,args,false,media,task);
      }catch(error){
        // One new process may reclaim driver allocations. Never redo completed
        // steps, touch an existing output, or change the requested clip.
        const upstream=p.engine==='upstream';
        const partial=()=>file(f.output)||(task&&file(task.input));
        // A new auto-window plan might change clip boundaries. Checkpoint
        // ownership must also remain with the original process.
        if((p.engine&&!upstream)||(upstream&&(p.windowMode!=='off'||p.resumeEnabled||p.resumeId))||
           !error.retryVram||p.vram!=='auto'||j.cancelled||j.progress.completed||
           ['decode','save'].includes(j.progress.phase)||partial())throw error;
        j.stage='自动调整显存';
        j.retryHint=upstream?'显存紧张，正切换到主模型权重分批读取，保留原有生成参数。':
          '显存紧张，正切换到逐层编码和小分块，保留原有生成参数。';
        append(j,j.retryHint);
        preview.clear(j);
        const old=j.budgets;
        const fresh=await guard(p);
        if(j.cancelled)fail('已取消');
        if(partial())throw error;
        if(occupied()||fresh.deviceUUID!==old.deviceUUID)fail('显卡或正在运行的任务已变化，已停止自动重试。');
        // Only the compat retry disables host caching. Upstream's zero
        // budget limits persistent GPU weights while keeping the RAM tier.
        if(!upstream){
          delete fresh.pin;
          fresh.vram=Math.min(3,fresh.vram);
        }else{
          delete j.diskIO;
          if(old.pin)fresh.pin=Math.min(old.pin,fresh.pin||old.pin);
        }
        fresh.streaming=true;
        j.budgets=fresh;
        delete j.effectiveExpertChunk;
        j.budgetLine='自动重试 1/1 · '+(upstream?'':'逐层编码 · ')+'主模型分批读取'+reserveLabel(fresh);
        j.retryHint=j.budgetLine;
        append(j,j.budgetLine);
        beginProgress(j,p.steps);
        if(p.mode==='r2v')j.progress.references={source:0,total:p.refs.length};
        const next=upstream?upstreamArgs(p,f,fresh):nativeArgs(p,f,fresh);
        if(!upstream&&drop?.framePath&&!p.lora)next.push('--metadata','none');
        await run(j,env,engine,next,false,media,task);
      }
      if(!file(f.output)||fs.statSync(f.output).size<128)fail('没有找到完整的视频文件');
      const base=f.destination.url(path.basename(f.output));
      j.url=base;
      if(task){
        j.baseUrl=base;
        j.previewStep=0;
        preview.clear(j);
        if(!file(task.input))fail('引擎没有输出精修数据，请使用配套的新版 tela.exe。');
        keepSource(task,p,f);
        j.sourceId=task.id;
        append(j,'已将原片和采样数据送入第二步。确认画面后可单独开始精修。');
      }
      complete=true;
      if(p.rtx){await finishRtx(j,snapshot,f.destination);return}
      j.state='done'; j.stage=task?'第一步完成 · 原片已送入 Refiner':'生成完成';
    }catch(e){
      if(j.baseUrl)j.url=j.baseUrl;
      j.state=j.cancelled?'cancelled':'error';j.stage=e.message+(j.baseUrl?' 已保留基础视频。':'');append(j,j.stage);
    }finally{
      preview.clear(j);
      j.end=Date.now();
      if(closeCheckpoint)try{if(closeCheckpoint(complete))append(j,'已保留最近完整采样断点。')}catch{append(j,'无法清理断点，请检查本地缓存目录。')}
      if(scaled)try{await scaled.cleanup()}catch{append(j,'临时缩放图片仍被占用，请检查缓存目录。')}
      if(sound)try{sound.cleanup()}catch{append(j,'临时音频仍被占用，退出时将重试清理。')}
      try{await cleanup(task)}catch{append(j,'精修临时文件被占用，请在任务结束后检查缓存目录。')}
      if(drop)try{await drop.cleanup()}catch{append(j,'暂存的素材仍被占用，退出时将重试清理。')}
      if(file(f.prompt))fs.unlinkSync(f.prompt);
    }
  }
  async function startDrop(req){
    if(busy()||occupied())fail('当前已有任务，请等它结束后再提交素材。');
    receiving=req;
    let drop;
    try{
      drop=await receiveDrop(req,root,body=>guard({...auto,...reserveSettings(body),engine:body.engine,ram:budget(body.ram??'auto'),vram:budget(body.vram??'auto'),previewStep:body.animatedPreview===true?1:0},body.action==='check'));
      receiving=null;
      if(drop.lastFramePath)drop.body.lastFrame=path.basename(drop.lastFramePath);
      return await start(drop.body,drop.body.action==='check',drop);
    }catch(e){
      if(drop)await drop.cleanup();
      throw e;
    }finally{if(receiving===req)receiving=null}
  }
  async function start(body,check,drop){
    if(busy()||occupied()) fail('请先停止本工作台当前的引擎或等待当前操作结束。');
    const p=normalize(body);
    const dualDisk=!check&&body.dualDisk===true&&Object.hasOwn(names,p.model);
    p.rtx=!check&&wantsRtx(body);
    if(p.mode==='r2v')requireReferenceEngine();
    if(p.lora&&!loraVersion)fail('当前引擎暂未启用加速 LoRA，请使用配套的新版工作台。');
    if(p.engine&&!file(nextNative))fail('生成组件不完整，请检查 bin 目录。');
    if(p.expertChunk)requireExpertRows(p.engine?nextNative:native);
    requirePrefetch(p.engine?nextNative:native,p.prefetchSlots);
    if(!file(checker)||(!check&&!file(native)))fail('引擎还未编译完成，请查看构建状态。');
    const j={id:crypto.randomUUID(),state:'running',stage:'检查资源',check,start:Date.now(),lines:[],model:p.model,dualDisk,engine:p.engine||'compat',
      previewStep:check?0:p.previewStep,expertChunk:p.expertChunk,prefetchSlots:p.prefetchSlots};
    if(!check)j.benchmark={sampler:p.sampler||'euler',window:p.windowMode||'off',stepCache:p.stepCache||'off',resumed:!!p.resumeId,
      ...(p.windowMode==='manual'?{windowFrames:p.windowFrames,windowOverlap:p.windowOverlap}:{}),
      ...(p.windowJoin?{windowJoin:p.windowJoin}:{}),
      width:p.width,height:p.height,seconds:p.seconds,expertChunk:p.expertChunk,prefetchSlots:p.prefetchSlots,
      fps:p.fps,steps:p.steps,seed:p.seed,audio:!!p.audio,spark:p.spark?(p.sparkMode||'classic'):'off',
      topk:p.spark?p.topk:0,mode:p.mode,rtx:!!p.rtx,refine:!!p.refine,preview:p.previewStep||0};
    job=j;
    try{
      const initialBudgets=await guard(p,check);
      if(j.cancelled)fail('已取消');
      const snapshot=paths.snapshot(true);
      const {info:v,files}=snapshot;
      if(!v.models[p.model].ok||!v.encoder||!v.turbo)fail('主模型、Text Encoder、Tokenizer 或 Turbo VAE 缺失，请检查模型目录');
      if(!v.cudaReady)fail('缺少 '+(snapshot.runtime.cudaMissing?.join('、')||'CUDA 12 运行库')+'。请选择已有 CUDA 12 目录，或运行包内「可选-补齐CUDA12运行库.cmd」。');
      if(!v.ffmpeg)fail('未找到 FFmpeg，请检查工具目录。');
      if(p.audio&&(!v.audio||(!v.python&&p.engine!=='fitq')))fail('音频模型、统计文件或 Python 不可用');
      if(p.lora){
        const chosen=v.loras?.find(o=>o.path.toLowerCase()===p.lora.toLowerCase());
        if(!chosen)fail('加速 LoRA 不在当前模型目录的可用列表，请重新识别或关闭。');
        p.lora=validateLora(chosen.path,p.engine);
      }
      if(p.mode==='r2v'){
        if(!v.image||!v.python||!snapshot.runtime.ffprobe)fail('参考生成需要 Wan VAE、Python、FFmpeg 和 FFprobe。');
        p.refs=p.refs.map(resolveReference);
        if(p.audioRef)p.audioRef=resolveReference({kind:'audio',path:p.audioRef}).path;
        if(p.extraAudioRefs)p.extraAudioRefs=p.extraAudioRefs.map(path=>resolveReference({kind:'audio',path}).path);
      }
      const frameFile=name=>{
        if(!name||!/^[-\w.]+\.(?:png|jpe?g|webp)$/i.test(name))return '';
        const target=join('uploads',name);
        try{return fs.lstatSync(target).isFile()&&path.relative(fs.realpathSync.native(target),target)===''?target:''}
        catch{return ''}
      };
      const image=drop?.framePath||frameFile(p.frame);
      const lastImage=drop?.lastFramePath||frameFile(p.lastFrame);
      if(p.hasLastFrame&&(!lastImage||!file(lastImage)))fail('请重新选择尾帧图片。');
      if(p.mode==='i2v'&&(!v.image||!v.python||!image||!file(image)))fail('请选择首帧图片并确认 Wan VAE 可用');
      const destination=outputs?.writable()??{dir:join('outputs'),url:name=>'/files/'+name};
      const f={index:files[p.model],encoder:files.encoder,tokenizer:files.tokenizer,turbo:files.turbo,stats:files.stats,...maps,image,lastImage,destination,
        prompt:join('cache',j.id+'.txt'),output:path.join(destination.dir,'MAGI2_'+p.model+'_'+j.start+'_'+j.id.slice(0,6)+'.mp4')};
      void execute(j,p,f,initialBudgets,snapshot,drop);
      return j;
    }catch(e){j.state='blocked'; j.stage=e.message;j.end=Date.now(); throw e}
  }
  async function secondStep(body){
    if(busy()||occupied())fail('已有任务运行中，请等它结束。');
    const destination=outputs.writable();
    const source=sources(root,destination).find(s=>s.id===body.source);
    if(body.action==='discard'){
      if(!source)fail('找不到对应的原片。');
      removeSource(root,source.id);
      return {ok:true};
    }
    const check=body.action==='check';
    const doRtx=!check&&wantsRtx(body);
    if(!check&&body.action!=='refine')fail('不支持的精修操作。');
    if(!check&&!source)fail('请先启用 Refiner 并生成原片，或选择有采样数据的原片。');
    // Older clients do not send a stage-two budget. The Python worker only
    // uses the VRAM hint. The independent CPU cache setting stays in stage one.
    const request={...auto,vram:check||body.vram===undefined?'auto':budget(body.vram)};
    const snapshot=paths.snapshot(true);
    const profile=findRefiner(root,config,snapshot,body.precision);
    if(profile.info.issue)fail(profile.info.issue);
    if(!snapshot.files.turbo||!snapshot.runtime.ffmpeg)fail('请先连接 Turbo VAE 和 FFmpeg。');
    const p={seed:source?.seed,audio:source?.audio,refine:settings({refiner:true,fps:12.5,
      refinerScale:body.scale,refinerNoise:body.noise},source?.width||896,source?.height||512)};
    const j={id:crypto.randomUUID(),state:'running',check,start:Date.now(),lines:[],secondStep:true,
      stage:check?'核对精修权重':'检查精修资源',sourceId:source?.id,model:source?.model};
    job=j;
    async function refine(){
      let task;
      try{
        const env=processEnv(snapshot,destination);
        const f={destination,turbo:snapshot.files.turbo,output:source&&path.join(destination.dir,source.name)};
        if(!check)j.baseUrl=source.url;
        const profileBudget={...request,secondStep:true,width:p.refine.width,height:p.refine.height,
            seconds:source?.seconds,fps:25,model:profile.info.precision};
        j.budgets=await guard(profileBudget,check,true);
        if(j.cancelled)fail('已取消');
        if(check){
          await run(j,env,profile.python,workerArgs(root,profile,f,'check'),true);
          j.stage='精修预检通过，未运行推理';j.state='checked';return;
        }
        j.budgetLine='精修分块参考 · 显存 '+j.budgets.vram+' GiB'+(request.vram==='auto'?'（自动）':'（手动）')+reserveLabel(j.budgets);
        append(j,j.budgetLine);
        task=outputTask(root,j,source,f,snapshot.runtime.ffmpeg);
        j.stage='第二步 · 加载精修模型';
        append(j,'原片 '+source.name+' · '+profile.info.precision+' · '+p.refine.width+' × '+p.refine.height+
          ' · 25 fps · 重绘强度 '+p.refine.noise+' · 种子 '+p.seed);
        await run(j,env,profile.python,workerArgs(root,profile,f,'render',p,task));
        if(!file(task.partial)||fs.statSync(task.partial).size<128)fail('精修视频未写完。');
        if(j.cancelled)fail('本次操作已取消');
        fs.renameSync(task.partial,task.target);
        j.url=destination.url(path.basename(task.target));
        j.refinedUrl=j.url;
        if(doRtx){await finishRtx(j,snapshot,destination);return}
        j.state='done';j.stage='第二步完成 · 已另存精修版';
      }catch(e){
        j.state=j.cancelled?'cancelled':'error';
        j.stage=e.message+(j.baseUrl?' 原片可重新精修。':'');
        append(j,j.stage);
      }finally{
        j.end=Date.now();
        try{await cleanup(task)}catch{append(j,'精修临时文件仍被占用。')}
      }
    }
    void refine();
    return j;
  }
  function cancel(id){
    if(job?.state!=='running'||job.id!==id)fail('没有匹配的本机任务');
    job.cancelled=true;
    preview.clear(job);
    if(proc)proc.kill();
    return {ok:true};
  }
  return {start,startDrop,status,resume,managePaths,manageRefs,secondStep,rtx,vovr,getJob:()=>job,busy,cancel,guard,
    transferSource:()=>paths.snapshot(true),
    servePreview:(req,res)=>preview.respond(req,res,job),
    shutdown(){receiving?.destroy();if(job?.state==='running')cancel(job.id)}};
}
