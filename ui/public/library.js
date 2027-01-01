'use strict';
window.modelLibrary=(()=>{
  const $=id=>document.getElementById(id);
  const dialog=$('modelDialog');
  const components={encoder:'Text Encoder · Qwen3.5 27B',tokenizer:'Tokenizer',turbo:'Turbo VAE',stats:'音频统计',ear:'音频 VAE · EAR',wan:'首帧 VAE · Wan'};
  const folders={main:['主模型文件夹','可选 MAGI-2 总目录、FITQ 单文件所在目录或分片目录'],encoder:['Text Encoder 文件夹','可选 ComfyUI 的 text_encoders，和主模型同目录可留空'],extra:['其他组件目录（可选）','Tokenizer、VAE、音频统计分散存放时可在下方单选文件']};
  const runtime={studio:['TELA Studio（可选）','已有 Studio 根目录，复用 bin 内的工具和运行库'],cuda:['CUDA 12','可选 CUDA 12 目录、bin、便携包根目录或 torch/lib'],tools:['FFmpeg','含 ffmpeg.exe 的文件夹'],python:['Python','可选 python.exe 所在目录、虚拟环境或便携包根目录']};
  folders.refiner=['Refiner 精修目录（可选）','存放精修模型与专用一步 LoRA 的文件夹'];
  const refinerFolders={
    refiner:['精修模型文件夹','选择含 INT8 或 BF16 的文件夹，留空自动查找'],
    refinerLora:['专用一步 LoRA 文件夹（可选）','和精修模型放在一起时留空']
  };
  const defaultIntro=$('pathsIntro').textContent;
  let refinerSupported=false,refinerOnly=false,refinerInfo=null;
  const aux=Object.keys(components).filter(k=>k!=='encoder');
  const fallbackLabels={w4:'W4A8',i8:'INT8'};
  let formats=fallbackLabels;
  const hasModel=()=>Object.keys(formats).some(k=>prefs?.selected?.[k]);
  const mainRole=role=>Object.hasOwn(formats,role);
  const labelFor=role=>mainRole(role)?'主模型 · '+formats[role]:components[role];
  const loraFolder={lora:['加速 LoRA 文件夹','选择存放 MAGI-2 LoRA 的本机文件夹']};
  let prefs,waiting=false,scanned=false,afterSave,loraSupported=false,picker=null,pickerUpdated=false;
  const node=(tag,text)=>{const el=document.createElement(tag);if(text)el.textContent=text;return el};
  const message=(text,cls='')=>{$('pathMessage').textContent=text;$('pathMessage').className=cls};
  const clean=v=>v.trim().replace(/^"(.*)"$/,'$1');
  const leaf=f=>f.split(/[\\/]/).pop();
  async function request(action,data={},signal){
    const res=await fetch('/api/magi/paths',{method:'POST',signal,headers:{'Content-Type':'application/json','X-Tela-Paths':'1'},body:JSON.stringify({action,...data})});
    const result=await res.json();
    if(!res.ok)throw Error(result.error||'目录操作失败');
    return result;
  }
  async function choose(data){
    const folder=data.kind==='folder',controller=new AbortController();
    const cancel=$('pathsCancel'),close=$('pathsClose');
    picker=controller;
    cancel.disabled=close.disabled=false;
    cancel.textContent='取消选择';
    close.setAttribute('aria-label','取消选择');
    dialog.dataset.choosing='true';
    message('正在打开 Windows '+(folder?'文件夹':'文件')+'选择窗口… 按 Alt + Tab 切换，或按 Esc 取消。');
    cancel.focus({preventScroll:true});
    let expired=false;
    const timer=setTimeout(()=>{expired=true;controller.abort()},120000);
    try{
      const result=await request('pick',globalThis.studioLexicon?.isEn()?{...data,lang:'en'}:data,controller.signal);
      controller.signal.throwIfAborted();
      return result;
    }catch(e){
      if(!controller.signal.aborted)throw e;
      if(expired)throw Error('选择超时。请重试'+(folder?'，也可粘贴目录后按回车':'')+'。');
      return {path:''};
    }finally{
      clearTimeout(timer);
      picker=null;
      delete dialog.dataset.choosing;
      cancel.textContent='取消';
      close.setAttribute('aria-label','关闭');
      cancel.disabled=close.disabled=waiting;
    }
  }
  function lock(b){
    waiting=b;
    for(const el of dialog.querySelectorAll('button,input,select'))el.disabled=b;
    $('savePaths').disabled=b||!scanned||(refinerOnly?invalidRefiner():!hasModel());
    for(const el of dialog.querySelectorAll('select'))if(el.options.length===1)el.disabled=true;
  }
  async function task(fn){
    if(waiting)return;
    lock(true);
    try{await fn()}catch(e){message(e.message,'warn')}finally{lock(false)}
  }
  function field(parent,id,title,hint,control,onClick){
    const row=node('div'),label=node('label',title),button=node('button',control.tagName==='INPUT'?'选择目录':'选文件');
    const status=node('small',hint);
    row.className='modelField';control.id=id;label.htmlFor=id;
    button.type='button';button.setAttribute('aria-label',title+' · '+button.textContent);
    status.id=id+'Status';label.append(status,control);
    button.onclick=async()=>{
      const caption=control.tagName==='INPUT'?'选择目录':'选文件';
      button.textContent='选择中…';
      button.setAttribute('aria-busy','true');
      try{await onClick()}finally{
        button.textContent=caption;
        button.removeAttribute('aria-busy');
      }
    };
    row.append(label,button);$(parent).append(row);
    return status;
  }
  function drawFolders(group,defs,parent){
    $(parent).replaceChildren();
    for(const [key,[title,hint]] of Object.entries(defs)){
      const input=node('input');
      input.type='text';input.spellcheck=false;input.autocomplete='off';
      input.value=prefs[group][key]||'';input.placeholder=hint;input.title=input.value||hint;
      const update=()=>{
        const previous=prefs[group][key];
        prefs[group][key]=clean(input.value);
        input.title=input.value||hint;
        if(group==='roots'&&key==='lora'&&previous!==prefs[group][key]){
          prefs.disabled=prefs.disabled.filter(k=>k!=='lora');
          prefs.selected.lora='';
        }else if(group==='roots'&&!Object.hasOwn(refinerFolders,key)&&previous!==prefs[group][key]){
          prefs.disabled=prefs.disabled.filter(k=>k==='lora'||(key==='encoder'?!['encoder','tokenizer'].includes(k):
            key==='extra'?(mainRole(k)||k==='encoder'):false));
          // Clear old matches when a directory changes, never silently mix two
          // main models. Keep independent single-file overrides on other drives.
          for(const role of [...Object.keys(formats),...Object.keys(components)]){
            const old=prefs.selected[role]||'';
            if((key==='main'&&mainRole(role))||(key==='encoder'&&role==='encoder')||
              (previous&&old.toLowerCase().startsWith(previous.toLowerCase().replace(/[\\/]+$/,'')+'\\'))||
              (key==='extra'&&['tokenizer','ear','wan','stats','turbo'].includes(role)))prefs.selected[role]='';
          }
          if(previous&&key==='main'&&!prefs.roots.encoder)prefs.selected.encoder='';
        }
        scanned=false;$('savePaths').disabled=true;
        if(group==='roots'&&key!=='lora')clearRefiner();
        message('路径已修改，按回车或点击「重新识别」。');
      };
      input.oninput=update;
      input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();task(scan)}};
      field(parent,'folder-'+key,title,'',input,()=>task(async()=>{
        const match=key==='refiner'?refinerInfo?.models?.INT8||refinerInfo?.models?.BF16:
          key==='refinerLora'?refinerInfo?.lora:'';
        const picked=await choose({kind:'folder',start:input.value||match||''});
        if(!picked.path){message('已取消选择，原路径未改动。也可粘贴目录后按回车。');return}
        input.value=picked.path;update();await scan();
      }));
    }
  }
  function missingCuda(rt){
    const names=rt?.cudaMissing?.join('、')||'CUDA 12 运行库';
    return (rt?.cuda13Only?'只检测到 CUDA 13。':'')+'缺少 '+names+'。';
  }
  function updateRuntime(rt){
    const entries={studio:rt.studio,cuda:rt.cudaReady&&rt.cuda,tools:rt.ffmpeg,python:rt.python};
    for(const [k,value] of Object.entries(entries)){
      const el=$('folder-'+k+'Status');
      el.textContent=value?'已找到 · '+leaf(value):k==='studio'?'未指定':'未找到';
      el.title=value||'';el.className=value?'ok':k==='studio'?'':'warn';
    }
    const input=$('folder-cuda'),status=$('folder-cudaStatus');
    let hint=$('cudaLibraryHint');
    if(!hint){
      hint=node('p');hint.id='cudaLibraryHint';hint.setAttribute('role','status');
      input.setAttribute('aria-describedby',hint.id);
      hint.style.overflowWrap='anywhere';hint.style.whiteSpace='pre-line';
      input.closest('.modelField').after(hint);
    }
    const files=Object.values(rt.cudaFiles||{}).filter(Boolean);
    status.title=files.join('\n')||rt.cuda||'';
    if(rt.cudaReady){
      status.textContent=rt.cudaFallback?'已从其他目录补齐':files.length?'已找到两项运行库':'已找到';
      hint.textContent=files.join('\n');
    }else{
      status.textContent='缺少运行库';
      hint.textContent=[missingCuda(rt),...files,
        '请选择已有 CUDA 12 的 bin，或选含 cu12 的 Python 环境、ComfyUI 便携包根目录。可直接粘贴路径后按回车。',
        'CUDA 13 可以保留，请勿改名替换 DLL。没有 CUDA 12 时，可在整合包内手动运行「可选-补齐CUDA12运行库.cmd」。'
      ].join('\n');
      $('runtimePanel').open=true;
    }
    hint.hidden=!hint.textContent;
    $('runtimeCount').textContent=!rt.cudaReady?'缺少 CUDA 12':!rt.ffmpeg?'缺少 FFmpeg':!rt.python?'缺少 Python':'已就绪';
    $('runtimeCount').className=rt.cudaReady&&rt.ffmpeg&&rt.python?'ok':'warn';
  }
  function updateCount(){
    $('auxCount').textContent=aux.filter(k=>prefs.selected[k]).length+' / '+aux.length;
    const missing=[];
    if(!hasModel())missing.push('主模型');
    if(!prefs.selected.encoder)missing.push('Text Encoder');
    if(!prefs.selected.tokenizer)missing.push('Tokenizer');
    if(!prefs.selected.turbo)missing.push('Turbo VAE');
    message(missing.length?'待选择 '+missing.join('、'):'基础组件已找到，可保存到本机。',missing.length?'warn':'ok');
    $('savePaths').disabled=waiting||!scanned||!hasModel();
  }
  async function pickFile(role){
    const start=prefs.selected[role]||(role==='lora'?prefs.roots.lora:role==='encoder'?prefs.roots.encoder:prefs.roots.main);
    const picked=await choose({kind:'file',role,start});
    if(!picked.path){message('已取消选择');return}
    const selected={...prefs.selected,[role]:picked.path};
    const result=await request('scan',{prefs:{...prefs,selected,disabled:prefs.disabled.filter(k=>k!==role)}});
    const match=result.choices[role]?.find(it=>it.file===picked.path);
    if(!match?.ok){
      if(role==='lora')throw Error('未识别为可用的 MAGI-2 加速 LoRA。'+(result.notes[0]||''));
      const other=mainRole(role)&&Object.keys(formats).find(k=>result.choices[k]?.some(it=>it.ok&&it.file===picked.path));
      if(other)throw Error('识别为 '+formats[other]+'，请选择对应的主模型格式。');
      const hint=role==='fitq135'||/(?:^|[\\/])(?:core|moe_layer_\d+)\.safetensors$/i.test(picked.path)?
        'FITQ 请选合并单文件或 magi2_fitq_manifest.json。':mainRole(role)&&/\.safetensors$/i.test(picked.path)?'分片模型请选 .index.json。':'';
      throw Error('无法连接'+labelFor(role)+'。'+hint+(match?.error||result.notes[0]||''));
    }
    applyScan(result);
  }
  function drawChoices(choices){
    $('mainChoices').replaceChildren();$('auxChoices').replaceChildren();$('loraChoices').replaceChildren();
    const all=Object.keys(formats);
    const present=all.filter(k=>choices[k]?.length||prefs.selected[k]);
    const missing=all.filter(k=>!present.includes(k));
    for(const role of [...present,'encoder',...aux,...(loraSupported?['lora']:[])]){
      // Keep every format reachable without stacking empty file controls.
      if(role==='encoder'&&missing.length){
        const manual=node('select');
        for(const k of missing)manual.append(new Option(formats[k],k));
        const hint=field('mainChoices','manualFormat',present.length?'添加其他主模型':'手动选择主模型',
          '',manual,()=>task(()=>pickFile(manual.value)));
        manual.onchange=()=>{hint.textContent=manual.value==='fitq135'?
          '选择合并单文件或 magi2_fitq_manifest.json':'选格式，再选单文件或分片索引'};
        manual.onchange();
      }
      const isLora=role==='lora',list=choices[role]||[],select=node('select');
      const parent=isLora?'loraChoices':aux.includes(role)?'auxChoices':'mainChoices';
      const label=isLora?'优先显示的加速 LoRA':labelFor(role);
      select.append(new Option(list.length?(isLora?'不指定优先文件':'不使用此项'):'未找到 · 可手动选文件',''));
      for(const item of list){
        const parts=item.file.split(/[\\/]/);
        const short=item.file.length>56?parts.slice(-2).join('\\')+'    ·    '+parts.slice(0,-2).join('\\'):item.file;
        const variant=mainRole(role)&&item.label&&item.label!==formats[role]?item.label+' · ':'';
        const option=new Option((item.ok?'':'[不完整] ')+variant+short,item.file);
        option.disabled=!item.ok;option.title=item.file;select.append(option);
      }
      select.value=list.find(it=>it.ok&&it.file===prefs.selected[role])?.file||'';
      const status=field(parent,'pick-'+role,label,'',select,()=>task(()=>pickFile(role)));
      const sync=()=>{
        prefs.selected[role]=select.value;select.title=select.value;
        const item=list.find(i=>i.file===select.value);
        const count=list.filter(i=>i.ok).length;
        status.textContent=item?((count>1?count+' 个可选 · ':'')+(item.expected>1?item.found+' 个分片':'已识别')):count?'可选择':'未找到';
        if(role==='fitq135'){
          const model=item||(!count&&list[0]);
          if(model){
            const single=model.expected===1;
            status.textContent=(single?'单文件':model.found+' / '+model.expected+' 个分片')+(model.ok?
              ' · '+(model.total/1024**3).toFixed(1)+' GiB':' · '+model.error);
            status.title=model.ok?(single?'已核对元数据、专家层布局和字节数。':'已核对清单、分片名称和字节数。')+
              '未读取全部权重做哈希校验。':model.error;
          }else status.title='';
        }
        status.className=item?'ok':isLora?'':'warn';
        if(isLora){
          $('loraCount').textContent=count?count+' 个可选':'未连接';
          $('loraCount').className=count?'ok':'';
        }
      };
      sync();
      select.onchange=()=>{
        prefs.disabled=prefs.disabled.filter(k=>k!==role);
        if(!select.value)prefs.disabled.push(role);
        sync();updateCount();
      };
    }
  }
  function invalidRefiner(){
    const info=refinerInfo;
    return !info||!!((info.root&&info.modelIssue)||(info.loraRoot&&info.loraIssue));
  }
  function clearRefiner(){
    refinerInfo=null;
    $('refinerResults').replaceChildren();
    $('refinerCount').textContent='';
    for(const key of Object.keys(refinerFolders)){
      const el=$('folder-'+key+'Status');
      if(el)el.textContent='';
    }
  }
  function showRefiner(info){
    clearRefiner();
    if(!info||!refinerSupported)return;
    refinerInfo=info;
    const modelNames=Object.keys(info.models).filter(k=>info.models[k]);
    const found=!!modelNames.length&&!!info.lora;
    function result(label,text,missing=false){
      const row=node('div');
      if(missing)row.className='warn';
      row.append(node('span',label),node('code',text));
      $('refinerResults').append(row);
    }
    for(const name of modelNames)result(name,info.models[name]);
    if(!modelNames.length)result('缺少模型','magi2_refiner_int8_convrot.safetensors 或 magi2_refiner_bf16.safetensors',true);
    result(info.lora?'一步 LoRA':'缺少 LoRA',info.lora||'magi2_refiner_distill_1step_lora.safetensors',!info.lora);
    for(const [key,value,ok] of [
      ['refiner',modelNames.join(' / '),modelNames.length],
      ['refinerLora','已识别',info.lora]]){
      const status=$('folder-'+key+'Status');
      status.textContent=ok?value:'未找到';
      status.className=ok?'ok':'warn';
    }
    $('refinerCount').className=found?'ok':invalidRefiner()?'warn':'';
    $('refinerCount').textContent=found?modelNames.join(' / ')+' + 一步 LoRA':modelNames.length?'缺少一步 LoRA':'未连接';
    if(!refinerOnly)return;
    const error=(info.root&&info.modelIssue)||(info.loraRoot&&info.loraIssue);
    if(error)message(error+' 请重新选择或恢复自动识别。','warn');
    else if(found)message('已找到精修模型和一步 LoRA，可保存到本机。','ok');
    else if(!info.root&&!info.loraRoot)message('保存后将自动查找。精修前需找到模型和一步 LoRA。');
    else message((info.modelIssue||info.loraIssue||'文件未齐。')+' 可先保存已识别的目录。','warn');
  }
  function refinerRequest(action){
    const {refiner='',refinerLora=''}=prefs.roots;
    return request(action,{prefs:{roots:{refiner,refinerLora}}});
  }
  function applyScan(result){
    showRefiner(result.refiner);
    formats=result.modelLabels||formats;
    prefs=result.prefs;scanned=true;
    drawChoices(result.choices);updateRuntime(result.runtime);
    $('pathNotes').textContent=result.notes.join('\n');
    updateCount();
  }
  async function scan(){
    scanned=false;
    if(refinerOnly){
      message('正在查找精修模型和专用一步 LoRA…');
      const result=await refinerRequest('scanRefiner');
      prefs=result.prefs;
      showRefiner(result.refiner);
      scanned=true;
      return;
    }
    message('正在读取索引和文件头…');
    applyScan(await request('scan',{prefs}));
    if(prefs.selected.tokenizer&&prefs.selected.turbo)$('auxPanel').open=false;
  }
  async function openPaths(showLora=false,showRefiner=false){
    if(waiting||$('openPaths').disabled)return;
    await task(async()=>{
      scanned=false;prefs=null;
      refinerOnly=showRefiner&&refinerSupported;
      dialog.classList.toggle('refinerOnly',refinerOnly);
      $('pathsTitle').textContent=refinerOnly?'选择精修目录':'连接本地模型';
      $('pathsIntro').textContent=refinerOnly?'只读引用本机文件。只保存精修目录，不会修改主模型和第一步的加速 LoRA。':defaultIntro;
      clearRefiner();
      $('refinerPanel').hidden=!refinerSupported;
      $('refinerPanel').open=refinerOnly;
      $('refinerFields').replaceChildren();
      $(refinerOnly?'refinerActions':'scanHeading').append($('scanPaths'));
      for(const id of ['folderFields','mainChoices','auxChoices','runtimeFields','pathNotes','loraFolder','loraChoices','loraCount'])$(id).replaceChildren();
      for(const id of ['auxPanel','runtimePanel','loraPanel'])$(id).open=false;
      $('loraPanel').hidden=!loraSupported;
      $('loraPanel').open=loraSupported&&showLora;
      dialog.showModal();message('正在读取本机设置…');
      const view=await request('view');prefs=view.prefs;formats=view.modelLabels||formats;
      if(refinerSupported)drawFolders('roots',refinerFolders,'refinerFields');
      if(refinerOnly){
        lock(true);
        await scan();
        if(view.notes?.length)message(view.notes.join(' '),'warn');
        dialog.querySelector('.libraryBody').scrollTop=0;
        return;
      }
      const {refiner,...primaryFolders}=folders;
      drawFolders('roots',refinerSupported?primaryFolders:folders,'folderFields');
      drawFolders('runtime',runtime,'runtimeFields');
      if(loraSupported)drawFolders('roots',loraFolder,'loraFolder');
      updateRuntime(view.runtime);lock(true);
      await scan();
      if(view.notes?.length)message(view.notes.join(' '),'warn');
      if(!pickerUpdated)$('pathNotes').append(document.createTextNode(($('pathNotes').textContent?'\n':'')+
        '当前服务仍使用旧选择器。可直接粘贴目录并按回车。任务结束后退出并重新启动工作台，启用新选择器。'));
      if(!prefs.selected.turbo||!prefs.selected.tokenizer)$('auxPanel').open=true;
      if(!view.runtime.cudaReady||!view.runtime.ffmpeg)$('runtimePanel').open=true;
      dialog.querySelector('.libraryBody').scrollTop=0;
    });
    if(showLora&&loraSupported&&dialog.open){
      $('folder-lora')?.focus({preventScroll:true});
      $('loraPanel').scrollIntoView({block:'nearest'});
    }
    if(showRefiner&&dialog.open){
      $('folder-refiner')?.focus({preventScroll:true});
      $('folder-refiner')?.scrollIntoView({block:'center'});
    }
  }
  $('openPaths').onclick=()=>openPaths();
  $('manageLora').onclick=()=>openPaths(true);
  $('quickRefinerFolder').onclick=$('refinerFolder').onclick=()=>openPaths(false,true);
  $('resetRefiner').onclick=()=>task(async()=>{
    for(const key of Object.keys(refinerFolders)){
      const input=$('folder-'+key);
      input.value='';input.oninput();
    }
    await scan();
  });
  $('pathsClose').onclick=$('pathsCancel').onclick=()=>{
    if(picker)picker.abort();
    else if(!waiting)dialog.close();
  };
  dialog.oncancel=e=>{
    if(waiting)e.preventDefault();
    picker?.abort();
  };
  $('scanPaths').onclick=()=>task(scan);
  $('savePaths').onclick=()=>task(async()=>{
    if(refinerOnly){
      await refinerRequest('saveRefiner');
      dialog.close();
      await afterSave(null);
      return;
    }
    const result=await request('save',{prefs});
    dialog.close();
    await afterSave(result.prefs.selected);
  });
  return {
    bind(fn){afterSave=fn},
    refresh(s,locked){
      const supported=s?.pathsVersion>=1,active=s?.job?.state==='running';
      if(!dialog.open){
        if(s)formats=s.modelLabels||fallbackLabels;
        loraSupported=s?.loraVersion>=1;pickerUpdated=s?.pickerVersion>=1;
        refinerSupported=s?.refinerFoldersVersion>=1;
      }
      $('openPaths').disabled=!supported||active||locked;
      const info=s?.refiner;
      const precisions=Object.entries(info?.models||{}).filter(([,file])=>file).map(([name])=>name).join(' / ');
      const label=$('refinerState');
      label.textContent=precisions?precisions+(info.lora?' · 一步 LoRA 已连接':' · 缺少一步 LoRA'):'未连接精修模型';
      label.className='sub'+(precisions&&info.lora?' ok':$('refiner').checked?' warn':'');
      label.title=[...Object.values(info?.models||{}),info?.lora].filter(Boolean).join('\n');
      for(const id of ['refinerFolder','quickRefinerFolder']){
        $(id).disabled=$('openPaths').disabled||!s?.refinerVersion;
        $(id).title=active?'生成结束后可修改精修目录':refinerSupported?'指定精修模型和专用一步 LoRA 的位置':'任务结束后重启工作台可分别选择两个目录';
      }
      $('manageLora').disabled=!loraSupported||$('openPaths').disabled;
      $('openPaths').title=active?'生成结束后可修改路径':'选择主模型、Text Encoder 和 VAE';
      $('encoderSummary').hidden=!supported;
      $('encoderName').textContent=s?.encoderFile?leaf(s.encoderFile):'尚未选择';
      $('encoderName').title=s?.encoderFile||'';
      const hint=!s?'':!supported?'当前服务使用旧版路径，任务结束后重启工作台可自行选择。':
        active?'':!Object.values(s.models||{}).some(model=>model?.ok)?'请点击「模型目录」，连接本机已有模型。':
        !s.encoder||!s.turbo?'请在「模型目录」补齐编码器、Tokenizer 和 Turbo VAE。':
        !s.cudaReady?missingCuda(s.runtimeInfo)+'请打开「模型目录 → 运行环境」选择目录。':
        !s.ffmpeg?'请在「模型目录 → 运行环境」选择 FFmpeg 目录。':'';
      $('pathHint').hidden=!hint;$('pathHint').textContent=hint;
    }
  };
})();
