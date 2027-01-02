(()=>{
  'use strict';
  const by=id=>document.getElementById(id);
  const button=by('studioUpdate'),bar=by('updateReport'),msg=by('updateNote'),meter=by('updateMeter');
  const endpoint='/api/studio/update',storage='tela.update.from';
  const copy={
    label:['一键更新','Update'],working:['更新中','Updating'],checking:['正在检查 GitHub 正式版…','Checking GitHub releases…'],
    latest:['已是最新正式版，无需更新。','Already up to date.'],installed:['更新成功。','Update installed.'],
    downloading:['正在下载','Downloading'],checkingFiles:['正在验证更新包和文件清单…','Validating the ZIP and file list…'],
    installing:['正在备份并更新程序文件…','Backing up and installing program files…'],
    restarting:['正在重启工作台，页面将自动刷新…','Restarting Studio. This page will refresh automatically…'],
    project:['GitHub 发布页','GitHub Releases'],close:['关闭更新提示','Dismiss update status'],
    tip:['检查 GitHub，有新版时自动下载、安装并重启。保留模型和个人设置。','Check GitHub, install a newer version and restart. Models and preferences are kept.'],
    busy:['工作台有任务正在运行，完成后请再试。','Studio is busy. Try again after the task finishes.'],
    draft:['草稿保存失败，未更新。请先保存创作内容。','Draft could not be saved. Save your work before updating.'],
    feed:['没有可识别的正式版，请查看发布页。','No compatible release found. See GitHub Releases.'],
    asset:['新版缺少匹配的 Windows x64 更新包。','No matching Windows x64 package for this release.'],
    digest:['文件校验失败，未安装。请重新下载。','Verification failed. Nothing installed. Please retry.'],
    network:['无法连接 GitHub，请检查网络后重试。','Cannot reach GitHub. Check your connection and retry.'],
    rate:['GitHub 暂时限制请求，请稍后再试。','GitHub request limit reached. Please try again later.'],
    download:['下载中断，当前版本未更改。','Download interrupted. Your installation is unchanged.'],
    invalid:['更新包内容不完整或不兼容，未安装。','Incomplete or incompatible update. Nothing installed.'],
    unsafe:['更新路径异常，已停止安装。','Unexpected file path. Installation stopped.'],
    variant:['本机扩展与新版不兼容，已保留原版。','A local extension conflicts with this version. Existing files were kept.'],
    disk:['磁盘空间不足或目录不可写。','Check available space and folder permissions.'],
    backup:['无法完成备份或替换，已保留原版。请检查文件是否被占用。','Could not back up or replace files. Check for locked files.'],
    restart:['新版未能启动，已恢复原版本。','New version failed to start. Previous version restored.'],
    recovery:['自动恢复未完成。请退出后重新启动，保留 .studio-updates 目录。','Recovery incomplete. Restart Studio and keep the .studio-updates folder.'],
    offline:['工作台暂时未连接，请稍后刷新。','Studio is not connected. Refresh shortly.'],
    failed:['更新未完成，请检查文件权限后重试。','Update did not finish. Check file permissions and retry.']
  };
  const t=k=>(copy[k]||copy.failed)[document.documentElement.lang==='en'?1:0];
  let state={},waiting=false,failed=0,timer,shown=false,from='';
  try{from=sessionStorage.getItem(storage)||''}catch{}
  const name=tag=>tag?.replace(/^v/,'').replace('-r',' R')||'';
  function draw(){
    const busy=waiting||state.active;
    button.disabled=!!busy;
    by('updateText').textContent=t(busy?'working':'label');
    by('updateVersion').textContent=state.current?.match(/-r\d+$/)?.[0].slice(1).toUpperCase()||'';
    button.title=name(state.current)+' · '+t('tip');
    by('updateLink').textContent=t('project');
    by('updateDismiss').title=t('close');
    by('updateDismiss').setAttribute('aria-label',t('close'));
    by('updateDismiss').hidden=!!busy;
    bar.hidden=!shown;
    bar.dataset.phase=state.phase||'idle';
    meter.hidden=state.phase!=='downloading';
    let text=t(state.phase==='error'?state.code:state.phase);
    if(!meter.hidden){
      meter.value=100*state.received/state.total;
      text+=' '+name(state.target)+' · '+Math.floor(meter.value)+'% ('+(state.received/1048576).toFixed(1)+' / '+(state.total/1048576).toFixed(1)+' MiB)';
    }else if(['latest','installed'].includes(state.phase))text=name(state.current)+' · '+text;
    msg.textContent=shown?text:'';
  }
  function remember(value){
    from=value;
    try{if(value)sessionStorage.setItem(storage,value);else sessionStorage.removeItem(storage)}catch{}
  }
  function showError(code){
    waiting=false;shown=true;remember('');state={current:state.current,phase:'error',code};draw();
  }
  async function call(start=false){
    const r=await fetch(endpoint,{cache:'no-store',signal:AbortSignal.timeout(12000),
      ...(start?{method:'POST',headers:{'X-Studio-Update':'1','Content-Type':'application/json'},body:'{}'}:{})});
    if(r.status===409)return {current:state.current,phase:'error',code:'busy'};
    if(!r.ok)throw Error();
    return r.json();
  }
  async function poll(start=false){
    clearTimeout(timer);
    try{
      const s=await call(start);
      failed=0;button.hidden=false;
      const previous=from||state.current;
      state=s;
      if(s.active){
        if(!from)remember(s.current);
        if(s.phase==='idle')state.phase='restarting';
        shown=waiting=true;
        timer=setTimeout(poll,650);
      }else if(previous&&s.current!==previous){
        remember(s.current);location.reload();return;
      }else{
        if(from&&s.phase==='idle'){shown=true;state.phase='installed'}
        remember('');waiting=false;
      }
      draw();
    }catch{
      if(waiting&&++failed<55){timer=setTimeout(poll,900);return}
      if(waiting||shown)showError('offline');
    }
  }
  button.addEventListener('click',async()=>{
    if(waiting||state.active)return;
    if(typeof closed!=='undefined'&&closed===true)return showError('offline');
    if(typeof current!=='undefined'&&(current?.job?.state==='running'||current?.output?.busy||current?.h3))return showError('busy');
    waiting=shown=true;state.phase='checking';draw();
    try{if(typeof workspace!=='undefined'&&workspace&&!await workspace.flush())return showError('draft')}
    catch{return showError('draft')}
    await poll(true);
  });
  by('updateDismiss').onclick=()=>{shown=false;draw()};
  new MutationObserver(draw).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  poll();
})();