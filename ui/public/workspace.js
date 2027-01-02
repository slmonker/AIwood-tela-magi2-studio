// One draft per browser profile and Studio origin. Form edits are synchronous.
// Upload bytes stay outside localStorage and are written only when media change.
globalThis.studioDraft=(()=>{
  'use strict';
  const key='tela.magi2.workspace.v1',store='uploads';
  let connection;
  function database(){
    if(!connection)connection=new Promise((resolve,reject)=>{
      const req=indexedDB.open(key,1);
      req.onupgradeneeded=()=>req.result.createObjectStore(store);
      req.onerror=req.onblocked=()=>reject(Error('storage'));
      req.onsuccess=()=>{
        const db=req.result;
        db.onversionchange=()=>{db.close();connection=null};
        resolve(db);
      };
    }).catch(e=>{connection=null;throw e});
    return connection;
  }
  async function transaction(mode,operation){
    const db=await database();
    return new Promise((resolve,reject)=>{
      const tx=db.transaction(store,mode);
      tx.oncomplete=()=>resolve();
      tx.onabort=tx.onerror=()=>reject(Error('storage'));
      try{operation(tx.objectStore(store))}catch(e){tx.abort();reject(e)}
    });
  }
  const messages={
    idle:'在此浏览器自动保存',saving:'正在保存素材…',saved:'草稿已在本机保存',loading:'正在恢复草稿…',
    restored:'已恢复上次编辑',error:'本机保存失败，请检查浏览器存储空间。',
    partial:'部分素材或设置无法恢复，请检查后重新选择。',other:'其他页面已更新草稿，本页继续编辑将覆盖它。'
  };
  function create({capture,apply,ask}){
    const byId=id=>document.getElementById(id);
    const status=byId('draftState'),clear=byId('clearDraft'),ids=new WeakMap();
    const viewKey=key+'.view',prompt=byId('prompt');
    let raw,initial,ready=false,loading=false,discarding=false;
    let mediaKey='',writing=null,other=false;
    function saveView(){
      if(!ready||discarding||other||!raw)return;
      try{
        localStorage.setItem(viewKey,JSON.stringify({y:window.scrollY,top:prompt.scrollTop,
          height:parseInt(prompt.style.height,10)||0,start:prompt.selectionStart,end:prompt.selectionEnd}));
      }catch{}
    }
    function restoreView(){
      try{
        const view=JSON.parse(localStorage.getItem(viewKey));
        if(!view||typeof view!=='object')return;
        if(Number.isInteger(view.height)&&view.height>=100&&view.height<=4096)
          prompt.style.height=view.height+'px';
        if(Number.isInteger(view.start)&&Number.isInteger(view.end))
          prompt.setSelectionRange(view.start,view.end);
        if(Number.isFinite(view.top))prompt.scrollTop=view.top;
        if(Number.isFinite(view.y)&&view.y>0)requestAnimationFrame(()=>{
          if(!window.scrollY)window.scrollTo(0,view.y);
        });
      }catch{}
    }
    function note(state){
      if(status.dataset.state!==state){
        status.dataset.state=state;
        status.textContent=messages[state];
      }
      clear.hidden=!raw&&state!=='error'&&state!=='partial';
      clear.disabled=loading||discarding;
    }
    try{
      raw=localStorage.getItem(key);
      initial=raw&&JSON.parse(raw);
      if(initial&&initial.version!==1)throw Error('version');
      if(initial){
        byId('prompt').value=typeof initial.fields?.prompt==='string'?initial.fields.prompt.slice(0,12000):'';
        note('loading');
      }else note('idle');
    }catch{initial=null;note('error')}

    function save(){
      if(!ready||loading||discarding)return;
      const selected=new Map();
      try{
        const state=capture(file=>{
          if(!ids.has(file))ids.set(file,crypto.randomUUID());
          const id=ids.get(file);
          selected.set(id,file);
          return {id,name:file.name,size:file.size,modified:file.lastModified};
        });
        const assets=Array.from(selected.keys()),signature=assets.join(',');
        const next=JSON.stringify({...state,assets,version:1});
        if(next===raw&&!other&&status.dataset.state!=='error')return;
        localStorage.setItem(key,next);
        raw=next;other=false;
        if(signature===mediaKey){note(writing?'saving':'saved');return}
        mediaKey=signature;
        note('saving');
        // Atomically add new files and drop files removed from the editor.
        const operation=transaction('readwrite',bucket=>{
          const req=bucket.getAllKeys();
          req.onsuccess=()=>{
            try{
              const stored=new Set(req.result);
              for(const id of stored)if(!selected.has(id))bucket.delete(id);
              for(const [id,file] of selected)if(!stored.has(id))
                bucket.put(file.slice(0,file.size,file.type),id);
            }catch{bucket.transaction.abort()}
          };
        });
        writing=operation;
        operation.then(()=>{
          if(writing===operation){writing=null;note(other?'other':'saved')}
        },()=>{
          if(writing===operation){writing=null;mediaKey=null;note('error')}
        });
      }catch{note('error')}
    }
    async function restore(){
      if(ready||loading)return;
      if(!initial){ready=true;return}
      loading=true;note('loading');
      const files=new Map(),editor=document.querySelector('.editor');
      editor.inert=true;
      let partial=false;
      try{
        // The same draft can hold both I2V endpoints, 50 image references, a video and ten audio clips.
        const assets=Array.isArray(initial.assets)?initial.assets.slice(0,63).filter(id=>typeof id==='string'&&id.length===36):[];
        mediaKey=assets.join(',');
        if(assets.length){
          try{
            await transaction('readonly',bucket=>{
              for(const id of assets){
                const req=bucket.get(id);
                req.onsuccess=()=>{if(req.result instanceof Blob)files.set(id,req.result)};
              }
            });
          }catch{partial=true}
        }
        const missing=apply(initial,info=>{
          const blob=files.get(info?.id);
          if(!blob||!blob.size||blob.size!==info.size||typeof info.name!=='string')throw Error('media');
          const file=new File([blob],info.name,{type:blob.type,lastModified:info.modified});
          ids.set(file,info.id);
          return file;
        });
        partial=partial||missing;
        restoreView();
      }catch{partial=true}
      finally{
        initial=null;ready=true;loading=false;
        editor.inert=false;note(partial?'partial':'restored');
      }
    }
    async function flush(){
      saveView();
      while(writing){try{await writing}catch{break}}
      return status.dataset.state!=='error';
    }
    clear.onclick=async()=>{
      if(discarding||loading||!ask('清空本浏览器的草稿并重置创作页？原文件、已生成的视频和模型目录都会保留。'))return;
      discarding=true;clear.disabled=true;
      try{
        await flush();
        localStorage.removeItem(key);
        localStorage.removeItem(viewKey);
        raw=null;
        try{sessionStorage.removeItem('magi2-refiner-fps')}catch{}
        if(globalThis.indexedDB)await transaction('readwrite',bucket=>bucket.clear());
        location.replace(location.href);
      }catch{discarding=false;note('error')}
    };
    window.addEventListener('storage',event=>{
      if(event.key===key&&event.newValue!==raw){other=true;mediaKey=null;note('other')}
    });
    window.addEventListener('pagehide',saveView);
    window.addEventListener('beforeunload',event=>{
      if(writing){event.preventDefault();event.returnValue=true}
    });
    document.addEventListener('visibilitychange',()=>{if(document.hidden)saveView()});
    // A finished render replaces a previously selected history entry. Update
    // just the selection, without capturing disabled controls from a running job.
    function published(url){
      if(!ready||!raw||other||discarding)return;
      try{
        if(raw!==localStorage.getItem(key))return;
        const next=JSON.stringify({...JSON.parse(raw),output:url,published:url});
        localStorage.setItem(key,next);raw=next;
      }catch{note('error')}
    }
    return {save,restore,flush,published};
  }
  return {create};
})();
