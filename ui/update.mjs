import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {project,versionKey,zipName,requireOk as check,maxZip,newFolder,verify,extract,install,restore,commit,pending} from './update-files.mjs';
const origin='https://github.com/'+project;
const api='https://api.github.com/repos/'+project+'/releases?per_page=50';
const headers={'User-Agent':'AIwood-Studio-Windows-x64','Accept':'application/vnd.github+json'};
export function choose(list,current){
  check(Array.isArray(list)&&versionKey(current),'feed');
  const items=list.filter(r=>r&&!r.prerelease&&!r.draft&&versionKey(r.tag_name)).sort((a,b)=>versionKey(b.tag_name)-versionKey(a.tag_name));
  check(items.length,'feed');
  const r=items[0],tag=r.tag_name;
  if(versionKey(tag)<=versionKey(current))return null;
  const name=zipName(tag),url=origin+'/releases/download/'+tag+'/'+name;
  const match=(r.assets||[]).filter(x=>x.name===name&&x.state==='uploaded');
  check(match.length===1,'asset');
  const file=match[0];
  check(file.browser_download_url===url&&Number.isSafeInteger(file.size)&&file.size>0&&file.size<=maxZip,'asset');
  check(/^sha256:[a-f0-9]{64}$/.test(file.digest),'digest');
  return {tag,url,size:file.size,hash:file.digest.slice(7)};
}
async function getFeed(){
  const res=await fetch(api,{redirect:'error',headers,cache:'no-store',signal:AbortSignal.timeout(16000)});
  check(![403,429].includes(res.status),'rate');
  check(res.ok,'network');
  const chunks=[];let total=0;
  for await(const chunk of res.body){
    total+=chunk.length;check(total<6*1024*1024,'feed');chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}
async function download(asset,dst,progress){
  const signal=AbortSignal.timeout(600000);
  let url=asset.url;
  for(let i=0;i<5;i++){
    const res=await fetch(url,{redirect:'manual',signal,headers:{...headers,Accept:'application/octet-stream'}});
    if([301,302,303,307,308].includes(res.status)){
      await res.body?.cancel();
      const next=new URL(res.headers.get('location'),url);
      check(next.protocol==='https:'&&!next.username&&!next.password&&!next.port&&
        ['release-assets.githubusercontent.com','objects.githubusercontent.com','github-releases.githubusercontent.com'].includes(next.hostname),'asset');
      url=next.href;continue;
    }
    check(res.status===200&&res.body,'download');
    const file=fs.openSync(dst,'wx'),hash=createHash('sha256');
    let size=0;
    try{
      for await(const part of res.body){
        size+=part.length;check(size<=asset.size,'digest');hash.update(part);
        check(fs.writeSync(file,part)===part.length,'disk');progress(size);
      }
    }finally{fs.closeSync(file)}
    check(size===asset.size&&hash.digest('hex')===asset.hash,'digest');
    return;
  }
  throw Error('download');
}
const known=['rate','feed','network','asset','digest','download','disk','invalid','unsafe','backup','conflict','verify','variant','restart','recovery','busy'];
const wait=ms=>new Promise(r=>setTimeout(r,ms));
export function createUpdate({root,port,server,occupied,log}){
  const ver=JSON.parse(fs.readFileSync(path.join(root,'studio-version.json'),'utf8'));
  check(ver.project===project&&ver.schema===1&&versionKey(ver.tag));
  const current=ver.tag;
  let status={phase:'idle',current},active=false;
  const blocked=()=>active||pending(root);
  const view=()=>({...status,active:blocked(),busy:!!occupied()});
  function start(){
    if(blocked()||occupied())return false;
    active=true;
    status={phase:'checking',current};
    void run();
    return true;
  }
  async function run(){
    let dir,rebind=false,child,finished=false,code='network';
    try{
      const asset=choose(await getFeed(),current);
      if(!asset){status.phase='latest';return}
      check(!occupied(),'busy');
      code='disk';dir=newFolder(root);
      const file=path.join(dir,'release.zip');
      Object.assign(status,{phase:'downloading',target:asset.tag,total:asset.size,received:0});
      code='download';
      await download(asset,file,n=>status.received=n);
      code='invalid';status.phase='checkingFiles';
      await extract(dir);
      const keys=verify(dir,asset.tag);
      check(!occupied(),'busy');
      code='backup';status.phase='installing';
      await wait(250);
      check(!occupied(),'busy');
      status.count=install(root,dir,keys);
      check(!occupied(),'busy');
      status.phase='restarting';code='restart';
      await wait(450);
      const app=server();
      const stopped=once(app,'close');
      app.close();app.closeAllConnections?.();
      await stopped;
      rebind=true;
      child=spawn(process.execPath,[path.join(root,'ui','server.mjs')],{
        cwd:process.cwd(),windowsHide:true,detached:true,stdio:['ignore','ignore','ignore','ipc'],
        env:{...process.env,TELA_UI_PORT:String(port),TELA_UPGRADE_BOOT:'1'}});
      await new Promise((ok,fail)=>{
        const timer=setTimeout(()=>stop(),25000);
        function stop(){clearTimeout(timer);fail(Error('restart'))}
        child.once('error',stop);child.once('exit',stop);
        child.once('message',m=>{
          if(m?.tag!==asset.tag||m?.port!==port||m?.root!==root)return stop();
          clearTimeout(timer);ok();
        });
      });
      const response=await fetch('http://127.0.0.1:'+port+'/api/studio/update',{redirect:'error',signal:AbortSignal.timeout(6000)});
      check(response.ok&&(await response.json()).current===asset.tag,'restart');
      check(child.exitCode===null&&child.connected,'restart');
      commit(root,dir);
      finished=true;
      child.disconnect();child.unref();
      log('update','Installed '+asset.tag+' ('+status.count+' files)');
    }catch(err){
      if(finished)return;
      const reason=err?.message;
      code=err?.code==='ENOSPC'?'disk':known.includes(reason)?reason:code;
      if(child?.pid&&child.exitCode===null){
        const gone=once(child,'exit').catch(()=>{});
        try{child.kill()}catch{}
        await Promise.race([gone,wait(3000)]);
      }
      if(dir&&pending(root)){
        try{restore(root,path.basename(dir))}catch{code='recovery'}
      }
      status={current,phase:'error',code};
      log('update','Update failed: '+code);
      if(rebind)server().listen(port,'127.0.0.1');
    }finally{
      if(dir&&!pending(root)){
        try{
          fs.rmSync(path.join(dir,'release.zip'),{force:true});
          fs.rmSync(path.join(dir,'new'),{recursive:true,force:true});
          if(!fs.existsSync(path.join(dir,'transaction.json')))fs.rmdirSync(dir);
        }catch{}
      }
      if(finished)setTimeout(()=>process.exit(0),250);
      else active=false;
    }
  }
  return {view,start,blocked,current};
}
