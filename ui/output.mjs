import {modelRoles} from './quant.mjs';
import path from 'node:path';
import fs from 'node:fs';
import {randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {pickLocal} from './library.mjs';

const media=/\.(?:mp4|webm|png|jpe?g|webp|gif)$/i;
// The offline worker writes transient MP4s beneath the output root. Only
// the verified, published result belongs in the player and history.
const privateWork=/^\.aiwood-sr-/i;
const generated=new RegExp('^MAGI2_(?:'+modelRoles.join('|')+')_\\d+_[\\da-f]{6}(?:_refined)?(?:_rtx2x)?(?:_vovr2x)?\\.mp4$','i');
const same=(a,b)=>path.relative(a,b)==='';
const fail=message=>{throw Error(message)};
function fullPath(raw){
  if(typeof raw!=='string')fail('请填写输出目录。');
  const s=raw.trim().replace(/^"(.+)"$/,'$1');
  if(!s||s.length>4096||/[\x00-\x1f]/.test(s)||!path.isAbsolute(s))fail('请填写完整的文件夹路径。');
  if(process.platform==='win32'){
    const win=s.replaceAll('/','\\');
    if(!/^(?:[a-z]:\\|\\\\[^\\?.][^\\]*\\[^\\]+)/i.test(win)||
       /[<>:"|?*]/.test(win.replace(/^[a-z]:/i,''))||
       win.split('\\').some(k=>/^(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$)/i.test(k)||(/[. ]$/.test(k)&&k!=='.'&&k!=='..')))
      fail('请使用有效的 Windows 文件夹路径，例如 D:\\视频输出。');
  }
  return path.resolve(s);
}
function ensureWritable(folder,create=false){
  let file;
  try{
    if(create)fs.mkdirSync(folder,{recursive:true});
    if(!fs.statSync(folder).isDirectory())throw Error();
    const probe=path.join(folder,'.tela-write-'+randomUUID()+'.tmp');
    const handle=fs.openSync(probe,'wx');
    file=probe;
    fs.closeSync(handle);
    fs.unlinkSync(file);
  }catch{
    if(file)try{fs.unlinkSync(file)}catch{}
    fail('输出目录不存在或不可写，请检查路径、磁盘和写入权限。');
  }
}
function launchExplorer(folder){
  if(process.platform!=='win32')fail('当前系统不支持自动打开目录，请复制路径。');
  return new Promise((resolve,reject)=>{
    // This is a user-facing window. SW_HIDE also hides the folder opened by Explorer.
    const child=spawn(path.join(process.env.SystemRoot||'C:\\Windows','explorer.exe'),[folder],
      {shell:false,windowsHide:false,stdio:'ignore',detached:true});
    child.once('error',()=>reject(Error('无法打开资源管理器，请复制输出路径。')));
    child.once('spawn',()=>{child.unref();resolve()});
  });
}
export function outputStore(root,{busy=()=>false,open=launchExplorer,pick=pickLocal}={}){
  const fallback=path.join(root,'outputs'),local=path.join(root,'output.local.json');
  const roots=new Map([['',fallback]]);
  let current='',picker=false;
  if(fs.existsSync(local)){
    try{
      const pref=JSON.parse(fs.readFileSync(local,'utf8'));
      if(pref.path){
        const folder=fullPath(pref.path);
        if(!same(folder,fallback)){
          if(!/^[a-f0-9-]{36}$/i.test(pref.id))throw Error();
          roots.set(pref.id,folder);
          current=pref.id;
        }
      }
    }catch{current=null}
  }
  function target(){
    const key=current,dir=roots.get(key);
    return {dir,key,url:rel=>'/files/'+rel.split('/').map(encodeURIComponent).join('/')+(key?'?folder='+key:'')};
  }
  function view(){
    const folder=roots.get(current)||'';
    let available=false;
    try{available=fs.statSync(folder).isDirectory()}catch{}
    return {path:folder,defaultPath:fallback,isDefault:current==='',available,busy:!!busy()};
  }
  function writable(){
    const dest=target();
    if(!dest.dir)fail('输出目录设置损坏，请更改目录或恢复默认。');
    ensureWritable(dest.dir);
    return dest;
  }
  async function manage(input,signal){
    const now=view();
    if(input?.action==='open'){
      if(!now.available)fail('输出目录暂时不可用，请检查磁盘或更改目录。');
      await open(now.path);
      return {ok:true,path:now.path};
    }
    if(now.busy)fail('任务进行中，结束后才能更改输出目录。');
    if(picker)fail('请先关闭已打开的目录选择窗口。');
    if(input?.action==='pick'){
      picker=true;
      try{
        let start=now.path||fallback;
        try{if(input.start)start=fullPath(input.start)}catch{}
        return await pick({kind:'folder',start,...(input.lang==='en'?{lang:'en'}:{})},signal);
      }finally{picker=false}
    }
    if(input?.action!=='save')fail('未知的目录操作。');
    const folder=input.path===''?fallback:fullPath(input.path);
    const isDefault=same(folder,fallback);
    ensureWritable(folder,true);
    const id=isDefault?'':([...roots].find(([,d])=>same(folder,d))?.[0]||randomUUID());
    const tmp=path.join(root,'.output-'+randomUUID()+'.tmp');
    try{
      fs.writeFileSync(tmp,JSON.stringify({path:isDefault?'':folder,id},null,2),{flag:'wx',encoding:'utf8'});
      fs.renameSync(tmp,local);
    }catch{
      try{fs.unlinkSync(tmp)}catch{}
      fail('无法保存输出目录，请确认工作台所在文件夹可以写入。');
    }
    roots.set(id,folder);
    current=id;
    return view();
  }
  function resolveFile(key,rel){
    const dir=roots.get(key);
    if(!dir||!media.test(rel)||(key&&!generated.test(rel))||rel.split('/').some(part=>!part||part==='.'||part==='..'||privateWork.test(part)||/[:\\\x00-\x1f]/.test(part)))return null;
    try{
      const real=fs.realpathSync.native(dir);
      const record=fs.realpathSync.native(path.join(dir,rel));
      if(!same(record,path.join(real,rel))||!fs.statSync(record).isFile())return null;
      return record;
    }catch{return null}
  }
  async function list(){
    const dest=target(),files=[];
    async function walk(dir,rel=''){
      let entries;
      try{entries=await fs.promises.readdir(dir,{withFileTypes:true})}catch{return}
      for(const e of entries){
        if(privateWork.test(e.name))continue;
        const sub=rel?rel+'/'+e.name:e.name;
        if(!dest.key&&e.isDirectory())await walk(path.join(dir,e.name),sub);
        else if(e.isFile()&&media.test(e.name)&&(!dest.key||generated.test(e.name))){
          try{
            const stat=await fs.promises.stat(path.join(dir,e.name));
            files.push({name:e.name,rel:sub,size:stat.size,mtime:stat.mtimeMs,type:/\.(mp4|webm)$/i.test(e.name)?'video':'image',url:dest.url(sub)});
          }catch{}
        }
      }
    }
    if(dest.dir)await walk(dest.dir);
    return files.sort((a,b)=>b.mtime-a.mtime);
  }
  return {view,target,writable,manage,list,resolveFile};
}
