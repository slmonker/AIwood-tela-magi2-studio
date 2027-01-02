import {maxReferenceImages,imageLimit,mediaHeaderLimit as maxHeader} from './upstream.mjs';
import path from 'node:path';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import {setTimeout as pause} from 'node:timers/promises';
import {referencePath} from './library.mjs';

const mib=1024**2;
const extensions={audio:['wav','mp3','flac','ogg','m4a','aac','opus'],image:['jpg','jpeg','png','webp'],video:['mp4','mov','mkv','webm','avi','m4v']};
const fail=message=>{throw Error(message)};

// A browser File has no usable absolute path. Keep the browser's filename out
// of the cache and reconstruct only the files named by this request's manifest.
function parseHeader(bytes){
  let input;
  try{input=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes))}
  catch{fail('无法读取拖入素材的参数。')}
  if(!input||!['check','render'].includes(input.action)||!['i2v','r2v'].includes(input.mode))
    fail('请选择图生视频或参考生成。');
  const tasks=[], counts={image:0,video:0};
  const add=(kind,drop,index)=>{
    if(!drop||typeof drop.ext!=='string'||!extensions[kind].includes(drop.ext))fail('拖入的素材格式不支持。');
    const limit=kind==='image'?25:kind==='audio'?50:512;
    if(!Number.isSafeInteger(drop.size)||drop.size<1||drop.size>limit*mib)
      fail('拖入的'+(kind==='image'?'图片':kind==='audio'?'音频':'视频')+'不能为空或超过 '+limit+' MiB。');
    tasks.push({size:drop.size,ext:drop.ext,index,kind});
  };
  if(input.extraAudioRefs!==undefined&&(!Array.isArray(input.extraAudioRefs)||input.extraAudioRefs.length>9||
     input.mode!=='r2v'||input.engine!=='upstream'||input.audio!==true||(!input.audioRef&&!input.audioRefDrop)))
    fail('多段参考音频需要新版引擎，最多 10 段。');
  if(input.ref||input.frame&&input.mode!=='i2v')fail('请勿混用首帧和参考素材。');
  if(input.mode!=='i2v'&&(input.lastFrame||input.lastFrameDrop!==undefined))fail('尾帧仅支持图生视频。');
  if(input.audioRef!==undefined||input.audioRefDrop!==undefined){
    if(input.mode!=='r2v'||input.audio!==true)fail('参考音频仅支持开启「生成音频」的参考生成。');
    if(input.audioRef!==undefined){
      if(input.audioRefDrop!==undefined)fail('只能指定一个参考音频来源。');
      referencePath('audio',input.audioRef);
    }
  }
  if(input.mode==='i2v'){
    if(input.refs!==undefined||!!input.frame===(input.frameDrop!==undefined)||
       (input.lastFrame&&input.lastFrameDrop!==undefined))fail('请分别选择首帧和尾帧图片。');
    if(input.frameDrop!==undefined)add('image',input.frameDrop,-1);
    if(input.lastFrameDrop!==undefined)add('image',input.lastFrameDrop,-3);
    delete input.frameDrop;
    delete input.lastFrameDrop;
  }else{
    const maxImages=imageLimit(input);
    if(input.frameDrop!==undefined||!Array.isArray(input.refs)||!input.refs.length||input.refs.length>maxImages+1)
      fail('参考生成至少需要一项素材，最多 '+maxImages+' 张图片和 1 段视频。');
    input.refs.forEach((item,i)=>{
      const kind=item?.kind;
      if(!['image','video'].includes(kind)||++counts[kind]>(kind==='image'?maxImages:1))
        fail('参考生成最多支持 '+maxImages+' 张图片和 1 段视频。');
      if(item.drop===undefined){referencePath(kind,item.path);return}
      if(item.path!==undefined)fail('单个素材仅可指定一种来源。');
      add(kind,item.drop,i);
    });
    if(input.audioRefDrop!==undefined){
      const drop=input.audioRefDrop;
      if(!drop||typeof drop!=='object'||Object.keys(drop).some(k=>k!=='size'&&k!=='ext'))fail('拖入的参考音频参数无效。');
      add('audio',drop,-2);
      delete input.audioRefDrop;
    }
  }
  for(const [i,item] of (input.extraAudioRefs||[]).entries()){
    if(typeof item==='string'){referencePath('audio',item);continue}
    if(!item?.drop||Object.keys(item).length!==1||Object.keys(item.drop).some(k=>k!=='size'&&k!=='ext'))
      fail('拖入的参考音频参数无效。');
    add('audio',item.drop,i);
  }
  if(!tasks.length)fail('没有收到需要暂存的文件。');
  return {input,tasks};
}

export async function receiveDrop(req,root,beforeSave){
  const length=Number(req.headers['content-length']);
  if(!Number.isSafeInteger(length)||length<3||length>maxHeader+1+(maxReferenceImages*25+512+10*50)*mib)
    fail('拖入素材总大小无效或超过限制。');
  const cache=path.resolve(root,'cache');
  let dir,handle;
  const owned=[];
  // Only files opened by this specific job are eligible for removal.
  function removeOwned(){
    if(!dir)return;
    let problem;
    for(const file of owned){
      try{fs.unlinkSync(file)}catch(e){if(e.code!=='ENOENT')problem=e}
    }
    try{fs.rmdirSync(dir)}catch(e){if(e.code!=='ENOENT')problem??=e}
    if(problem)throw problem;
    dir=null;
  }
  function onExit(){try{removeOwned()}catch{}}
  async function cleanup(){
    if(handle){await handle.close();handle=null}
    for(let i=0;dir;i++){
      try{removeOwned()}
      catch(e){
        if(i>=5||!['EBUSY','EPERM','EACCES'].includes(e.code))throw Error('临时素材仍被占用，工作台退出时将再尝试清理。');
        await pause(50*(i+1));
      }
    }
    process.off('exit',onExit);
  }
  let header=Buffer.alloc(0),tasks,body,framePath,lastFramePath,idx=0,remaining=0;
  try{
    // Keep the request stream alive on a handled validation error so the
    // browser receives the JSON error response instead of a connection reset.
    for await(const chunk of req.iterator({destroyOnReturn:false})){
      let data=chunk;
      if(!tasks){
        const newline=data.indexOf(10);
        const part=newline<0?data:data.subarray(0,newline);
        if(header.length+part.length>maxHeader)fail('拖入素材的参数过长。');
        header=Buffer.concat([header,part]);
        if(newline<0)continue;
        ({input:body,tasks}=parseHeader(header));
        if(tasks.reduce((n,t)=>n+t.size,header.length+1)!==length)fail('素材大小与提交参数不符，请重新拖入。');
        if(beforeSave)await beforeSave(body);
        await fsp.mkdir(cache,{recursive:true});
        if((await fsp.lstat(cache)).isSymbolicLink()||path.relative(await fsp.realpath(cache),cache)!=='')
          fail('缓存目录已重定向，无法安全暂存素材。');
        dir=await fsp.mkdtemp(path.join(cache,'drop-'));
        process.once('exit',onExit);
        data=data.subarray(newline+1);
      }
      while(data.length){
        if(idx>=tasks.length)fail('收到额外的素材数据。');
        const task=tasks[idx];
        if(!handle){
          const dest=path.join(dir,String(idx)+'.'+task.ext);
          handle=await fsp.open(dest,'wx',0o600);
          owned.push(dest);
          remaining=task.size;
          if(task.kind==='audio'&&task.index>=0)body.extraAudioRefs[task.index]=dest;
          else if(task.kind==='audio')body.audioRef=dest;
          else if(task.index===-1)framePath=dest;
          else if(task.index===-3)lastFramePath=dest;
          else body.refs[task.index]={kind:task.kind,path:dest};
        }
        const {bytesWritten}=await handle.write(data,0,Math.min(data.length,remaining),null);
        if(!bytesWritten)fail('本机无法暂存素材。');
        data=data.subarray(bytesWritten);
        remaining-=bytesWritten;
        if(!remaining){await handle.close();handle=null;idx++}
      }
    }
    if(!body||idx!==tasks.length||remaining)fail('未收到完整的素材文件，请重新拖入。');
    return {body,framePath,lastFramePath,cleanup};
  }catch(e){
    await cleanup();
    throw e;
  }
}
