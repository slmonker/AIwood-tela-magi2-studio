// Studio owns only resume-<id>/studio.json and known step files in its local cache.
// The native reader performs final model hash, shape and scheduler validation.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const fields='model mode res aspect seconds fps steps seed sampler topk audio spark width height'.split(' ');
const idRE=/^[a-f0-9]{32}$/;
const stepRE=/^step_(\d\d)\.safetensors$/;
const scratchRE=/^step_\d\d\.safetensors\.tmp\.\d+\.\d+$/;
const fail=m=>{throw Error(m)};
const stat=f=>fs.lstatSync(f,{throwIfNoEntry:false});
const project=p=>Object.fromEntries(fields.map(k=>[k,p[k]]));
const safeDir=d=>{const s=stat(d);return s?.isDirectory()&&s.isSymbolicLink?.()===false};
const regular=f=>{const s=stat(f);return s?.isFile()&&s.nlink===1?s:null};

function readStep(dir,name,m){
  const number=Number(stepRE.exec(name)?.[1]);
  if(!number||number>=m.steps)return;
  const file=path.join(dir,name),s=regular(file);
  if(!s||s.size<32)return;
  const fd=fs.openSync(file,'r');
  try{
    const size=Buffer.alloc(8);
    if(fs.readSync(fd,size)!==8)return;
    const n=Number(size.readBigUInt64LE());
    if(!n||n>131072||8+n>=s.size)return;
    const data=Buffer.alloc(n);
    if(fs.readSync(fd,data)!==n)return;
    const header=JSON.parse(data.toString()),md=header.__metadata__;
    if(md?.family!=='magi2'||+md.step!==number||+md.total_steps!==m.steps||
       +md.width!==m.width||+md.height!==m.height||+md.fps!==m.fps||+md.seed!==m.seed||
       md.sampler!==m.sampler||!md.checkpoint_hash||!header.video_xt)return;
    delete header.__metadata__;
    const slices=Object.values(header).map(t=>{
      const [a,b]=t.data_offsets;
      if(t.dtype!=='F32'||!Number.isSafeInteger(a)||!Number.isSafeInteger(b)||b<=a||
         !t.shape.every(x=>Number.isSafeInteger(x)&&x>0)||4*t.shape.reduce((a,b)=>a*b,1)!==b-a)throw Error();
      return [a,b];
    }).sort((a,b)=>a[0]-b[0]);
    let end=0;
    for(const slice of slices){if(slice[0]!==end)return;end=slice[1]}
    if(end!==s.size-8-n)return;
    return {file,step:number,bytes:s.size};
  }catch{return}
  finally{fs.closeSync(fd)}
}
async function identity(id,p,f,raw,j){
  const hash=crypto.createHash('sha256');
  const key=data=>hash.update(JSON.stringify(data)+'\n');
  key([id,project(p),p.prompt,p.loraStrength]);
  for(const file of [f.index,f.encoder,f.tokenizer,f.turbo,p.lora,p.audio&&raw.ear,p.audio&&f.stats,p.mode!=='t2v'&&raw.wan]){
    if(!file)continue;
    const info=fs.statSync(file);
    key([path.resolve(file).toLowerCase(),info.size,info.mtimeMs]);
  }
  const refs=p.mode==='i2v'?[{kind:'first',path:f.image}]:[...p.refs];
  if(p.mode==='i2v'&&f.lastImage)refs.push({kind:'last',path:f.lastImage});
  if(p.audioRef)refs.push({kind:'audio',path:p.audioRef});
  for(const file of p.extraAudioRefs||[])refs.push({kind:'audio',path:file});
  for(const ref of refs){
    const digest=crypto.createHash('sha256');
    for await(const chunk of fs.createReadStream(ref.path,{highWaterMark:1024*1024})){
      if(j.cancelled)fail('已取消');
      digest.update(chunk);
    }
    key([ref.kind,digest.digest('hex')]);
  }
  return hash.digest('hex');
}
export function checkpointStore(root){
  const cache=path.join(root,'cache');
  function directory(id){
    if(!idRE.test(id)||typeof id!=='string'||!safeDir(cache))fail('本地断点目录或编号无效。');
    return path.join(cache,'resume-'+id);
  }
  function inspect(id){
    const dir=directory(id),meta=path.join(dir,'studio.json');
    if(!safeDir(dir)||!(regular(meta)?.size<=4096))fail('找不到本地断点记录。');
    const m=JSON.parse(fs.readFileSync(meta,'utf8'));
    if(m.version!==1||id!==m.id||!/^[a-f0-9]{64}$/.test(m.key)||!Number.isSafeInteger(m.created))fail('无效的本地断点记录。');
    const entries=fs.readdirSync(dir);
    const latest=entries.filter(name=>stepRE.test(name)).sort().reverse().map(name=>readStep(dir,name,m)).find(Boolean);
    return {dir,meta,m,entries,latest};
  }
  function list(){
    if(!safeDir(cache))return [];
    const found=[];
    for(const name of fs.readdirSync(cache)){
      if(!/^resume-[0-9a-f]{32}$/.test(name))continue;
      try{
        const {m,latest}=inspect(name.slice(7));
        if(latest)found.push({...project(m),id:m.id,created:m.created,step:latest.step,bytes:latest.bytes});
      }catch{}
    }
    return found.sort((a,b)=>b.created-a.created);
  }
  function prune(id,done=false,final=false){
    const {dir,meta,entries,latest}=inspect(id);
    for(const name of entries){
      const file=path.join(dir,name);
      if((final&&scratchRE.test(name))||(stepRE.test(name)&&(done||final&&!latest||latest&&file!==latest.file))){
        if(regular(file))fs.unlinkSync(file);
      }
    }
    if(final&&(done||!latest)){
      if(fs.readdirSync(dir).every(s=>s==='studio.json')){
        fs.unlinkSync(meta);fs.rmdirSync(dir);
      }
    }
    return !!latest&&!done;
  }
  function discard(id){
    prune(id,true,true);
    return {ok:true,sources:list()};
  }
  async function prepare(j,p,f,raw){
    const id=p.resumeId||crypto.randomBytes(16).toString('hex'),dir=directory(id);
    const key=await identity(id,p,f,raw,j);
    if(j.cancelled)fail('已取消');
    f.resumeDir=dir;
    if(p.resumeId){
      const {m,latest}=inspect(id);
      if(!latest)fail('没有完整的采样断点。');
      if(m.key!==key)fail('断点与当前任务不匹配，请核对原提示词、素材、模型、LoRA、种子和采样设置。');
      f.resume=latest.file;
    }
    if(j.check)return;
    if(!p.resumeId){
      fs.mkdirSync(dir);
      fs.writeFileSync(path.join(dir,'studio.json'),JSON.stringify({version:1,id,created:Date.now(),...project(p),key}),{flag:'wx'});
    }
    const timer=setInterval(()=>{try{prune(id)}catch{}},2500);
    timer.unref();
    return success=>{clearInterval(timer);return prune(id,success,true)};
  }
  return {list,discard,prepare};
}
