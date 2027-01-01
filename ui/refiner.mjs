import {modelRoles} from './quant.mjs';
const baseName=new RegExp('^MAGI2_('+modelRoles.join('|')+')_\\d+_[a-f0-9]{6}\\.mp4$');
import fs from 'node:fs';
import path from 'node:path';

export const jobKey='TELA_MAGI2_REFINER_JOB';
const filenames={
  INT8:['magi2_refiner_int8_convrot.safetensors',7010257912],
  BF16:['magi2_refiner_bf16.safetensors',13484643144],
  LoRA:['magi2_refiner_distill_1step_lora.safetensors',1175492664]
};
const modelDirs=['','magi2_refiner','diffusion_models/magi2_refiner','models/magi2_refiner',
  'models/diffusion_models/magi2_refiner','diffusion_models','models/diffusion_models'];
const adapterDirs=['','loras','loras/magi2_refiner','models/loras','models/loras/magi2_refiner',
  ...modelDirs.slice(1),'magi2_refiner/loras','models/magi2_refiner/loras'];
function folder(value){
  if(!value||typeof value!=='string'||!path.isAbsolute(value)||/^[\\/]{2}/.test(value))return '';
  if(process.platform==='win32'&&!/^[a-z]:[\\/]/i.test(value))return '';
  const dir=path.resolve(value);
  return dir===path.parse(dir).root?'':dir;
}
// Probe a fixed set of filenames. Never list a user's model tree or open the weights.
function candidates(bases,subs){
  const dirs=new Set();
  for(const base of bases){
    const dir=folder(base);
    if(dir)for(const sub of subs)dirs.add(path.join(dir,sub));
  }
  return dirs;
}
function findFile(dirs,[leaf,bytes],stat){
  for(const dir of dirs){
    const file=path.join(dir,leaf);
    try{
      const entry=stat(file);
      if(entry.isFile()&&entry.size===bytes&&!fs.existsSync(file+'.aria2')&&
         !fs.realpathSync.native(file).startsWith('\\\\'))return file;
    }catch{/* Missing or inaccessible candidates are normal. */}
  }
}
function nearbyLoras(dirs,base){
  const dir=folder(base);
  if(!dir)return;
  const parent=path.dirname(dir);
  const siblings=[parent];
  // A typical ComfyUI layout has models/diffusion_models/magi2_refiner
  // alongside models/loras, one level above the refiner's parent.
  if(path.basename(parent).toLowerCase()==='diffusion_models')siblings.push(path.dirname(parent));
  for(const sibling of siblings){
    if(!folder(sibling))continue;
    dirs.add(path.join(sibling,'loras'));
    dirs.add(path.join(sibling,'loras','magi2_refiner'));
  }
}

export function scanRefinerFolders(root,config,snapshot,preferred='',stat=fs.statSync){
  if(!['','INT8','BF16'].includes(preferred))throw Error('精修模型选项无效。');
  const {files={},runtime={},info={}}=snapshot;
  const modelRoot=String(info.refinerRoot??'').trim();
  const loraRoot=String(info.refinerLoraRoot??'').trim();
  const bases=modelRoot?[modelRoot]:[info.extraRoot,info.root,path.join(root,'models'),
    config.magi,config.comfy&&path.join(config.comfy,'models'),
    ...modelRoles.filter(k=>files[k]).map(k=>path.dirname(files[k]))];
  const dirs=candidates(bases,modelRoot?modelDirs:[...modelDirs,'loras','models/loras']);
  const int8=findFile(dirs,filenames.INT8,stat);
  const bf16=findFile(dirs,filenames.BF16,stat);
  const model=preferred==='INT8'?int8:preferred==='BF16'?bf16:int8||bf16;
  const colocated=model&&path.dirname(model);
  // An explicit folder is authoritative, even when empty, stale or incomplete.
  const adapters=candidates(loraRoot?[loraRoot]:[colocated,...bases],adapterDirs);
  if(!loraRoot){
    nearbyLoras(adapters,colocated);
    nearbyLoras(adapters,modelRoot);
  }
  const lora=findFile(adapters,filenames.LoRA,stat);
  const python=runtime.refinerPython||runtime.python;
  const precision=!model?'':model===int8?'INT8':'BF16';
  const modelIssue=model?'':(modelRoot?'所选精修模型目录':'自动查找')+'未找到完整的 '+(preferred||'INT8 或 BF16')+' 精修模型。';
  const loraIssue=lora?'':(loraRoot?'所选精修 LoRA 目录':'自动查找')+'未找到完整的 Refiner 一步 LoRA。';
  const issue=modelIssue||loraIssue||(!python?'请选择带 CUDA 版 PyTorch 的 Python。':'');
  return {model,lora,python,info:{root:modelRoot,loraRoot,modelIssue,loraIssue,precision,issue,ready:!issue,
    models:{INT8:int8||'',BF16:bf16||''},lora:lora||''}};
}

export function findRefiner(root,config,snapshot,preferred=''){
  return scanRefinerFolders(root,config,snapshot,preferred);
}

export function trainedSide(n,longer){
  for(const [mul,num,den] of longer?[[112,15,7],[128,17,8]]:[[128,17,8],[112,15,7]]){
    if(n%mul===0)return n*num/den;
  }
  const value=n*17/128;
  return (value%1===.5?2*Math.round((value-.5)/2):Math.round(value))*16;
}
function trainedSize(width,height){
  // Round one shared scale on the 16 px grid so the new ratios stay exact.
  // Match tools/refine/refiner.py, including rounding a half step upward.
  for(const [x,y] of [[3,4],[4,3],[7,3]]){
    const units=width/(16*x);
    if(Number.isInteger(units)&&units>0&&height===16*y*units){
      const size=16*Math.floor((17*units+4)/8);
      return [x*size,y*size];
    }
  }
  return [trainedSide(width,width>height),trainedSide(height,height>width)];
}
export function settings(input,width,height){
  const {refiner=false,refinerScale='trained',refinerNoise=220}=input;
  if(typeof refiner!=='boolean')throw Error('精修开关参数无效。');
  if(!refiner)return null;
  if(Number(input.fps)!==12.5)throw Error('精修需要 12.5 fps 的基础视频，完成后输出 25 fps。');
  if(!['trained','2x'].includes(refinerScale))throw Error('精修倍率无效。');
  if(!Number.isInteger(refinerNoise)||refinerNoise<1||refinerNoise>600)throw Error('重绘强度应为 1 到 600 的整数。');
  const [w,h]=refinerScale==='2x'?[width*2,height*2]:trainedSize(width,height);
  return {scale:refinerScale,noise:refinerNoise,width:w,height:h};
}

export function workerArgs(root,profile,files,mode,p,task){
  const args=['-I','-B','-u',path.join(root,'tools','refine','worker.py'),mode,
    '--model',profile.model,'--lora',profile.lora,'--turbo',files.turbo];
  if(mode==='render'){
    const r=p.refine;
    args.push('--input',task.input,'--output',task.partial,'--source',files.output,
      '--ffmpeg',task.ffmpeg,'--scale',r.scale,'--noise',String(r.noise),'--seed',String(p.seed),
      '--width',String(r.width),'--height',String(r.height));
    if(p.audio)args.push('--audio');
  }
  return args;
}

export function refineTask(root,j){
  const id=j.id.replaceAll('-','');
  if(!/^[0-9a-f]{32}$/.test(id))throw Error('精修任务编号无效。');
  const folder=path.join(root,'cache','refine-'+id);
  const input=path.join(folder,'samples.safetensors');
  fs.mkdirSync(folder);
  return {id,folder,input};
}
export function keepSource(task,p,f){
  const {width,height,model,seed,audio,seconds,res,aspect}=p;
  const name=path.basename(f.output);
  const source=fs.statSync(f.output);
  const info={width,height,model,seed,audio,seconds,res,aspect,name,created:Date.now(),
    bytes:source.size,mtime:source.mtimeMs,latentBytes:fs.statSync(task.input).size};
  if(info.latentBytes<128)throw Error('未获得精修数据。');
  fs.writeFileSync(path.join(task.folder,'source.json'),JSON.stringify(info),{flag:'wx'});
  task.saved=true;
}
const sourceId=/^[a-f0-9]{32}$/;
export function sources(root,dest){
  if(!dest?.dir)return [];
  const cache=path.join(root,'cache'),out=[];
  if(!fs.existsSync(cache))return out;
  for(const d of fs.readdirSync(cache,{withFileTypes:true})){
    if(!d.isDirectory()||!d.name.startsWith('refine-')||!sourceId.test(d.name.slice(7)))continue;
    const folder=path.join(cache,d.name),id=d.name.slice(7);
    try{
      const index=path.join(folder,'source.json');
      if(fs.statSync(index).size>4096||!fs.lstatSync(index).isFile())continue;
      const s=JSON.parse(fs.readFileSync(index,'utf8'));
      if(!modelRoles.includes(s.model)||baseName.exec(s.name)?.[1]!==s.model||!s.name.endsWith('_'+id.slice(0,6)+'.mp4'))continue;
      const original=fs.lstatSync(path.join(dest.dir,s.name));
      const latent=fs.lstatSync(path.join(folder,'samples.safetensors'));
      if(!original.isFile()||!latent.isFile()||s.bytes!==original.size||s.mtime!==original.mtimeMs||
         latent.size!==s.latentBytes||!Number.isInteger(s.seed)||!Number.isInteger(s.width)||!Number.isInteger(s.height))continue;
      out.push({...s,id,url:dest.url(s.name)});
    }catch{}
  }
  return out.sort((a,b)=>b.created-a.created);
}
export function removeSource(root,id){
  if(!sourceId.test(id))throw Error('无效的精修编号。');
  const dir=path.join(root,'cache','refine-'+id);
  if(!fs.lstatSync(dir).isDirectory())throw Error('未找到精修缓存。');
  fs.unlinkSync(path.join(dir,'samples.safetensors'));
  fs.unlinkSync(path.join(dir,'source.json'));
  fs.rmdirSync(dir);
}
export function outputTask(root,j,source,f,ffmpeg){
  if(!sourceId.test(source.id))throw Error('精修来源无效。');
  const input=path.join(root,'cache','refine-'+source.id,'samples.safetensors');
  const target=path.join(f.destination.dir,'MAGI2_'+source.model+'_'+j.start+'_'+j.id.slice(0,6)+'_refined.mp4');
  const partial=target+'.'+j.id+'.part';
  if(fs.existsSync(target)||fs.existsSync(partial))throw Error('输出文件已存在，请重试。');
  return {input,target,partial,ffmpeg};
}
export async function cleanup(task){
  if(!task||task.saved)return;
  for(const f of [task.partial||task.input]){
    for(let i=0;i<10;i++){
      try{await fs.promises.unlink(f);break}
      catch(e){
        if(e.code==='ENOENT')break;
        if(i===9)throw e;
        await new Promise(r=>setTimeout(r,200));
      }
    }
  }
  if(task.folder)await fs.promises.rmdir(task.folder);
}
