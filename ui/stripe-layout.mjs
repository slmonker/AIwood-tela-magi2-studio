import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {modelRoles} from './quant.mjs';
import {inspectFitq,isFitqManifest} from './fitq-library.mjs';

// Only a resolved main-model entry from the library can be selected. The renderer
// and the copy worker compute the layout independently of browser input.
export const validRole=role=>modelRoles.includes(role);
export const validDrive=d=>typeof d==='string'&&/^[A-Z]$/.test(d);
export const cycles=Object.freeze([2,3,4,6,8,10,12]);
const block=2**21, minFile=32*2**20;
export const stripeSize=(file,cycle)=>Math.floor(file.size/(block*cycle))*block;
const legacyNames=Array.from({length:41},(_,i)=>'model-'+String(i+1).padStart(5,'0')+'-of-00041.safetensors');
const requireThat=(ok,message)=>{if(!ok)throw new Error(message)};
const device=/^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])$/iu;
function checkName(name){
  requireThat(typeof name==='string'&&name.length>0&&name.length<=248&&name.trim()===name&&
    !name.includes('..')&&!name.endsWith('.')&&!/[<>:"/\\|?*\x00-\x1f\uD800-\uDFFF]/u.test(name)&&
    !device.test(name.split('.')[0].trim()),'分片或模型文件名不符合本机规则，所有文件必须与索引在同一目录。');
}
export function safeStat(file){
  const s=fs.lstatSync(file,{throwIfNoEntry:false});
  if(s)requireThat(!s.isSymbolicLink()&&fs.realpathSync.native(file).toLowerCase()===file.toLowerCase(),'路径含重定向，无法使用。');
  return s;
}
function regular(file){
  const s=safeStat(file);
  requireThat(s?.isFile()&&Number.isSafeInteger(s.size)&&s.size>0&&!fs.existsSync(file+'.aria2'),
              '模型文件缺失、为空或尚未下载完成 '+path.basename(file));
  return s;
}
function indexedFiles(source,size){
  requireThat(size<=64*2**20,'主模型索引超过 64 MiB。');
  const map=JSON.parse(fs.readFileSync(source,'utf8').replace(/^\uFEFF/,''))?.weight_map;
  requireThat(map&&typeof map==='object'&&!Array.isArray(map),'主模型索引缺少分片表。');
  const unique=new Set(Object.values(map));
  requireThat(unique.size>0&&unique.size<=4096,'主模型分片数量超出支持范围。');
  const keys=new Set();
  for(const name of unique){
    checkName(name);
    // Safetensors::load_index uses a case-sensitive suffix for shard entries.
    requireThat(name.endsWith('.safetensors')&&!keys.has(name.toUpperCase()),'分片必须以 .safetensors 结尾，名称不得存在大小写冲突。');
    keys.add(name.toUpperCase());
  }
  return {map,unique};
}
export function readModel(snapshot,role){
  requireThat(validRole(role),'请选择已识别的 MAGI-2 主模型。');
  const input=snapshot.files[role];
  requireThat(typeof input==='string'&&input,'请先在模型目录中选择完整的主模型。');
  requireThat(/^[a-z]:[\\/]/i.test(input)&&!input.slice(2).includes(':')&&!/(^|[\\/])\.{1,2}([\\/]|$)/.test(input),'仅支持本机磁盘上的权重。');
  const selected=path.normalize(input);
  checkName(path.basename(selected));
  // Existing model libraries may use a directory junction. Resolve it once and
  // pass only the physical canonical path to the worker, never a linked file.
  requireThat(fs.lstatSync(selected).isFile(),'主模型索引或单文件不能是链接。');
  const source=fs.realpathSync.native(selected);
  requireThat(/^[a-z]:\\/i.test(source),'主模型必须位于本机磁盘。');
  const stat=regular(source);
  const base=path.dirname(source),name=path.basename(source);
  checkName(name);
  let names=[name],indexName=null,version='v2';
  if(role==='fitq135'&&isFitqManifest(source)){
    const state=inspectFitq(source);
    requireThat(state.ok,state.error||'FITQ 清单或专家层不完整。');
    indexName=name;
    names=['core.safetensors',...Array.from({length:36},(_,i)=>'moe_layer_'+String(i+2).padStart(2,'0')+'.safetensors')];
  }else if(role!=='fitq135'&&role!=='gguf'&&/\.safetensors\.index\.json$/i.test(name)){
    const {map,unique}=indexedFiles(source,stat.size);
    indexName=name;
    if((role==='w4'||role==='i8')&&name==='model.safetensors.index.json'&&unique.size===41&&legacyNames.every(n=>unique.has(n))){
      const suffix=role==='w4'?'.weight_codebook':'.weight_scale';
      requireThat(Object.keys(map).some(t=>t.endsWith(suffix)),'分片索引与所选量化类型不匹配。');
      version='v1';names=legacyNames;
    }else names=[...unique].sort();
  }else{
    requireThat(role==='gguf'?/\.gguf$/i.test(name):/\.safetensors$/i.test(name),'请重新选择与主模型格式一致的权重。');
  }
  const links=new Set();
  function checkIdentity(file,s){
    if(s.nlink>1){
      const full=fs.lstatSync(file,{bigint:true});
      const key=full.dev+':'+full.ino;
      requireThat(!links.has(key),'多个分片指向同一个文件。');
      links.add(key);
    }
  }
  if(indexName)checkIdentity(source,stat);
  const files=names.map((name,i)=>{
    const file=path.join(base,name),s=regular(file);
    checkIdentity(file,s);
    // Some distributions have the same 41 names but use a different layer
    // layout. Preserve v1 only for the original 36 large expert banks.
    if(version==='v1'&&(s.size>4*2**30)!==(i>=3&&i<39))version='v2';
    return {file,name,size:s.size};
  });
  const targets=version==='v1'?files.slice(3,39):
    files.filter(f=>f.size>=minFile&&!(role==='fitq135'&&indexName&&f.name==='core.safetensors'));
  const id=version==='v1'?'':createHash('sha256').update(source,'utf8').digest('hex').slice(0,16);
  const python=snapshot.runtime?.python||snapshot.runtime?.fitqPython;
  const indexSize=indexName?stat.size:0;
  requireThat(Number.isSafeInteger(files.reduce((n,f)=>n+f.size,indexSize)),'模型大小超出可计算范围。');
  return {role,source,primary:source[0].toUpperCase(),files,targets,indexName,indexSize,version,id,python};
}
export function folderFor(model,drive,mode){
  const {role,version,id}=model;
  requireThat(validRole(role)&&validDrive(drive)&&['stripe','full'].includes(mode)&&
    (version==='v1'?id===''&&(role==='w4'||role==='i8'):version==='v2'&&/^[0-9a-f]{16}$/.test(id)),'缓存目录参数不正确。');
  const family=mode==='stripe'?['TELA-MAGI2-Cache',version]:['TELA-MAGI2-Models'];
  return path.win32.join(drive+':\\',...family,role,id);
}

// A marker is usable only with both exact Windows file identities, sizes and
// modification times. The copy worker checks the payload digest before activation.
function matches(st,raw,k){
  return st.dev===raw.readBigUInt64LE(k)&&st.ino===raw.readBigUInt64LE(k+8)&&st.size===raw.readBigUInt64LE(k+16)&&
    st.mtimeNs/100n+116444736000000000n===raw.readBigUInt64LE(k+24);
}
export function getExisting(folder,model,mode){
  const found=new Map();
  let dir=path.parse(folder).root;
  for(const part of folder.slice(dir.length).split(path.sep)){
    dir=path.join(dir,part);
    const st=safeStat(dir);
    if(!st)return found;
    requireThat(st.isDirectory(),'目标位置已被文件占用。');
  }
  const entries=mode==='stripe'?model.targets:model.indexName?
    model.files.concat([{name:model.indexName,size:model.indexSize}]):model.files;
  for(const file of entries){
    const target=path.join(folder,file.name);
    if(mode==='full'){
      const st=safeStat(target);
      if(!st)continue;
      requireThat(st.isFile()&&st.size===file.size,'目标有同名文件且大小不同，已禁止覆盖。');
      found.set(file.name,1);
    }else{
      const data=safeStat(target+'.stripe'),tag=safeStat(target+'.ready');
      if(!data&&!tag)continue;
      requireThat(data?.isFile()&&tag?.isFile()&&tag.size===112,'已有缓存不完整，请检查目标文件。');
      const raw=fs.readFileSync(target+'.ready');
      const st=fs.lstatSync(file.file,{bigint:true});
      const dest=fs.lstatSync(target+'.stripe',{bigint:true});
      const c=Number(raw.readBigUInt64LE(8));
      requireThat(raw.length===112&&raw.readBigUInt64LE(0)===0x3153454c49544f46n&&cycles.includes(c)&&
        st.isFile()&&dest.isFile()&&st.dev!==dest.dev&&matches(st,raw,16)&&matches(dest,raw,48)&&
        data.size===stripeSize(file,c),'权重或缓存已变化，已保留原文件。');
      found.set(file.name,c);
    }
  }
  return found;
}
