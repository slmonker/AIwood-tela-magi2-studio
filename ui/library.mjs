import {maxReferenceImages} from './upstream.mjs';
import {modelLabels,modelRoles,inspectMain} from './quant.mjs';
import {readGGUF} from './gguf.mjs';
import {fitqManifest,isFitqManifest,isFitqPart,inspectFitq,inspectFitqSingle} from './fitq-library.mjs';
import fs from 'node:fs';
import path from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {resolveRuntime} from './runtime.mjs';
import {findRefiner} from './refiner.mjs';
import {previewEnv} from './preview.mjs';

const exec=promisify(execFile);
export const roles=[...modelRoles,'encoder','tokenizer','turbo','stats','ear','wan','lora'];
const names={...Object.fromEntries(modelRoles.map(k=>[k,'MAGI-2 '+modelLabels[k]])),encoder:'Qwen3.5 27B',tokenizer:'Tokenizer',turbo:'Turbo VAE',stats:'音频统计',ear:'音频 VAE',wan:'首帧 VAE',lora:'MAGI-2 LoRA'};
const mainKeys=['block.layers.0.mhc_attn.proj.weight','block.layers.0.attention.sinks','pre_adapter.video_embedder.weight','post_adapter.final_linear_audio.weight'];
const qkv='block.layers.0.attention.linear_qkv';
const indexName=/\.safetensors\.index\.json$/i;
const weights=/\.safetensors$/i;
const shard=/-\d+-of-\d+\.safetensors$/i;
const lower=s=>s.toLowerCase();
const same=(a,b)=>!!a&&!!b&&lower(path.normalize(a))===lower(path.normalize(b));
const size=f=>{try{const s=fs.statSync(f);return s.isFile()?s.size:0}catch{return 0}};
const available=f=>size(f)>0&&!fs.existsSync(f+'.aria2');
const isDir=f=>{try{return fs.statSync(f).isDirectory()}catch{return false}};
const fail=msg=>{throw Error(msg)};
const abs=(root,v)=>{
  if(v===undefined||v==='')return '';
  if(typeof v!=='string'||v.length>2048||/[\x00-\x1f]/.test(v))fail('路径格式不正确');
  v=v.trim().replace(/^"(.*)"$/,'$1');
  if(!v)return '';
  if(/^[\\/]{2}|^[a-z]:(?![\\/])|[<>"|*?]/i.test(v)||v.slice(2).includes(':'))fail('请选择本机文件夹或填写本机路径');
  return path.resolve(root,v);
};
function relative(root,v){
  if(!v)return '';
  const rel=path.relative(root,v);
  return !rel?'.':/^\.\.([\\/]|$)/.test(rel)||path.isAbsolute(rel)?v:rel;
}
const mapped=(keys,src,fn)=>Object.fromEntries(keys.map(k=>[k,fn(src?.[k])]));
function settings(input,fn){
  return {roots:mapped(['main','encoder','extra','lora','refiner','refinerLora'],input.roots,fn),selected:mapped(roles,input.selected,fn),
    disabled:roles.filter(k=>Array.isArray(input.disabled)&&input.disabled.includes(k)&&!input.selected?.[k]),
    runtime:mapped(['studio','cuda','tools','python'],input.runtime,fn)};
}
function defaults(root,cfg){
  const main=cfg.magi||path.join(root,'models');
  const encoder=cfg.comfy?path.join(cfg.comfy,'models','text_encoders'):'';
  return {roots:{main:isDir(main)?main:'',encoder:isDir(encoder)?encoder:'',refiner:'',refinerLora:''}};
}

function limit(){
  return {left:48*1024**2,headers:0,dirs:0,files:0,truncated:false};
}
function charge(cap,n){
  if(n>8*1024**2)fail('索引或文件头大于 8 MiB');
  if(n>cap.left){cap.truncated=true;fail('本次扫描已达到读取上限')}
  cap.left-=n;
}
function header(f,cap){
  if(!available(f))fail('缺失或尚未下载完成');
  if(cap.headers++>=192){cap.truncated=true;fail('文件太多，请缩小目录范围')}
  const fd=fs.openSync(f,'r');
  try{
    const buf=Buffer.alloc(8);
    if(fs.readSync(fd,buf,0,8,0)!==8)fail('文件头不完整');
    const n=Number(buf.readBigUInt64LE());
    if(n<2||n>size(f)-8)fail('无效的 safetensors 文件头');
    charge(cap,n);
    const b=Buffer.alloc(n);
    if(fs.readSync(fd,b,0,n,8)!==n)fail('文件头不完整');
    const tensors=JSON.parse(b.toString('utf8'));
    // Catch truncated single files without loading a weight tensor.
    const len=size(f)-8-n;
    for(const [name,t] of Object.entries(tensors)){
      if(name==='__metadata__')continue;
      const [a,z]=t?.data_offsets||[];
      if(!Number.isSafeInteger(a)||!Number.isSafeInteger(z)||a<0||a>z||z>len)fail('张量数据不完整');
    }
    return tensors;
  }finally{fs.closeSync(fd)}
}

// MAGI-2 config.h and names.cpp. Shapes are [input width, output width].
// The first and last two layers use separate weights for each modality.
const loraWidths={
  'attention.linear_qkv':[6144,10240], 'attention.linear_proj':[8192,6144],
  'mlp.gate_up_proj':[6144,32768], 'mlp.down_proj':[16384,6144],
  'mlp.split_linear':[6144,8192], 'mlp.merge_linear':[8192,6144],
  'mlp.shared_gate_up_proj':[6144,4096], 'mlp.shared_down_proj':[2048,6144],
  'mlp.modality_gate_up_proj':[6144,4096], 'mlp.modality_down_proj':[2048,6144]
};
const factorSuffix=/(?:\.lora_([AaBb])(?:\.(?:([^.]+)\.)?weight)?|\.lora_(down|up)\.(?:([^.]+)\.)?weight|(?:\.lora_linear_layer|[._]lora)\.(down|up)\.weight)$/;
function loraTarget(stem){
  const bare=stem.replace(/^(?:(?:base_model|model|diffusion_model|transformer|unet)\.)+/,'');
  const match=/^(?:block\.)?layers\.([1-9]?\d)\.(attention|mlp)\.([a-z_]+)(?:\.m([012]))?$/.exec(bare)||
    /^(?:lora_unet|lora_transformer|lycoris)_(?:block_)?layers_([1-9]?\d)_(attention|mlp)_([a-z_]+)$/.exec(bare);
  if(!match||+match[1]>=40)return null;
  const [,index,kind,key,slice]=match, edge=+index<2||+index>=38;
  const dims=loraWidths[kind+'.'+key];
  if(!dims||kind==='mlp'&&edge!==['gate_up_proj','down_proj'].includes(key))return null;
  const stacked=edge||key.startsWith('modality_');
  if(slice!==undefined&&(!stacked||!bare.startsWith('layers.')))return null;
  const upstreamOnly=kind==='mlp'&&(key==='split_linear'||key==='merge_linear');
  return {dims,stacked:stacked&&slice===undefined,upstreamOnly};
}
function readLora(file,cap){
  if(!weights.test(file)||shard.test(file))fail('请选择单个 .safetensors 格式的 MAGI-2 LoRA');
  const tensors=header(file,cap),meta=tensors.__metadata__,pairs=new Map(),ranges=[];
  let upstreamOnly=false;
  if(meta?.lora_alpha&&!Number.isFinite(Number(meta.lora_alpha)))fail('LoRA alpha 数值无效');
  for(const [key,t] of Object.entries(tensors)){
    if(key==='__metadata__')continue;
    const [start,end]=t.data_offsets;
    const bytes=({F32:4,BF16:2,F16:2,F8_E4M3:1})[t.dtype];
    if(!bytes||!Array.isArray(t.shape)||!t.shape.every(n=>Number.isSafeInteger(n)&&n>0)||
       t.shape.reduce((total,n)=>total*n,bytes)!==end-start)fail('LoRA 张量类型、维度或数据长度不匹配');
    ranges.push([start,end]);
    if(key.endsWith('.alpha')&&end-start===bytes)continue;
    const suffix=factorSuffix.exec(key);
    if(!suffix)fail('不兼容的 MAGI-2 LoRA 权重');
    const stem=key.slice(0,suffix.index),target=loraTarget(stem);
    if(!target)fail('未识别为 MAGI-2 LoRA 层');
    // A mixed adapter must run as a whole. Older engines could silently
    // apply the other factors while dropping the MoE split/merge projections.
    upstreamOnly||=target.upstreamOnly;
    const down=/^(?:a|down)$/i.test(suffix[1]||suffix[3]||suffix[5]);
    const adapter=suffix[2]||suffix[4]||'',part=down?'a':'b';
    const pair=pairs.get(stem)||{adapter};
    if(pair[part]||adapter!==pair.adapter)fail('LoRA 因子重复或适配器名称不一致');
    const shape=t.shape;
    if((target.stacked?(shape.length!==3||shape[0]!==3):shape.length!==2)||
       (down?shape.at(-1)!==target.dims[0]:shape.at(-2)!==target.dims[1]))fail('MAGI-2 LoRA 层维度不匹配');
    pair[part]=shape.at(down?-2:-1);
    pairs.set(stem,pair);
  }
  if(!pairs.size)fail('未找到 MAGI-2 LoRA 权重');
  for(const {a,b} of pairs.values()){
    if(!a||!b||a!==b)fail('LoRA 的 A/B 权重不完整或秩不一致');
  }
  let offset=0;
  for(const [start,end] of ranges.sort((a,b)=>a[0]-b[0])){
    if(start!==offset)fail('LoRA 张量数据区间重叠或不连续');
    offset=end;
  }
  return {role:'lora',file,name:path.basename(file).replace(weights,''),ok:true,...(upstreamOnly?{upstreamOnly:true}:{}),
    // Studio's suggested sampler setting is separate from the source method.
    steps:/^dmd2_(?:4|6)step$/i.test(meta?.method||'')?6:null,
    signature:createHash('sha256').update(JSON.stringify(tensors)).digest('hex')};
}
export function validateLora(file,engine){
  if(typeof file!=='string'||!path.isAbsolute(file))fail('请选择本机 LoRA 文件的绝对路径');
  const f=abs(process.cwd(),file);
  const item=readLora(f,limit());
  if(item.upstreamOnly&&engine!=='upstream')
    fail('当前主模型或采样方式不支持这个专家层 LoRA，请选择 W4A8、INT8 等模型，或更换 LoRA。');
  return item.file;
}

// Keep LoRA discovery independent of checkpoint scanning. In particular an
// existing paths.local.json can discover new adapters without a full rescan.
function loraCatalog(root,config,prefs,notes=new Set()){
  const {roots,selected}=prefs, choices=[],seen=new Set(),signatures=new Set();
  const cap=limit();
  cap.left=16*1024**2;
  const comfy=config.comfy?path.join(config.comfy,'models','loras'):'';
  const magiDir=/^magi[ ._-]?2(?:$|[ ._-])/i;
  let comfyReal='';
  if(comfy)try{comfyReal=lower(fs.realpathSync.native(comfy))}catch{}
  let error='';
  function add(file,explicit=false){
    try{
      const real=lower(fs.realpathSync.native(file));
      if(seen.has(real))return;
      seen.add(real);
      const {signature,...item}=readLora(file,cap);
      const id=lower(path.basename(file))+'|'+size(file)+'|'+signature;
      if(signatures.has(id))return;
      signatures.add(id);
      choices.push(item);
    }catch(e){
      if(explicit)error=names.lora+' · '+e.message;
      if(explicit||same(file,roots.lora))notes.add(path.basename(file)+' · '+e.message);
    }
  }
  if(selected.lora)add(selected.lora,true);
  const pending=[],dirs=new Set();
  function enqueue(dir,depth=0,filtered=false){
    if(!dir||!isDir(dir)||same(dir,path.parse(dir).root))return;
    let real;
    try{real=lower(fs.realpathSync.native(dir))}catch{return}
    if(dirs.has(real))return;
    if(dirs.size>=32){cap.truncated=true;return}
    dirs.add(real);
    pending.push({dir,depth,filtered:filtered||same(dir,comfy)||real===comfyReal});
  }
  if(roots.lora){
    if(same(roots.lora,path.parse(roots.lora).root))fail('请选择 LoRA 文件夹，避免扫描整个盘符');
    if(isDir(roots.lora))enqueue(roots.lora);
    else if(size(roots.lora))add(roots.lora);
    else notes.add('LoRA 路径不存在或无法访问 '+roots.lora);
  }
  enqueue(path.join(root,'models','loras'));
  enqueue(comfy);
  for(const base of new Set([roots.main,roots.extra,config.magi].filter(Boolean))){
    const dir=isDir(base)?base:size(base)?path.dirname(base):'';
    if(!dir||same(dir,path.parse(dir).root))continue;
    if(/^loras?$/i.test(path.basename(dir)))enqueue(dir);
    for(const name of ['loras','lora','models/loras','ComfyUI/models/loras']){
      const candidate=path.join(dir,name);
      enqueue(candidate,0,isDir(path.join(path.dirname(candidate),'text_encoders')));
    }
    const parent=path.dirname(dir);
    if(!same(parent,path.parse(parent).root)&&/magi[ ._-]?2/i.test(path.basename(dir)))enqueue(path.join(parent,'loras'));
  }
  const hinted=/(?:magi[ ._-]?2|dmd)/i;
  for(const {dir,depth,filtered} of pending){
    let items;
    try{items=fs.readdirSync(dir,{withFileTypes:true})}
    catch{if(same(dir,roots.lora))notes.add('LoRA 文件夹无法读取 '+dir);continue}
    for(const item of items){
      if(item.name.startsWith('.')||/^(node_modules|venv|__pycache__|python_embeded|custom_nodes|outputs?|input|temp|cache)$/i.test(item.name))continue;
      if(filtered&&!hinted.test(item.name))continue;
      const file=path.join(dir,item.name);
      if(item.isDirectory()||item.isSymbolicLink()&&isDir(file)){
        if(depth<3&&(!filtered&&!item.isSymbolicLink()||magiDir.test(item.name)))enqueue(file,depth+1);
      }else if(weights.test(file)&&!shard.test(file)){
        if(cap.headers>=96||cap.left<128){cap.truncated=true;break}
        add(file);
      }
    }
    if(cap.headers>=96||cap.left<128)break;
  }
  if(cap.truncated)notes.add('已限制 LoRA 扫描范围。若有遗漏，请直接选择文件或较小的子目录。');
  return {choices,error};
}
function readModel(f,cap,partNames){
  const indexed=indexName.test(f),dir=path.dirname(f);
  if(!available(f))fail('文件缺失或仍在下载');
  let map,meta,files;
  if(indexed){
    charge(cap,size(f));
    const j=JSON.parse(fs.readFileSync(f,'utf8').replace(/^\uFEFF/,''));
    map=j.weight_map;meta=j.metadata;
    if(!map||typeof map!=='object'||Array.isArray(map))fail('缺少 weight_map 分片表');
    files=[...new Set(Object.values(map))];
    if(!files.length||files.length>4096)fail('索引分片数无效');
    for(const name of files){
      if(typeof name!=='string'||!weights.test(name)||/[\\/:\x00-\x1f]/.test(name)||name.includes('..'))fail('分片必须位于索引所在目录');
      partNames?.add(lower(path.join(dir,name)));
    }
  }else{
    map=header(f,cap);meta=map.__metadata__;files=[path.basename(f)];
    if(meta?.format==='magi2-fitq2-v1'&&meta.layout==='unified_single_file')
      return {...inspectFitqSingle(f,map),name:names.fitq135};
  }
  const has=k=>Object.hasOwn(map,k);
  const prefix=['model.language_model.','language_model.','model.',''].find(p=>
    has(p+'embed_tokens.weight')&&has(p+'layers.0.input_layernorm.weight')&&has(p+'layers.0.linear_attn.A_log')&&has(p+'layers.63.input_layernorm.weight'));
  let role,verify,label;
  if(mainKeys.every(has)){
    // A provisional role is only used for an error row when a shard is missing.
    role=has(qkv+'.weight_codebook')?'w4':has(qkv+'.weight_scale')?'i8':'bf16';
    verify=true;
  }else if(prefix!==undefined){
    role='encoder';verify=prefix+'layers.0.input_layernorm.weight';
  }else if(!indexed&&has('decoder.conv_in.conv.weight')&&has('decoder.conv_out.conv.weight')&&
    map['decoder.conv_in.conv.weight']?.shape?.[1]===48&&map['decoder.conv_out.conv.weight']?.shape?.[0]===12&&
    has('decoder.conv_in.conv.bias')&&has('decoder.conv_out.conv.bias')){
    role='turbo';
  }else if(!indexed&&map.mean?.shape?.[0]===64&&map.std?.shape?.[0]===64&&map.mean.dtype==='F32'&&map.std.dtype==='F32'){
    role='stats';
  }else return null;
  let total=0,found=0,error='';
  for(const name of files){
    const file=path.join(dir,name);
    if(available(file)){found++;total+=size(file)}else if(!error)error='缺少或未下载完成 '+name;
  }
  if(!error&&Number(meta?.total_size)>total)error='分片总大小不足';
  if(verify&&!error){
    try{
      const heads=new Map();
      const location=k=>indexed?path.join(dir,map[k]):f;
      const table=k=>{
        if(!has(k))fail('缺少张量 '+k);
        if(!indexed)return map;
        const file=location(k);
        if(!heads.has(file))heads.set(file,header(file,cap));
        return heads.get(file);
      };
      const tensor=k=>{
        const t=table(k)[k];
        if(!t)fail('索引与分片内容不匹配 '+k);
        return t;
      };
      const quant=stem=>{
        const key=stem+'.comfy_quant';
        if(!has(key)){
          const rep=['.weight','.weight_idx',''].map(k=>stem+k).find(has);
          const shared=rep?table(rep).__metadata__?._quantization_metadata:undefined;
          if(shared){
            const layers=JSON.parse(shared).layers;
            return layers?.[stem]||layers?.['model.diffusion_model.'+stem]||layers?.['diffusion_model.'+stem];
          }
          return undefined;
        }
        const t=tensor(key),[a,z]=t.data_offsets,n=z-a;
        if(t.dtype!=='U8'||n<1||n>4096||t.shape?.length!==1||t.shape[0]!==n)fail('量化描述无效');
        charge(cap,n);
        const fd=fs.openSync(location(key),'r');
        try{
          const h=Buffer.alloc(8),buf=Buffer.alloc(n);
          if(fs.readSync(fd,h,0,8,0)!==8)fail('缺少文件头');
          const off=Number(h.readBigUInt64LE())+8+a;
          if(!Number.isSafeInteger(off)||fs.readSync(fd,buf,0,n,off)!==n)fail('量化描述缺失');
          return JSON.parse(buf.toString('utf8'));
        }finally{fs.closeSync(fd)}
      };
      if(role==='encoder'){
        const t=tensor(verify);
        if(t.shape?.length!==1||t.shape[0]!==5120)return null;
      }else{
        ({role,label}=inspectMain(map,tensor,quant));
      }
    }catch(e){error=e.message}
  }
  return {role,label,file:f,name:names[role],idx:f,expected:files.length,found,total,ok:!error,error};
}

function component(f,cap,partNames,explicit){
  const leaf=path.basename(f);
  if(isFitqManifest(f))return {...inspectFitq(f,cap),name:names.fitq135};
  if((explicit==='fitq135'&&!weights.test(f))||(isFitqPart(f)&&fs.existsSync(path.join(path.dirname(f),fitqManifest))))
    fail('FITQ 1.35 bpw 请选择合并单文件或 '+fitqManifest+'，勿单选分片');
  if(!available(f))fail('缺失或未下载完成');
  if(/\.gguf$/i.test(leaf)){
    const model=readGGUF(f,cap);
    return model?{...model,name:names[model.role],idx:f,file:f,expected:1,found:1,total:size(f),ok:true,error:''}:null;
  }
  if(indexName.test(leaf)||weights.test(leaf))return readModel(f,cap,partNames);
  let role;
  if(/^tokenizer\.json$/i.test(leaf))role='tokenizer';
  else if(/^vocab\.json$/i.test(leaf)&&available(path.join(path.dirname(f),'merges.txt')))role='tokenizer';
  else if(leaf.endsWith('.pyt')&&(explicit==='ear'||/ear|audio/i.test(leaf)))role='ear';
  else if(leaf.endsWith('.pth')&&(explicit==='wan'||/wan.*vae|vae.*wan/i.test(leaf)))role='wan';
  if(role)return {role,file:f,name:names[role],ok:true};
  return null;
}
function priority(f){
  const leaf=path.basename(f);
  return isFitqManifest(leaf)?-1:indexName.test(leaf)?0:/^tokenizer\.json$/i.test(leaf)?1:/magi|fitq|qwen3[._-]?5.*27b|ear.*vae|wan.*vae|turbo|audio_latent_stats|^model\.safetensors$/i.test(leaf)?2:3;
}
function collect(start,cap,notes){
  const files=[];
  if(!start)return files;
  if(size(start))return [start];
  if(!isDir(start)){notes.add('目录不存在或无法访问 '+start);return files}
  if(same(start,path.parse(start).root))fail('请选择存放模型的文件夹，避免扫描整个盘符');
  let base=start;
  for(const child of ['ComfyUI/models','models']){
    const nested=path.join(base,child);
    if(isDir(path.join(nested,'text_encoders'))||isDir(path.join(nested,'diffusion_models'))){base=nested;break}
  }
  const comfy=isDir(path.join(base,'text_encoders'))&&isDir(path.join(base,'diffusion_models'));
  const pending=[[base,0]];
  for(let i=0;i<pending.length;i++){
    if(cap.dirs++>=160||cap.files>=5000){cap.truncated=true;break}
    const [dir,depth]=pending[i];
    let items;
    try{items=fs.readdirSync(dir,{withFileTypes:true})}catch{notes.add('目录无法读取 '+dir);continue}
    items.sort((a,b)=>priority(a.name)-priority(b.name));
    const hasFitq=items.some(it=>isFitqManifest(it.name));
    const fitqParts=hasFitq||items.some(it=>/^moe_layer_\d+\.safetensors$/i.test(it.name));
    if(fitqParts&&!hasFitq)notes.add('FITQ 缺少 '+fitqManifest+' · '+dir);
    for(const item of items){
      if(fitqParts&&isFitqPart(item.name))continue;
      const f=path.join(dir,item.name);
      if(item.name.startsWith('.')||/^(node_modules|venv|python_embeded|custom_nodes|__pycache__|logs|output[s]?|input|temp|cache|loras?|controlnet|checkpoints_backup)$/i.test(item.name))continue;
      if(item.isDirectory()||item.isSymbolicLink()&&isDir(f)){
        if(comfy&&depth===0&&!/^(diffusion_models|text_encoders|vae|unet|tokenizers?|fitq.*|magi.?2.*)$/i.test(item.name))continue;
        // Named model junctions are common in ComfyUI. Do not walk arbitrary links.
        if(item.isSymbolicLink()&&!/magi.?2|fitq|qwen|text_encoder|turbo_vae/i.test(item.name))continue;
        if(depth<3&&pending.length<160)pending.push([f,depth+1]);
        else cap.truncated=true;
      }else if(isFitqManifest(f)||indexName.test(f)||/\.gguf$/i.test(f)||weights.test(f)&&!shard.test(f)||/\.py[t]$|\.pth$|^(tokenizer|vocab)\.json$/i.test(item.name)){
        if(++cap.files>5000){cap.truncated=true;break}
        files.push(f);
      }
    }
  }
  return files;
}

export function discover(root,raw={},config={}){
  const prefs=settings(raw,v=>abs(root,v));
  if(prefs.selected.fitq135&&isDir(prefs.selected.fitq135))
    prefs.selected.fitq135=path.join(prefs.selected.fitq135,fitqManifest);
  const choices=Object.fromEntries(roles.map(k=>[k,[]]));
  const notes=new Set(),visited=new Set(),parts=new Set();
  choices.lora=loraCatalog(root,config,prefs,notes).choices;
  const add=(f,cap,explicit)=>{
    if(parts.has(lower(f))&&!explicit)return;
    if(!explicit&&/^vocab\.json$/i.test(path.basename(f))&&available(path.join(path.dirname(f),'tokenizer.json')))return;
    try{
      // A junction and its backing directory can be part of the same library.
      // Keep the user's selected spelling and show the physical file only once.
      const key=isFitqManifest(f)?lower(path.join(fs.realpathSync.native(path.dirname(f)),fitqManifest)):lower(fs.realpathSync.native(f));
      if(visited.has(key))return;
      const obj=component(f,cap,parts,explicit);
      if(!obj){
        if(explicit||Object.values(prefs.roots).some(r=>same(r,f)))notes.add('未识别为兼容组件 '+f);
        return;
      }
      visited.add(key);
      choices[obj.role].push(obj);
      if(!obj.ok)notes.add(obj.name+' · '+obj.error);
    }catch(e){
      if(explicit||indexName.test(f)||/magi.?2|fitq|\.gguf$/i.test(path.basename(f))||Object.values(prefs.roots).some(r=>same(r,f)))notes.add(path.basename(f)+' · '+e.message);
    }
  };
  // Explicit files remain available even if their folder is outside the roots.
  for(const role of roles){
    const f=prefs.selected[role];
    if(f&&role!=='lora')add(f,limit(),role);
  }
  const cap=limit();
  const files=new Set();
  for(const base of new Set([prefs.roots.main,prefs.roots.encoder,prefs.roots.extra])){
    for(const f of collect(base,cap,notes))files.add(f);
  }
  // If a single variant directory was chosen, also check well-known sibling
  // components. Never enumerate the parent or another volume.
  for(const base of [prefs.roots.main,prefs.roots.encoder].filter(Boolean)){
    const dir=isDir(base)?base:path.dirname(base);
    if(![...files].some(f=>same(path.dirname(f),dir)&&(isFitqManifest(f)||indexName.test(f)||/\.gguf$/i.test(f)||weights.test(f))))continue;
    const parent=path.dirname(dir);
    if(same(parent,path.parse(parent).root))continue;
    for(const rel of ['text_encoder/tokenizer.json','tokenizer/tokenizer.json','turbo_vae/model.safetensors',
      'ear_vae.pyt','Wan2.2_VAE.pth','audio_latent_stats.safetensors','MAGI-2-INT8-ConvRot/audio_latent_stats.safetensors']){
      const candidate=path.join(parent,rel);
      if(available(candidate))files.add(candidate);
    }
  }
  const ordered=[...files].sort((a,b)=>priority(a)-priority(b));
  for(const f of ordered){
    if(cap.headers>=192||cap.left<128){cap.truncated=true;break}
    if(parts.has(lower(f)))continue;
    add(f,cap);
  }
  if(cap.truncated)notes.add('已限制扫描范围。若有遗漏，请直接选中对应的模型子目录或文件。');
  for(const role of roles){
    const list=choices[role];
    const picked=prefs.selected[role];
    const weight=item=>{
      let rank=item.ok?0:100;
      if(role==='encoder'){
        if(prefs.roots.encoder&&(same(item.file,prefs.roots.encoder)||lower(item.file).startsWith(lower(prefs.roots.encoder+path.sep))))rank-=10;
        if(/w4a8.*int/i.test(path.basename(item.file)))rank-=3;
      }
      if(role==='tokenizer'){
        if(same(path.dirname(item.file),path.dirname(prefs.selected.encoder||'~')))rank-=5;
        if(path.basename(item.file)==='tokenizer.json')rank-=1;
        if(/text_encoder|qwen3[._-]?5/i.test(item.file))rank-=2;
      }
      return rank;
    };
    list.sort((a,b)=>weight(a)-weight(b));
    const match=list.find(i=>same(i.file,picked));
    if(picked&&!match)notes.add(names[role]+' 没有匹配到选定文件，请重新选择');
    const first=role==='fitq135'?list.find(it=>it.ok):list[0];
    prefs.selected[role]=match?.file||(picked||prefs.disabled.includes(role)?'':first?.file||'');
  }
  return {modelLabels,prefs,choices,notes:[...notes].slice(0,12)};
}

function resolveFiles(root,config,prefs){
  const components={},errors={};
  const adapters=loraCatalog(root,config,prefs);
  if(adapters.error)errors.lora=adapters.error;
  else if(!prefs.disabled.includes('lora')&&adapters.choices.length){
    components.lora=adapters.choices[0];
    prefs.selected.lora=components.lora.file;
  }
  for(const role of roles){
    const f=prefs.selected[role];
    if(!f||role==='lora')continue;
    try{
      const item=component(f,limit(),null,role);
      if(!item||item.role!==role)fail('类型或结构不匹配');
      if(!item.ok)fail(item.error);
      components[role]=item;
    }catch(e){errors[role]=names[role]+' · '+e.message}
  }
  const runtime=resolveRuntime(root,config,prefs.runtime);
  const files=Object.fromEntries(roles.map(k=>[k,components[k]?.file||'']));
  if(files.tokenizer)files.tokenizer=path.dirname(files.tokenizer);
  const models=Object.fromEntries(modelRoles.map(k=>[k,components[k]||{
    name:names[k],ok:false,idx:prefs.selected[k],error:errors[k]||'未选择'
  }]));
  const info={modelLabels,models,root:prefs.roots.main,extraRoot:prefs.roots.extra,refinerRoot:prefs.roots.refiner,refinerLoraRoot:prefs.roots.refinerLora,encoderFile:files.encoder,encoder:!!files.encoder&&!!files.tokenizer,
    turbo:!!files.turbo,audio:!!files.stats&&!!files.ear,image:!!files.wan,python:!!runtime.python,
    ffmpeg:!!runtime.ffmpeg,cudaReady:runtime.cudaReady,pathsVersion:1,paths:prefs.selected,pathErrors:errors,
    loras:adapters.choices.map(({file:path,name,steps,upstreamOnly})=>
      ({path,name,steps,...(upstreamOnly?{upstreamOnly}:{})})),runtimeInfo:runtime};
  return {files,runtime,info};
}
export function library(root,config){
  const local=path.join(root,'paths.local.json');
  let prefs,cache,readAt=0,loadProblem='';
  function load(){
    if(prefs)return;
    if(fs.existsSync(local)){
      try{
        if(size(local)>128*1024)fail('配置文件过大');
        prefs=settings(JSON.parse(fs.readFileSync(local,'utf8')),v=>abs(root,v));
      }catch{prefs=settings({},v=>v||'');loadProblem='无法读取已保存的路径，请重新选择。'}
    }else{
      // Preserve old installations without scanning the user's ComfyUI library.
      const base=defaults(root,config);
      const te=base.roots.encoder;
      let legacy='';
      if(te)try{
        const preferred=fs.readdirSync(te).find(f=>/qwen3[._-]?5.*27b.*w4a8.*int.*\.safetensors$/i.test(f)&&!shard.test(f));
        if(preferred)legacy=path.join(te,preferred);
      }catch{}
      if(legacy&&available(legacy)){
        base.selected={encoder:legacy};
        base.roots.encoder='';
      }
      prefs=discover(root,base,config).prefs;
      if(legacy&&available(legacy))prefs.roots.encoder=te;
    }
  }
  function snapshot(force=false){
    load();
    if(!cache||force||Date.now()-readAt>120000){
      cache=resolveFiles(root,config,prefs);
      readAt=Date.now();
    }
    return cache;
  }
  function view(){
    load();
    return {modelLabels,prefs,notes:loadProblem?[loadProblem]:[],runtime:snapshot().runtime};
  }
  function inspectRefiner(next,runtime){
    const {main,extra,refiner,refinerLora}=next.roots;
    return findRefiner(root,config,{files:next.selected,runtime,info:{
      root:main,extraRoot:extra,refinerRoot:refiner,refinerLoraRoot:refinerLora
    }}).info;
  }
  function preview(input){
    const result=discover(root,input,config);
    const runtime=resolveRuntime(root,config,result.prefs.runtime);
    return {...result,runtime,refiner:inspectRefiner(result.prefs,runtime)};
  }
  function persist(next,checked=null){
    const tmp=path.join(root,'.paths-'+randomUUID()+'.tmp');
    const saved=settings(next,v=>relative(root,v));
    try{
      fs.writeFileSync(tmp,JSON.stringify(saved,null,2)+'\n',{flag:'wx',encoding:'utf8'});
      fs.renameSync(tmp,local);
    }finally{try{fs.unlinkSync(tmp)}catch{}}
    prefs=next;cache=checked;readAt=Date.now();loadProblem='';
  }
  function validateRefiner(info,previous={}){
    if(info.root&&info.root!==previous.refiner&&info.modelIssue)fail(info.modelIssue);
    if(info.loraRoot&&info.loraRoot!==previous.refinerLora&&info.loraIssue)fail(info.loraIssue);
  }
  function refinerFolders(roots,save=false){
    load();
    // Only these two keys belong to this editor. Preserve all other local choices.
    const next={...prefs,roots:{...prefs.roots}};
    if(!roots||!['refiner','refinerLora'].some(k=>Object.hasOwn(roots,k)))fail('请指定精修目录，留空可恢复自动识别。');
    for(const key of ['refiner','refinerLora']){
      if(Object.hasOwn(roots,key))next.roots[key]=abs(root,roots[key]);
    }
    const runtime=resolveRuntime(root,config,next.runtime);
    const refiner=inspectRefiner(next,runtime);
    if(save){
      if(loadProblem)fail(loadProblem+' 请先在「模型目录」中恢复本机设置。');
      validateRefiner(refiner);
      persist(next);
    }
    return {prefs:next,refiner};
  }
  function save(input){
    load();
    const next=settings(input,v=>abs(root,v));
    const checked=resolveFiles(root,config,next);
    if(Object.keys(checked.info.pathErrors).length)fail(Object.values(checked.info.pathErrors).join('，'));
    if(!modelRoles.some(k=>checked.files[k]))fail('请先选择一个完整的 MAGI-2 主模型');
    // An unchanged optional Refiner folder on a detached drive cannot block stage one.
    validateRefiner(inspectRefiner(next,checked.runtime),prefs.roots);
    persist(next,checked);
    return view();
  }
  return {snapshot,view,preview,save,refinerFolders};
}

const mediaExtensions={
  audio:['.wav','.mp3','.flac','.ogg','.m4a','.aac','.opus'],
  image:['.png','.jpg','.jpeg','.webp'],
  video:['.mp4','.mov','.mkv','.webm','.m4v','.avi']
};
export function referencePath(kind,value){
  if(kind!=='image'&&kind!=='video'&&kind!=='audio')fail('请选择图片、视频或音频作为参考素材。');
  if(typeof value!=='string'||value.length>2048||!(/^[a-z]:[\\/][^\\/]/i.test(value))||
     /[\x00-\x1f\x7f"<>|*?:]/.test(value.slice(2)))fail('参考素材必须使用带盘符的本机绝对路径。');
  for(const part of value.slice(3).split(/[\\/]/)){
    if(!part||/[. ]$/.test(part)||/^(con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[0-9¹²³])(?:\.|$)/i.test(part))
      fail('参考素材路径含无效的文件名或目录名。');
  }
  if(!mediaExtensions[kind].includes(path.win32.extname(value).toLowerCase()))
    fail(kind==='audio'?'参考音频请使用 WAV、MP3、FLAC、OGG、M4A、AAC 或 OPUS。':kind==='image'?'参考图片请使用 PNG、JPG、JPEG 或 WebP。':'参考视频请使用 MP4、MOV、MKV、WebM、M4V 或 AVI。');
  return path.win32.normalize(value);
}
export async function pickReference(kind,multiple=false,signal,lang){
  if(kind!=='image'&&kind!=='video'&&kind!=='audio')fail('未知的参考素材类型。');
  const filter=(kind==='audio'?'Audio':kind==='image'?'Images':'Videos')+'|'+mediaExtensions[kind].map(ext=>'*'+ext).join(';');
  const many=kind==='image'&&multiple===true;
  const result=await chooseLocal('file','',filter,many,signal,lang);
  if(many){
    const paths=result.path?result.path.split('\n').map(file=>referencePath(kind,file)):[];
    if(paths.length>maxReferenceImages)fail('一次最多选择 '+maxReferenceImages+' 张图片。');
    return {paths};
  }
  return {path:result.path?referencePath(kind,result.path):''};
}
export async function pickLocal({kind,role,start,lang},signal){
  if(kind!=='folder'&&kind!=='file')fail('未知的选择类型');
  const filters={fitq135:fitqManifest+';*.safetensors',gguf:'*.gguf',encoder:'*.safetensors;*.safetensors.index.json;*.gguf',ear:'*.pyt',wan:'*.pth',tokenizer:'tokenizer.json;vocab.json',stats:'*.safetensors',turbo:'*.safetensors',lora:'*.safetensors'};
  if(kind==='file'&&!roles.includes(role))fail('未知组件');
  return chooseLocal(kind,start,'Model|'+(filters[role]||'*.safetensors;*.safetensors.index.json'),false,signal,lang);
}
let picking=false;
async function chooseLocal(kind,start,filter,multiple,signal,lang){
  const english=lang==='en';
  if(process.platform!=='win32')fail('请在文本框中填入本机路径');
  if(signal?.aborted)return {path:''};
  if(picking)fail('已有一个选择窗口，请先完成选择');
  let dir=abs(process.cwd(),start);
  if(dir&&!isDir(dir))dir=path.dirname(dir);
  const shell=path.join(process.env.SystemRoot||'C:\\Windows','System32','WindowsPowerShell','v1.0','powershell.exe');
  // Pass the initial directory only through the environment. No user path is
  // evaluated as code. A standard desktop dialog returns a path, not a file upload.
  const code=[
    '$ErrorActionPreference="Stop"',
    'Add-Type -AssemblyName System.Windows.Forms',
    '[System.Windows.Forms.Application]::EnableVisualStyles()',
    '$owner=New-Object System.Windows.Forms.Form',
    '$owner.Text="TELA · '+(kind==='folder'?(english?'Choose folder':'选择文件夹'):(english?'Choose file':'选择文件'))+'"',
    '$owner.StartPosition="CenterScreen";$owner.FormBorderStyle="FixedDialog"',
    '$owner.ShowInTaskbar=$true;$owner.MaximizeBox=$false;$owner.MinimizeBox=$false',
    '$owner.Width=280;$owner.Height=92',
    '$caption=New-Object System.Windows.Forms.Label',
    '$caption.Text="'+(english?'Select an item, or press Esc to cancel.':'请在系统窗口中选择，或按 Esc 取消。')+'";$caption.Dock="Fill";$caption.TextAlign="MiddleCenter"',
    '$owner.Controls.Add($caption)',
    // Raise the owner *after* the native dialog opens. Windows also raises
    // its owned windows. A transparent tool window has no Alt+Tab entry.
    '$raise=New-Object System.Windows.Forms.Timer',
    '$raise.Interval=180',
    '$raise.Add_Tick({$raise.Stop();$owner.TopMost=$true})',
    kind==='folder'?'$d=New-Object System.Windows.Forms.FolderBrowserDialog;$d.ShowNewFolderButton=$false;$d.SelectedPath=$env:TELA_PICK_DIR':
      '$d=New-Object System.Windows.Forms.OpenFileDialog;$d.CheckFileExists=$true;$d.Multiselect='+(multiple?'$true':'$false')+';$d.Filter=$env:TELA_PICK_FILTER;$d.InitialDirectory=$env:TELA_PICK_DIR',
    kind==='folder'?'$d.Description=$owner.Text':'$d.Title=$owner.Text',
    // windowsHide hides the process's first ShowWindow call, including forms.
    'try{$owner.Show();$owner.Hide();$owner.Show();$owner.Activate();$raise.Start();if($d.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK){',
    kind==='folder'?'$p=$d.SelectedPath':multiple?'$p=$d.FileNames -join [char]10':'$p=$d.FileName',
    '[Console]::Out.Write([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($p)))',
    '}}finally{$raise.Dispose();$d.Dispose();$owner.Dispose()}'
  ].join('\n');
  picking=true;
  try{
    const {stdout}=await exec(shell,['-NoProfile','-NonInteractive','-STA','-EncodedCommand',Buffer.from(code,'utf16le').toString('base64')],
      {windowsHide:true,signal,timeout:120000,maxBuffer:multiple?512*1024:32768,env:{...previewEnv(process.env),TELA_PICK_DIR:isDir(dir)?dir:'',
        TELA_PICK_FILTER:filter}});
    return {path:Buffer.from(stdout.trim(),'base64').toString('utf8')};
  }catch{
    if(signal?.aborted)return {path:''};
    fail('系统选择窗口未能打开或已超时，请重试或直接填写本机路径')
  }
  finally{picking=false}
}
