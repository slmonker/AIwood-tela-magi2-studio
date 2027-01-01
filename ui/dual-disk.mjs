import fs from 'node:fs';
import path from 'node:path';
import {modelRoles} from './quant.mjs';
import {upstreamInfo} from './upstream.mjs';
import {validDrive,validRole,safeStat,readModel,folderFor,getExisting,stripeSize} from './stripe-layout.mjs';
export {validRole} from './stripe-layout.mjs';

const memo=new Map();
const empty=reason=>({ready:false,reason});
// The page can toggle reads but never supply a drive, path or executable.
export function dualCache(root,role,index,fresh=false,candidate=null){
  if(!validRole(role)||!index)return empty('当前模型未配置双盘缓存');
  const key=JSON.stringify([root,role,index]);
  const saved=memo.get(key);
  if(!candidate&&!fresh&&saved?.until>Date.now())return saved.state;
  function save(state){
    if(memo.size>48)memo.clear();
    if(!candidate)memo.set(key,{state,until:Date.now()+10000});return state;
  }
  const cfg=path.join(root,'dual-disk.local.json');
  try{
    let drive=candidate;
    if(!candidate){
      const st=safeStat(cfg);
      if(!st?.isFile()||st.size>2048)return save(empty('尚未配置双盘缓存'));
      drive=JSON.parse(fs.readFileSync(cfg,'utf8'))[role];
    }
    if(!validDrive(drive))return save(empty('此模型未建立双盘缓存'));
    const model=readModel({files:{[role]:index}},role);
    const {primary,targets,version,id}=model;
    if(primary===drive||!targets.length)return save(empty('请选择匹配的主模型和独立的缓存盘'));
    const existing=getExisting(folderFor(model,drive,'stripe'),model,'stripe');
    if(existing.size!==targets.length||new Set(existing.values()).size!==1)
      return save(empty('缓存不完整或比例不一致，回退单盘'));
    const cycle=existing.values().next().value;
    const size=targets.reduce((n,f)=>n+stripeSize(f,cycle),0);
    return save({ready:true,primary,drive,cycle,count:targets.length,version,id,gb:(size/(1024**3)).toFixed(1)});
  }catch{return save(empty('缓存文件或主模型已变化，回退单盘'))}
}
// A model may also be registered through a junction under another library
// path. Reset those aliases after the worker has committed a new drive.
export function invalidateDual(){memo.clear()}
export function dualStatus(root,files,fresh){
  return Object.fromEntries(modelRoles.map(role=>[role,dualCache(root,role,files[role],fresh)]));
}
export function setDual(child,root,j,live,args){
  for(const key of Object.keys(child))if(key.toUpperCase()==='TELA_MAGI2_STRIPES')delete child[key];
  if(!live||j.check||j.dualDisk!==true||!validRole(j.model))return null;
  const fitq=j.model==='fitq135';
  if(fitq){
    // The FITQ text encoder is a separate native subprocess in the same job.
    const task=args.indexOf('render');
    if(j.engine!=='fitq'||task<1||!/[\\/]fitq[\\/]worker\.py$/i.test(args[task-1]))return null;
  }else if(j.engine==='fitq'||(j.engine==='upstream'&&!upstreamInfo(true).modelRoles.includes(j.model)))return null;
  const key=fitq?'--model':'--checkpoint';
  const pos=args.indexOf(key);
  if(pos<0||!args[pos+1])return null;
  const status=dualCache(root,j.model,args[pos+1],true);
  if(status.ready)child.TELA_MAGI2_STRIPES=folderFor({...status,role:j.model},status.drive,'stripe');
  return status;
}
export function dualLine(line,job){
  const m=/^\[magi2\.dual\] files=(\d+) primary_mib=(\d+) secondary_mib=(\d+) fallback=(\d+)$/.exec(line);
  if(!m)return null;
  const io={primary:Number(m[2]),secondary:Number(m[3]),fallback:Number(m[4])};
  const before=job.diskIO;
  job.diskIO=io;
  if(io.fallback>(before?.fallback||0))return '双盘读取异常，已从主盘重读受影响的分片';
  if(!io.secondary)return '';
  if(!before?.secondary)return '双盘并行读取已生效';
  return '双盘累计读取 · 主盘 '+(io.primary/1024).toFixed(1)+' GiB · 缓存盘 '+(io.secondary/1024).toFixed(1)+' GiB';
}

