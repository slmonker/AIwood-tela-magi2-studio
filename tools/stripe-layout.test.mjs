import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {modelRoles} from '../ui/quant.mjs';
import {readModel,folderFor,validRole,stripeSize} from '../ui/stripe-layout.mjs';
import {createTransfer} from '../ui/transfer.mjs';
import {dualCache,setDual} from '../ui/dual-disk.mjs';

const win=(name,fn)=>test(name,{skip:process.platform!=='win32'},fn);
const MiB=2**20;
// Use tiny local files with mocked metadata. All access to the virtual secondary
// volume is intercepted, including reads of its identity markers.
function fixture(t){
  const root=fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(),'tela-layout-')));
  const drive=root[0].toUpperCase()==='Z'?'Y':'Z',prefix=drive+':\\';
  const virtual=name=>typeof name==='string'&&name.startsWith(prefix);
  const sizes=new Map(),remote=new Map(),markers=new Map();
  const lstat=fs.lstatSync,real=fs.realpathSync.native,read=fs.readFileSync;
  const write=(name,content='tiny',size=null)=>{
    const file=path.join(root,name);
    fs.writeFileSync(file,content);
    if(size)sizes.set(file,size);
    return file;
  };
  t.after(()=>{for(const entry of fs.readdirSync(root))fs.unlinkSync(path.join(root,entry));fs.rmdirSync(root)});
  t.mock.method(fs.realpathSync,'native',(name,opts)=>virtual(name)?name:real(name,opts));
  t.mock.method(fs,'readFileSync',(name,opts)=>virtual(name)?markers.get(name):read(name,opts));
  t.mock.method(fs,'lstatSync',(file,opts)=>{
    const v=virtual(file);
    if(v&&!remote.has(file))return undefined;
    const s=lstat(v?remote.get(file):file,opts);
    if(!s)return s;
    if(v)s.dev=opts?.bigint?s.dev+1n:s.dev+1;
    if(sizes.has(file))s.size=opts?.bigint?BigInt(sizes.get(file)):sizes.get(file);
    return s;
  });
  function stage(model,f,cycle){
    const folder=folderFor(model,drive,'stripe');
    for(let dir=folder;dir!==prefix;dir=path.dirname(dir))remote.set(dir,root);
    const key=path.join(folder,f.name),tag=key+'.ready',out=key+'.stripe';
    for(const [file,size] of [[out,stripeSize(f,cycle)],[tag,112]]){
      sizes.set(file,size);remote.set(file,write('fake-'+remote.size));
    }
    const marker=Buffer.alloc(112);
    const info=file=>{
      const s=fs.lstatSync(file,{bigint:true});
      return [s.dev,s.ino,s.size,s.mtimeNs/100n+116444736000000000n];
    };
    [0x3153454c49544f46n,BigInt(cycle),...info(f.file),...info(out)].forEach((n,i)=>marker.writeBigUInt64LE(n,i*8));
    markers.set(tag,marker);
    return marker;
  }
  const files={},snapshot={files,runtime:{python:'mock'}};
  const model=role=>readModel(snapshot,role);
  const service=createTransfer({root,source:()=>snapshot,occupied:()=>false,inventory:async()=>[
    {drive:root[0].toUpperCase(),disk:0,free:100*2**30,format:'NTFS'},
    {drive,disk:1,free:100*2**30,format:'NTFS'}]});
  const plans=async role=>(await service.describe(role)).drives.find(d=>d.drive===drive).plans;
  return {write,files,drive,root,stage,model,plans,sizes};
}
win('All registered main roles support a verified single file with a separate v2 directory',async t=>{
  const {write,files,drive,root,stage,model,plans}=fixture(t);
  write('dual-disk.local.json',JSON.stringify(Object.fromEntries(modelRoles.map(k=>[k,drive]))));
  for(const role of modelRoles){
    const name='模型 '+role+(role==='gguf'?'.gguf':'.safetensors');
    files[role]=write(name,'tiny',33*MiB);
    const m=model(role);
    assert.equal(m.version,'v2');assert.equal(m.indexSize,0);
    assert.equal(m.id,createHash('sha256').update(files[role]).digest('hex').slice(0,16));
    const p=await plans(role);
    assert.equal(p[0].folder,path.join(drive+':\\','TELA-MAGI2-Cache','v2',role,m.id));
    assert.equal(p.at(-1).folder,path.join(drive+':\\','TELA-MAGI2-Models',role,m.id));
    assert.equal(p.at(-1).size,33*MiB);
    assert.equal(p[0].size,16*MiB);
    stage(m,m.files[0],2);
    const child={};const fitq=role==='fitq135';
    const args=fitq?[path.join(root,'tools','fitq','worker.py'),'render','--model',files[role]]:['render','--checkpoint',files[role]];
    const job={engine:fitq?'fitq':'compat',model:role,dualDisk:true};
    const status=setDual(child,root,job,true,args);
    assert.equal(status.ready,true,role+' '+status.reason);
    assert.equal(child.TELA_MAGI2_STRIPES,p[0].folder);
    assert.equal(setDual(child,root,{...job,check:true},true,args),null);
    assert.equal(child.TELA_MAGI2_STRIPES,undefined);
    assert.equal(setDual(child,root,job,true,['studio-encode','file']),null);
    if(['qtip2','qmix','e8p2','fitq135'].includes(role))assert.equal(setDual(child,root,{...job,engine:'upstream'},true,args),null);
    else assert.equal(setDual(child,root,{...job,engine:'upstream'},true,args).ready,true);
  }
});
win('Original 41-shard W4A8 and INT8 retain v1 while other size distributions use v2',t=>{
  const {write,files,model,sizes,drive}=fixture(t);
  const names=Array.from({length:41},(_,i)=>'model-'+String(i+1).padStart(5,'0')+'-of-00041.safetensors');
  const paths=names.map((name,i)=>write(name,'tiny',i>=3&&i<39?5*2**30:33*MiB));
  for(const role of ['w4','i8']){
    const suffix=role==='w4'?'.weight_codebook':'.weight_scale';
    const weight_map=Object.fromEntries(names.map((name,i)=>['layer.'+i+suffix,name]));
    files[role]=write('model.safetensors.index.json',JSON.stringify({weight_map}));
    const old=model(role);
    assert.equal(old.version,'v1');assert.equal(old.targets.length,36);
    assert.equal(folderFor(old,drive,'stripe'),path.join(drive+':\\','TELA-MAGI2-Cache','v1',role));
    sizes.set(paths[3],35*MiB);
    const changed=model(role);
    assert.equal(changed.version,'v2');assert.equal(changed.targets.length,41);
    sizes.set(paths[3],5*2**30);
    files[role]=write('diffusion_pytorch_model.safetensors.index.json',JSON.stringify({weight_map}));
    assert.equal(model(role).version,'v2');
  }
});
win('Variable shard sizes, active-cycle reconciliation, replacement and partial marker detection',async t=>{
  const {write,files,drive,stage,model,plans,root,sizes}=fixture(t);
  const names=['小.safetensors','权重01.safetensors','权重02.safetensors'];
  const sizesInMiB=[31,32,43];
  names.forEach((name,i)=>write(name,'ok',sizesInMiB[i]*MiB));
  const doc='\uFEFF'+JSON.stringify({weight_map:{a:names[1],b:names[2],c:names[0],d:names[1]}});
  files.nvfp4=write('量化版.safetensors.index.json',doc);
  write('dual-disk.local.json',JSON.stringify({nvfp4:drive}));
  const m=model('nvfp4');
  assert.equal(m.files.length,3);assert.equal(m.targets.length,2);
  let p=await plans('nvfp4');
  assert.equal(p[0].size,(16+20)*MiB);
  assert.equal(p.at(-1).size,(31+32+43)*MiB+Buffer.byteLength(doc));
  assert.equal(p.at(-1).count,3);
  const state=()=>dualCache(root,'nvfp4',files.nvfp4,true);
  stage(m,m.targets[0],2);
  p=await plans('nvfp4');
  assert.equal(p[0].need,20*MiB);assert.ok(p[1].reason);
  assert.equal(state().ready,false);
  stage(m,m.targets[1],3);
  assert.equal(state().ready,false);
  const marker=stage(m,m.targets[1],2);
  assert.equal(state().ready,true);assert.equal(state().count,2);
  assert.equal((await plans('nvfp4'))[0].need,0);
  marker[20]^=1;assert.equal(state().ready,false);
  marker[20]^=1;assert.equal(state().ready,true);
  sizes.set(m.targets[0].file,36*MiB);
  assert.equal(state().ready,false);
  files.nvfp4=write('其它.safetensors.index.json',doc);
  assert.notEqual(m.id,model('nvfp4').id);
  assert.equal(state().ready,false);
});
win('Reject unsafe names, wrong role, ambiguous or incomplete layouts, and empty stripe sets',async t=>{
  const {write,files,model,plans,root}=fixture(t);
  for(const k of ['encoder','../../','constructor','__proto__','fitq','',null])assert.equal(validRole(k),false);
  const file='layer.safetensors';
  const a=write(file);
  const index='test.safetensors.index.json';
  for(const v of ['../x.safetensors','file:ads.safetensors','COM1.safetensors','AUX.safetensors','\\x.safetensors',
      'a..b.safetensors','ab?.safetensors','bad\u0001.safetensors','missing.safetensors','folder/layer.safetensors',
      'a.gguf',file.toUpperCase(),'Layer.safetensors',null]){
    files.fp8=write(index,JSON.stringify({weight_map:{w:file,v}}));
    assert.throws(()=>model('fp8'));
  }
  files.fp8=write(index,JSON.stringify({weight_map:{w:file}}));
  const p=await plans('fp8');
  assert.match(p[0].reason,/32 MiB/);assert.equal(p.at(-1).reason,'');
  files.gguf=a;assert.throws(()=>model('gguf'));
  files.fitq135=files.fp8;assert.throws(()=>model('fitq135'));
  fs.linkSync(a,path.join(root,'alias.safetensors'));
  files.fp8=write(index,JSON.stringify({weight_map:{a:file,b:'alias.safetensors'}}));
  assert.throws(()=>model('fp8'),/同一个文件/);
  write(file+'.aria2');files.w3=a;assert.throws(()=>model('w3'),/下载/);
});
win('FITQ stripe mode reads only 36 expert shards, full copy includes core and manifest',async t=>{
  const {write,files,model,plans}=fixture(t);
  const layers=Array.from({length:36},(_,i)=>i+2);
  const core_shard={file:'core.safetensors',bytes:64*MiB,sha256:'0'.repeat(64)};
  const moe_shards=layers.map(layer_idx=>({layer_idx,num_heads:16,file:'moe_layer_'+String(layer_idx).padStart(2,'0')+'.safetensors',
    code_w13:[12,16,20,34].includes(layer_idx)?'fq1':'fq1p25',code_w2:[12,37].includes(layer_idx)?'fq1p5':'fq1p25',bytes:32*MiB,sha256:'1'.repeat(64)}));
  const doc={format:'magi2-fitq2-v1',variant:'flagship',quant_summary:{preset:'ultra'},model_config:{num_layers:40,
    hidden_size:6144,text_in_channels:5120,video_in_channels:48,moe:{enabled:true,num_heads:16,num_experts:256,moe_layers:layers}},
    core_shard,moe_shards,total_moe_bytes:36*32*MiB,total_bytes:(36*32+64)*MiB};
  for(const e of [core_shard,...moe_shards])write(e.file,'stub',e.bytes);
  const name='magi2_fitq_manifest.json';
  files.fitq135=write(name,JSON.stringify(doc));
  const m=model('fitq135');
  assert.equal(m.files.length,37);assert.equal(m.targets.length,36);
  assert.ok(m.targets.every(f=>f.name.startsWith('moe_layer_')));
  const p=await plans('fitq135');
  assert.equal(p[0].size,36*16*MiB);
  assert.equal(p.at(-1).size,doc.total_bytes+Buffer.byteLength(JSON.stringify(doc)));
  doc.moe_shards[0].file='../bad.safetensors';write(name,JSON.stringify(doc));
  assert.throws(()=>model('fitq135'));
});
