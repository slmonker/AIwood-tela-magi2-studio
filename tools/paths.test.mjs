import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {discover,library} from '../ui/library.mjs';
import {createStudio} from '../ui/magi.mjs';

const join=path.join;
function put(f,data){
  fs.mkdirSync(path.dirname(f),{recursive:true});
  fs.writeFileSync(f,data);
  return f;
}
function tensor(f,entries){
  const table=Object.fromEntries(Object.entries(entries).map(([key,[dtype,...shape]])=>[key,{dtype,shape,data_offsets:[0,1]}]));
  if(table[qkv+'.weight']){
    const format=table[qkv+'.weight_s_rel']||table[qkv+'.weight_s_channel']||table[qkv+'.weight_codebook']?'asym_w4a8_int8':'int8_tensorwise';
    table.__metadata__={_quantization_metadata:JSON.stringify({layers:{[qkv]:{format,convrot_groupsize:256}}})};
  }
  const h=Buffer.from(JSON.stringify(table)),buf=Buffer.alloc(h.length+9);
  buf.writeBigUInt64LE(BigInt(h.length));h.copy(buf,8);
  return put(f,buf);
}
const qkv='block.layers.0.attention.linear_qkv';
const main={'block.layers.0.mhc_attn.proj.weight':['F32',1],'block.layers.0.attention.sinks':['BF16',64],
  'pre_adapter.video_embedder.weight':['BF16',1],'post_adapter.final_linear_audio.weight':['BF16',1],
  [qkv+'.weight']:['I8',30720,6144],[qkv+'.weight_scale']:['F32',1]};
const w4={...main,...Object.fromEntries(['.weight_s_rel','.weight_s_channel','.weight_codebook'].map(t=>[qkv+t,['F32',1]]))};
const text={'model.language_model.layers.0.input_layernorm.weight':['BF16',5120],'model.language_model.layers.0.linear_attn.A_log':['F32',48],
 'model.language_model.layers.63.input_layernorm.weight':['BF16',5120],'model.language_model.embed_tokens.weight':['I8',248320,5120]};
function fixture(root){
  const base=join(root,'已有模型 (本地)'),te=join(root,'编码器 & tokenizer');
  const folder=join(base,'自定义名称'),stems=['第一片.safetensors','第二片.safetensors'];
  const map=Object.fromEntries(Object.keys(w4).map((k,i)=>[k,stems[i%2]]));
  for(const s of stems)tensor(join(folder,s),Object.fromEntries(Object.entries(w4).filter(([k])=>map[k]===s)));
  const idx=put(join(folder,'重命名.safetensors.index.json'),JSON.stringify({weight_map:map}));
  const int8=tensor(join(base,'other','custom.safetensors'),main);
  const bad=tensor(join(te,'qwen3.5_27b_w4a8_int.safetensors'),{...text,'model.language_model.layers.0.input_layernorm.weight':['BF16',4096]});
  const enc=tensor(join(te,'中文名称.safetensors'),text);
  put(join(te,'tokenizer.json'),'{}');
  tensor(join(base,'vae','解码器.safetensors'),Object.fromEntries(['in','out'].flatMap(k=>['weight','bias'].map(t=>['decoder.conv_'+k+'.conv.'+t,['BF16',k==='in'?512:12,k==='in'?48:64,3,3,3]]))));
  tensor(join(base,'statistics.safetensors'),{mean:['F32',64],std:['F32',64]});
  put(join(base,'EAR_VAE.pyt'),'test');put(join(base,'Wan2.2_VAE.pth'),'test');
  return {base,te,idx,enc,bad,int8,shard:join(folder,stems[1]),input:{roots:{main:base,encoder:te}}};
}


function accel(file,{dim=6144,edge=false,method='dmd2_4step'}={}){
  const a=(edge?3:1)*dim*2,b=(edge?3:1)*10240*2;
  const stem='block.layers.'+(edge?0:2)+'.attention.linear_qkv';
  const header={__metadata__:{method,lora_alpha:'1'},[stem+'.lora_A']:{dtype:'BF16',shape:edge?[3,1,dim]:[1,dim],data_offsets:[0,a]},
    [stem+'.lora_B']:{dtype:'BF16',shape:edge?[3,10240,1]:[10240,1],data_offsets:[a,a+b]}};
  const text=Buffer.from(JSON.stringify(header)),buf=Buffer.alloc(8+text.length+a+b);
  buf.writeBigUInt64LE(BigInt(text.length));text.copy(buf,8);
  return put(file,buf);
}

function isolated(t){
  const root=fs.mkdtempSync(join(os.tmpdir(),'tela-paths-test-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
test('MAGI-2 LoRA selection, arbitrary file names, 3D, method and portable restore',t=>{
 const root=isolated(t),fx=fixture(root),store=join(root,'自选目录','加速 选项');
 const one=accel(join(store,'preview.safetensors'));
 const two=accel(join(store,'多模态.safetensors'),{edge:true,method:'unspecified'});
 const bad=accel(join(store,'bad.safetensors'),{dim:512});
 const lib=library(root,{}),preview=lib.preview({roots:{...fx.input.roots,lora:store}});
 assert.equal(preview.choices.lora.length,2);
 assert.equal(preview.choices.lora.find(i=>i.file===one).steps,6);
 assert.equal(preview.choices.lora.find(i=>i.file===two).steps,null);
 assert.ok(!preview.choices.lora.some(i=>i.file===bad));
 preview.prefs.selected.lora=two;
 lib.save(preview.prefs);
 const saved=library(root,{}).snapshot();
 assert.equal(saved.info.paths.lora,two);
 assert.equal(saved.info.loras.length,2);
 assert.ok(!fs.readFileSync(join(root,'paths.local.json'),'utf8').includes(JSON.stringify(root).slice(1,-1)));
});

test('custom folders, two sharded files, portable save and reload, no config on scan',t=>{
  const root=isolated(t),fx=fixture(root),l=library(root,{}),p=l.preview(fx.input);
  assert.deepEqual(p.notes,[]);
  assert.equal(p.prefs.selected.w4,fx.idx);assert.equal(p.prefs.selected.i8,fx.int8);
  assert.equal(p.prefs.selected.encoder,fx.enc);assert.equal(p.choices.encoder.length,1);
  assert.equal(p.choices.w4.length,1);assert.equal(p.choices.w4[0].found,2);
  assert.ok(['w4','i8','encoder','tokenizer','turbo','stats','ear','wan'].every(k=>p.prefs.selected[k]));
  assert.ok(Object.keys(p.modelLabels).every(k=>['w4','i8'].includes(k)||!p.prefs.selected[k]));
  assert.equal(p.choices.lora.length,0);
  const cfg=join(root,'paths.local.json');
  assert.ok(!fs.existsSync(cfg));
  const before=fs.statSync(fx.shard).mtimeMs;
  l.save(p.prefs);
  const raw=fs.readFileSync(cfg,'utf8');
  assert.ok(!raw.includes(JSON.stringify(root).slice(1,-1)));
  const saved=library(root,{}).snapshot();
  assert.equal(saved.files.tokenizer,fx.te);
  assert.equal(saved.files.encoder,fx.enc);
  assert.ok(saved.info.audio&&saved.info.image&&saved.info.turbo&&saved.info.encoder);
  assert.equal(fs.statSync(fx.shard).mtimeMs,before);
  put(fx.shard+'.aria2','busy');
  assert.equal(l.snapshot(true).info.models.w4.ok,false);
  assert.throws(()=>l.save(p.prefs),/缺少/);
  assert.equal(fs.readFileSync(cfg,'utf8'),raw);
  assert.throws(()=>l.save({...p.prefs,selected:{...p.prefs.selected,encoder:fx.bad}}),/不匹配/);
});
test('missing shards, unknown precision, traversal and giant headers are rejected',t=>{
  const root=isolated(t),fx=fixture(root);
  fs.unlinkSync(fx.shard);
  const bad={...main,[qkv+'.weight']:['F8_E4M3',1]};
  tensor(fx.int8,bad);
  put(join(fx.base,'escape.safetensors.index.json'),JSON.stringify({weight_map:{test:'../outside.safetensors'}}));
  const out=discover(root,fx.input);
  assert.equal(out.choices.w4[0].ok,false);
  assert.equal(out.choices.i8[0].ok,false);
  assert.ok(out.notes.some(n=>n.includes('所在目录')));
  assert.ok(out.notes.some(n=>n.includes('第二片')));
  const wrong=put(join(root,'bad.safetensors'),Buffer.alloc(16,255));
  assert.ok(discover(root,{roots:{main:wrong}}).notes.length);
  assert.throws(()=>discover(root,{roots:{main:path.parse(root).root}}),/盘符/);
});
test('sharded encoder selected from ComfyUI model root, multiple candidates, external single file override',t=>{
  const root=isolated(t),fx=fixture(root);
  const sub=join(root,'portable','ComfyUI','models','text_encoders','qwen');
  const f=tensor(join(sub,'weights-00001-of-00001.safetensors'),text);
  const index=put(join(sub,'other.safetensors.index.json'),JSON.stringify({weight_map:Object.fromEntries(Object.keys(text).map(k=>[k,path.basename(f)]))}));
  const another=tensor(join(fx.base,'aux.safetensors'),main);
  const out=discover(root,{roots:{main:fx.base,encoder:join(root,'portable')},selected:{i8:another}});
  assert.equal(out.prefs.selected.encoder,index);
  assert.equal(out.prefs.selected.i8,another);
  assert.equal(out.choices.i8.length,2);
  const x=discover(root,{roots:{main:fx.idx},selected:{encoder:fx.enc}});
  assert.equal(x.prefs.selected.encoder,fx.enc);
  assert.equal(x.prefs.selected.w4,fx.idx);
});
test('empty first launch and active engine protection',async t=>{
  const root=isolated(t);
  const lib=library(root,{});
  assert.equal(lib.snapshot().info.models.w4.ok,false);
  const st=createStudio({root,config:{},gpuStatus:async()=>null,occupied:()=>true,log:()=>{}});
  for(const action of ['view','pick','scan','save'])await assert.rejects(st.managePaths({action}),/正在运行/);
  assert.ok(!fs.existsSync(join(root,'paths.local.json')));
});
