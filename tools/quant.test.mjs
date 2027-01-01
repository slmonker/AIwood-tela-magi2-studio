import test from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import {spawnSync} from 'node:child_process';
import {library,discover} from '../ui/library.mjs';
import {inspectMain,modelRoles} from '../ui/quant.mjs';
import {fileURLToPath} from 'node:url';
const check=fileURLToPath(new URL('../bin/tela-check.exe',import.meta.url));
const formats={w4:'asym_w4a8_int8',i4c:'convrot_w4a4',w3:'w3a8_int8',i8:'int8_tensorwise',
  qtip2:'qtip_tcq_2bit',qmix:'qtip_tcq_15bit',e8p2:'quip_e8p_2bit',nvfp4:'nvfp4'};
const q='block.layers.0.attention.linear_qkv',moe='block.layers.2.mlp.moe_mlp.W_';
function rootFor(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-quant-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
function sample(folder,dense,expert,damage=false){
  fs.mkdirSync(folder,{recursive:true});
  fs.writeFileSync(path.join(folder,'config.json'), JSON.stringify({num_layers:3,hidden_size:256,num_heads_q:4,
    num_heads_kv:2,head_dim:64,mm_layers:[0,1],moe_config:{num_experts:2,top_k:1,num_heads:1,moe_layers:[2],
    expert_intermediate_size:256,split_merge_intermediate_size:256}}));
  const map={},chunks=[];let offset=0;
  function field(k,dtype,shape,data){
    const bytes=shape.reduce((a,b)=>a*b,1)*({I16:2,F16:2,BF16:2,F32:4}[dtype]||1);
    map[k]={shape,dtype,data_offsets:[offset,offset+bytes]};offset+=bytes;
    chunks.push(data||Buffer.alloc(bytes));
  }
  for(const n of ['block.layers.0.mhc_attn.proj.weight','block.layers.0.attention.sinks','pre_adapter.video_embedder.weight','post_adapter.final_linear_audio.weight'])field(n,'F32',[1]);
  function matrix(stem,rows,id){
    const elem=(k,t,cols)=>field(stem+'.'+k,t,cols===0?rows:[...rows,cols]);
    if(id==='bf16'){elem('weight','BF16',256);return}
    if(id==='fp8'){
      field(stem+(stem===q?'.weight':''),'F8_E4M3',[...rows,256]);
      field(stem+(stem===q?'.weight_scale':'_scale'),'F32',[...rows,1]);return
    }
    if(id.startsWith('exl')){
      field(stem+'.trellis','I16',[...rows.slice(0,-1),16,rows.at(-1)/16,Number(id.at(-1))*16]);
      field(stem+'.suh','F16',[...rows.slice(0,-1),256]);elem('svh','F16',0);return;
    }
    const group_size=['w4','w3','nvfp4'].includes(id)?16:64;
    const meta=Buffer.from(JSON.stringify({format:formats[id],...(id==='nvfp4'?{}:{convrot_groupsize:256}),
      ...(id==='i4c'||id==='i8'?{}:{group_size})}));
    field(stem+'.comfy_quant','U8',[meta.length],meta);
    elem(id==='e8p2'?'weight_idx':'weight',['i8','w3','i4c','w4'].includes(id)?'I8':'U8',
      {w4:128,i4c:128,w3:96,qtip2:64,qmix:48,e8p2:32,i8:256,nvfp4:128}[id]);
    if(id==='i8'||id==='i4c'){elem('weight_scale','F32',id==='i8'?1:0);return}
    if(id==='nvfp4'){elem('weight_scale','F8_E4M3',16);field(stem+'.weight_scale_2','F32',rows.slice(0,-1));return}
    elem('weight_s_channel',id==='qtip2'?'F16':'F32',0);
    elem('weight_s_rel','F8_E4M3',256/group_size);
    if(id==='e8p2'){
      field(stem+'.weight_codebook_e8p','F32',[256,8]);
      if(!damage)elem('weight_signs','U8',32);
    }else if(id==='qtip2'||id==='qmix')field(stem+'.weight_codebook_qtip','F32',[1024,2]);
    else field(stem+'.weight_codebook','F32',[id==='w4'?16:8]);
  }
  matrix(q,[1536],dense);
  matrix(moe+'gate_up',[2,512],expert);matrix(moe+'down',[2,256],expert);
  const head=Buffer.from(JSON.stringify(map)),length=Buffer.alloc(8);
  length.writeBigUInt64LE(BigInt(head.length));
  const file=path.join(folder,'任意文件名.safetensors');
  fs.writeFileSync(file,Buffer.concat([length,head,...chunks]));
  return file;
}
for(const [role,dense] of Object.entries({i4c:'i4c',w4:'w4',i8:'i8',w3:'w3',qtip2:'i4c',qmix:'w4',e8p2:'w4',bf16:'bf16',fp8:'fp8',nvfp4:'nvfp4',exl2:'exl2',exl3:'exl3',exl4:'exl4'})){
  test('MAGI quant scan, saved selection and host metadata · '+role,t=>{
    const root=rootFor(t),folder=path.join(root,'custom'),f=sample(folder,dense,role);
    const lib=library(root,{}),p=lib.preview({roots:{main:folder}});
    assert.equal(p.prefs.selected[role],f,JSON.stringify(p.notes));
    assert.equal(p.choices[role][0].ok,true,JSON.stringify(p.notes));
    lib.save(p.prefs);
    const snapshot=library(root,{}).snapshot(true);
    assert.equal(snapshot.files[role],f);
    assert.deepEqual(modelRoles.filter(k=>snapshot.info.models[k].ok),[role]);
    if(process.platform==='win32'&&fs.existsSync(check)){
      const r=spawnSync(check,[f],{cwd:folder,encoding:'utf8',windowsHide:true,env:{...process.env,CUDA_VISIBLE_DEVICES:'-1'}});
      assert.equal(r.status,0,r.stderr||r.error?.message);
    }
  });
}
test('refuse a damaged E8P sign plane and an unsupported layout',t=>{
 const root=rootFor(t),f=sample(root,'w4','e8p2',true);
 const result=discover(root,{roots:{main:f}});
 assert.ok(!Object.values(result.choices).flat().some(item=>item.ok));
 assert.throws(()=>inspectMain({[q+'.weight']:1},()=>({dtype:'U8',shape:[256,128]}),()=>({format:'unknown'})),/不支持/);
 if(process.platform==='win32'&&fs.existsSync(check)){
   const r=spawnSync(check,[f],{cwd:root,windowsHide:true,env:{...process.env,CUDA_VISIBLE_DEVICES:'-1'}});
   assert.notEqual(r.status,0);
 }
});


test('reject unrelated INT4, incomplete integer tags, swizzled NVFP4 and pruned experts',()=>{
 const k=q+'.weight',map={[k]:1,[q+'.weight_scale']:1},noop=()=>undefined;
 assert.throws(()=>inspectMain(map,()=>({dtype:'I8',shape:[128,128]}),noop),/量化结构/);
 for(const [key,reason] of [['experts.w13_q',/GPTQ/],['W_gate_up.part_0.qweight',/NVFP4/],['W_gate_up.s_row',/专家权重/]]){
   assert.throws(()=>inspectMain({...map,['block.layers.2.mlp.moe_mlp.'+key]:1},noop,noop),reason);
 }
 const pruned={...map,'block.layers.39.attention.sinks':1,[moe+'gate_up.weight']:1};
 assert.throws(()=>inspectMain(pruned,name=>({dtype:'F16',shape:name===k?[128,256]:[1696,4096,512]}),noop),/剪枝/);
});
