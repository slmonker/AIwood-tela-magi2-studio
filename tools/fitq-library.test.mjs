import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {discover,library} from '../ui/library.mjs';
import {fitqManifest,inspectFitq} from '../ui/fitq-library.mjs';

function fixture(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'fitq-model-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const parent=path.join(root,'模型库'),dir=path.join(parent,'任意名字','1.35 bpw');
  fs.mkdirSync(dir,{recursive:true});
  const manifest=path.join(dir,fitqManifest);
  const layers=Array.from({length:36},(_,i)=>i+2);
  const moe_shards=layers.map(layer_idx=>({
    layer_idx,num_heads:16,file:'moe_layer_'+String(layer_idx).padStart(2,'0')+'.safetensors',
    bytes:layer_idx===12?1954570968:[16,20,34].includes(layer_idx)?1820353240:layer_idx===37?2223006464:
      layer_idx<10?2088788600:2088788736,
    code_w13:[12,16,20,34].includes(layer_idx)?'fq1':'fq1p25',
    code_w2:[12,37].includes(layer_idx)?'fq1p5':'fq1p25',sha256:'0'.repeat(64)
  }));
  const doc={format:'magi2-fitq2-v1',variant:'flagship',quant_summary:{preset:'ultra'},
    model_config:{num_layers:40,hidden_size:6144,text_in_channels:5120,video_in_channels:48,
      moe:{enabled:true,num_heads:16,num_experts:256,moe_layers:layers}},
    core_shard:{file:'core.safetensors',bytes:24776866236,sha256:'1'.repeat(64)},
    moe_shards,total_bytes:99167953116,total_moe_bytes:74391086880};
  const write=doc=>fs.writeFileSync(manifest,JSON.stringify(doc));
  write(doc);
  // Tiny fixtures and mocked metadata only. Never allocate or truncate full-size shards.
  const sizes=new Map();
  for(const shard of [doc.core_shard,...doc.moe_shards]){
    const file=path.join(dir,shard.file);
    fs.writeFileSync(file,'stub');
    sizes.set(file,shard.bytes);
  }
  const lstat=fs.lstatSync;
  t.mock.method(fs,'lstatSync',(file,options)=>{
    const stat=lstat(file,options);
    if(stat&&sizes.has(file))stat.size=sizes.get(file);
    return stat;
  });
  return {root,parent,dir,manifest,doc,write,sizes};
}
test('FITQ 1.35 bpw: parent discovery, folder, direct manifest, portable save, no weight reads',t=>{
  const {root,parent,dir,manifest}=fixture(t);
  const original=fs.openSync;
  let weightOpens=0;
  t.mock.method(fs,'openSync',function(file,...args){
    if(String(file).endsWith('.safetensors'))weightOpens++;
    return original(file,...args);
  });
  for(const input of [{roots:{main:parent}},{roots:{main:dir}},{roots:{main:manifest}},
    {selected:{fitq135:manifest}},{selected:{fitq135:dir}}]){
    const result=discover(root,input);
    const [item]=result.choices.fitq135;
    assert.equal(item.ok,true,item.error);
    assert.equal(item.expected,37);
    assert.equal(item.found,37);
    assert.equal(item.total,99167953116);
    assert.equal(result.prefs.selected.fitq135,manifest);
  }
  const catalog=library(root,{});
  const result=catalog.preview({roots:{main:parent}});
  catalog.save(result.prefs);
  const check=library(root,{}).snapshot(true);
  assert.equal(check.files.fitq135,manifest);
  assert.equal(check.info.models.fitq135.ok,true);
  assert.equal(weightOpens,0);
});
test('FITQ: wrong format, layout, duplicate layers, traversal, absolute paths and bad totals are refused',t=>{
  const {manifest,doc,write}=fixture(t);
  for(const change of [
    m=>m.format='unknown',m=>m.quant_summary.preset='other',m=>m.model_config.num_layers=39,
    m=>m.moe_shards[2].layer_idx=2,m=>m.moe_shards.pop(),m=>m.moe_shards[0].code_w2='fq1',
    m=>m.moe_shards[0].file='../moe_layer_02.safetensors',m=>m.core_shard.file='Z:\\core.safetensors',
    m=>m.core_shard.file='core.safetensors:extra',m=>m.total_bytes++,m=>m.core_shard.sha256='bad'
  ]){
    const bad=structuredClone(doc);change(bad);write(bad);
    const item=inspectFitq(manifest);
    assert.equal(item.ok,false);
    assert.ok(item.error);
  }
  fs.writeFileSync(manifest,Buffer.alloc(256*1024+1));
  assert.match(inspectFitq(manifest).error,/256 KiB/);
});
test('FITQ: missing, partial, or still downloading shards cannot be saved',t=>{
  const {root,dir,parent,manifest,sizes}=fixture(t);
  const core=path.join(dir,'core.safetensors');
  sizes.set(core,sizes.get(core)-1);
  const catalog=library(root,{});
  const result=discover(root,{roots:{main:parent}});
  assert.equal(result.prefs.selected.fitq135,'');
  assert.equal(result.choices.fitq135[0].found,36);
  assert.match(result.notes.join(' '),/core\.safetensors 大小不符/);
  assert.throws(()=>catalog.save({selected:{fitq135:manifest}}),/大小不符/);
  fs.writeFileSync(path.join(dir,'moe_layer_37.safetensors.aria2'),'stub');
  assert.equal(inspectFitq(manifest).found,35);
  fs.unlinkSync(path.join(dir,'moe_layer_35.safetensors'));
  assert.equal(inspectFitq(manifest).found,34);
  fs.unlinkSync(manifest);
  const missing=discover(root,{roots:{main:parent}});
  assert.match(missing.notes.join(' '),/缺少 magi2_fitq_manifest\.json/);
});

test('FITQ 1.35 bpw single: header only, renamed file, saved selection, shards coexist, no 2.25 fallback',t=>{
  const {root,parent,manifest,doc,sizes}=fixture(t);
  const dir=path.join(parent,'unified');
  fs.mkdirSync(dir);
  const single=path.join(dir,'我的单文件.safetensors');
  const header={__metadata__:{format:doc.format,variant:doc.variant,layout:'unified_single_file',
    model_config:JSON.stringify(doc.model_config),quant_summary:JSON.stringify(doc.quant_summary)}};
  const words={fq1:8,fq1p25:10,fq1p5:12};
  let pos=0;
  function tensor(name,dtype,shape){
    const start=pos;
    pos+=shape.reduce((a,b)=>a*b,dtype==='U8'?1:4);
    header[name]={dtype,shape,data_offsets:[start,pos]};
  }
  for(const layer of doc.moe_shards){
    for(let h=0;h<16;h++){
      for(const [proj,n,k] of [['w13',4096,512],['w2',512,2048]]){
        const prefix='block.layers.'+layer.layer_idx+'.mlp.heads.'+h+'.'+proj;
        const code=layer['code_'+proj];
        tensor(prefix+'.streams','I32',[256,n/16,k/16*words[code]]);
        tensor(prefix+'.s_row','F32',[256,n]);
        tensor(prefix+'.comfy_quant','U8',[160]);
      }
    }
  }
  function write(){
    const data=Buffer.from(JSON.stringify(header));
    const prefix=Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(data.length));
    fs.writeFileSync(single,Buffer.concat([prefix,data]));
  }
  write();
  const stat=fs.statSync;
  assert.ok(stat(single).size<1024*1024);
  sizes.set(single,99167968404);
  t.mock.method(fs,'statSync',(file,options)=>{
    const result=stat(file,options);
    if(result&&file===single)result.size=sizes.get(single);
    return result;
  });
  const detected=discover(root,{roots:{main:dir}});
  assert.equal(detected.prefs.selected.fitq135,single,detected.notes.join(' '));
  const both=discover(root,{roots:{main:parent},selected:{fitq135:single}});
  assert.equal(both.prefs.selected.fitq135,single);
  assert.deepEqual(new Set(both.choices.fitq135.filter(a=>a.ok).map(a=>a.file)),new Set([single,manifest]));
  const catalog=library(root,{});
  catalog.save(both.prefs);
  const snap=library(root,{}).snapshot(true);
  assert.equal(snap.files.fitq135,single);
  assert.equal(snap.info.models.fitq135.expected,1);
  assert.equal(snap.info.models.fitq135.total,99167968404);
  const read=()=>discover(root,{selected:{fitq135:single}}).choices.fitq135[0];
  sizes.set(single,99167968402);
  assert.match(read().error,/99,167,968,404/);
  sizes.set(single,99167968404);
  header.__metadata__.quant_summary=JSON.stringify({preset:'other'});
  write();
  assert.equal(read().ok,false);
  header.__metadata__.quant_summary=JSON.stringify(doc.quant_summary);
  const tail='block.layers.37.mlp.heads.15.w2.streams';
  header[tail].shape[2]++;
  write();
  assert.match(read().error,/37\.mlp\.heads\.15\.w2\.streams/);
  delete header[tail];
  write();
  assert.equal(read().ok,false);
});
