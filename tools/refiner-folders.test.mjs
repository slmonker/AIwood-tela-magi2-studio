import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {findRefiner,scanRefinerFolders} from '../ui/refiner.mjs';

const INT8='magi2_refiner_int8_convrot.safetensors';
const BF16='magi2_refiner_bf16.safetensors';
const ADAPTER='magi2_refiner_distill_1step_lora.safetensors';
const sizes=new Map([[INT8,7010257912],[BF16,13484643144],[ADAPTER,1175492664]]);

function fixture(t){
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'tela-folders-'));
  const root=path.join(dir,'工作台 portable');
  const config={magi:path.join(dir,'旧设置'),comfy:path.join(dir,'ComfyUI')};
  const files=new Map(),folders=new Set([dir]),probes=[];
  function put(base,leaf,size=sizes.get(leaf)){
    let current=base;
    while(!folders.has(current)){
      assert(current.startsWith(dir+path.sep));
      folders.add(current);
      current=path.dirname(current);
    }
    fs.mkdirSync(base,{recursive:true});
    const file=path.join(base,leaf);
    fs.writeFileSync(file,'x',{flag:'wx'});
    files.set(file,size);
    return file;
  }
  function stat(file){
    probes.push(file);
    if(!files.has(file))throw new Error('Not in fixture');
    const entry=fs.statSync(file);
    // Only fake the byte count. Marker checks and realpath use actual one-byte files.
    entry.size=files.get(file);
    return entry;
  }
  function scan(info={},preferred='',extra={}){
    return scanRefinerFolders(root,config,{info,runtime:{python:'python',refinerPython:'cuda-python'},...extra},preferred,stat);
  }
  t.after(()=>{
    for(const file of files.keys()){
      assert.equal(fs.statSync(file).size,1);
      fs.unlinkSync(file);
    }
    for(const folder of [...folders].sort((a,b)=>b.length-a.length))fs.rmdirSync(folder);
  });
  return {root,dir,config,put,scan,probes};
}

test('selected folder overrides all automatically discovered models and can locate a sibling loras folder',t=>{
  const {dir,config,put,scan,probes}=fixture(t);
  put(config.magi,INT8);
  put(config.magi,ADAPTER);
  const base=path.join(dir,'新的 模型','models');
  const refinerRoot=path.join(base,'diffusion_models','magi2_refiner');
  const model=put(refinerRoot,BF16);
  const lora=put(path.join(base,'loras'),ADAPTER);
  const p=scan({refinerRoot,extraRoot:config.magi});
  assert.equal(p.model,model);
  assert.equal(p.lora,lora);
  assert.equal(p.python,'cuda-python');
  assert.deepEqual(p.info.models,{INT8:'',BF16:model});
  assert.equal(p.info.root,refinerRoot);
  assert.equal(p.info.loraRoot,'');
  assert.equal(p.info.ready,true);
  assert.equal(p.info.modelIssue,'');
  assert.equal(p.info.loraIssue,'');
  assert.equal(p.info.precision,'BF16');
  const missing=scan({refinerRoot},'INT8');
  assert.equal(missing.model,undefined);
  assert.match(missing.info.modelIssue,/INT8/);
  assert.equal(missing.info.ready,false);
  assert(!probes.some(f=>f.startsWith(config.magi+path.sep)));
});

test('independent adapter folder is authoritative even if nearby and automatic folders both have a valid file',t=>{
  const {dir,config,put,scan}=fixture(t);
  const refinerRoot=path.join(dir,'精修权重');
  const refinerLoraRoot=path.join(dir,'另外的 LoRA');
  put(refinerRoot,INT8);
  put(refinerRoot,ADAPTER);
  put(config.magi,ADAPTER);
  put(refinerLoraRoot,'magi2_dmd2_v4_4-6step_WIP_g0120.safetensors',sizes.get(ADAPTER));
  const p=scan({refinerRoot,refinerLoraRoot});
  assert.equal(p.info.modelIssue,'');
  assert.match(p.info.loraIssue,/一步 LoRA/);
  assert.equal(p.info.issue,p.info.loraIssue);
  assert.equal(p.info.lora,'');
  assert.equal(p.info.loraRoot,refinerLoraRoot);
  const exact=put(path.join(refinerLoraRoot,'loras'),ADAPTER);
  assert.equal(scan({refinerRoot,refinerLoraRoot}).lora,exact);
  assert.equal(scan({refinerLoraRoot,root:refinerRoot}).lora,exact);
});

test('automatic discovery works after moving the package and supports both precision choices',t=>{
  const {root,put,scan}=fixture(t);
  const sub=path.join(root,'models','magi2_refiner');
  const int8=put(sub,INT8),bf16=put(sub,BF16),lora=put(sub,ADAPTER);
  const p=scan({refinerRoot:'  ',refinerLoraRoot:''});
  assert.equal(p.model,int8);
  assert.equal(p.info.precision,'INT8');
  assert.equal(p.lora,lora);
  assert.equal(scan({},'BF16').model,bf16);
  assert.equal(scan({refinerRoot:root}).model,int8);
  assert.throws(()=>scan({},'FP16'),/选项无效/);
  const noPython=scan({},'',{runtime:{}});
  assert.match(noPython.info.issue,/Python/);
  assert.equal(noPython.info.modelIssue,'');
  assert.equal(noPython.info.loraIssue,'');
});

test('wrong sizes, incomplete downloads, and arbitrary descendants are not eligible',t=>{
  const {dir,root,config,put,scan,probes}=fixture(t);
  const refinerRoot=path.join(dir,'本地');
  put(refinerRoot,INT8,9);
  put(refinerRoot,BF16);
  put(refinerRoot,BF16+'.aria2',1);
  put(refinerRoot,ADAPTER,sizes.get(ADAPTER)-1);
  put(path.join(refinerRoot,'misc','深层目录'),INT8);
  put(config.magi,INT8);
  put(config.magi,ADAPTER);
  const p=scan({refinerRoot});
  assert.equal(p.info.ready,false);
  assert(p.info.modelIssue&&p.info.loraIssue);
  assert.equal(p.info.issue,p.info.modelIssue);
  assert(!probes.some(f=>f.includes('深层目录')||f.startsWith(config.magi+path.sep)));
  const live=findRefiner(root,config,{info:{refinerRoot},runtime:{python:'python'},files:{}});
  assert.equal(live.info.ready,false);
  assert.equal(live.info.lora,'');
});

test('explicit invalid paths never fall back or enumerate a drive',t=>{
  const {root,scan,probes,config,put}=fixture(t);
  put(config.magi,INT8);
  put(config.magi,ADAPTER);
  const drive=path.parse(root).root;
  for(const refinerRoot of [drive,drive+'tmp'+path.sep+'..','relative','//example.invalid/share']){
    const p=scan({refinerRoot});
    assert.equal(p.info.ready,false);
    assert(p.info.modelIssue&&p.info.loraIssue);
  }
  assert.equal(probes.length,0);
});

test('main and adapter roots can be corrected separately without losing model discovery',t=>{
  const {dir,put,config,scan}=fixture(t);
  const model=put(path.join(config.comfy,'models','diffusion_models','magi2_refiner'),INT8);
  const custom=path.join(dir,'独立一步');
  const lora=put(custom,ADAPTER);
  const p=scan({refinerLoraRoot:custom});
  assert.equal(p.model,model);
  assert.equal(p.lora,lora);
  assert.equal(p.info.ready,true);
  const missing=scan({refinerRoot:path.join(dir,'empty'),refinerLoraRoot:custom});
  assert(missing.info.modelIssue);
  assert.equal(missing.info.loraIssue,'');
  assert.equal(missing.lora,lora);
});
