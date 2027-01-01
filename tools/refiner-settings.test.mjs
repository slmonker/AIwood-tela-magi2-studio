import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {library} from '../ui/library.mjs';
import {findRefiner,workerArgs} from '../ui/refiner.mjs';
import {createStudio} from '../ui/magi.mjs';

function fixture(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-refiner-settings-'));
  const inside=(...parts)=>path.join(root,...parts);
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  const local=inside('paths.local.json');
  const roots={refiner:inside('我的精修 模型'),refinerLora:inside('独立 一步适配器')};
  const model=path.join(roots.refiner,'magi2_refiner_int8_convrot.safetensors');
  const adapter=path.join(roots.refinerLora,'magi2_refiner_distill_1step_lora.safetensors');
  const sizes=new Map([[model,7010257912],[adapter,1175492664]]);
  for(const f of sizes.keys()){
    fs.mkdirSync(path.dirname(f),{recursive:true});
    fs.writeFileSync(f,'x',{flag:'wx'});
  }
  const stat=fs.statSync;
  t.mock.method(fs,'statSync',function(f,...args){
    const result=stat(f,...args);
    if(sizes.has(f))result.size=sizes.get(f);
    return result;
  });
  let busy=false;
  const st=createStudio({root,config:{},gpuStatus:()=>assert.fail('unexpected GPU call'),occupied:()=>busy,log:()=>{}});
  // Existing folder metadata stays readable independently of the disabled generation worker.
  const archive=library(root,{});
  const actions=async(action,options=roots)=>busy?st.managePaths({action,prefs:{roots:options}}):
    archive.refinerFolders(options,action==='saveRefiner');
  return {root,local,roots,model,adapter,actions,inside,st,setBusy:v=>busy=v};
}

test('save only Refiner folders before first stage setup, portable reload and worker arguments',async t=>{
  const {root,local,roots,model,adapter,actions,inside}=fixture(t);
  const preview=await actions('scanRefiner');
  assert.equal(preview.refiner.models.INT8,model);
  assert.equal(preview.refiner.lora,adapter);
  assert.equal(fs.existsSync(local),false);
  const saved=await actions('saveRefiner',{...roots,main:inside('injected')});
  assert.equal(saved.prefs.roots.main,'');
  assert.equal(saved.prefs.selected.w4,'');
  assert.equal(JSON.parse(fs.readFileSync(local)).roots.refiner,path.basename(roots.refiner));
  const snapshot=library(root,{}).snapshot();
  assert.equal(snapshot.info.refinerRoot,roots.refiner);
  assert.equal(snapshot.info.refinerLoraRoot,roots.refinerLora);
  const profile=findRefiner(root,{},snapshot,'INT8');
  const args=workerArgs(root,profile,{turbo:'fake'},'check');
  assert.equal(args[args.indexOf('--model')+1],model);
  assert.equal(args[args.indexOf('--lora')+1],adapter);
  assert.ok(!fs.existsSync(inside('cache')));
});

test('changed paths preserve first-stage and runtime choices, invalid save never replaces preferences',async t=>{
  const {root,local,roots,actions,inside,adapter}=fixture(t);
  fs.writeFileSync(local,JSON.stringify({roots:{main:'primary',encoder:'text',lora:'accelerator'},selected:{w4:'old.index.json',lora:'fast.safetensors'},disabled:['ear'],runtime:{python:'portable'}}));
  const initial=library(root,{}).view().prefs;
  const saved=await actions('saveRefiner');
  assert.deepEqual(saved.prefs,{...initial,roots:{...initial.roots,...roots}});
  const raw=fs.readFileSync(local,'utf8');
  const missing=inside('空文件夹');
  const scan=await actions('scanRefiner',{refiner:missing});
  assert.match(scan.refiner.modelIssue,/精修模型/);
  assert.equal(scan.refiner.lora,adapter);
  await assert.rejects(actions('saveRefiner',{refiner:missing}),/精修模型/);
  await assert.rejects(actions('saveRefiner',{refinerLora:missing}),/一步 LoRA/);
  await assert.rejects(actions('saveRefiner',{refiner:'\\\\server\\share'}),/本机/);
  fs.writeFileSync(adapter+'.aria2','incomplete');
  await assert.rejects(actions('saveRefiner'),/一步 LoRA/);
  assert.equal(fs.readFileSync(local,'utf8'),raw);
  const reset=await actions('saveRefiner',{refiner:'',refinerLora:''});
  assert.deepEqual(reset.prefs,initial);
});
test('both folder actions respect the busy guard and refuse to overwrite corrupt settings',async t=>{
  const {local,actions,setBusy}=fixture(t);
  setBusy(true);
  for(const action of ['scanRefiner','saveRefiner'])await assert.rejects(actions(action),/正在运行/);
  assert.ok(!fs.existsSync(local));
  fs.writeFileSync(local,'{bad');
  setBusy(false);
  await assert.rejects(actions('saveRefiner'),/无法读取/);
  assert.equal(fs.readFileSync(local,'utf8'),'{bad');
});
test('full library preview reports the same folder matches as the dedicated editor',async t=>{
  const {roots,model,adapter,st}=fixture(t);
  const result=await st.managePaths({action:'scan',prefs:{roots}});
  assert.equal(result.refiner.models.INT8,model);
  assert.equal(result.refiner.lora,adapter);
  assert.equal(result.choices.lora.length,0);
});
