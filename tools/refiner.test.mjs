import assert from 'node:assert/strict';
import test from 'node:test';
import path from 'node:path';
import fs from 'node:fs';
import os from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {randomUUID} from 'node:crypto';
import {normalize,nativeArgs,renderEnv,refinerEnv} from '../ui/magi.mjs';
import {settings,refineTask,keepSource,sources,removeSource,outputTask,cleanup,workerArgs,jobKey} from '../ui/refiner.mjs';
import {outputStore} from '../ui/output.mjs';

const base={model:'w4',mode:'t2v',res:'540p',aspect:'16:9',prompt:'一只赤狐',seed:711,seconds:2,
  steps:6,fps:12.5,vram:16,ram:48,audio:true};
test('default is off, with no stale refiner environment or alteration to native sampler options',()=>{
  const old=normalize(base),enabled=normalize({...base,refiner:true});
  assert.equal(old.refine,null);
  assert.deepEqual(nativeArgs(old,{}),nativeArgs(enabled,{}));
  assert.equal(renderEnv({[jobKey]:'old'},{} )[jobKey],undefined);
  assert.equal(renderEnv({[jobKey.toLowerCase()]:'old'},{} )[jobKey.toLowerCase()],undefined);
  assert.equal(normalize({...base,fps:25}).fps,25);
  assert.throws(()=>normalize({...base,fps:25,refiner:true}),/12.5/);
  for(const bad of [null,1,'false',{},[]])assert.throws(()=>normalize({...base,refiner:bad}));
});
test('stage one works for text, image and references and registered output geometry',()=>{
  for(const mode of ['t2v','i2v','r2v']){
    const refs=mode==='r2v'?[{kind:'image',path:'D:/test/image.png'}]:[];
    const p=normalize({...base,mode,refs,refiner:true});
    assert.deepEqual(p.refine,{scale:'trained',noise:220,width:1920,height:1088});
  }
  const config=(w,h,other={})=>settings({refiner:true,fps:12.5,...other},w,h);
  assert.equal(config(640,352).height,752);
  assert.equal(config(848,480).width,1808);
  assert.equal(config(512,896).height,1920);
  assert.equal(config(896,512,{refinerScale:'2x'}).width,1792);
  for(const refinerNoise of [0,-2,601,null,2.2,'0',NaN])assert.throws(()=>config(896,512,{refinerNoise}));
  assert.throws(()=>config(896,512,{refinerScale:'xyz'}));
});
test('trained and exact 2x refinement preserve 3:4, 4:3 and 21:9 at all four tiers',()=>{
  const portrait=[[432,576,912,1216],[576,768,1248,1664],[624,832,1344,1792],[816,1088,1728,2304]];
  const cinema=[[784,336,1680,720],[1008,432,2128,912],[1120,480,2352,1008],[1456,624,3136,1344]];
  const cases=[...portrait,...portrait.map(([w,h,W,H])=>[h,w,H,W]),...cinema];
  for(const [w,h,W,H] of cases){
    for(const scale of ['trained','2x']){
      const actual=settings({refiner:true,fps:12.5,refinerScale:scale},w,h);
      assert.deepEqual([actual.width,actual.height],scale==='trained'?[W,H]:[2*w,2*h]);
      assert.equal(actual.width*h,actual.height*w);
      assert.equal(actual.width%16+actual.height%16,0);
    }
  }
  // Exercise the worker's actual size function without importing torch.
  const code=String.raw`
import ast, json, sys
from pathlib import Path
tree = ast.parse(Path(sys.argv[1]).read_text(encoding="utf8"))
fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'trained_size')
exec(compile(ast.Module(body=[fn], type_ignores=[]), 'trained_size', 'exec'))
for w, h, W, H in json.loads(sys.argv[2]):
    assert trained_size(w,h) == (W,H), (w,h,trained_size(w,h))
assert trained_size(896,512) == (1920,1088)
assert trained_size(512,896) == (1088,1920)
assert trained_size(640,640) == (1360,1360)
`;
  const python=process.env.PYTHON||(process.platform==='win32'?'python':'python3');
  const file=fileURLToPath(new URL('./refine/refiner.py',import.meta.url));
  const out=spawnSync(python,['-I','-B','-S','-X','utf8','-c',code,file,JSON.stringify(cases)],
    {windowsHide:true,encoding:'utf8',timeout:15000,env:{...process.env,CUDA_VISIBLE_DEVICES:'-1'}});
  assert.ifError(out.error);
  assert.equal(out.status,0,out.stderr);
});
function fixture(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-refine-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  fs.mkdirSync(path.join(root,'cache'));
  const dir=path.join(root,'outputs');
  fs.mkdirSync(dir);
  const destination=outputStore(root).target(),job={id:randomUUID()};
  const output=path.join(dir,'MAGI2_w4_123456_'+job.id.slice(0,6)+'.mp4');
  fs.writeFileSync(output,Buffer.alloc(512));
  const f={destination,output,turbo:'turbo.safetensors'};
  const task=refineTask(root,job);
  fs.writeFileSync(task.input,Buffer.alloc(256));
  return {job,task,root,destination,f};
}
test('stage one persists without a model load, stage two can run again after restart with original audio',async t=>{
  const {task,root,destination,f}=fixture(t);
  assert.deepEqual(sources(root,destination),[]);
  keepSource(task,normalize({...base,refiner:true}),f);
  await cleanup(task);
  const [source]=sources(root,outputStore(root).target());
  assert.equal(source.seed,711);
  assert.equal(source.audio,true);
  assert(!('prompt' in source));
  const first=outputTask(root,{id:randomUUID(),start:1234},source,f,'ffmpeg.exe');
  const second=outputTask(root,{id:randomUUID(),start:1235},source,f,'ffmpeg.exe');
  assert.notEqual(first.target,second.target);
  assert.equal(first.input,second.input);
  const args=workerArgs(root,{model:'int8',lora:'step1'},f,'render',normalize({...base,refiner:true}),second);
  assert(args.includes('--audio')&&args.includes('1920')&&args.includes('1088'));
  assert(!args.includes('--checkpoint')&&!args.includes('--text-encoder'));
  fs.writeFileSync(first.partial,'partial');
  fs.writeFileSync(second.target,'finished');
  await cleanup(first);
  assert(!fs.existsSync(first.partial));
  assert(fs.existsSync(first.input));
  assert.throws(()=>removeSource(root,'../..'));
  removeSource(root,task.id);
  assert.deepEqual(sources(root,destination),[]);
  assert(fs.existsSync(f.output)&&fs.existsSync(second.target));
});
test('changed media, a different destination and incomplete samples are never offered as a source',async t=>{
  const {task,root,destination,f}=fixture(t);
  keepSource(task,normalize({...base,refiner:true}),f);
  assert.equal(sources(root,destination).length,1);
  assert.equal(sources(root,{...destination,dir:root}).length,0);
  fs.appendFileSync(f.output,'replaced');
  assert.equal(sources(root,destination).length,0);
  const interrupted=refineTask(root,{id:randomUUID()});
  fs.writeFileSync(interrupted.input,'partial');
  await cleanup(interrupted);
  assert(!fs.existsSync(interrupted.folder));
});

test('worker masks CUDA during checks and only uses the selected UUID and fresh VRAM hint in a live run',()=>{
  const env={cuda_visible_devices:'3',tela_refiner_vram_gib:'80',tela_refiner_reserve_mib:'3000',
    TELA_MAGI2_PREVIEW_STEP:'1',[jobKey]:'old'};
  const key='GPU-11223344-1234-1234-1234-123456789abc';
  const switched=refinerEnv(env,{deviceUUID:key,vram:7});
  assert.deepEqual(switched,{CUDA_VISIBLE_DEVICES:key,TELA_REFINER_VRAM_GIB:'7'});
  assert.deepEqual(refinerEnv(env,null,true),{CUDA_VISIBLE_DEVICES:'-1'});
  assert.equal(refinerEnv(env,{deviceUUID:key,vram:7,reserveMiB:4096}).TELA_REFINER_RESERVE_MIB,'4096');
  assert.throws(()=>refinerEnv(env,{deviceUUID:key,vram:0}),/精修显存/);
  assert.equal(env.cuda_visible_devices,'3');
});

test('Refiner plans from actual geometry, quantized layer costs and live memory without loading CUDA',()=>{
  const code = String.raw`
import sys, ast, gc, time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
from refine import (MIB, GIB, LayerCost, Workset, auto_workset, auto_tile, reserve_bytes,
                    refined_rows, estimate_peak)

assert all(reserve_bytes(str(m)) == m*MIB for m in (768, 2048, 2560, 4096))
assert all(reserve_bytes(s) == 0 for s in ('', '767', '4097', '-1', '4096m', '1.5'))
model = LayerCost(True, 560000000, 270000000, 11008)
short = refined_rows(7, 768, 1280, 256)
long = refined_rows(32, 1088, 1920, 256)
assert short == 13 * 48 * 80 + 256 and long == 63 * 68 * 120 + 256
assert auto_workset(16*GIB, short, model).feed_rows > auto_workset(16*GIB, long, model).feed_rows
assert auto_workset(16*GIB, long, model).feed_rows > auto_workset(8*GIB, long, model).feed_rows
bf16 = model._replace(packed=False)
boundary = estimate_peak(long, bf16, Workset())
assert auto_workset(boundary, long, bf16) == Workset()
assert auto_workset(boundary, long, model).weight_rows > 0
assert auto_tile(8*GIB, 9, 96, 170) < auto_tile(22*GIB, 9, 96, 170)
assert auto_tile(8*GIB, 7, 24, 24) == 64 and auto_tile(0, 9, 96, 170) == 16

# Exercise only the worker's control flow with in-memory fakes. The rest of
# worker.py, including the import of torch, is deliberately never executed.
tree = ast.parse((Path(sys.argv[1])/'refine'/'worker.py').read_text(encoding='utf8'))
stage = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'refine_stage')
exec(compile(ast.Module(body=[stage], type_ignores=[]), 'refine_stage', 'exec'))
loads, calls = [], []
def load(*args, work):
    loads.append(work)
    return 'cached'
def refine(samples, text, weights, width, height, seed, device, tick, noise, work):
    assert weights == 'cached' and (width,height,seed,noise) == (1280,768,42,220)
    calls.append(work)
    if len(calls) < 3:
        raise MemoryError()
    return {'video_lat':'ok'}
refiner = SimpleNamespace(load=load, refine=refine)
torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None))
status = lambda text: None
auto_reserve = lambda: 4096*MIB
budget_hint = lambda: 30
usable_vram = lambda: (24 if not loads else 8)*GIB
args = SimpleNamespace(model='test',lora='adapter',seed=42,noise=220)
assert refine_stage(args,1280,768,SimpleNamespace(shape=(48,7)),[0]*256,model)[0] == 'ok'
assert len(loads) == 1 and len(calls) == 3 and calls[-1].compact
assert loads[0].feature_rows > calls[0].feature_rows > calls[1].feature_rows > calls[2].feature_rows
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
`;
  const python = process.env.PYTHON || (process.platform==='win32'?'python':'python3');
  const out=spawnSync(python,['-I','-B','-S','-X','utf8','-c',code,fileURLToPath(new URL('.',import.meta.url))],
    {windowsHide:true,encoding:'utf8',timeout:15000,env:{...process.env,CUDA_VISIBLE_DEVICES:'-1'}});
  assert.ifError(out.error);
  assert.equal(out.status,0,out.stderr);
});
