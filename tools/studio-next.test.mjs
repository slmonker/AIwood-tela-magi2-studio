import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {checkpointStore} from '../ui/resume.mjs';
import {normalize,renderEnv,resourcePlan} from '../ui/magi.mjs';
import {fitqRun,fitqProgress,fitqInfo} from '../ui/fitq.mjs';
import {rtxInfo} from '../ui/rtx.mjs';
const standard={model:'w4',mode:'t2v',prompt:'下雨的午后',seconds:10,res:'480p',aspect:'16:9',fps:12.5,seed:4135,
    steps:6,vram:'auto',ram:'auto',topk:0.4,spark:true};
const up={...standard,engine:'upstream',resumeEnabled:true,sampler:'euler'};
const fitq={...standard,engine:'fitq',model:'fitq135',sampler:'unipc',spark:false};
const gpu={available:true,computeCap:7.5,totalMB:32607,freeMB:26000,utilization:0,driver:'617.42'};
const temp=t=>{
  const base=fs.mkdtempSync(path.join(os.tmpdir(),'studio-cpu-'));
  t.after(()=>fs.rmSync(base,{recursive:true,force:true}));
  fs.mkdirSync(path.join(base,'cache'));
  return base;
};
test('native, new and FITQ option boundaries are independent',()=>{
  assert.equal(normalize(standard).engine,undefined);
  assert.throws(()=>normalize({...standard,seconds:31}));
  assert.equal(normalize({...up,resumeEnabled:false,seconds:120,windowMode:'auto'}).seconds,120);
  assert.throws(()=>normalize({...up,seconds:31}));
  assert.throws(()=>normalize({...up,model:'fitq135'}));
  assert.throws(()=>normalize({...fitq,engine:'compat'}));
  assert.throws(()=>normalize({...fitq,mode:'i2v'}));
  for(const bad of [{spark:true},{refiner:true},{animatedPreview:true},{sampler:'res_2s'},{resumeEnabled:true}])
    assert.throws(()=>normalize({...fitq,...bad}));
  assert.equal(normalize(fitq).sampler,'unipc');
  const native=resourcePlan(gpu,105,0,normalize(standard));
  const updated=resourcePlan(gpu,105,0,normalize(up));
  const preview=resourcePlan(gpu,105,0,normalize({...up,animatedPreview:true}));
  assert.equal(typeof native.budgets.vram,'number');
  assert.equal(updated.budgets.vram,'auto');
  assert.equal(updated.budgets.ram,'auto');
  assert.equal(updated.budgets.reserveMiB,native.budgets.reserveMiB);
  assert.equal(preview.budgets.reserveMiB-updated.budgets.reserveMiB,512);
  assert.equal(Number(renderEnv({},preview.budgets,1).TELA_MAGI2_AUTO_RESERVE_MIB),preview.budgets.reserveMiB);
  assert.ok(resourcePlan(gpu,105,0,{...up,vram:28}).reason);
  assert.ok(resourcePlan(gpu,105,0,{...fitq,ram:106}).reason);
  assert.ok(resourcePlan({...gpu,computeCap:8.6},105,0,up).reason);
  assert.ok(resourcePlan({...gpu,utilization:80},105,0,fitq).reason);
});
test('upstream reserve and pin limits stay separate from manual budgets, dry runs and FITQ',()=>{
  const host={total:128,headroom:104,env:{}};
  const plan=(p=up,h=host,check=false)=>resourcePlan(gpu,105,0,normalize(p),h,check).budgets;
  const high=plan();
  assert.equal(high.vram,'auto');
  assert.equal(high.ram,'auto');
  assert.equal(high.pin,48);
  const cap='TELA_STUDIO_PIN_CAP_MIB';
  const live=renderEnv({},high,0,'upstream');
  assert.equal(live[cap],String(48*1024));
  assert.equal(live.TELA_HOST_PIN_LIMIT_MB,undefined);
  const override=renderEnv({TELA_HOST_PIN_LIMIT_MB:'256',[cap]:'1024'},high,0,'upstream');
  assert.equal(override[cap],undefined);
  assert.equal(override.TELA_HOST_PIN_LIMIT_MB,'256');
  assert.equal(renderEnv({[cap]:'1024'},high)[cap],undefined);
  assert.equal(plan(up,{...host,headroom:92}).pin,40);
  for(const h of [{...host,total:96},{...host,headroom:91},{...host,env:{tela_host_pin_limit_mb:'1024'}}])
    assert.equal(plan(up,h).pin,undefined);
  assert.equal(plan({...up,ram:72}).pin,undefined);
  assert.deepEqual(plan({...up,vram:16}),{ram:'auto',vram:16});
  assert.equal(plan(fitq).pin,undefined);
  assert.deepEqual(plan(up,host,true),{ram:'auto',vram:'auto'});
  const manual=plan({...up,vram:16,ram:48});
  assert.deepEqual(manual,{ram:48,vram:16});
  const env=renderEnv({TELA_MAGI2_AUTO_RESERVE_MIB:'3000',TELA_MAGI2_AUTO_RETRY:'1',[cap]:'1024'},manual,0,'upstream');
  assert.equal(env[cap],undefined);
  assert.equal(env.TELA_MAGI2_AUTO_RESERVE_MIB,undefined);
  assert.equal(env.TELA_MAGI2_AUTO_RETRY,undefined);
});
function step(dir,step,p,cut=false){
  const meta={family:'magi2',step:String(step),total_steps:String(p.steps),seed:String(p.seed),sampler:p.sampler,
    fps:String(p.fps),width:String(p.width),height:String(p.height),checkpoint_hash:'abc'};
  const h=Buffer.from(JSON.stringify({__metadata__:meta,video_xt:{dtype:'F32',shape:[1,1,1,1],data_offsets:[0,4]}}));
  const data=Buffer.alloc(8+h.length+(cut?3:4));
  data.writeBigUInt64LE(BigInt(h.length));h.copy(data,8);
  fs.writeFileSync(path.join(dir,'step_0'+step+'.safetensors'),data);
}
test('only latest valid checkpoint survives failure, same dropped content works at another path',async t=>{
  const root=temp(t),store=checkpointStore(root);
  const pic=path.join(root,'first.png'),file=path.join(root,'a.txt');
  fs.writeFileSync(pic,'image bytes');fs.writeFileSync(file,'model');
  const f={image:pic,encoder:file,index:file,tokenizer:file,turbo:file};
  const p=normalize({...up,mode:'i2v'});
  await store.prepare({check:true},p,f,{});
  assert.equal(fs.existsSync(f.resumeDir),false);
  const finish=await store.prepare({},p,f,{});
  step(f.resumeDir,1,p);step(f.resumeDir,2,p);step(f.resumeDir,3,p,true);
  fs.writeFileSync(path.join(f.resumeDir,'step_04.safetensors.tmp.123.133'),'');
  assert.equal(finish(false),true);
  assert.deepEqual(fs.readdirSync(f.resumeDir).sort(),['step_02.safetensors','studio.json']);
  const [s]=store.list();
  assert.equal(s.step,2);
  const saved=fs.readFileSync(path.join(f.resumeDir,'studio.json'),'utf8');
  assert.ok(!saved.includes('下雨')&&!saved.includes('first.png'));
  const again={...p,resumeId:s.id,ram:6,vram:5};
  for(const bad of [{seed:10},{prompt:'sunny'},{sampler:'dpmpp_2m'},{topk:.3}]){
    await assert.rejects(store.prepare({}, {...again,...bad},f,{}),/不匹配/);
  }
  const second=path.join(root,'new.png');
  fs.writeFileSync(second,'another');f.image=second;
  await assert.rejects(store.prepare({},again,f,{}),/不匹配/);
  fs.writeFileSync(second,'image bytes');
  const success=await store.prepare({},again,f,{});
  assert.equal(path.basename(f.resume),'step_02.safetensors');
  assert.equal(success(true),false);
  assert.deepEqual(store.list(),[]);
  assert(!fs.existsSync(f.resumeDir));
  assert.ok(fs.existsSync(second));
  assert.throws(()=>store.discard('../a.txt'));
});
test('checkpoint discard rejects redirected folders and keeps unrelated files',async t=>{
  const root=temp(t),store=checkpointStore(root),p=normalize(up),f={};
  const finish=await store.prepare({},p,f,{});
  step(f.resumeDir,1,p);
  const innocent=path.join(f.resumeDir,'my.mp4');
  fs.writeFileSync(innocent,'keep');
  finish(false);
  const id=store.list()[0].id;
  const redirected='a'.repeat(32),symlink=path.join(root,'cache','resume-'+redirected);
  fs.symlinkSync(f.resumeDir,symlink,'junction');
  assert.throws(()=>store.discard(redirected));
  assert.equal(store.list().length,1);
  store.discard(id);
  assert.equal(fs.readFileSync(innocent,'utf8'),'keep');
});
test('FITQ feature encoder exits before worker, temporary features removed on success and on failure',async t=>{
  const root=temp(t),p=normalize({...fitq,audio:true});
  fs.mkdirSync(path.join(root,'tools','fitq'),{recursive:true});
  fs.mkdirSync(path.join(root,'bin'));
  const engine=path.join(root,'bin','tela-next.exe');
  for(const filename of [engine,path.join(root,'tools','fitq','worker.py'),path.join(root,'tools','rtx_interpolate.py')])
    fs.writeFileSync(filename,'');
  const runtime={fitqPython:'python.exe',ffmpeg:'ffmpeg.exe',rtxPython:'python.exe',ffprobe:'ffprobe.exe'};
  assert.ok(fitqInfo(root,runtime).ready);
  assert.ok(!rtxInfo(root,runtime,{...gpu,computeCap:8.6}).ready);
  assert.ok(!rtxInfo(root,runtime,{...gpu,computeCap:8.9}).ready);
  for(const mode of ['check','ok','fail']){
    const j={id:'unit',check:mode==='check',budgets:resourcePlan(gpu,105,0,p).budgets,state:'running'};
    const f={index:'magi2_fitq_manifest.json',turbo:'turbo',encoder:'Qwen',tokenizer:'json',prompt:'p.txt',output:path.join(root,mode+'.mp4')};
    let encoded=false,calls=0;
    const run=async(job,env,exe,args,cpu)=>{
      calls++;
      if(exe===engine){
        assert.equal(cpu,false);assert.equal(args[1],'studio-encode');
        assert.equal(Number(args.at(-1)),j.budgets.encodeMiB);
        await new Promise(resolve=>setImmediate(resolve));
        fs.writeFileSync(f.text,'result');encoded=true;
      }else{
        assert.equal(exe,'python.exe');assert.equal(cpu,j.check);
        assert.equal(encoded,!j.check);
        assert.equal(fs.existsSync(f.text),!j.check);
        assert(args.includes('ear.pyt')&&args.includes('stats')&&args.includes('unipc'));
        if(!j.check)fs.writeFileSync(args[args.indexOf('--output')+1],Buffer.alloc(4096));
        if(mode==='fail')throw Error('No space');
        if(!j.check){
          fitqProgress(j,'[fitq] step=1/6 ms=100');
          assert.equal(j.progress.completed,1);
        }
      }
    };
    const r=fitqRun({root,engine,j,p,f,snapshot:{runtime,files:{ear:'ear.pyt',stats:'stats'}},env:{},run,append(){}});
    if(mode==='fail')await assert.rejects(r,/No space/);else await r;
    assert.equal(calls,j.check?1:2);
    assert(!fs.existsSync(f.text));
    assert.equal(fs.existsSync(f.output),mode==='ok');
    assert(!fs.readdirSync(root).some(s=>s.includes('pending.mp4')));
  }
});
