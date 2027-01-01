// CPU-only integration checks. The worker and GPU are simulated in a
// temporary Studio, with no real queue, Python, GPU or model access.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import {EventEmitter} from 'node:events';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {outputStore} from '../ui/output.mjs';
import {vovrSource} from '../ui/vovr.mjs';

const stem='MAGI2_w4_1798750433000_be902c';
const movie=stem+'.mp4';
const result=stem+'_vovr2x.mp4';
const fixture=t=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'magi-vovr-'));
  for(const dir of ['outputs','cache'])fs.mkdirSync(path.join(root,dir));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true,maxRetries:10}));
  return root;
};

test('VOVR accepts active Studio output URLs and exposes separate results in history',async t=>{
  const root=fixture(t);
  const outputs=outputStore(root);
  await outputs.manage({action:'save',path:path.join(root,'成片 & 超分')});
  const dest=outputs.target(),names=[];
  for(const suffix of ['','_refined','_rtx2x','_refined_rtx2x']){
    const name=stem+suffix+'.mp4',up=stem+suffix+'_vovr2x.mp4';
    const file=path.join(dest.dir,name);
    fs.writeFileSync(file,'original');
    const source=vovrSource(outputs,dest.url(name));
    assert.equal(source.file,fs.realpathSync.native(file));
    assert.equal(source.url,dest.url(name));
    assert.equal(source.name,name);
    fs.writeFileSync(path.join(dest.dir,up),'processed');
    assert.equal(outputs.resolveFile(dest.key,up),fs.realpathSync.native(path.join(dest.dir,up)));
    assert.throws(()=>vovrSource(outputs,dest.url(up)));
    assert.throws(()=>vovrSource(outputs,dest.url(name)));
    assert.equal(fs.readFileSync(file,'utf8'),'original');
    names.push(name,up);
  }
  for(const item of [stem+'_vovr2x_vovr2x.mp4',stem+'_vovr2x_rtx2x.mp4','private.mp4','foo.exe',result+'.part']){
    fs.writeFileSync(path.join(dest.dir,item),'unrelated');
    assert.equal(outputs.resolveFile(dest.key,item),null);
    assert.throws(()=>vovrSource(outputs,dest.url(item)));
  }
  for(const input of [null,{},'file:///'+movie,'/files/'+movie,'https://example.invalid/'+movie,
    '/files/../'+movie,'/files/%2e%2e/'+movie,dest.url(movie)+'&extra=1',path.join(dest.dir,movie)]){
    assert.throws(()=>vovrSource(outputs,input));
  }
  assert.deepEqual((await outputs.list()).map(f=>f.name).sort(),names.sort());
  await outputs.manage({action:'save',path:''});
  assert.throws(()=>vovrSource(outputs,dest.url(movie)));
  const tmp=fs.mkdtempSync(path.join(outputs.target().dir,'.aiwood-sr-'));
  fs.writeFileSync(path.join(tmp,result),'still encoding');
  assert.equal(outputs.resolveFile('',path.basename(tmp)+'/'+result),null);
  assert.equal((await outputs.list()).length,0);
});

async function mockStudio(t){
  const root=fixture(t),ui=path.join(root,'ui');
  const from=fileURLToPath(new URL('../ui/',import.meta.url));
  fs.cpSync(from,ui,{recursive:true});
  const pathOf=name=>pathToFileURL(path.join(ui,name)).href;
  fs.writeFileSync(path.join(ui,'vovr.mjs'),[
    "export {vovrSource} from "+JSON.stringify(pathToFileURL(path.join(from,'vovr.mjs')).href)+";",
    "export const flags={ready:true};",
    "export const vovrInfo=()=>({version:1,ready:flags.ready,reason:flags.ready?'':'worker missing'});",
    "export async function runVovr(arg){await arg.guard();return flags.worker(arg)}",
  ].join('\n'));
  const {flags}=await import(pathOf('vovr.mjs'));
  const {createStudio}=await import(pathOf('magi.mjs'));
  const gpu={available:true,computeCap:7.5,totalMB:32000,freeMB:26000,utilization:0,index:0,driver:'617.42'};
  const fetch=globalThis.fetch;
  globalThis.fetch=async()=>({ok:true,json:async()=>({exec_info:{queue_remaining:flags.queue??0}})});
  t.after(()=>{globalThis.fetch=fetch});
  const outputs=outputStore(root,{busy:()=>api.busy()});
  const api=createStudio({root,config:{},gpuStatus:async()=>gpu,outputs,
    occupied:()=>!!flags.occupied,log:()=>{}});
  t.after(()=>api.shutdown());
  const dest=outputs.target();
  fs.writeFileSync(path.join(dest.dir,movie),'source');
  return {api,gpu,outputs,dest,flags,url:dest.url(movie)};
}
async function finish(job){
  for(let tries=0;tries<200&&!job.end;tries++)await delay(5);
  assert.ok(job.end>=job.start);
  assert.equal(job.state,job.vovr.state);
  assert.equal(job.stage,job.vovr.stage);
}

test('VOVR status, guard checks, cancellation, child lifetime and verified history',async t=>{
  const {api,gpu,outputs,dest,flags,url}=await mockStudio(t);
  assert.deepEqual((await api.status()).vovr,{version:1,ready:true,reason:''});
  await assert.rejects(api.vovr({url,exe:'other.exe'}));
  await assert.rejects(api.vovr({path:'X:/video.mp4'}));
  flags.occupied=true;
  await assert.rejects(api.vovr({url}),/已有任务/);
  flags.occupied=false;
  let spawned=0;
  flags.worker=()=>{spawned++;throw Error('unexpected worker')};
  for(const [obj,key,value,reason] of [[gpu,'utilization',100,/显卡正在使用/],[gpu,'freeMB',1500,/可用显存/],
     [flags,'queue',2,/ComfyUI/],[flags,'ready',false,/worker missing/]]){
    const old=obj[key];obj[key]=value;
    const j=await api.vovr({url});
    await finish(j);
    assert.equal(j.state,'error');
    assert.equal(j.url,url);
    assert.match(j.vovr.error,reason);
    obj[key]=old;
  }
  assert.equal(spawned,0);
  const child=new EventEmitter();
  let killCount=0;
  let started;
  const tracked=new Promise(resolve=>{started=resolve});
  flags.worker=async({job,track})=>{
    track(child);
    Object.assign(job.vovr,{frames:2,total:8,pct:25});
    await new Promise((resolve,reject)=>{
      child.kill=()=>{killCount++;reject(Error('stopping'))};
      started();
    });
  };
  const active=await api.vovr({url});
  await tracked;
  assert.equal(active.kind,'vovr');
  assert.equal(active.progress.phase,'vovr');
  assert.equal(api.getJob().vovr.pct,25);
  assert.equal(active.sourceUrl,url);
  await assert.rejects(api.rtx({url}),/不支持 NVIDIA RTX/);
  await assert.rejects(api.vovr({url}),/尚未退出|已有任务/);
  await assert.rejects(outputs.manage({action:'save',path:''}),/任务/);
  api.cancel(active.id);
  await finish(active);
  assert.equal(active.state,'cancelled');
  assert.equal(active.url,url);
  assert.equal(killCount,1);
  // A process can emit an error before it is fully closed. It must still
  // occupy the Studio slot, even after the API reports cancellation.
  assert.ok(api.busy());
  await assert.rejects(api.vovr({url}),/尚未退出/);
  child.emit('close',1);
  assert.ok(!api.busy());
  flags.worker=async()=>({name:result,url:dest.url(result)});
  const missing=await api.vovr({url});
  await finish(missing);
  assert.equal(missing.state,'error');
  assert.equal(missing.url,url);
  flags.worker=async({source,job})=>{
    assert.equal(source.url,url);
    assert.ok(job.lines.some(line=>line.includes('生成进程已退出')));
    fs.writeFileSync(path.join(dest.dir,result),'success',{flag:'wx'});
    Object.assign(job.vovr,{frames:8,total:8});
    return {name:result,url:dest.url(result)};
  };
  const done=await api.vovr({url});
  await finish(done);
  assert.equal(done.state,'done');
  assert.equal(done.vovr.pct,100);
  assert.equal(done.url,dest.url(result));
  assert.equal(done.vovr.url,done.url);
  assert.equal(done.vovr.sourceUrl,url);
  assert.equal(fs.readFileSync(path.join(dest.dir,movie),'utf8'),'source');
  await assert.rejects(api.vovr({url:done.url}));
});
