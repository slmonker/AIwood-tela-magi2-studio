import {edition} from '../ui/edition.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import os from 'node:os';
import path from 'node:path';
import fs from 'node:fs';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {rtxSource,rtxInfo,parseRtxProgress,verifyRtx,wantsRtx,videoInfo} from '../ui/rtx.mjs';
import {createStudio} from '../ui/magi.mjs';
import {outputStore} from '../ui/output.mjs';
import {resolveRuntime} from '../ui/runtime.mjs';

const source='MAGI2_w4_1798750433000_be902c.mp4';
const refined=source.replace('.mp4','_refined.mp4');
const result=name=>name.replace('.mp4','_rtx2x.mp4');
function tempStudio(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-rtx-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true,maxRetries:5}));
  for(const dir of ['outputs','cache','tools'])fs.mkdirSync(path.join(root,dir));
  return root;
}
test('RTX: only Studio MP4s in the active directory, including refined clips, once',async t=>{
  const root=tempStudio(t),store=outputStore(root);
  await store.manage({action:'save',path:path.join(root,'作品 & 补帧')});
  const dest=store.target();
  for(const name of [source,refined]){
    fs.writeFileSync(path.join(dest.dir,name),'original');
    const s=rtxSource(store,dest.url(name));
    assert.equal(s.url,dest.url(result(name)));
    fs.writeFileSync(s.target,'interpolated');
    assert.throws(()=>rtxSource(store,s.sourceUrl),/已有/);
    assert.throws(()=>rtxSource(store,s.url),/已补帧/);
    assert.equal(rtxSource(store,s.url,true).input,s.target);
    assert.equal(fs.readFileSync(s.input,'utf8'),'original');
  }
  for(const wrong of ['private.mp4',result(result(source)),source+'.part',source+'?folder=other']){
    assert.throws(()=>rtxSource(store,dest.url(wrong),true));
  }
  assert.equal((await store.list()).length,4);
  assert.throws(()=>rtxSource(store,'/files/'+source,true));
  assert.throws(()=>rtxSource(store,'file:///'+source,true));
  assert.throws(()=>rtxSource(store,'/files/../'+source,true));
  await store.manage({action:'save',path:''});
  assert.throws(()=>rtxSource(store,dest.url(source),true));
});
test('2x progress, unchanged duration and audio, no optional setting implicitly starts RTX',()=>{
  assert.equal(wantsRtx({}),false);
  assert.throws(()=>wantsRtx({rtx:true}),/不支持 NVIDIA RTX/);
  assert.throws(()=>wantsRtx({rtx:'false'}));
  const stats={frame:0,cuts:0,total:0};
  assert.equal(parseRtxProgress('[rtx] frame=5 total=10 cuts=1 fps=25',stats),true);
  for(const bad of ['[rtx] frame=6 total=9 cuts=1 fps=25','[rtx] frame=4 total=10 cuts=0 fps=25','unexpected'])
    assert.equal(parseRtxProgress(bad,stats),false);
  const before={fps:12.5,frames:10,width:1280,height:720,seconds:0.8,audio:true};
  const after={...before,fps:25,frames:20};
  assert.throws(()=>verifyRtx(before,after,stats));
  assert.ok(parseRtxProgress('[rtx] frame=10 total=10 cuts=1 fps=25',stats));
  verifyRtx(before,after,stats);
  for(const change of [{width:720},{audio:false},{frames:19},{seconds:0.78-0.01},{fps:50}])
    assert.throws(()=>verifyRtx(before,{...after,...change},stats));
  assert.equal(rtxInfo('.',{},{}).ready,false);
});

// This test only uses the local Python and FFmpeg explicitly opted into by the
// developer. The synthetic worker never enters the real NVIDIA GPU session.
test('enabled builds use the manual queue, SM75 rejects all frame interpolation requests (CPU)',{
  skip:edition.interpolation&&!process.env.TELA_TEST_RTX_CPU,timeout:30000
},async t=>{
  const root=tempStudio(t),outputs=outputStore(root);
  if(!edition.interpolation){
    const api=createStudio({root,config:{},outputs,log:()=>{},gpuStatus:async()=>assert.fail('unexpected GPU probe')});
    for(const args of [{url:'/files/'+source},{action:'probe',url:'/files/'+source}])
      await assert.rejects(api.rtx(args),/不支持 NVIDIA RTX/);
    await assert.rejects(api.start({rtx:true},false),/不支持 NVIDIA RTX/);
    assert.ok(!api.busy());return;
  }
  const dest=outputs.target(),file=path.join(dest.dir,source);
  const runtime=resolveRuntime(root,{});
  assert.ok(runtime.rtxPython&&runtime.ffmpeg&&runtime.ffprobe);
  execFileSync(runtime.ffmpeg,['-v','error','-f','lavfi','-i','testsrc2=s=320x180:r=25/2:d=1.6','-f','lavfi','-i',
    'sine=frequency=440:sample_rate=48000:duration=1.6','-c:v','libx264','-threads','1','-c:a','aac','-n',file],{windowsHide:true});
  const original=fs.readFileSync(file);
  const py=path.join(root,'tools','rtx_interpolate.py');
  const actual=fileURLToPath(new URL('./rtx_interpolate.py',import.meta.url));
  const makeWorker=body=>fs.writeFileSync(py,'import os,sys\nos.environ["CUDA_VISIBLE_DEVICES"]="-1"\n'+body);
  const log=[];
  const gpu={available:true,computeCap:12,driver:'617.42',freeMB:23000,utilization:0,index:0};
  const api=createStudio({root,config:{},outputs,occupied:()=>false,log:(_,s)=>log.push(s),gpuStatus:async()=>gpu});
  const save=globalThis.fetch;globalThis.fetch=async()=>({ok:true,json:async()=>({exec_info:{queue_remaining:0}})});
  t.after(()=>{globalThis.fetch=save;api.shutdown()});
  const url=dest.url(source);
  const wait=async pred=>{for(let i=0;i<200;i++){if(pred())return;await delay(50)}assert.fail('timeout: '+log.join())};
  const finish=j=>wait(()=>j.state!=='running'&&!!j.end);
  assert.deepEqual(await api.rtx({action:'probe',url}),{fps:12.5});
  makeWorker('import time\nprint("[rtx] frame=1 total=20 cuts=0 fps=25",flush=True)\ntime.sleep(8)');
  const cancel=await api.rtx({url});
  await assert.rejects(api.rtx({url}),/已有任务/);
  await wait(()=>cancel.rtx.frame===1);
  api.cancel(cancel.id);
  await finish(cancel);
  assert.equal(cancel.state,'cancelled');
  gpu.utilization=100;
  const busy=await api.rtx({url});await finish(busy);assert.equal(busy.state,'error');
  assert.match(busy.stage,/显卡正在使用/);
  gpu.utilization=0;
  makeWorker('open(sys.argv[sys.argv.index("--output")+1],"xb").write(b"broken")\nprint("[rtx-error] 测试异常",file=sys.stderr)\nsys.exit(1)');
  const error=await api.rtx({url});await finish(error);
  assert.equal(error.state,'error');assert.match(error.stage,/测试异常/);assert.equal(error.url,url);
  assert.deepEqual(fs.readdirSync(dest.dir),[source]);
  makeWorker('import contextlib,runpy\nworker=runpy.run_path('+JSON.stringify(actual)+')\n'+
    'worker["process"].__globals__["gpu_session"]=lambda info:contextlib.nullcontext(lambda a,b:a)\n'+
    'sys.exit(worker["main"]())\n');
  const job=await api.rtx({url});await finish(job);
  assert.equal(job.state,'done',JSON.stringify(job));
  assert.equal(job.url,dest.url(result(source)));
  assert.equal(job.rtx.sourceUrl,url);
  const output=await videoInfo(runtime.ffprobe,path.join(dest.dir,result(source)));
  assert.equal(output.frames,40);
  assert.equal(output.fps,25);
  assert.equal(output.audio,true);
  assert.equal(output.seconds,1.6);
  assert.ok(original.equals(fs.readFileSync(file)));
  await assert.rejects(api.rtx({url:job.url}),/已补帧/);
  assert.equal((await outputs.list()).length,2);
});
