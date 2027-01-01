import assert from 'node:assert/strict';
import test from 'node:test';
import {PassThrough} from 'node:stream';
import {once} from 'node:events';
import {normalize, nativeArgs, resourcePlan, renderEnv, memoryDiagnostic} from '../ui/magi.mjs';
import {beginProgress,progressEvent,readLines} from '../ui/progress.mjs';
import {inferGeForce,magiGpuStatus} from '../ui/gpu.mjs';
const p={model:'w4',mode:'t2v',res:'540p',aspect:'16:9',prompt:'测试',steps:16,seed:42,seconds:5,fps:12.5,vram:12,ram:32,audio:true,spark:true};
const f={index:'model.safetensors.index.json',encoder:'qwen.safetensors',tokenizer:'text_encoder',turbo:'turbo',stats:'stats',image:'first.png',ear:'ear.tmap',wan:'wan.tmap',prompt:'prompt.txt',output:'clip.mp4'};
const gpu={available:true,totalMB:32768,freeMB:29000,utilization:1,computeCap:12};
const resourceReason=(...args)=>resourcePlan(...args).reason;
const auto=normalize({...p,vram:'auto',ram:'auto'});
test('memory diagnostics distinguish shortage, decode need, low-memory tiles, and CUDA failures',()=>{
  const sampling=memoryDiagnostic('magi2: sampling VRAM insufficient, need 391 MiB more, free 720 MiB. ...');
  assert.match(sampling.message,/采样.*空闲 720 MiB，还差 391 MiB/);
  const decode=memoryDiagnostic('magi2: decode VRAM insufficient, need 1811 MiB, available 1202 MiB.');
  assert.match(decode.message,/解码.*需要 1811 MiB，可用 1202 MiB/);
  const tile=memoryDiagnostic('[magi2.decode] tile_px=192');
  assert.equal(tile.priority,0);
  assert.match(tile.message,/192 像素分块/);
  for(const line of ['CUDA error: out of memory','cudaErrorMemoryAllocation','cudaMalloc failed: out of memory','CUDA_ERROR_OUT_OF_MEMORY']){
    const oom=memoryDiagnostic(line);
    assert.equal(oom.priority,1);
    assert.match(oom.message,/显卡分配内存失败/);
  }
  for(const line of ['out of memory','CUDA illegal access','[magi2.decode] tile_px=0',''])assert.equal(memoryDiagnostic(line),null);
});
test('三种模式都支持 1 到 30 秒，帧数按所选帧率传给原生引擎',()=>{
  for(const mode of ['t2v','i2v','r2v'])for(const fps of [12.5,25]){
    const refs=mode==='r2v'?[{kind:'image',path:'D:/fixtures/ref.png'}]:[];
    for(let seconds=1;seconds<=30;seconds++){
      const request=normalize({...p,mode,refs,fps,seconds:String(seconds)});
      assert.equal(request.seconds,seconds);
      const cmd=nativeArgs(request,f);
      assert.equal(cmd[cmd.indexOf('--frames')+1],String(Math.round(fps*seconds)));
      assert.equal(cmd[cmd.indexOf('--fps')+1],String(fps));
    }
    for(const seconds of [0,-1,'',null,undefined,true,[1],1.5,'30.1',31,NaN,Infinity]){
      assert.throws(()=>normalize({...p,mode,refs,fps,seconds}),/生成时长/);
    }
  }
});
test('expanded weight caching respects commit, free RAM, existing limits and manual budgets',()=>{
  const plan=(free,headroom,total=127.8,env={},request=auto)=>resourcePlan(gpu,free,0,request,{total,headroom,env}).budgets;
  assert.deepEqual(plan(103,109),{vram:26,reserveMiB:2048,ram:80,pin:48});
  assert.deepEqual(plan(100,100),{vram:26,reserveMiB:2048,ram:80,pin:48});
  assert.deepEqual(plan(103,95),{vram:26,reserveMiB:2048,ram:72,pin:40});
  assert.deepEqual(plan(92,105),{vram:26,reserveMiB:2048,ram:72,pin:40});
  for(const low of [plan(99,91.9),plan(104,0),plan(103,NaN),plan(103,110,115),
      plan(104,104,128,{TELA_HOST_PIN_LIMIT_MB:'0'}),plan(104,104,128,{tela_host_pin_limit_mb:'20000'})]){
    assert.equal(low.pin,undefined);
    assert.ok(low.ram>=64&&low.ram<=70);
  }
  assert.deepEqual(plan(110,115,128,{},p),{vram:12,ram:32});
  const env={ORIGINAL:'1'};
  const fast=plan(103,109);
  const args=nativeArgs(auto,f,fast);
  assert.equal(args[args.indexOf('--ram-budget')+1],'80gb');
  assert.equal(renderEnv(env,fast).TELA_HOST_PIN_LIMIT_MB,'49152');
  assert.equal(renderEnv(env,plan(93,99)).TELA_HOST_PIN_LIMIT_MB,'40960');
  assert.equal(renderEnv(env,p).TELA_HOST_PIN_LIMIT_MB,undefined);
  assert.deepEqual(env,{ORIGINAL:'1'});
  assert.ok(resourcePlan(gpu,106,1,auto,{total:128,headroom:106,env}).reason);
});
test('native progress counts finished steps after sync and keeps layer submissions separate',()=>{
  const job={state:'running'};
  beginProgress(job,16);
  const emit=(line,t=100)=>progressEvent(job,'@TELA_PROGRESS '+line,t);
  assert.equal(progressEvent(job,'step 9/16'),false);
  assert.ok(emit('load 0 0 0 0'));
  assert.equal(job.progress.phase,'load');
  emit('encode 0 1 0 0');assert.equal(job.progress.phase,'encode');
  emit('prepare 1 1 0 0');assert.equal(job.progress.phase,'prepare');
  emit('sample 0 16 0 60');assert.equal(job.progress.phase,'sample');
  emit('layer 0 16 60 60',150);
  assert.equal(job.progress.layer,60);
  assert.equal(job.progress.completed,0);
  emit('step 1 16 60 60',200);
  assert.equal(job.progress.completed,1);
  assert.equal(job.progress.layer,0);
  emit('layer 1 16 9 60',205);
  for(const event of ['layer 0 16 40 60','layer 1 16 8 60','step 1 16 60 60','step 20 16 60 60','step 2 15 60 60','encode 0 1 0 0'])emit(event,225);
  assert.equal(job.progress.completed,1);
  assert.equal(job.progress.layer,9);
  assert.equal(job.progress.lastStep,200);
  for(let n=2;n<=16;n++)emit('step '+n+' 16 60 60',100+n*100);
  assert.equal(job.progress.lastStep-job.progress.sampleStart,1600);
  emit('decode 0 1 0 0');
  assert.equal(job.progress.phase,'decode');
  emit('save 1 1 0 0');
  assert.equal(job.progress.phase,'save');
  assert.equal(job.state,'running');
  assert.equal(job.progress.completed,16);
  emit('layer 13 16 2 60');assert.equal(job.progress.phase,'save');
});
test('split writes, CRLF and a final unterminated line do not lose progress or damage logs',async()=>{
  const stream=new PassThrough(),job={state:'running'},logs=[];
  beginProgress(job,2);
  readLines(stream,line=>{if(!progressEvent(job,line))logs.push(line)});
  const finished=once(stream,'end');
  const input=Buffer.from('中文\r\n@TELA_PROGRESS sample 0 2 0 60\n@TELA_PROGRESS step 1 2 60 60\r@TELA_PROGRESS layer 1 2 33 60\r\nend');
  for(let start=0;start<input.length;start+=3)stream.write(input.subarray(start,start+3));
  stream.end();
  await finished;
  assert.deepEqual(logs,['中文','end']);
  assert.equal(job.progress.completed,1);
  assert.equal(job.progress.layer,33);
  job.cancelled=true;
  progressEvent(job,'@TELA_PROGRESS step 2 2 60 60');
  assert.equal(job.progress.completed,1);
});
test('weight residency and actual Spark dispatch stay in the log and follow completed steps',()=>{
  const j={state:'running'};
  beginProgress(j,16);
  const emit=line=>progressEvent(j,line);
  assert.equal(emit('[magi2.memory] vram_mib=17345 pinned_mib=26624 streamed_mib=24'),false);
  assert.deepEqual(j.progress.weights,{vram:17345,pinned:26624,streamed:24});
  emit('@TELA_PROGRESS sample 0 16 0 40');
  assert.equal(emit('[magi2.spark] step=1/16 mode=warmup path=dense routed=0/40 ms=75487'),false);
  assert.equal(j.progress.completed,0);
  assert.deepEqual(j.progress.dispatch,{step:1,mode:'warmup',path:'dense',routed:0,layers:40,ms:75487});
  emit('@TELA_PROGRESS step 4 16 40 40');
  const msg='[magi2.spark] step=5/16 mode=grouped path=spark_fp8 routed=39/40 ms=61056';
  for(const bad of ['5/15','3/16','7/16'])emit(msg.replace('5/16',bad));
  emit(msg.replace('39/40','40/40'));
  emit(msg.replace('spark_fp8','dense'));
  assert.equal(j.progress.dispatch.step,1);
  emit(msg);
  assert.deepEqual(j.progress.dispatch,{step:5,mode:'grouped',path:'spark_fp8',routed:39,layers:40,ms:61056});
  emit('@TELA_PROGRESS step 5 16 40 40');
  emit('[magi2.spark] step=6/16 mode=classic path=spark_int8 routed=40/40 ms=67321');
  assert.equal(j.progress.dispatch.mode,'classic');
  emit('@TELA_PROGRESS step 6 16 40 40');
  j.cancelled=true;
  emit(msg.replace('5/16','7/16'));
  assert.equal(j.progress.dispatch.step,6);
  assert.deepEqual(j.progress.timing,{warmup:{steps:1,ms:75487},sparse:{steps:2,ms:128377}});
});
test('busy queue, missing telemetry and high memory usage block new operations',()=>{
  assert.match(resourceReason(gpu,95,1,p),/ComfyUI/);
  assert.ok(resourceReason(gpu,95,-1,p));
  assert.ok(resourceReason(null,95,0,p));
  assert.ok(resourceReason({...gpu,freeMB:2100},95,0,p));
  assert.ok(resourceReason({...gpu,utilization:90},95,null,p));
  assert.ok(resourceReason(gpu,31.99,0,p));
  assert.equal(resourceReason(gpu,32,0,p),'');
  assert.equal(resourceReason(gpu,96,0,p),'');
  assert.equal(resourceReason(gpu,96,null,p),'');
});
test('Auto reserves exact MiB by installed memory, adds preview once and leaves manual and dry renders alone',()=>{
  const key='TELA_MAGI2_AUTO_RESERVE_MIB';
  const dirty={[key]:'444',[key.toLowerCase()]:'999'};
  for(const [totalMB,base] of [[8192,768],[12288,768],[12289,832],[16384,1024],[24576,1536],[32768,2048],[49152,2048]]){
    for(const animatedPreview of [true,false]){
      const request=normalize({...auto,animatedPreview,previewStep:3,ram:32});
      const reserveMiB=base+(animatedPreview?512:0);
      const card={...gpu,totalMB,freeMB:reserveMiB+1024};
      const plan=resourcePlan(card,84,0,request);
      assert.deepEqual(plan.budgets,{vram:1,ram:32,reserveMiB});
      const env=renderEnv(dirty,plan.budgets,request.previewStep);
      assert.equal(env[key],String(reserveMiB));
      assert.equal(env[key.toLowerCase()],undefined);
      card.freeMB--;
      assert.match(resourcePlan(card,84,0,request).autoIssue,/不足 1 GiB/);
      const manual=resourcePlan(card,84,0,{...request,vram:1,ram:'auto'});
      assert.deepEqual(manual.budgets,{vram:1,ram:56});
      const dry=resourcePlan(card,84,0,request,null,true);
      for(const testPlan of [manual,dry]){
        assert.equal(testPlan.reason,'');
        assert.equal(testPlan.budgets.reserveMiB,undefined);
        const child=renderEnv(dirty,testPlan.budgets,request.previewStep);
        assert.equal(child[key],undefined);
        assert.equal(child[key.toLowerCase()],undefined);
      }
    }
  }
});
test('auto budgets cover low and high memory machines with no fixed 20/64 GiB ceiling',()=>{
  const plan=(video,free)=>resourcePlan({...gpu,freeMB:video*1024},free,0,auto);
  assert.deepEqual(plan(31,110).budgets,{vram:29,reserveMiB:2048,ram:73});
  assert.deepEqual(plan(27,84.9).budgets,{vram:25,reserveMiB:2048,ram:56});
  assert.deepEqual(plan(23,30).budgets,{vram:21,reserveMiB:2048,ram:16});
  assert.deepEqual(plan(23,30).limits,{vram:23,ram:30});
  assert.deepEqual(plan(22.99,29.99).budgets,{vram:20,reserveMiB:2048,ram:15});
  assert.deepEqual(plan(6,8).budgets,{vram:4,reserveMiB:2048,ram:2});
  assert.ok(plan(1,1).reason);
  assert.deepEqual(plan(48,256).budgets,{vram:46,reserveMiB:2048,ram:170});
  assert.ok(plan(.99,2).reason);
  assert.ok(plan(2,.99).reason);
  for(const queue of [1,-1,undefined,NaN]) assert.match(resourceReason(gpu,90,queue,auto),/ComfyUI/);
  for(const free of [null,NaN,Infinity]) assert.ok(resourceReason(gpu,free,0,auto));
  for(const bad of [null,{...gpu,utilization:25},{...gpu,freeMB:NaN}]) assert.ok(resourceReason(bad,90,0,auto));
});
test('either, both or neither budget can be automatic and native arguments are always numeric',()=>{
  for(const [vram,ram,v,r] of [['auto','auto',26,56],['auto','32',26,32],['12','auto',12,56],['12','32',12,32]]){
    const request=normalize({...p,vram,ram});
    const plan=resourcePlan(gpu,84,0,request);
    assert.equal(plan.reason,'');
    assert.deepEqual(plan.budgets,{vram:v,ram:r,...(vram==='auto'?{reserveMiB:2048}:{})});
    const args=nativeArgs(request,f,plan.budgets);
    assert.equal(args[args.indexOf('--vram-budget')+1],v+'gb');
    assert.equal(args[args.indexOf('--ram-budget')+1],r+'gb');
  }
  assert.throws(()=>nativeArgs(auto,f));
  for(const key of ['vram','ram'])for(const value of [0,null,'autogb','AUTO','NaN','-1'])assert.throws(()=>normalize({...p,[key]:value}));
});
test('a later snapshot recalculates only auto budgets, and can block an earlier valid plan',()=>{
  const mixed=normalize({...auto,ram:'32'});
  assert.deepEqual(resourcePlan(gpu,84,0,mixed).budgets,{vram:26,reserveMiB:2048,ram:32});
  const lower={...gpu,freeMB:24*1024};
  assert.deepEqual(resourcePlan(lower,60,0,mixed).budgets,{vram:22,reserveMiB:2048,ram:32});
  assert.equal(resourcePlan(lower,45,0,mixed).reason,'');
  assert.equal(resourcePlan(lower,60,0,{...auto,vram:20}).reason,'');
  assert.ok(resourcePlan(lower,31.99,0,mixed).reason);
  assert.ok(resourcePlan(lower,60,0,{...auto,vram:25}).reason);
  assert.ok(resourcePlan(lower,60,1,mixed).reason);
});
test('Spark modes are explicit when enabled and missing mode preserves the classic API',()=>{
  for(const [input,mode,keep] of [
    [{},'classic','0.25'],
    [{sparkMode:'grouped'},'grouped','0.25'],
    [{sparkMode:'grouped',topk:'0.3'},'grouped','0.3'],
    [{sparkMode:'classic',topk:0.4},'classic','0.4'],
    [{sparkMode:'grouped',topk:'1'},'grouped','1']
  ]){
    const request=normalize({...p,...input}),cmd=nativeArgs(request,f);
    assert.equal(request.sparkMode,mode);
    assert.equal(cmd[cmd.indexOf('--spark')+1],'on');
    assert.equal(cmd[cmd.indexOf('--spark-mode')+1],mode);
    assert.equal(cmd[cmd.indexOf('--spark-topk')+1],keep);
  }
  const off=nativeArgs(normalize({...p,spark:false,sparkMode:'grouped',topk:0.3}),f);
  assert.equal(off[off.indexOf('--spark')+1],'off');
  assert.ok(!off.includes('--spark-mode')&&!off.includes('--spark-topk'));
  for(const sparkMode of ['auto','',null,'classic --offline',1])assert.throws(()=>normalize({...p,sparkMode}));
  for(const topk of [0,0.2,0.31,'30%',NaN])assert.throws(()=>normalize({...p,topk}));
});
test('offline commands use only named inputs and fixed switches',()=>{
  const cmd=nativeArgs(normalize(p),f);
  assert.equal(cmd[cmd.indexOf('--preview')+1],'off');
  assert.ok(cmd.includes('--offline')&&cmd.includes('ear.tmap')&&cmd.includes('896x512'));
  assert.ok(!cmd.includes('--ref')&&!cmd.includes('wan.tmap')&&!cmd.includes('quantize'));
  const i2v=nativeArgs(normalize({...p,mode:'i2v',audio:false,aspect:'9:16'}),f);
  assert.ok(i2v.includes('512x896')&&i2v.includes('wan.tmap')&&i2v.includes('first.png')&&!i2v.includes('ear.tmap'));
  for (const [key,val] of Object.entries({model:'../x',mode:'edit',vram:0,seconds:-1,steps:0,seed:-1,res:'8k',prompt:'',fps:30}))assert.throws(()=>normalize({...p,[key]:val}));
});
test('manual budgets use positive integer GiB up to the actual free amount',()=>{
  for(const [vram,ram] of [[1,1],[2,4],[6,8],[12,16],[24,85],[47,191]]){
    const user=normalize({...p,vram:String(vram),ram:String(ram)});
    const plan=resourcePlan({...gpu,freeMB:vram*1024},ram,0,user);
    assert.deepEqual(plan.budgets,{vram,ram});
    assert.ok(resourcePlan({...gpu,freeMB:vram*1024-1},ram,0,user).reason);
    assert.ok(resourcePlan({...gpu,freeMB:vram*1024},ram-.01,0,user).reason);
  }
  for(const key of ['vram','ram'])for(const value of [1.25,[],[4],true,'custom','1.0','1e2','0xff','0',Number.MAX_SAFE_INTEGER+1]){
    assert.throws(()=>normalize({...p,[key]:value}));
  }
});
test('GPU generations and masked CPU checks respect queue and activity',()=>{
  for(const cap of [8.6,8.9,12]){
    assert.equal(resourceReason({...gpu,computeCap:cap,freeMB:3072},9,null,auto),'');
  }
  for(const cap of [7.5,8.0,9.0,null]){
    const other={...gpu,computeCap:cap,freeMB:50};
    assert.ok(resourceReason({...gpu,computeCap:cap},96,0,auto));
    assert.equal(resourcePlan(other,.25,0,p,null,true).reason,'');
    assert.match(resourcePlan(other,20,1,p,null,true).reason,/ComfyUI/);
    assert.ok(resourcePlan({...other,utilization:25},20,0,p,null,true).reason);
  }
});
const device=(index,name,cap,total,free=total,util=0)=>[
  index,'GPU-0000000'+index+'-0123-4567-890a-0123456789bc','00000000:0'+index+':00.0',
  name,'595.50',total,total-free,free,util,'N/A',cap
];
test('old-driver query retries without compute_cap and never assumes a 50-series GPU',async()=>{
  assert.equal(inferGeForce('NVIDIA GeForce RTX 2080 Ti'),7.5);
  assert.equal(inferGeForce('NVIDIA GeForce RTX 3070 Laptop GPU'),8.6);
  assert.equal(inferGeForce('RTX 4060Ti'),8.9);
  assert.equal(inferGeForce('NVIDIA GeForce RTX 5080'),12);
  for(const name of ['RTX A4000','RTX 5000','Unknown','GeForce GTX 1070'])assert.equal(inferGeForce(name),null);
  const run=async(exe,args)=>{
    assert.equal(exe,'nvidia-smi');
    if(args[0].includes('compute_cap'))throw new Error('unsupported field');
    const row=device(0,'NVIDIA GeForce RTX 3060',8.6,12288);
    row[4]='515.00';
    return {stdout:row.slice(0,-1).join(', ')};
  };
  const card=await magiGpuStatus(run,{TELA_FORCE_COMPUTE_CAP:'12'});
  assert.equal(card.computeCap,8.6);
  assert.equal(card.temperatureC,null);
  assert.ok(card.inferred&&card.driverHint);
  assert.equal(resourceReason(card,24,0,auto),'');
  assert.equal((await magiGpuStatus(async()=>{throw Error()},{})).available,false);
});
test('multi-GPU parsing keeps each row intact and pins the selected device by UUID',async()=>{
  const rows=[device(0,'RTX 2080 Ti',7.5,11000),device(1,'RTX 4060',8.9,8192),
    device(2,'RTX 3090',8.6,24576,10934,75)];
  const probe=env=>magiGpuStatus(async()=>({stdout:rows.map(line=>line.join(', ')).join('\r\n')}),env);
  const card=await probe({});
  assert.equal(card.count,3);
  assert.equal(card.name,'RTX 3090');
  assert.equal(card.freeMB,10934);
  assert.equal(card.deviceUUID,rows[2][1]);
  assert.ok(!JSON.stringify(card).includes(card.deviceUUID));
  assert.match(resourceReason(card,48,0,auto),/显卡正在使用/);
  const other=await probe({CUDA_VISIBLE_DEVICES:rows[1][1]});
  assert.equal(other.name,'RTX 4060');
  assert.equal((await probe({CUDA_VISIBLE_DEVICES:'1,0',CUDA_DEVICE_ORDER:'PCI_BUS_ID'})).index,1);
  assert.match(resourceReason(await probe({CUDA_VISIBLE_DEVICES:rows[0][1]}),20,0,auto),/不支持 RTX 20/);
  for(const mask of ['1','-1','','GPU-0000000','GPU-00000004'])assert.equal((await probe({CUDA_VISIBLE_DEVICES:mask})).available,false);
  rows.splice(2,1);
  assert.equal((await probe({})).index,1);
});

test('explain Auto shortage after reserving desktop space',()=>{
  const d=memoryDiagnostic('magi2: sampling VRAM insufficient, need 670 MiB more, free 8020 MiB after display reserve. Reduce resolution, duration, fps or references.');
  assert.equal(d.priority,2);
  assert.match(d.message,/预览余量后可用 8020 MiB，采样还差 670 MiB/);
});

test('Auto adjusts for the requested clip and still respects explicit limits',()=>{
  const card={...gpu,totalMB:32607,freeMB:30886};
  const short={...auto,width:640,height:352,seconds:2,fps:12.5,audio:false,spark:false};
  const heavy={...short,width:896,height:512,seconds:10,fps:25,previewStep:2,spark:true,sparkMode:'grouped',topk:0.4};
  const plan=p=>resourcePlan(card,84,0,p).budgets;
  const base=plan(short),task=plan(heavy);
  assert(task.reserveMiB>base.reserveMiB+512);
  assert(task.reserveMiB>plan({...heavy,fps:12.5}).reserveMiB);
  assert(task.reserveMiB>plan({...heavy,width:640,height:352}).reserveMiB);
  assert(task.reserveMiB>plan({...heavy,seconds:2}).reserveMiB);
  assert(task.reserveMiB>plan({...heavy,spark:false}).reserveMiB);
  const refs={...heavy,mode:'r2v',refs:[{kind:'video'},{kind:'image'}],lora:'local',audioRef:'ref',audio:true};
  assert(plan(refs).reserveMiB>task.reserveMiB);
  assert.equal(plan(refs).reserveMiB,globalThis.magiBudgetPlan(card,{...refs,refs:undefined,videos:1,images:1}).reserveMiB);
  for(const totalMB of [6144,8192,12288,16384,24576,32607,49152]){
    for(const width of [640,896,1280])for(const seconds of [1,5,10,20,30])for(const fps of [12.5,25]){
      const freeMB=totalMB-960;
      const result=resourcePlan({...card,totalMB,freeMB},45,0,{...refs,width,height:720,seconds,fps});
      assert.equal(result.reason,'');
      const b=result.budgets;
      assert(b.reserveMiB>=768&&b.reserveMiB<=4096&&b.reserveMiB%64===0&&b.vram>=1);
      assert(b.vram*1024+b.reserveMiB<=freeMB);
    }
  }
  assert.equal(plan({...refs,vram:20}).reserveMiB,undefined);
  const name='TELA_MAGI2_AUTO_RETRY';
  assert.equal(renderEnv({[name]:'1'},base)[name],undefined);
  assert.equal(renderEnv({[name.toLowerCase()]:'1'},{...base,streaming:true})[name],'1');
  assert.equal(renderEnv({},{vram:3,ram:4,streaming:true})[name],undefined);
});
