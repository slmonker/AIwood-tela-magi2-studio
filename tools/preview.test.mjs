import test from 'node:test';
import assert from 'node:assert/strict';
import {PassThrough} from 'node:stream';
import {once,EventEmitter} from 'node:events';
import {setImmediate as tick} from 'node:timers/promises';
import {syncBuiltinESMExports} from 'node:module';
import childProcess,{spawn} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {runInNewContext} from 'node:vm';
import {normalize,nativeArgs,renderEnv,refinerEnv,createStudio} from '../ui/magi.mjs';
import {beginProgress,progressEvent,readLines} from '../ui/progress.mjs';
import {previewSession,previewEnv} from '../ui/preview.mjs';

const base={model:'w4',mode:'t2v',res:'480p',aspect:'16:9',prompt:'test',steps:6,seed:7,seconds:2,
  fps:25,vram:12,ram:32};
const key='TELA_MAGI2_PREVIEW_STEP';
const reserveKey='TELA_MAGI2_AUTO_RESERVE_MIB';
const expertKey='TELA_STUDIO_MOE_CHUNK_ROWS';
const vramLine=(phase,free=16700,weights=0,pinned=0)=>
  '[magi2.vram] phase='+phase+' free_mib='+free+' weights_mib='+weights+' pinned_mib='+pinned;
const manualBudget='[magi2.auto] reserve_mib=512 free_mib=16700 workspace_mib=3800 weight_budget_mib=12288';
const cacheThresholds='[magi2.cache] target_mib=3072 trigger_mib=2944 floor_mib=1280';
const cacheAction=(name,free=3068,released=0,gain=0)=>
  '[magi2.cache] action='+name+' free_mib='+free+' released_mib='+released+' gain_mib='+gain;
const prefix=(step=2,w=1,h=1,n=1,mode='turbo')=>
  '[magi2.preview] step='+step+' width='+w+' height='+h+' frames='+n+' mode='+mode+' rgb=';

function setup(extra={},stderr=true){
  const job={id:'6dfccbbe-c8ad-4607-b115-b591e62dc8a0',state:'running',previewStep:2,lines:[],...extra};
  beginProgress(job,6);
  const session=previewSession(),stream=new PassThrough();
  readLines(stream,line=>{
    if(!progressEvent(job,line))job.lines.push(line);
  },stderr?head=>session.begin(job,head):undefined);
  function get(url=job.preview?.url,remoteAddress='127.0.0.1',method='GET'){
    const out={};
    session.respond({url,method,socket:{remoteAddress}},{
      writeHead(status,headers){Object.assign(out,{status,headers})},
      end(bytes){out.bytes=bytes}
    },job);
    assert.equal(out.headers['Cache-Control'],'no-store');
    return out;
  }
  async function close(){
    const done=once(stream,'end');
    stream.end();
    await done;
  }
  return {job,session,stream,get,close};
}

test('dynamic preview is opt-in, validates the first step and does not enable the terminal HUD',()=>{
  assert.equal(normalize(base).previewStep,0);
  assert.equal(normalize({...base,animatedPreview:false,previewStep:-7}).previewStep,0);
  const enabled={...base,animatedPreview:true};
  assert.equal(normalize(enabled).previewStep,2);
  assert.equal(normalize({...enabled,steps:1}).previewStep,1);
  for(const n of [1,6])assert.equal(normalize({...enabled,previewStep:n}).previewStep,n);
  for(const n of [null,false,0,-1,7,1.5,'2',Infinity,NaN,{}])assert.throws(()=>normalize({...enabled,previewStep:n}),/预览/);
  for(const value of [1,'true',null,{}])assert.throws(()=>normalize({...base,animatedPreview:value}),/预览/);
  const args=nativeArgs(normalize(enabled),{});
  assert.equal(args[args.indexOf('--preview')+1],'off');
  const env={[key]:'9',[key.toLowerCase()]:'8',[reserveKey]:'31',[reserveKey.toLowerCase()]:'12',PATH:'ok'};
  assert.deepEqual(previewEnv(env),{PATH:'ok'});
  assert.deepEqual(renderEnv(env,{}),{PATH:'ok',TELA_STUDIO_PROGRESS:'1'});
  assert.deepEqual(renderEnv(env,{pin:40},3),{PATH:'ok',TELA_STUDIO_PROGRESS:'1',TELA_HOST_PIN_LIMIT_MB:'40960',[key]:'3'});
  assert.equal(env[key],'9');
});

test('stderr handles split UTF-8, every header boundary, split CRLF, base64 quartets and final EOF',async()=>{
  const {job,stream,get,close}=setup();
  const rgb=Buffer.alloc(45*31*3*3);
  for(let i=0;i<rgb.length;i++)rgb[i]=(i*7+31)%256;
  const text=Buffer.from('中文日志\r\n@TELA_PROGRESS step 2 6 40 40\r'+prefix(2,45,31,3)+rgb.toString('base64')+'\r\n');
  for(const byte of text)stream.write(Buffer.from([byte]));
  assert.equal(job.progress.completed,2);
  assert.deepEqual(job.lines,['中文日志']);
  assert.deepEqual(job.preview,{step:2,width:45,height:31,frames:3,mode:'turbo',url:'/api/magi/preview/'+job.id+'/2'});
  assert(!JSON.stringify(job).includes(rgb.toString('base64').slice(0,24)));
  const old=job.preview.url;
  const response=get();
  assert.equal(response.status,200);
  assert.equal(response.headers['Content-Type'],'application/octet-stream');
  assert.equal(response.headers['Content-Length'],rgb.length);
  assert.deepEqual(response.bytes,rgb);
  assert.equal(get(old+'?wrong=1').status,404);
  assert.equal(get(old.replace(job.id,'another')).status,404);
  assert.equal(get(old,'10.1.2.3').status,403);
  assert.equal(get(old,'127.0.0.1','POST').status,405);
  stream.write(prefix(3,1,1,1,'latent')+'AQID');
  await close();
  assert.equal(job.preview.mode,'latent');
  assert.equal(get(old).status,404);
  assert.deepEqual(get().bytes,Buffer.from([1,2,3]));
});

test('maximum-sized RGB24 sequence streams without the log line cap',async()=>{
  const {job,stream,get,close}=setup();
  const count=448*448*12*3;
  stream.write(prefix(6,448,448,12,'latent'));
  const part='QUJD'.repeat(16384);
  for(let left=count/3*4;left>0;left-=part.length)stream.write(part.slice(0,left));
  stream.write('\r@TELA_PROGRESS step 6 6 40 40\n');
  await close();
  const {bytes}=get();
  assert.equal(bytes.length,count);
  assert.equal(bytes.subarray(-6).toString(),'ABCABC');
  assert.equal(job.progress.completed,6);
  assert.deepEqual(job.lines,[]);
});

test('damaged, stale, duplicate, out-of-range or noncanonical samples stay private and do not replace the last good sample',async()=>{
  const {job,stream,get,close}=setup();
  stream.write(prefix(3)+'YWJj\n');
  const old=job.preview.url;
  for(const head of [prefix(1),prefix(2),prefix(3),prefix(7),prefix(4,0),prefix(4,449),prefix(4,1,449),
    prefix(4,1,1,0),prefix(4,1,1,13),prefix(4,1,1,1,'other'),prefix('04'),prefix(4).replace(' width','  width')]){
    stream.write(head+'ZGVm\r\n');
  }
  for(const corrupt of ['','QQ','AA==','AB!A','AA说B','AAAAA','AA\r\nAAAAA','X'.repeat(30000)])
    stream.write(prefix(4)+corrupt+'\n');
  stream.write(prefix(4,18,26,2)+'YXNkZg\r\nYWJjZA==\r\n');
  stream.write('invalid prefix '+prefix(5)+'YWFh\n');
  stream.write('@TELA_PROGRESS step 5 6 40 40\r\n[ordinary] still running\n');
  stream.write(prefix(5,448,448,12)+'ORPHAN');
  await close();
  assert.equal(job.preview.url,old);
  assert.equal(get().bytes.toString(),'abc');
  assert.equal(job.progress.completed,5);
  assert.deepEqual(job.lines,['[ordinary] still running']);
});

test('disabled previews, dry runs, stdout and cancelled jobs never log image data',async()=>{
  for(const [extra,stderr] of [[{previewStep:0},true],[{check:true},true],[{},false],[{cancelled:true},true]]){
    const {job,stream,get,close}=setup(extra,stderr);
    stream.write(prefix(2,64,64)+'QUJD'.repeat(4096)+'\r');
    stream.write('[ordinary] next\n');
    await close();
    assert.deepEqual(job.lines,['[ordinary] next']);
    assert.equal(job.preview,undefined);
    assert.equal(get().status,404);
  }
});

test('clear discards both the published preview and the incomplete next preview',async()=>{
  for(const state of ['done','cancelled','error']){
    const {session,job,stream,get,close}=setup();
    stream.write(prefix()+'QUJD\n');
    const url=job.preview.url;
    stream.write(prefix(3,2)+'QUJD');
    assert.equal(get().bytes.toString(),'ABC');
    job.state=state;
    session.clear(job);
    stream.write('QUJD\n');
    await close();
    assert.equal(job.preview,undefined);
    assert.equal(get(url).status,404);
    assert.deepEqual(job.lines,[]);
  }
});

test('expert row overrides are strict, per render and independent of memory limits',()=>{
  const env={[expertKey]:'8192',[expertKey.toLowerCase()]:'2048'};
  assert.equal(normalize(base).expertChunk,0);
  for(const bad of [null,-1,512,16384,'auto','1024',true,{},[],[2048],4096.1])
    assert.throws(()=>normalize({...base,expertChunk:bad}),/专家分块/);
  assert.throws(()=>normalize({...base,engine:'fitq',model:'fitq135',expertChunk:4096}),/FITQ 不支持手动专家分块/);
  assert.equal(normalize({...base,engine:'fitq',model:'fitq135',expertChunk:0}).expertChunk,0);
  for(const engine of ['compat','upstream']){
    for(const expertChunk of [0,1024,2048,4096,8192]){
      const p=normalize({...base,engine,expertChunk});
      const child=renderEnv(env,{vram:16,ram:48},0,engine,p.expertChunk);
      assert.equal(child[expertKey],expertChunk?String(expertChunk):undefined);
      assert.equal(child[expertKey.toLowerCase()],undefined);
    }
  }
  for(const child of [renderEnv(env,{}),refinerEnv(env,{vram:12}),refinerEnv(env,{},true)]){
    assert.equal(child[expertKey],undefined);
    assert.equal(child[expertKey.toLowerCase()],undefined);
  }
  assert.equal(env[expertKey],'8192');
});

test('simulated studio preflight, render, completion, process failure and cancellation stay isolated',async t=>{
  // This test runs in its own node:test worker. All models, output files,
  // the queue and child processes below are in-memory fixtures.
  const root=path.join(path.parse(process.cwd()).root,'virtual-preview-test');
  const join=(...p)=>path.join(root,...p),bin=join('bin');
  const children=[],logs=[],files=new Map();
  function header(name,entries){
    const map=Object.fromEntries(Object.entries(entries).map(([k,shape])=>[k,{shape,dtype:'I8',data_offsets:[0,1]}]));
    const stem='block.layers.0.attention.linear_qkv';
    if(map[stem+'.weight'])map.__metadata__={_quantization_metadata:JSON.stringify({layers:{[stem]:{format:'int8_tensorwise',convrot_groupsize:256}}})};
    const json=Buffer.from(JSON.stringify(map)),data=Buffer.alloc(json.length+9);
    data.writeBigUInt64LE(BigInt(json.length));json.copy(data,8);
    files.set(join(name),data);
  }
  const selected={i8:'main.safetensors',encoder:'text.safetensors',tokenizer:'tokenizer.json',turbo:'turbo.safetensors'};
  header(selected.i8,{'block.layers.0.mhc_attn.proj.weight':[1],'block.layers.0.attention.sinks':[1],
    'pre_adapter.video_embedder.weight':[1],'post_adapter.final_linear_audio.weight':[1],
    'block.layers.0.attention.linear_qkv.weight':[30720,6144],'block.layers.0.attention.linear_qkv.weight_scale':[1]});
  header(selected.encoder,{'embed_tokens.weight':[1],'layers.0.input_layernorm.weight':[5120],
    'layers.0.linear_attn.A_log':[1],'layers.63.input_layernorm.weight':[5120]});
  header(selected.turbo,{'decoder.conv_in.conv.weight':[1,48],'decoder.conv_out.conv.weight':[12],
    'decoder.conv_in.conv.bias':[1],'decoder.conv_out.conv.bias':[1]});
  files.set(join('paths.local.json'),Buffer.from(JSON.stringify({selected})));
  files.set(join(selected.tokenizer),Buffer.from('{}'));
  for(const name of ['tela.exe','tela-next.exe','tela-check.exe','ffmpeg.exe','cudart64_12.dll','cublasLt64_12.dll'])
    files.set(join('bin',name),Buffer.alloc(1));
  const folders=new Set([join('cache'),bin]);
  files.set(join('bin','python.exe'),Buffer.alloc(1));
  // Only expected sizes are represented. No model contents or real disks are used.
  files.set(join('models','magi2_refiner_int8_convrot.safetensors'),{length:7010257912});
  files.set(join('models','magi2_refiner_distill_1step_lora.safetensors'),{length:1175492664});
  const mock=(object,method,fn)=>t.mock.method(object,method,fn);
  mock(globalThis,'fetch',async()=>({ok:true,json:async()=>({exec_info:{queue_remaining:0}})}));
  mock(os,'freemem',()=>90*1024**3);
  mock(fs,'existsSync',f=>files.has(f)||folders.has(f));
  const stat=f=>({size:files.get(f)?.length||0,mtimeMs:123,nlink:1,isSymbolicLink:()=>false,isFile:()=>files.has(f),isDirectory:()=>folders.has(f)});
  mock(fs,'statSync',stat);
  mock(fs,'lstatSync',stat);
  mock(fs,'mkdirSync',f=>folders.add(f));
  mock(fs,'rmdirSync',f=>folders.delete(f));
  mock(fs,'renameSync',(a,b)=>{files.set(b,files.get(a));files.delete(a)});
  mock(fs.promises,'unlink',async f=>files.delete(f));
  mock(fs.promises,'rmdir',async f=>folders.delete(f));
  mock(fs.realpathSync,'native',f=>f);
  mock(fs,'readdirSync',dir=>[...folders].filter(f=>path.dirname(f)===dir).map(f=>({name:path.basename(f),isDirectory:()=>true})));
  mock(fs,'readFileSync',f=>files.get(f).toString());
  mock(fs,'openSync',f=>f);
  mock(fs,'readSync',(f,buf,off,len,pos)=>files.get(f).copy(buf,off,pos,pos+len));
  mock(fs,'closeSync',()=>{});
  mock(fs,'writeFileSync',(f,text)=>files.set(f,Buffer.from(text)));
  mock(fs,'unlinkSync',f=>files.delete(f));
  const fakeSpawn=mock(childProcess,'spawn',(exe,args,{env})=>{
    const child=Object.assign(new EventEmitter(),{exe,args,env,stdout:new PassThrough(),stderr:new PassThrough(),
      kill(){this.emit('close',1)}});
    children.push(child);
    return child;
  });
  mock(childProcess,'execFile',()=>assert.fail('no external utilities are needed'));
  syncBuiltinESMExports();
  try{
    assert.equal(spawn,fakeSpawn);
    const selected=join('我的成片','分镜 2');
    const folder=()=>({dir:selected,url:name=>'/files/'+name+'?folder=test'});
    const outputs={view:()=>({path:selected}),target:folder,writable:folder};
    let gpu={available:true,utilization:0,freeMB:500,computeCap:7.5};
    const studio=createStudio({root,config:{},outputs,gpuStatus:async()=>gpu,
      occupied:()=>false,log:(source,text)=>logs.push(text)});
    const p={...base,model:'i8',animatedPreview:true,previewStep:3};
    assert.equal((await studio.status()).previewVersion,1);
    assert.match((await studio.status()).guard,/不支持 RTX 20/);
    assert.equal((await studio.status()).checkGuard,'');
    await assert.rejects(studio.start(p,false),/不支持 RTX 20/);
    assert.equal(children.length,0);
    const dry=await studio.start(p,true);
    assert.equal(dry.previewStep,0);
    assert.equal(children[0].env[key],undefined);
    children[0].emit('close',0);
    await tick();
    assert(children[1].args.includes('--dry-run'));
    assert.equal(children[1].env[key],undefined);
    assert.equal(children[1].env[reserveKey],undefined);
    children[1].stderr.write(vramLine('workspace')+'\n'+manualBudget+'\n');
    children[1].stderr.write(cacheThresholds+'\n'+cacheAction('hold')+'\n');
    assert(!logs.some(line=>line.includes('[magi2.cache]')||line.includes('缓存回退触发线')));
    assert(!dry.lines.some(s=>s.includes('16700')));
    children[1].stderr.write(prefix(3)+'QUJD\n');
    children[1].emit('close',0);
    await tick();
    assert.equal(dry.state,'checked');
    assert.equal(dry.preview,undefined);
    gpu={...gpu,computeCap:8.6,freeMB:30000};
    Object.defineProperty(gpu,'deviceUUID',{value:'GPU-11223344-1234-1234-1234-123456789abc'});
    for(const outcome of ['done','error','cancelled','disabled']){
      const on=outcome!=='disabled';
      const j=await studio.start({...p,animatedPreview:on},false);
      await tick();
      const proc=children.at(-1);
      assert.equal(j.previewStep,on?3:0);
      assert.equal(proc.env.TELA_OUTPUT_DIR,selected);
      assert.equal(proc.env.CUDA_VISIBLE_DEVICES,gpu.deviceUUID);
      assert(!JSON.stringify(await studio.status()).includes(gpu.deviceUUID));
      assert.equal(path.dirname(proc.args[proc.args.indexOf('-o')+1]),selected);
      assert.equal(proc.env[key],on?'3':undefined);
      assert.equal(proc.env[reserveKey],undefined);
      if(outcome==='done'){
        assert.match(j.budgetLine,/显存权重上限 12 GiB（手动）/);
        const before=j.lines.length;
        const logged=logs.length;
        proc.stdout.write(cacheThresholds+'\n'+cacheAction('spill',2870,4096,48)+'\n');
        for(const invalid of [
          cacheThresholds+' path=F:\\private-cache.wav',cacheAction('hold')+' extra=private-cache.wav',
          'debug '+cacheAction('stop')+' source=private-cache.wav',cacheAction('constructor'),
          cacheAction('unknown'),cacheAction('hold',-1),cacheAction('spill',42,3.5),
          cacheAction('stop',42,18,'-10'),cacheThresholds.replace('3072','-3072'),
          cacheThresholds.replace(' floor_mib=1280',''),cacheAction('retry')+' CUDA out of memory'
        ])proc.stderr.write(invalid+'\n');
        assert.equal(logs.length,logged);
        assert.equal(j.lines.length,before);
        assert(!JSON.stringify(await studio.status()).includes('private-cache.wav'));
        proc.stdout.write(vramLine('ready')+'\n'+manualBudget+'\n');
        proc.stderr.write(vramLine('workspace')+' source=private-file.wav\n'+vramLine('unknown')+'\n');
        assert.equal(j.lines.length,before);
        assert(!logs.some(s=>s.includes('private-file.wav')));
        proc.stderr.write(manualBudget+'\n');
        assert.match(j.lines.at(-1),/^手动 .*空闲显存 16700 MiB.*工作区 3800 MiB.*预留 512 MiB.*权重上限 12288 MiB/);
        const te='[magi2.vram] phase=text encoder_mib=12890 remaining_mib=0 before_mib=16700 free_mib=29591';
        proc.stderr.write(te+' path=private-file.wav\n');
        assert(!logs.some(s=>s.includes('private-file.wav')));
        proc.stderr.write(te+'\n');
        assert.equal(j.lines.at(-1),'Text Encoder · 权重和工作区 12890 → 0 MiB · 空闲显存 16700 → 29591 MiB');
        assert(logs.includes(te));
        const progress=JSON.stringify(j.progress);
        proc.stderr.write(cacheThresholds+'\n');
        assert.equal(j.lines.at(-1),'显存预留目标 3072 MiB · 缓存回退触发线 2944 MiB · 安全底线 1280 MiB');
        assert(logs.includes(cacheThresholds));
        for(const [name,free,released,gain,description] of [
          ['hold',3068,0,0,'显存小幅波动，保留缓存'],
          ['rebalance',0,0,0,'将按显存缺口重新分配权重预算']
        ]){
          const line=cacheAction(name,free,released,gain);
          proc.stderr.write(line.slice(0,18));
          proc.stderr.write(line.slice(18)+'\r\n');
          assert.equal(j.lines.at(-1),description+' · 空闲显存 '+free+' MiB');
          assert(logs.includes(line));
        }
        assert.equal(JSON.stringify(j.progress),progress);
        assert.equal(j.retryHint,undefined);
        for(const [phase,expected] of Object.entries({
          encoded:'文字和素材编码完成',workspace:'计算工作区已预分配',
          mapped:'主模型显存已映射',uploaded:'权重已上传',pinned:'锁页缓存已建立',
          reuse:'复用已注册的锁页缓存',pinlimit:'新增锁页内存受限，剩余权重分批读取',
          trim:'回退部分缓存',retry:'降低权重预算重试',ready:'准备采样'
        })){
          const line=vramLine(phase);
          proc.stderr.write(line.slice(0,17));
          proc.stderr.write(line.slice(17)+'\r\n');
          assert.equal(j.lines.at(-1),expected+' · 空闲显存 16700 MiB · 显存权重 0 MiB · 锁页内存 0 MiB');
          assert(logs.includes(line));
        }
        assert.equal(j.progress.completed,0);
        assert.equal(j.progress.weights,undefined);
      }
      proc.stderr.write('@TELA_PROGRESS step 3 6 40 40\n'+prefix(3)+'QUJD\n');
      if(outcome==='done'){
        proc.stderr.write('CUDA error: out of memory\n[magi2.decode] tile_px=192\n');
        assert.ok(j.lines.some(s=>s.includes('192 像素分块')));
      }
      if(outcome==='error')proc.stderr.write('magi2: sampling VRAM insufficient, need 257 MiB more, free 914 MiB.\nCUDA error: out of memory\n');
      assert.equal(j.preview?.step,on?3:undefined);
      assert(!JSON.stringify(await studio.status()).includes('QUJD'));
      if(outcome==='cancelled')studio.cancel(j.id);
      else{
        files.set(proc.args[proc.args.indexOf('-o')+1],Buffer.alloc(256));
        proc.emit('close',outcome==='error'?1:0);
      }
      await tick();
      assert.equal(j.state,on?outcome:'done');
      if(outcome==='error'){
        assert.match(j.stage,/采样.*还差 257 MiB/);
        assert.ok(j.lines.some(s=>s.includes('magi2: sampling VRAM insufficient')));
        assert.ok(j.lines.some(s=>s.includes('CUDA error: out of memory')));
      }
      if(j.state==='done')assert.match(j.url,/^\/files\/MAGI2_i8_\d+_[0-9a-f]{6}\.mp4\?folder=test$/);
      assert.equal(j.preview,undefined);
      assert.equal(studio.busy(),false);
    }
    // Exercise the real scheduling path. The only subprocesses are the
    // EventEmitters above. The retry must preserve the exact render request.
    const retryKey='TELA_MAGI2_AUTO_RETRY';
    const cudaOOM='CUDA out of memory\n';
    const gpuOOM='GPU 0 (NVIDIA GeForce RTX 3090) out of memory\n';
    const requestAuto={...p,ram:32,vram:'auto',spark:true,sparkMode:'grouped',topk:0.4,seed:789};
    const outputOf=child=>child.args[child.args.indexOf('-o')+1];
    async function launch(options={}){
      const before=children.length;
      const job=await studio.start({...requestAuto,...options},false);
      await tick();
      const child=children.at(-1);
      assert.equal(job.state,'running',job.stage);
      assert.equal(children.length,before+1);
      assert.equal(child.env[retryKey],undefined);
      assert.equal(child.env.CUDA_VISIBLE_DEVICES,gpu.deviceUUID);
      return {job,child,before};
    }
    // A mixed install must never silently ignore a manual expert chunk.
    const pe=Buffer.alloc(145000);
    pe.write('MZ');pe.writeUInt32LE(128,60);pe.write('PE',128);
    pe.writeUInt16LE(1,134);pe.writeUInt16LE(240,148);
    pe.write('.rdata',392);pe.writeUInt32LE(pe.length-4096,408);pe.writeUInt32LE(4096,412);
    pe.write(expertKey,4096+128*1024-8); // Marker straddles the read boundary.
    files.set(join('bin','tela-next.exe'),pe);
    assert.deepEqual((await studio.status()).expertChunkEngines,{upstream:true,compat:false});
    await assert.rejects(studio.start({...p,expertChunk:2048},false),/不支持手动专家分块/);
    files.set(join('bin','tela.exe'),pe);
    assert.deepEqual((await studio.status()).expertChunkEngines,{upstream:true,compat:true});
    for(const engine of ['compat','upstream']){
      const {job,child}=await launch({engine,expertChunk:4096,vram:16});
      assert.equal(child.env[expertKey],'4096');
      assert.equal(job.expertChunk,4096);
      assert.equal(job.benchmark.expertChunk,4096);
      assert.equal(job.effectiveExpertChunk,undefined);
      child.stderr.write('[magi2.chunks] tokens=1024 experts=2048 rows=114608\n');
      assert.equal(job.effectiveExpertChunk,2048);
      assert.ok(job.lines.includes('采样共 114608 行 · 计算分块 1024 行 · 专家分块 2048 行'));
      assert.ok(job.lines.some(line=>line.includes('请求 4096 行，实际 2048 行')));
      studio.cancel(job.id);
      await tick();
    }
    for(const [symptom,finish] of [[gpuOOM,'done'],[cudaOOM,'error'],[gpuOOM,'cancelled'],['magi2: sampling VRAM insufficient during weight placement.\n','done']]){
      const {job,child,before}=await launch();
      child.stderr.write(symptom);
      // Cache messages cannot clear a genuine allocation error or supply
      // a second failure signal from arbitrary text appended to telemetry.
      child.stderr.write(cacheAction('hold')+'\n'+cacheAction('stop')+' permission denied\n');
      assert.equal(children.length,before+1);
      child.emit('close',1);
      await tick();
      const next=children.at(-1);
      assert.equal(children.length,before+2,job.stage);
      assert.notEqual(child,next);
      assert.equal(next.env[retryKey],'1');
      for(const field of ['CUDA_VISIBLE_DEVICES','TELA_OUTPUT_DIR',key,reserveKey])
        assert.equal(next.env[field],child.env[field],field);
      assert.equal(next.env.CUDA_VISIBLE_DEVICES,gpu.deviceUUID);
      const args=[...child.args],idx=args.indexOf('--vram-budget')+1;
      assert(idx>0);
      assert.notEqual(args[idx],next.args[idx]);
      args[idx]=next.args[idx];
      assert.deepEqual(next.args,args);
      assert.equal(job.progress.completed,0);
      assert.match(job.retryHint,/重试 1\/1/);
      assert.equal((await studio.status()).job.id,job.id);
      if(finish==='done'){
        files.set(outputOf(next),Buffer.alloc(256));
        next.emit('close',0);
      }else if(finish==='cancelled')studio.cancel(job.id);
      else{next.stderr.write(cudaOOM);next.emit('close',1)}
      await tick();
      assert.equal(children.length,before+2,'no third attempt');
      assert.equal(job.state,finish);
      assert.equal(studio.busy(),false);
    }
    for(const name of ['manual','cancel','cancel-on-exit','gpu-changed','completed-step','output','samples','stdout','other-error','signal','zero','disk']){
      const opts=name==='manual'?{vram:12}:name==='samples'?{refiner:true,fps:12.5}:{};
      const {job,child,before}=await launch(opts);
      const previousGPU=gpu;
      if(name==='gpu-changed'){
        gpu={...gpu};
        Object.defineProperty(gpu,'deviceUUID',{value:'GPU-99887766-1234-1234-1234-123456789abc'});
      }
      if(name==='completed-step')child.stderr.write('@TELA_PROGRESS step 1 6 40 40\n');
      if(name==='output'||name==='zero')files.set(outputOf(child),Buffer.alloc(256));
      if(name==='samples'){
        const id=child.env.TELA_MAGI2_REFINER_JOB;
        assert(id);
        files.set(join('cache','refine-'+id,'samples.safetensors'),Buffer.alloc(256));
      }
      if(name==='stdout')child.stdout.write(cudaOOM);
      else if(name==='other-error')child.stderr.write('invalid checkpoint format\n'+cacheAction('rebalance')+'\n'+cacheAction('spill')+' CUDA out of memory\n');
      else child.stderr.write(cudaOOM);
      if(name==='disk')child.stderr.write('[magi2.decode] tile_px=192\nError writing output: No space left on device\n');
      if(name==='cancel')studio.cancel(job.id);
      else child.emit('close',name==='signal'?null:name==='zero'?0:1);
      if(name==='cancel-on-exit')studio.cancel(job.id);
      await tick();
      gpu=previousGPU;
      assert.equal(children.length,before+1,'unexpected retry: '+name);
      assert.equal(job.state,name==='zero'?'done':name.startsWith('cancel')?'cancelled':'error',name);
      assert.equal(studio.busy(),false);
      if(name==='completed-step')assert.equal(job.progress.completed,1);
    }
    // Upstream must retain the same binary, sampler, Taylor cache, geometry,
    // preview, model and seed. Only the resident GPU weight budget changes.
    const upstream={engine:'upstream',stepCache:'taylor',sampler:'dpmpp_2m',aspect:'21:9'};
    for(const succeed of [true,false]){
      const {job,child,before}=await launch({...upstream,expertChunk:8192});
      assert.equal(child.env[expertKey],'8192');
      assert.equal(child.exe,join('bin','tela-next.exe'));
      assert.equal(child.env.TELA_STUDIO_PROGRESS,'1');
      assert.ok(Number(child.env[reserveKey])>0);
      const index=child.args.indexOf('--vram-budget')+1;
      assert.equal(child.args[index],'auto');
      assert.equal(child.args[child.args.indexOf('--step-cache')+1],'taylor');
      child.stderr.write(vramLine('retry')+'\n'+manualBudget+'\n'+vramLine('workspace')+'\n'+cacheThresholds+'\n');
      assert.ok(job.lines.some(s=>s.includes('调整计算分块或权重缓存')));
      assert.ok(job.lines.some(s=>s.includes('计算工作区已预分配')));
      assert.ok(job.lines.some(s=>s.includes('权重预算 12288 MiB')));
      assert.ok(job.lines.some(s=>s.includes('安全底线 1280 MiB')));
      child.stderr.write(succeed?'magi2: sampling VRAM insufficient during weight placement\n':gpuOOM);
      child.emit('close',1);
      await tick();
      const next=children.at(-1);
      assert.equal(children.length,before+2,job.stage);
      assert.equal(next.exe,child.exe);
      const expected=[...child.args];
      expected[index]='0';
      assert.deepEqual(next.args,expected);
      assert.equal(next.env[retryKey],'1');
      for(const field of ['CUDA_VISIBLE_DEVICES','TELA_STUDIO_VIDEO_ONLY','TELA_STUDIO_PROGRESS',key,reserveKey,expertKey])
        assert.equal(next.env[field],child.env[field],field);
      if(succeed)files.set(outputOf(next),Buffer.alloc(256));
      else next.stderr.write(cudaOOM);
      next.emit('close',succeed?0:1);
      await tick();
      assert.equal(job.state,succeed?'done':'error');
      assert.equal(children.length,before+2);
    }
    for(const [name,settings={},notice=''] of [
      ['manual',{vram:12}],['windowed',{windowMode:'auto',animatedPreview:false}],['checkpoint',{resumeEnabled:true}],
      ['cancel'],['partial'],['interrupted'],['invalid',{},'magi2: invalid reference video\n'],
      ['host',{},'GPU 0 out of memory [cudaHostAlloc]\n'],
      ['attention',{},'[magi2.attn] step=1/6 dense=1 fp8=0 int8=0 fp4=0 ms=40\n'],
      ['layer',{},'@TELA_PROGRESS layer 0 6 1 40\n'],['step',{},'@TELA_PROGRESS step 1 6 40 40\n'],
      ['window-layer',{windowMode:'auto',animatedPreview:false},'@TELA_PROGRESS sample 0 6 0 40\n@TELA_WINDOW seq 1 2 1 6 0 5 40\n'],
      ['decode',{},'[magi2.decode] tile_px=192\n'],['save',{},'@TELA_PROGRESS save 0 0 0 0\n'],
      ['workspace',{},'magi2: sampling VRAM insufficient, need 257 MiB more, free 2048 MiB after display reserve\n']
    ]){
      const {job,child,before}=await launch({engine:'upstream',...settings});
      if(name==='manual')assert.match(job.budgetLine,/显存总预算 12 GiB/);
      if(name==='partial')files.set(outputOf(child),Buffer.alloc(32));
      child.stderr.write(notice+cudaOOM);
      if(name==='window-layer'){
        assert.equal(job.progress.window?.layer,5);
        assert.ok(job.lines.every(line=>!line.includes('@TELA_WINDOW')));
      }
      if(name==='cancel')studio.cancel(job.id);
      else child.emit('close',name==='interrupted'?0xc000013a:1);
      await tick();
      assert.equal(children.length,before+1,'unexpected upstream retry: '+name);
      assert.equal(job.state,name==='cancel'?'cancelled':'error');
      if(name==='host')assert.match(job.stage,/系统锁页内存/);
    }
    // Carry real Studio metadata from a mocked first pass to the Python worker.
    gpu.totalMB=8192;
    gpu.freeMB=2000;
    const low=await studio.status();
    assert.equal(low.guard,'');
    assert.equal(low.autoBudget.vram,1);
    assert.match(low.previewIssue,/1280 MiB/);
    gpu.freeMB=8192;
    const ready=await studio.status();
    assert.equal(ready.autoBudget.vram,7);
    assert.equal(ready.previewBudget.vram,6);
    const first=await studio.start({...p,refiner:true,vram:'auto',fps:12.5},false);
    await tick();
    const engine=children.at(-1);
    const src=engine.args[engine.args.indexOf('-o')+1];
    const id=engine.env.TELA_MAGI2_REFINER_JOB;
    assert.equal(engine.env.CUDA_VISIBLE_DEVICES,gpu.deviceUUID);
    assert.equal(id,first.id.replaceAll('-',''));
    assert.equal(engine.args[engine.args.indexOf('--vram-budget')+1],'6gb');
    assert.equal(engine.env[reserveKey],'1280');
    assert.match(first.budgetLine,/目标预留 1280 MiB/);
    engine.stderr.write('[magi2.auto] reserve_mib=1280 free_mib=7777 workspace_mib=1200 weight_budget_mib=5297\n');
    assert.match(first.lines.at(-1),/^自动 .*预留 1280 MiB.*权重预算 5297 MiB/);
    engine.stderr.write(vramLine('ready',1433,5144,18245)+'\n');
    assert.equal(first.lines.at(-1),'准备采样 · 空闲显存 1433 MiB · 显存权重 5144 MiB · 锁页内存 18245 MiB');
    engine.stderr.write('[magi2.memory] vram_mib=5144 pinned_mib=18245 streamed_mib=9000\n');
    assert.deepEqual(first.progress.weights,{vram:5144,pinned:18245,streamed:9000});
    const latent=join('cache','refine-'+id,'samples.safetensors');
    files.set(src,Buffer.alloc(400));
    files.set(latent,Buffer.alloc(420));
    engine.emit('close',0);
    await tick();
    assert.equal(first.state,'done',first.stage);
    assert.equal(first.sourceId,id);
    const status=await studio.status();
    assert.equal(status.refinerBudgetVersion,1);
    assert.equal(status.refiner.sources[0].id,id);
    const request={action:'refine',source:id,precision:'INT8',noise:220,scale:'trained'};
    gpu.computeCap=7.5;
    const check=await studio.secondStep({...request,action:'check'});
    await tick();
    const cpu=children.at(-1);
    assert.ok(cpu.args.includes('check'));
    assert.equal(cpu.env.CUDA_VISIBLE_DEVICES,'-1');
    assert.equal(cpu.env.TELA_REFINER_VRAM_GIB,undefined);
    assert.equal(cpu.env.TELA_REFINER_RESERVE_MIB,undefined);
    cpu.emit('close',0);
    await tick();
    assert.equal(check.state,'checked',check.stage);
    for(const [cap,vram,util] of [[7.5,2,0],[8.6,9,0],[8.9,3,35]]){
      gpu.computeCap=cap;gpu.utilization=util;
      const before=children.length;
      const refused=await studio.secondStep({...request,vram});
      await tick();
      assert.equal(refused.state,'error');
      assert.equal(children.length,before);
    }
    gpu.utilization=0;
    await assert.rejects(studio.secondStep({...request,vram:0}),/正整数/);
    for(const [cap,vram] of [[8.6,undefined],[8.9,5],[12,'auto']]){
      gpu.computeCap=cap;
      const hd=await studio.secondStep({...request,vram});
      await tick();
      const worker=children.at(-1);
      assert.equal(hd.state,'running',hd.stage);
      assert.equal(worker.env.CUDA_VISIBLE_DEVICES,gpu.deviceUUID);
      assert.equal(worker.env.TELA_REFINER_VRAM_GIB,cap===8.9?'5':'7');
      assert.equal(worker.env.TELA_REFINER_RESERVE_MIB,cap===8.9?undefined:'768');
      assert.equal(worker.env[reserveKey],undefined);
      worker.stderr.write(vramLine('workspace')+'\n'+manualBudget+'\n');
      worker.stderr.write(cacheThresholds+'\n'+cacheAction('stop')+'\n');
      assert(!hd.lines.some(s=>s.includes('[magi2.cache]')||s.includes('锁页缓存')||s.includes('缓存回退触发线')));
      assert(!hd.lines.some(s=>s.includes('16700')));
      assert.equal(worker.env.TELA_MAGI2_REFINER_JOB,undefined);
      assert.equal(worker.args[worker.args.indexOf('--input')+1],latent);
      assert.equal(worker.args[worker.args.indexOf('--source')+1],src);
      const partial=worker.args[worker.args.indexOf('--output')+1];
      assert.notEqual(src,partial);
      files.set(partial,Buffer.alloc(640));
      worker.emit('close',0);
      await tick();
      assert.equal(hd.state,'done',hd.stage);
      assert.match(hd.url,/_refined\.mp4\?folder=test$/);
      assert.equal(hd.baseUrl,first.url);
      assert.ok(!files.has(partial)&&files.has(src)&&files.has(latent));
    }
    assert(!logs.join('\n').includes('QUJD'));
    assert(!logs.join('\n').includes(gpu.deviceUUID));
  }finally{
    t.mock.restoreAll();
    syncBuiltinESMExports();
  }
});

test('Studio uses current render settings for the reserve and isolates the active budget and retry notice',()=>{
  const load=name=>fs.readFileSync(new URL('../ui/public/'+name,import.meta.url),'utf8');
  const html=load('index.html');
  assert.match(html,/src="\/budget\.js[^"]*"><\/script>\s*<script src="\/magi\.js/);
  const elements=new Map(),noop=()=>{};
  const el=id=>{
    if(!elements.has(id))elements.set(id,{style:{},addEventListener:noop});
    return elements.get(id);
  };
  const sandbox={document:{getElementById:el,addEventListener:noop},addEventListener:noop,
    modelLibrary:{bind:noop},setInterval:noop,Blob,fetch:()=>new Promise(()=>{})};
  sandbox.window=sandbox;
  // Run the actual browser script with no live network, timers or NVIDIA utilities.
  runInNewContext(load('budget.js'),sandbox,{timeout:1500});
  runInNewContext(load('magi.js'),sandbox,{timeout:1500});
  const {budgetSettings,suggestedBudget,showReserve,showRetry}=sandbox;
  const selection={...base,vram:'auto',mode:'r2v',res:'720p',aspect:'9:16',seconds:'30',fps:'12.5',
    lora:'private-adapter',audioRefDrop:{ext:'wav',size:1234},refs:[
      {kind:'image',path:'private-photo'},{kind:'image',drop:{}},{kind:'video',path:'private-video'}],
    animatedPreview:true,previewStep:3,spark:true,sparkMode:'grouped',topk:'0.3',prompt:'private-prompt'};
  const input=budgetSettings(selection);
  assert.deepEqual([input.width,input.height,input.seconds,input.fps,input.frames],[720,1280,30,12.5,375]);
  assert.deepEqual([input.images,input.videos,input.audioRef,input.lora,input.animatedPreview,input.spark,input.topk],
    [2,1,true,true,true,true,0.3]);
  assert(!JSON.stringify(input).includes('private-'));
  const other=budgetSettings({...selection,mode:'t2v',animatedPreview:false});
  assert.deepEqual([other.images,other.videos,other.audioRef,other.previewStep],[0,0,false,0]);
  const s={gpu:{freeMB:8192},budgetVersion:4,autoBudget:{vram:7},previewBudget:{vram:6}};
  const large={...s,gpu:{totalMB:32768,freeMB:29184}};
  const basic=suggestedBudget(large,budgetSettings({...base,aspect:'1:1'}));
  const heavy=suggestedBudget(large,input);
  assert(heavy.reserveMiB>basic.reserveMiB&&heavy.vram<basic.vram);
  assert.match(suggestedBudget({...s,gpu:{totalMB:8192,freeMB:2000}},input).autoIssue,/不足/);
  const refined=suggestedBudget(large,{secondStep:true,width:1920,height:1088,seconds:30,fps:25,model:'INT8'});
  assert(refined.reserveMiB>basic.reserveMiB);
  sandbox.magiBudgetPlan=(gpu,settings)=>{
    assert.equal(gpu,s.gpu);
    assert.equal(settings,input);
    return {vram:5,reserveMiB:3072};
  };
  const plan=suggestedBudget(s,input);
  assert.equal(plan.vram,5);
  assert.equal(suggestedBudget({...s,budgetVersion:3},input).vram,6);
  sandbox.magiBudgetPlan=undefined;
  assert.equal(suggestedBudget(s,input).deferred,true);
  assert.equal(suggestedBudget(s,input).reserveMiB,undefined);
  showReserve(8192,plan.reserveMiB,null);
  assert.equal(el('reserveFill').style.width,'37.5%');
  assert.match(el('reserveFree').textContent,/5\.00 GiB/);
  assert.match(el('reserveSummary').textContent,/3072 MiB/);
  const job={state:'running',budgets:{reserveMiB:3520},retryHint:'正在降低缓存重试'};
  showReserve(1088,plan.reserveMiB,job);
  assert.equal(el('reserveMeter').hidden,true);
  assert.match(el('reserveSummary').textContent,/3520 MiB/);
  showRetry(job);
  assert.equal(el('retryHint').textContent,job.retryHint);
  for(const flags of [{state:'done'},{cancelled:true},{check:true}]){
    showRetry({...job,...flags});
    assert.equal(el('retryHint').hidden,true);
  }
  showReserve(8192,undefined,null);
  assert.equal(el('reserveSummary').hidden,true);
  for(const id of ['reserveSummary','reserveMeter','reserveFree','reserveTarget','reserveFill','retryHint'])
    assert(html.includes('id="'+id+'"'));
});
