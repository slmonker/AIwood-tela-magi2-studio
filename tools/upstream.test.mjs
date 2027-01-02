import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizeUpstream,upstreamArgs,upstreamInfo,upstreamWindowSpan} from '../ui/upstream.mjs';

// All paths are synthetic. No executable, media, model, disk write or GPU required.
const media={
  index:'D:\\主模型\\model.safetensors.index.json',encoder:'D:\\编码器\\qwen.safetensors',
  tokenizer:'D:\\数据\\tokenizer',turbo:'D:\\数据\\turbo_vae.safetensors',
  ear:'D:\\数据\\ear-vae.tmap',stats:'D:\\数据\\stats.json',wan:'D:\\数据\\wan.pth',
  image:'D:\\参考\\第一帧.png',prompt:'D:\\任务\\prompt.txt',output:'D:\\任务\\out.mp4',
};
const base={model:'w4',mode:'t2v',prompt:'一只纸船',width:848,height:480,seed:42,steps:6,
  seconds:10,fps:12.5,vram:'auto',ram:'auto',audio:false,spark:true,topk:0.4};
const make=(body={},p={})=>normalizeUpstream({engine:'upstream',...body},{...base,...p});
const args=(body,p)=>upstreamArgs(make(body,p),media);
const values=(a,k)=>a.flatMap((e,i)=>e===k?[a[i+1]]:[]);
const single=(a,k,v)=>assert.deepEqual(values(a,k),[String(v)],k);

test('capabilities follow the dedicated binary and supported reader list',()=>{
  const missing=upstreamInfo(false),info=upstreamInfo(true);
  assert.ok(!missing.ready&&missing.reason);
  assert.ok(info.ready&&!info.reason&&info.resume);
  assert.equal(info.maxSeconds,120);
  assert.equal(info.maxSingleSeconds,30);
  assert.deepEqual(info.samplers,['euler','res_2s','dpmpp_2m','unipc','unipc2_logsnr']);
  for(const role of ['i4c','i8','w4','gguf','exl2'])assert.ok(info.modelRoles.includes(role));
  for(const role of info.modelRoles)assert.equal(make({},{model:role}).model,role);
  assert.throws(()=>make({},{model:'qtip'}),/量化/);
  assert.throws(()=>make({engine:'legacy'}),/引擎/);
  assert.throws(()=>upstreamArgs(base,media),/引擎/);
  for(const sampler of info.samplers)single(args({sampler}),'--sampler',sampler==='unipc2_logsnr'?'unipc':sampler);
  for(const stepCache of info.stepCache)single(args({stepCache}),'--step-cache',stepCache);
  assert.throws(()=>make({sampler:'dpmpp_2s'}),/采样器/);
  assert.throws(()=>make({stepCache:'turbo'}),/缓存/);
});

test('stream-only zero is reserved for an internal automatic retry',()=>{
  const p=make();
  const retry={vram:'auto',ram:'auto',streaming:true,reserveMiB:2304};
  single(upstreamArgs(p,media,retry),'--vram-budget','0');
  single(upstreamArgs({...p,...retry},media),'--vram-budget','auto');
  single(upstreamArgs(p,media,{...retry,vram:14}),'--vram-budget','14gb');
  assert.throws(()=>upstreamArgs(p,media,{...retry,vram:0}),/预算/);
});

test('offline T2V uses server paths, preserves numeric budgets, LoRA and Spark settings',()=>{
  const a=args();
  assert.deepEqual(a.slice(0,2),['render','--offline']);
  for(const [k,v] of Object.entries({'--checkpoint':media.index,'--text-encoder':media.encoder,
    '--tokenizer':media.tokenizer,'--turbo-vae':media.turbo,'--prompt':'@'+media.prompt,'-o':media.output,
    '--metadata':'none','--preview':'off','--seed':42,'--steps':6,'--size':'848x480','--frames':125,
    '--fps':12.5,'--spark':'on','--spark-topk':0.4,'--audio':'none','--sampler':'euler',
    '--step-cache':'off','--vram-budget':'auto','--ram-budget':'auto'}))single(a,k,v);
  for(const flag of ['--lora','--spark-mode','--audio-vae','--video-vae','--ref','--resume-dir'])assert.ok(!a.includes(flag));
  const lora='D:\\LoRA 模型\\加速 6步.safetensors';
  const manual=upstreamArgs(make({},{lora,loraStrength:1.25,spark:false}),media,{vram:12,ram:64});
  single(manual,'--vram-budget','12gb');
  single(manual,'--ram-budget','64gb');
  single(manual,'--lora',lora+':1.25:branch');
  single(manual,'--spark','off');
  assert.ok(!manual.includes('--spark-topk'));
  for(const v of [0,-2,1.1,NaN,'6gb'])assert.throws(()=>args({},{vram:v}),/预算/);
  assert.throws(()=>args({},{lora,loraStrength:0}),/LoRA/);
  for(const topk of [0.25,0.3,0.4,0.5])single(args({},{topk}),'--spark-topk',topk);
  assert.throws(()=>args({},{topk:1}),/Spark/);
  assert.throws(()=>upstreamArgs(make(),{...media,index:''}),/主模型/);
});

test('I2V uses a first frame, R2V keeps reference order and generates new audio',()=>{
  const a=args({},{mode:'i2v'});
  single(a,'--first-frame',media.image);
  single(a,'--video-vae',media.wan);
  assert.ok(!a.includes('--ref'));
  const refs=[{kind:'image',path:media.image},{kind:'video',path:'D:\\参考\\短片.m4v'},
    {kind:'image',path:'D:\\参考\\第二张.webp'}];
  const audioRef='D:\\参考\\声音.opus',prompt='从@图片1到@图片2，动作@视频1，音色@音频1。';
  const p=make({},{mode:'r2v',refs,prompt,audio:true,audioRef});
  assert.equal(p.prompt,'从figure_1到figure_2，动作video_1，音色audio_1。');
  assert.equal(make({},{prompt}).prompt,prompt);
  const b=upstreamArgs(p,media);
  single(b,'--audio','generate');
  single(b,'--audio-vae',media.ear);
  single(b,'--audio-latent-stats',media.stats);
  single(b,'--video-vae',media.wan);
  assert.deepEqual(values(b,'--ref'),[...refs.map(r=>r.path),audioRef]);
  assert.ok(!b.some(v=>v.startsWith('--r2v-')||v==='--first-frame'));
  assert.throws(()=>make({},{mode:'r2v',refs,audioRef,audio:false}),/音频/);
  assert.throws(()=>make({},{mode:'t2v',audioRef,audio:true}),/音频/);
  assert.throws(()=>args({},{mode:'r2v',refs:[]}),/参考/);
  assert.throws(()=>args({},{mode:'r2v',refs:[{kind:'audio',path:audioRef}]}),/图片/);
  assert.throws(()=>upstreamArgs(p,{...media,ear:null}),/音频/);
});

test('single windows match the native stride, tail and float32 duration round trip',()=>{
  for(const [fps,seconds,frames,span] of [[12.5,1,13,13],[12.5,10,125,125],[12.5,17,213,217],
    [12.5,25,313,317],[12.5,30,375,377],[25,10,250,249],[25,30,750,749]]){
    const a=args({},{fps,seconds});
    assert.equal(upstreamWindowSpan(fps,seconds),span);
    single(a,'--frames',frames);
    single(a,'--window-frames',span);
    assert.ok(!a.includes('--window-overlap'));
  }
  for(const seconds of [0,1.5,31])assert.throws(()=>make({},{seconds}),/单窗/);
  assert.throws(()=>make({},{fps:24}),/fps/);
  assert.throws(()=>make({},{fps:25,refine:{}}),/精修/);
  assert.doesNotThrow(()=>make({},{refine:{},previewStep:2}));
});

test('window fitting, manual overlap and sampler pinning honor native limits',()=>{
  const auto={windowMode:'auto'},manual={windowMode:'manual',windowFrames:'49',windowOverlap:'12'};
  const a=args(auto,{seconds:120,fps:25});
  single(a,'--frames',3000);
  single(a,'--window-frames',0);
  single(a,'--window-blend','average');
  single(args({...manual,windowJoin:'joint'}),'--window-blend','average');
  single(args({...manual,windowJoin:'warm'},{steps:16}),'--window-blend','warmup:8:17');
  single(args({...manual,windowJoin:'warm'},{steps:1}),'--window-blend','pin');
  single(args({...manual,windowJoin:'pin'}),'--window-blend','pin');
  assert.ok(!args({...auto,windowJoin:'legacy'}).includes('--window-blend'));
  assert.ok(!args({windowMode:'off',windowJoin:'warm'}).includes('--window-blend'));
  assert.ok(!args({...manual,windowJoin:'warm'},{mode:'i2v'}).includes('--window-blend'));
  assert.equal(make({...auto,windowJoin:'joint'},{mode:'r2v'}).windowJoin,undefined);
  assert.throws(()=>make({...auto,windowJoin:'invalid'}),/分窗衔接/);
  for(const sampler of ['unipc','unipc2_logsnr','res_2s','dpmpp_2m']){
    const b=args({...manual,sampler});
    single(b,'--window-frames',49);
    single(b,'--window-overlap',12);
    single(b,'--window-blend','pin');
    single(b,'--sampler',sampler==='unipc2_logsnr'?'unipc':sampler);
    assert.equal(b.includes('--knots'),sampler==='unipc2_logsnr');
  }
  assert.throws(()=>make(auto,{seconds:121}),/分窗/);
  assert.throws(()=>make({windowMode:'best'}),/分窗/);
  for(const mode of [auto,manual]){
    const p=make({...mode,animatedPreview:true},{previewStep:2,animatedPreview:true});
    assert.equal(p.previewStep,2);
    single(upstreamArgs(p,media),'--preview','off'); // Studio uses its own pipe, never the terminal HUD.
  }
  assert.throws(()=>make(auto,{refine:{}}),/精修/);
  assert.throws(()=>make({...auto,stepCache:'reuse'}),/缓存/);
  assert.throws(()=>make({...auto,resumeEnabled:true}),/断点/);
  for(const windowFrames of [29,34,125,129,NaN,'49.5'])assert.throws(()=>make({...manual,windowFrames}),/分窗/);
  for(const windowOverlap of [-4,5,52,'auto'])assert.throws(()=>make({...manual,windowOverlap}),/重叠/);
});

test('resume only accepts a server-bound source and compatible settings',()=>{
  const resumeId='a7'.repeat(16);
  const saved={...media,resumeDir:'D:\\任务\\断点',resume:'D:\\旧任务\\step_03.safetensors'};
  const p=make({resumeEnabled:true,resumeId});
  const a=upstreamArgs(p,saved);
  single(a,'--resume-dir',saved.resumeDir);
  single(a,'--resume',saved.resume);
  assert.ok(!a.includes(resumeId));
  const fresh=upstreamArgs(make({resumeEnabled:true}),saved);
  single(fresh,'--resume-dir',saved.resumeDir);
  assert.ok(!fresh.includes('--resume'));
  assert.throws(()=>upstreamArgs(p,media),/断点保存目录/);
  assert.throws(()=>upstreamArgs(p,{...saved,resume:''}),/断点文件/);
  for(const bad of [saved.resume,'..','A'.repeat(32),true])assert.throws(()=>make({resumeEnabled:true,resumeId:bad}),/编号/);
  assert.throws(()=>make({resumeEnabled:'true'}),/开关/);
  assert.throws(()=>make({resumeId}),/保持/);
  assert.throws(()=>make({resumeEnabled:true},{steps:1}),/两步/);
  assert.throws(()=>make({resumeEnabled:true,sampler:'unipc'}),/UniPC/);
  assert.throws(()=>make({resumeEnabled:true,stepCache:'reuse'}),/缓存/);
  assert.throws(()=>make({sampler:'res_2s',stepCache:'reuse+tea'}),/RES/);
  assert.doesNotThrow(()=>make({sampler:'res_2s',stepCache:'reuse'}));
});

test('UniPC2 LogSNR sends one unshifted grid and independent video/audio shifts to UniPC',()=>{
  const sampler='unipc2_logsnr';
  const a=args({sampler,knots:'1,0',shift:1,audioShift:1},{steps:8,audio:true});
  single(a,'--sampler','unipc');
  single(a,'--steps',8);
  single(a,'--shift',7);
  single(a,'--audio-shift',3);
  single(a,'--audio','generate');
  const grid=values(a,'--knots')[0].split(',').map(Number);
  const expected=[1,0.9375,0.8588009773,0.7115006299,0.5,0.2884993701,0.1411990227,0.0625,0];
  assert.equal(grid.length,expected.length);
  grid.forEach((v,i)=>assert.ok(Math.abs(v-expected[i])<1e-9));
  for(const original of ['unipc','euler','res_2s','dpmpp_2m']){
    const previous=args({sampler:original});
    single(previous,'--sampler',original);
    for(const k of ['--knots','--shift','--audio-shift'])assert.ok(!previous.includes(k));
  }
  assert.throws(()=>make({sampler,resumeEnabled:true}),/UniPC/);
  assert.throws(()=>make({sampler,resumeEnabled:true,resumeId:'f'.repeat(32)}),/UniPC/);
  assert.equal(make({sampler,windowMode:'auto',windowJoin:'joint'}).windowJoin,undefined);
  single(args({sampler,windowMode:'auto'}),'--window-blend','pin');
});

test('LogSNR grid respects 1–64 steps including the linear fallback and original step count',()=>{
  const sampler='unipc2_logsnr';
  for(let steps=1;steps<=64;steps++){
    const a=args({sampler},{steps});
    const all=values(a,'--knots');
    assert.equal(all.length,1);
    const grid=all[0].split(',').map(Number);
    assert.equal(grid.length,steps+1);
    assert.equal(grid[0],1);
    assert.equal(grid.at(-1),0);
    for(let i=1;i<grid.length;i++){
      assert.ok(Math.fround(grid[i-1])>Math.fround(grid[i]));
      assert.ok(Math.abs(grid[i]+grid[steps-i]-1)<1e-10);
      if(steps>2&&i<steps){
        const logit=Math.log(grid[i]/(1-grid[i]));
        assert.ok(Math.abs(logit-Math.log(15)*(steps-2*i)/(steps-2))<1e-9);
      }
    }
    single(a,'--steps',steps);
    assert.ok(!a.includes('--window-blend'));
  }
  for(const steps of [0,65,2.5,NaN])assert.throws(()=>args({sampler},{steps}),/采样步数/);
});
