import test from 'node:test';
import assert from 'node:assert/strict';
import {normalize,normalizeRefs,nativeArgs,validateVideoProbe,referenceProgress} from '../ui/magi.mjs';
import {beginProgress} from '../ui/progress.mjs';

const image={kind:'image',path:'D:\\我的素材\\主角 & 形象.PNG'};
const still={kind:'image',path:'E:\\scene\\场景 02.webp'};
const video={kind:'video',path:'D:\\我的素材\\动作 (1).mp4'};
const settings={model:'w4',mode:'r2v',prompt:'@图片1 在 @图片2 中，动作参考 @视频1',refs:[image,video,still],
  res:'360p',aspect:'16:9',steps:16,seed:42,seconds:1,fps:12.5,vram:12,ram:32,
  spark:true,sparkMode:'grouped',topk:0.25,audio:false};
const files={index:'m',encoder:'te',tokenizer:'tok',turbo:'d',wan:'wan.tmap',prompt:'txt',output:'out',image:'frame.png'};

test('三种模式可选加速 LoRA，强度独立，步数只按显式值提交',()=>{
 const lora='F:\\加速权重\\我的 4step.safetensors';
 for(const mode of ['t2v','i2v','r2v']){
  const input={...settings,mode,refs:mode==='r2v'?settings.refs:undefined};
  const a=nativeArgs(normalize(input),files);
  assert.ok(!a.includes('--lora'));
  const chosen=nativeArgs(normalize({...input,lora,loraStrength:0.85}),files);
  assert.equal(chosen[chosen.indexOf('--lora')+1],lora+':0.85:branch');
  assert.equal(chosen[chosen.indexOf('--steps')+1],'16');
  assert.equal(chosen[chosen.indexOf('--metadata')+1],'none');
  assert.equal(chosen.includes('--ref'),mode==='i2v');
 }
 for(const loraStrength of [0,-1,2.01,'x',Infinity,true])assert.throws(()=>normalize({...settings,lora,loraStrength}));
 for(const path of ['..\\lora.safetensors','http://test/file.safetensors','C:\\a:fold.safetensors','C:\\x.exe'])
  assert.throws(()=>normalize({...settings,lora:path}));
});

test('参考图与参考视频各自编号，原生参数直接读取本地文件',()=>{
  const args=nativeArgs(normalize(settings),files);
  const get=key=>{assert.ok(args.includes(key));return args[args.indexOf(key)+1]};
  assert.equal(get('--video-vae'),files.wan);
  assert.equal(get('--r2v-image-1'),image.path);
  assert.equal(get('--r2v-image-2'),still.path);
  assert.equal(get('--r2v-video'),video.path);
  assert.equal(get('--spark-mode'),'grouped');
  assert.ok(!args.includes('--audio-vae')&&!args.includes('--ref'));
  assert.deepEqual(normalizeRefs([video]),[video]);
  assert.equal(normalizeRefs([image,still,image,still,video],'@图片4').length,5);
  assert.throws(()=>nativeArgs(normalize(settings),{...files,wan:''}),/Wan/);
});

test('缺失、越界、错误类型及非本机参考均拒绝，不会回退到文生',()=>{
  for(const refs of [undefined,null,[],[video,video],Array(51).fill(image),
      [{kind:'audio',path:'D:\\x.mp3'}],[{...image,path:video.path}],
      ...['a.png','https://invalid.test/a.png','\\\\server\\dir\\1.jpg','D:\\..\\x.png','D:\\nul.png',
          'D:\\x:stream.png','C:\\a\nb.jpg','C:\\user\\bad.exe'].map(path=>[{...image,path}])])
    assert.throws(()=>normalize({...settings,prompt:'test',refs}));
  for(const prompt of ['@图片3','@视频2','@图片0','@视频00','@图片999'])assert.throws(()=>normalize({...settings,prompt}));
  assert.throws(()=>normalize({...settings,frame:'f.jpg'}));
  for(const mode of ['t2v','i2v']){
    assert.throws(()=>normalize({...settings,mode}));
    const plain=nativeArgs(normalize({...settings,mode,refs:undefined,prompt:'test'}),files);
    assert.equal(plain.some(a=>a.startsWith('--r2v-')),false);
    assert.equal(plain.includes('--ref'),mode==='i2v');
  }
});

test('参考片以画面流时长为准，支持容器时长回退，限制 2 到 30 秒',()=>{
  const input=(seconds,whole=90)=>({streams:[{codec_type:'audio'},{codec_type:'video',width:128,height:96,duration:seconds}],format:{duration:whole}});
  for(const seconds of ['2',5,30])assert.equal(validateVideoProbe(input(seconds)),+seconds);
  assert.equal(validateVideoProbe(input('N/A',4)),4);
  for(const data of [{},input(1.99),input(30.01),input('invalid'),input('N/A',0)])assert.throws(()=>validateVideoProbe(data));
});

test('编码进度按素材前进，不能覆盖后续采样阶段',()=>{
  const j={state:'running'};beginProgress(j,16);
  const progress=line=>referenceProgress(j,'[magi2.r2v] '+line);
  assert.ok(progress('source=1/2 kind=image frames=1 size=1024x1024'));
  assert.match(j.stage,/1 \/ 2/);
  assert.ok(progress('source=2/2 kind=video frames=0 size=896x512'));
  assert.ok(!progress('source=1/2 kind=image frames=1 size=1024x1024'));
  assert.ok(progress('images=1 videos=1 rows=19123'));
  assert.equal(j.progress.references.rows,19123);
  j.progress.phase='sample';
  assert.ok(!progress('images=1 videos=1 rows=12345'));
});

test('50 numbered images remain ordered with a video and independent audio',async()=>{
  const {upstreamArgs}=await import('../ui/upstream.mjs');
  const set=Array.from({length:50},(_,i)=>({...image,path:'D:\\参考\\镜头 '+(i+1)+'.png'}));
  const mixed=[...set.slice(0,3),video,...set.slice(3)];
  const input={...settings,refs:mixed,prompt:'@图片10、@图片50 @视频1 @音频1',audio:true,audioRef:'D:\\素材\\voice.wav'};
  for(const model of ['w4','i8','i4c','w3','exl2','exl3','exl4','exlm','fp8','nvfp4','bf16','gguf']){
    const p=normalize({...input,model});
    assert.equal(p.engine,'upstream');
    assert.equal(p.prompt,'figure_10、figure_50 video_1 audio_1');
    const args=upstreamArgs(p,{...files,ear:'e',stats:'s'});
    assert.deepEqual(args.flatMap((x,i)=>x==='--ref'?[args[i+1]]:[]),[...mixed.map(r=>r.path),input.audioRef]);
    assert.throws(()=>nativeArgs(p,files),/4 张/);
  }
  for(const prompt of ['@图片51','@图片0','@图片04','@图片500','@视频2'])assert.throws(()=>normalize({...input,prompt}));
  assert.throws(()=>normalize({...input,refs:[...mixed,image]}),/50 张/);
  for(const model of ['qtip2','qmix','e8p2'])assert.throws(()=>normalize({...input,model}),/4 张/);
  assert.throws(()=>normalize({...input,engine:'compat'}),/4 张/);
});
test('I2V supplies distinct validated start/end files and rejects invalid modes',async()=>{
  const {upstreamArgs}=await import('../ui/upstream.mjs');
  const b={...settings,mode:'i2v',refs:undefined,frame:'a.png',lastFrame:'b.png'};
  const p=normalize(b);
  assert.equal(p.hasLastFrame,true);
  assert.equal(p.engine,'upstream');
  assert.throws(()=>upstreamArgs(p,files),/尾帧/);
  const args=upstreamArgs(p,{...files,lastImage:'resolved.png'});
  assert.equal(args[args.indexOf('--first-frame')+1],'frame.png');
  assert.equal(args[args.indexOf('--last-frame')+1],'resolved.png');
  assert.ok(!args.includes('b.png')&&!args.includes('--ref'));
  assert.throws(()=>nativeArgs(p,files),/尾帧/);
  for(const lastFrame of ['../x.png','C:\\x.png','f.exe',3,null])assert.throws(()=>normalize({...b,lastFrame}),/尾帧/);
  for(const mode of ['r2v','t2v'])assert.throws(()=>normalize({...b,mode}),/尾帧/);
  assert.throws(()=>normalize({...b,model:'qtip2'}),/尾帧/);
  assert.ok(!upstreamArgs(normalize({...b,engine:'upstream',lastFrame:''}),files).includes('--last-frame'));
});
test('reference progress accepts two-digit indexes and rejects overflow',()=>{
  const j={state:'running'};beginProgress(j,5);
  assert.equal(referenceProgress(j,'[magi2.r2v] source=1/52 kind=image frames=1 size=512x512'),false);
  assert.ok(referenceProgress(j,'[magi2.r2v] source=50/51 kind=image frames=1 size=512x512'));
  assert.ok(referenceProgress(j,'[magi2.r2v] source=51/51 kind=video frames=25 size=512x512'));
  assert.equal(referenceProgress(j,'[magi2.r2v] images=51 videos=0 rows=51'),false);
  assert.ok(referenceProgress(j,'[magi2.r2v] images=50 videos=1 rows=21111'));
});
