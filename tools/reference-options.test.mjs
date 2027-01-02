import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {execFileSync} from 'node:child_process';
import {Readable} from 'node:stream';
import {normalize} from '../ui/magi.mjs';
import {upstreamArgs} from '../ui/upstream.mjs';
import {receiveDrop} from '../ui/drop.mjs';
import {prepareImages,probeReference} from '../ui/ref-resize.mjs';
const {imagePlan,estimate,videoEstimate,audioIssue}=globalThis.magiReference;
const pic={kind:'image',path:'F:\\refs\\image.png'};
const base={engine:'upstream',model:'w4',mode:'r2v',prompt:'@图片1',refs:[pic],audio:true,
  res:'360p',aspect:'16:9',steps:6,seed:42,seconds:2,fps:12.5,vram:'auto',ram:'auto',spark:true,topk:0.4};
const files={index:'m',encoder:'e',tokenizer:'t',turbo:'d',ear:'ear.tmap',stats:'stats',wan:'wan.tmap',prompt:'txt',output:'out'};
const audios=Array.from({length:10},(_,i)=>'F:\\refs\\'+i+'.wav');
for(const [id,count,width,height] of [['2048',4,2048,2048],['1080p',8,1920,1080],['1024',16,1024,1024]]){
  test('resize preset '+id+' honors count, aspect, context and portrait bounds',()=>{
    const sizes=Array(count).fill({width,height});
    const result=estimate(sizes,null,10,id,'@图片1');
    assert.ok(result.adjusted);assert.ok(result.vision<=16384);
    assert.ok(estimate(sizes,null,0,null,'').vision>16384);
    assert.equal(normalize({...base,refResize:id,refs:Array(count).fill(pic)}).refResize,id);
    assert.throws(()=>normalize({...base,refResize:id,refs:Array(count+1).fill(pic)}));
    const {targets:[a,b,c]}=imagePlan(id,[{width:4000,height:2250},{width:2250,height:4000},{width:104,height:151}]);
    assert.equal(a.width,width);assert.equal(a.width,b.height);assert.equal(a.height,b.width);
    assert.equal(a.height,Math.round(width*9/16));assert.equal(c.resize,false);
  });
}
test('disabled retains the original limit, invalid presets and non-reference requests rejected',()=>{
  assert.equal(normalize({...base,refs:Array(50).fill(pic)}).refResize,undefined);
  for(const id of [null,'toString','__proto__','x','4k',1024,['2048']])assert.throws(()=>normalize({...base,refResize:id}));
  assert.throws(()=>normalize({...base,refResize:'1024',mode:'t2v',refs:undefined}));
});
test('token estimate accounts for video, does not treat audio seconds or user prose as visual tokens',()=>{
  const sizes=[{width:3840,height:2160}];
  const a=estimate(sizes,null,0,null,'');
  assert.equal(a.images,8160);
  const b=estimate(sizes,null,2,null,'一行文字');
  assert.equal(a.vision,b.vision);assert.equal(b.text,4);assert.equal(b.audio,26);
  const video={width:1280,height:720,duration:6};
  assert.ok(videoEstimate(video)>5000);
  const combo=estimate(Array(8).fill(sizes[0]),video,1,'1080p','');
  assert.ok(combo.vision<=16384);assert.ok(combo.video>0);
});
test('multi-clip audio uses independent refs, ordered aliases and generation, never forced audio',()=>{
  const x={...base,audioRef:audios[0],extraAudioRefs:audios.slice(1),prompt:'@音频1 @音频10'};
  const p=normalize(x),args=upstreamArgs(p,files);
  assert.equal(p.prompt,'audio_1 audio_10');
  assert.deepEqual(args.flatMap((k,i)=>k==='--ref'?[args[i+1]]:[]),[pic.path,...audios]);
  assert.equal(args[args.indexOf('--audio')+1],'generate');
  for(const change of [{prompt:'@音频11'},{prompt:'@音频0'},{extraAudioRefs:[pic.path]},{extraAudioRefs:audios},
    {engine:'compat'},{audio:false},{audioRef:undefined},{extraAudioRefs:['bad.wav']},{extraAudioRefs:'x'}])
    assert.throws(()=>normalize({...x,...change}));
  assert.equal(audioIssue([2,28,30]),'');assert.equal(audioIssue([30,30]),'');
  for(const d of [[1],[31],[30,30,2],Array(11).fill(2)])assert.ok(audioIssue(d));
  assert.ok(audioIssue([2,3],false));
});
function temp(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'ref-sizes-'));
  fs.mkdirSync(path.join(root,'cache'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
test('mixed drop, path and drop audio preserve wire order, remove only staged files',async t=>{
  const root=temp(t),drop={ext:'wav',size:3};
  const post={...base,action:'check',refResize:'1080p',audioRefDrop:drop,extraAudioRefs:[audios[1],{drop}],prompt:'@音频3'};
  function req(data){
    const buf=Buffer.from(JSON.stringify(data)+'\nabcdef'),s=Readable.from([buf]);
    s.headers={'content-length':String(buf.length)};return s;
  }
  const r=await receiveDrop(req(post),root);
  const p=normalize(r.body);
  assert.equal(fs.readFileSync(p.audioRef,'utf8'),'abc');
  assert.equal(p.extraAudioRefs[0],audios[1]);assert.equal(fs.readFileSync(p.extraAudioRefs[1],'utf8'),'def');
  await r.cleanup();assert.deepEqual(fs.readdirSync(path.join(root,'cache')),[]);
  for(const extraAudioRefs of [audios,[{drop,path:'bad'}],[{drop:{size:3,ext:'exe'}}]])await assert.rejects(receiveDrop(req({...post,extraAudioRefs}),root));
});
const bin=process.env.TELA_FFMPEG_DIR;
test('real FFmpeg resizes a private copy, reads duration and cleans successful and interrupted tasks',{skip:!bin},async t=>{
  const root=temp(t),cache=path.join(root,'cache'),runtime={ffmpeg:path.join(bin,'ffmpeg.exe'),ffprobe:path.join(bin,'ffprobe.exe')};
  const run=(...args)=>execFileSync(runtime.ffmpeg,['-v','error','-nostdin','-filter_threads','1','-threads','1',...args],{windowsHide:true});
  const source=path.join(root,'图 20% 片.png'),wav=path.join(root,'test.wav');
  run('-f','lavfi','-i','testsrc=size=1500x2000','-frames:v','1','-threads','1','-update','1',source);
  run('-f','lavfi','-i','anullsrc=r=44100:cl=stereo','-t','3',wav);
  const orig=fs.readFileSync(source);
  assert.equal((await probeReference(runtime,{kind:'audio',path:wav})).duration,3);
  const refs=[{kind:'image',path:source},{kind:'video',path:'not-a-file'}];
  const opts={cache,refs,id:'1024',runtime,env:process.env,job:{},track(){},report(){}};
  const task=await prepareImages(opts);
  assert.deepEqual(await probeReference(runtime,task.refs[0]),{width:768,height:1024});
  assert.notEqual(task.refs[0].path,source);assert.equal(task.refs[1],refs[1]);
  assert.deepEqual(fs.readFileSync(source),orig);
  await task.cleanup();assert.deepEqual(fs.readdirSync(cache),[]);
  await assert.rejects(prepareImages({...opts,report(){opts.job.cancelled=true}}));
  assert.deepEqual(fs.readdirSync(cache),[]);
  const same=await prepareImages({...opts,job:{},id:'2048'});
  assert.equal(same.refs[0].path,source);await same.cleanup();
});
