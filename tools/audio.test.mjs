import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {Readable} from 'node:stream';
import {audioReferenceTask,normalize,nativeArgs} from '../ui/magi.mjs';
import {receiveDrop} from '../ui/drop.mjs';

const visual={kind:'image',path:'D:\\样本\\测试.png'};
const audio='D:\\样本\\一段声音.MP3';
const request={model:'w4',mode:'r2v',prompt:'@图片1 说话，声音参考 @音频1',refs:[visual],audio:true,audioRef:audio,
  res:'360p',aspect:'16:9',steps:6,seed:42,seconds:2,fps:12.5,vram:8,ram:16};
const files={index:'m',encoder:'te',tokenizer:'tok',turbo:'d',ear:'ear.tmap',wan:'wan.tmap',stats:'stats',prompt:'txt',output:'out',
  audioRef:'F:\\cache\\audio-ref-123\\audio.safetensors'};

test('R2V audio is separate from visual references and uses a latent, never the original file',()=>{
  for(const ext of ['wav','MP3','flac','ogg','m4a','aac','opus']){
    const audioRef='F:\\素材\\声音 & 片段.'+ext;
    const p=normalize({...request,audioRef});
    assert.equal(p.audioRef,audioRef);
    const args=nativeArgs(p,files);
    assert.equal(args[args.indexOf('--r2v-audio')+1],files.audioRef);
    assert.equal(args[args.indexOf('--r2v-image-1')+1],visual.path);
    assert.equal(args[args.indexOf('--metadata')+1],'none');
    assert.ok(!args.includes(audioRef));
  }
  assert.throws(()=>nativeArgs(normalize(request),{...files,audioRef:undefined}));
  assert.throws(()=>nativeArgs(normalize(request),{...files,audioRef:audio}));
  const noAudio={...request,audioRef:undefined,prompt:'无参考音频'};
  assert.ok(!nativeArgs(normalize(noAudio),files).includes('--r2v-audio'));
  for(const mode of ['i2v','t2v']){
    const base={...request,mode,refs:undefined};
    assert.throws(()=>normalize(base));
    assert.ok(!nativeArgs(normalize({...base,audioRef:undefined}),files).includes('--r2v-audio'));
  }
});

test('R2V audio requires a visual reference, generated audio and one valid local audio file',()=>{
  for(const change of [{prompt:'@音频2'},{prompt:'@音频1',audioRef:undefined},{refs:[]},{refs:[{kind:'audio',path:audio}]},{audio:false},{audio:'true'},
    {audioRefDrop:{}},...['',null,25,[audio],{},'a.mp3','https://invalid.test/x.wav','\\\\server\\share\\1.mp3',
      'D:\\a:ads.mp3','D:\\folder\\..\\b.wav','D:\\test.pyt','D:\\nul.wav','D:\\x.png','D:\\x\ny.opus'].map(audioRef=>({audioRef}))]){
    assert.throws(()=>normalize({...request,...change}));
  }
});

function temp(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'magi2-audio-test-'));
  fs.mkdirSync(path.join(root,'cache'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
function packet(body,...payloads){
  const bytes=Buffer.concat([Buffer.from(JSON.stringify(body)+'\n'),...payloads]);
  const req=Readable.from([bytes.subarray(0,-1),bytes.subarray(-1)]);
  req.headers={'content-length':String(bytes.length)};
  return req;
}
const sound=Buffer.from([1,10,2,3,0]);
const picture=Buffer.from([0x89,11,64]);
const image={kind:'image',drop:{size:picture.length,ext:'png'}};
const post={...request,action:'check',audioRef:undefined,audioRefDrop:{size:sound.length,ext:'ogg'},refs:[image]};

test('dropped R2V audio arrives last after visual files and is cleaned up separately',async t=>{
  const root=temp(t);
  const drop=await receiveDrop(packet(post,picture,sound),root);
  assert.equal(drop.body.audioRefDrop,undefined);
  assert.deepEqual(fs.readFileSync(drop.body.audioRef),sound);
  assert.deepEqual(fs.readFileSync(drop.body.refs[0].path),picture);
  assert.equal(path.extname(drop.body.audioRef),'.ogg');
  normalize(drop.body);
  await drop.cleanup();
  assert.deepEqual(fs.readdirSync(path.join(root,'cache')),[]);
  const localVisual=await receiveDrop(packet({...post,refs:[visual]},sound),root);
  assert.deepEqual(localVisual.body.refs,[visual]);
  await localVisual.cleanup();
  const localAudio=await receiveDrop(packet({...post,audioRef:audio,audioRefDrop:undefined},picture),root);
  assert.equal(localAudio.body.audioRef,audio);
  await localAudio.cleanup();
  assert.deepEqual(fs.readdirSync(path.join(root,'cache')),[]);
});
test('conflicting paths, malformed drops, oversize clips and unsupported modes are rejected',async t=>{
  const root=temp(t);
  for(const change of [{mode:'t2v'},{mode:'i2v',refs:undefined,frameDrop:image.drop},{audio:false},{audioRef:audio},
      {refs:[]},{audioRefDrop:null},{audioRefDrop:{...post.audioRefDrop,path:audio}},{audioRefDrop:{...post.audioRefDrop,ext:'../a'}},
      {audioRefDrop:{...post.audioRefDrop,size:0}}]){
    await assert.rejects(receiveDrop(packet({...post,...change},picture,sound),root));
  }
  const large={...post.audioRefDrop,size:50*1024*1024+1};
  await assert.rejects(receiveDrop(packet({...post,audioRefDrop:large},picture,sound),root),/50 MiB/);
  assert.deepEqual(fs.readdirSync(path.join(root,'cache')),[]);
});

test('CPU worker receives EAR + stats, output is per-job and removed on success or failure',async t=>{
  const root=temp(t),src=path.join(root,'示例.wav');
  fs.writeFileSync(src,sound);
  fs.mkdirSync(path.join(root,'tools'));
  const worker=path.join(root,'tools','audio_ref.py');
  fs.writeFileSync(worker,'# test stub never executed');
  const snapshot={files:{ear:'ear.pyt',stats:'stats.safetensors'},runtime:{python:'python.exe',ffmpeg:'ffmpeg.exe'}};
  const create=()=>audioReferenceTask(root,src,snapshot);
  const a=create(),b=create();
  assert.notEqual(a.output,b.output);
  try{
    await a.encode(async(j,env,exe,args,cpu,redact)=>{
      assert.equal(exe,snapshot.runtime.python);
      assert.equal(cpu,true);
      assert.deepEqual(args,['-I','-B',worker,'--input',src,'--ear','ear.pyt','--stats','stats.safetensors','--ffmpeg','ffmpeg.exe','--output',a.output]);
      assert.ok(redact.some(r=>r.path===src));
      fs.writeFileSync(a.output,'mock latent');
    },{},{});
    await assert.rejects(b.encode(async()=>{}),/编码结果/);
    await assert.rejects(b.encode(async()=>{fs.writeFileSync(b.output,'partial');throw Error('cancelled')}),/cancelled/);
  }finally{a.cleanup();b.cleanup();a.cleanup()}
  assert.deepEqual(fs.readdirSync(path.join(root,'cache')),[]);
  assert.deepEqual(fs.readFileSync(src),sound);
  fs.truncateSync(src,50*1024*1024+1);
  assert.throws(create,/50 MiB/);
});
