import test from 'node:test';
import assert from 'node:assert/strict';
import {PassThrough} from 'node:stream';
import {once} from 'node:events';
import {beginProgress,progressEvent,readLines} from '../ui/progress.mjs';
import {previewSession} from '../ui/preview.mjs';

function start(steps=16,window='auto'){
  const j={id:'windows',engine:'upstream',state:'running',benchmark:{window},previewStep:0};
  beginProgress(j,steps);
  progressEvent(j,'@TELA_PROGRESS sample 0 '+steps+' 0 40',100);
  return j;
}
const mark=(unit,layer,seq=16,n=2)=>{
  const prefix=unit<n*seq;
  const win=1+(prefix?Math.floor(unit/seq):unit%n);
  const step=1+(prefix?unit%seq:Math.floor(unit/n));
  return ['@TELA_WINDOW',prefix?'seq':'mix',win,n,step,seq,unit,layer,40].join(' ');
};
test('2 windows and 16 steps advance on 1280 distinct submissions, with or without preview',()=>{
  for(const [mode,preview] of [['manual',2],['auto',0]]){
    const j=start(16,mode),p=j.progress;
    j.previewStep=preview;
    for(let unit=0;unit<32;unit++){
      for(let layer=1;layer<=40;layer++){
        assert.equal(progressEvent(j,mark(unit,layer)),true);
        assert.equal(p.completed,Math.floor(unit/2));
        assert.equal(p.window.win,unit<16?1:2);
        assert.equal(p.window.step,unit%16+1);
        assert.equal(p.window.layer,layer);
        assert.equal(p.layer,layer);
        assert.equal(p.layers,40);
      }
      if(unit%2){
        const step=(unit+1)/2;
        progressEvent(j,'[magi2.spark] step='+step+'/16 mode=grouped path=spark_fp8 routed=39/40 ms=12500');
        assert.equal(p.dispatch.step,step);
        progressEvent(j,'@TELA_PROGRESS step '+step+' 16 0 40',100+step*12500);
        assert.equal(p.completed,step);
        assert.equal(p.layer,0);
      }
    }
    assert.equal(p.window,undefined);
    assert.equal(p.timing.sparse.steps,16);
    assert.equal(p.lastStep,200100);
  }
});

test('warmup, blend and reordered duplicate submissions keep the same physical layer count',()=>{
  for(const seq of [0,2,5]){
    const j=start(5),p=j.progress;
    for(let unit=0;unit<15;unit++){
      for(const layer of [1,18,36,12,36,40,1,40]){
        progressEvent(j,mark(unit,layer,seq,3));
      }
      if(unit>0)progressEvent(j,mark(unit-1,40,seq,3));
      assert.equal(p.window.unit,unit);
      assert.equal(p.window.phase,unit<seq*3?'seq':'mix');
      assert.equal(p.window.layer,40);
      if(unit%3===2)progressEvent(j,'@TELA_PROGRESS step '+(unit+1)/3+' 5 0 40');
    }
    assert.equal(p.completed,5);
  }
});

test('out-of-order, stale, invalid and cancelled layer messages are discarded privately',()=>{
  const j=start(),p=j.progress;
  progressEvent(j,mark(0,4));
  const snapshot=structuredClone(p);
  for(const bad of ['seq 1 2 1 16 0 0 40','seq 3 2 1 16 0 7 40','seq 1 2 1 16 0 41 40',
      'seq 1 2 1 16 0 7 41','seq 1 2 1 16 1 7 40','mix 1 2 1 16 0 7 40',
      'seq 1 2 1 17 0 7 40','seq 1 2 1 16 0 7 40 x','seq 1 1025 1 16 0 5 40','bogus']){
    assert.equal(progressEvent(j,'@TELA_WINDOW '+bad),true);
  }
  for(const msg of [mark(0,3),mark(0,9,16,3),mark(0,9,2),mark(2,1),'@TELA_PROGRESS layer 0 16 13 40'])
    progressEvent(j,msg);
  assert.deepEqual(p,snapshot);
  j.cancelled=true;
  progressEvent(j,mark(0,10));
  assert.deepEqual(p,snapshot);
  j.cancelled=false;
  progressEvent(j,'@TELA_PROGRESS decode 0 0 0 0');
  progressEvent(j,mark(0,10));
  assert.equal(p.phase,'decode');
  assert.equal(p.window,undefined);
});

test('auto fitting to a single window still accepts the original layer protocol',()=>{
  for(const mode of ['auto','off']){
    const j=start(16,mode);
    if(mode==='off')progressEvent(j,mark(0,5));
    progressEvent(j,'@TELA_PROGRESS layer 0 16 10 40');
    progressEvent(j,mark(0,8));
    assert.equal(j.progress.layer,10);
    assert.equal(j.progress.window,undefined);
  }
});

test('fragmented window progress and interleaved preview never leak into user logs',async()=>{
  const j=start(),session=previewSession(),stream=new PassThrough(),log=[];
  j.previewStep=2;
  readLines(stream,line=>{if(!progressEvent(j,line))log.push(line)},head=>session.begin(j,head));
  const preview='[magi2.preview] step=2 width=1 height=1 frames=1 mode=latent rev=1 win=1 total=2 stage=seq offset=0 count=1 rgb=QUJD';
  const raw=[mark(0,40),mark(1,40),'@TELA_PROGRESS step 1 16 0 40',preview,mark(2,1),'ok'].join('\r\n');
  const done=once(stream,'end');
  for(const byte of Buffer.from(raw))stream.write(Buffer.from([byte]));
  stream.end();await done;
  assert.deepEqual(log,['ok']);
  assert.equal(j.progress.completed,1);
  assert.equal(j.progress.window.step,3);
  assert.equal(j.preview.step,2);
  assert.equal(j.preview.rev,1);
});
