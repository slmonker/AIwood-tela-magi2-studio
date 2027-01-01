import test from 'node:test';
import assert from 'node:assert/strict';
import {PassThrough} from 'node:stream';
import {once} from 'node:events';
import {normalize,renderEnv} from '../ui/magi.mjs';
import {beginProgress,progressEvent,readLines} from '../ui/progress.mjs';
import {previewSession} from '../ui/preview.mjs';

// In-memory copies of the stderr and HTTP interfaces. No model or GPU needed.
const first={step:2,width:1,height:1,frames:2,mode:'latent',
  rev:1,win:1,total:4,stage:'seq',offset:0,count:2};
const head=(changes={})=>'[magi2.preview] '+Object.entries({...first,...changes})
  .map(([k,v])=>k+'='+v).join(' ')+' rgb=';
const ordinary='[magi2.preview] step=3 width=1 height=1 frames=2 mode=turbo rgb=';
const payload='QUJDREVG';
function fixture(window='auto',extra={},stderr=true){
  const job={id:'test-window',state:'running',engine:'upstream',previewStep:2,benchmark:{window},...extra};
  beginProgress(job,6);
  const session=previewSession(),stream=new PassThrough(),lines=[];
  readLines(stream,line=>{
    if(!progressEvent(job,line))lines.push(line);
  },stderr?prefix=>session.begin(job,prefix):undefined);
  function get(url=job.preview?.url,remoteAddress='127.0.0.1',method='GET',current=job){
    const result={};
    session.respond({url,method,socket:{remoteAddress}},{
      writeHead(status,headers){Object.assign(result,{status,headers})},
      end(bytes){result.bytes=bytes}
    },current);
    assert.equal(result.headers['Cache-Control'],'no-store');
    return result;
  }
  async function end(){
    const done=once(stream,'end');
    stream.end();
    await done;
  }
  return {job,session,stream,lines,get,end};
}

test('both fitting modes honor the selected preview step while retaining window restrictions',()=>{
  const base={engine:'upstream',model:'w4',mode:'t2v',res:'480p',aspect:'16:9',prompt:'test',
    seconds:120,steps:6,fps:12.5,seed:5,ram:'auto',vram:'auto',windowFrames:49,windowOverlap:12};
  for(const windowMode of ['auto','manual']){
    const requested={...base,windowMode,animatedPreview:true,previewStep:4};
    const p=normalize(requested);
    assert.equal(p.previewStep,4);
    assert.equal(renderEnv({}, {},p.previewStep,p.engine).TELA_MAGI2_PREVIEW_STEP,'4');
    assert.equal(normalize({...requested,animatedPreview:false}).previewStep,0);
    assert.throws(()=>normalize({...requested,previewStep:7}),/预览/);
    assert.throws(()=>normalize({...requested,stepCache:'taylor'}),/缓存/);
    assert.throws(()=>normalize({...requested,resumeEnabled:true}),/断点/);
    assert.throws(()=>normalize({...requested,refiner:true}),/精修/);
  }
});

test('publication is atomic across fragmented input, repeated steps, window resets and final stitching',async()=>{
  const {job,stream,lines,get,end}=fixture('manual');
  const url=n=>'/api/magi/preview/'+job.id+'/'+n;
  for(const byte of Buffer.from('合成中\r\n'+head()+payload+'\r\n'))stream.write(Buffer.from([byte]));
  assert.deepEqual(job.preview,{...first,url:url(1)});
  assert.equal(get().bytes.toString(),'ABCDEF');
  stream.write(head({rev:2,step:6})+'R0hJSktM\n');
  assert.equal(get(url(1)).status,404);
  const second={...first,rev:3,win:2,width:53,height:30,frames:18,offset:11,count:7};
  const rgb=Buffer.alloc(53*30*18*3);
  for(let i=0;i<rgb.length;i++)rgb[i]=(i*7+1)%256;
  const text=head(second)+rgb.toString('base64');
  for(let i=0;i<text.length;i+=37)stream.write(text.slice(i,i+37));
  assert.equal(get().bytes.toString(),'GHIJKL');
  assert.equal(get(url(3)).status,404);
  stream.write('\n');
  assert.deepEqual(job.preview,{...second,url:url(3)});
  assert.equal(get(url(2)).status,404);
  assert.deepEqual(get().bytes,rgb);
  assert.equal(get().headers['Content-Length'],rgb.length);
  assert(!JSON.stringify(job).includes(rgb.toString('base64').slice(0,32)));
  stream.write(head({rev:4,stage:'mix',win:3,offset:1,count:1})+payload+'\n');
  assert.equal(job.preview.stage,'mix');
  assert.equal(job.preview.step,2);
  stream.write('@TELA_PROGRESS step 3 6 40 40\n'+head({rev:5,stage:'full',win:4})+'R0hJSktM');
  await end();
  assert.equal(job.progress.completed,3);
  assert.deepEqual(job.preview,{...first,rev:5,stage:'full',win:4,url:url(5)});
  assert.equal(get().bytes.toString(),'GHIJKL');
  assert.deepEqual(lines,['合成中']);
});

test('maximum window clip and longest valid header stream past the normal log limit',async()=>{
  const {job,stream,lines,get,end}=fixture('auto',{previewStep:1});
  stream.write(head({step:1,win:1024,total:1024,rev:65536,width:192,height:192,
    frames:48,stage:'full',count:48}));
  const part='QUJD'.repeat(16384),pixels=192*192*48;
  for(let left=pixels*4;left>0;left-=part.length)stream.write(part.slice(0,left));
  stream.write('\n');
  await end();
  assert.equal(job.preview.total,1024);
  assert.equal(job.preview.frames,48);
  assert.equal(get().bytes.length,pixels*3);
  assert.equal(get().bytes.subarray(-3).toString(),'ABC');
  assert.deepEqual(lines,[]);
});

test('noncanonical, out-of-range and malformed headers are rejected before allocation',()=>{
  const {job,session}=fixture();
  for(const changes of [
    {step:1},{step:7},{step:'02'},{width:0},{height:193},{width:193},{frames:0},{frames:49},
    {mode:'turbo'},{mode:'other'},{rev:0},{rev:'01'},{rev:'1.1'},{rev:'9'.repeat(20)},
    {win:0},{win:5},{win:'02'},{total:1},{total:1025},{stage:'end'},{stage:'full'},
    {stage:'full',win:4,count:1},{stage:'full',win:4,offset:1,count:1},
    {offset:-1},{offset:'00'},{offset:2,count:1},{count:0},{count:3}
  ])assert.equal(session.begin(job,head(changes)),undefined,JSON.stringify(changes));
  for(const prefix of [head({extra:'x'}),head().replace(' rev=1',''),head().replace('win=1 total=4','total=4 win=1'),
    head().replace(' offset','  offset'),head().replace('stage=seq','stage=seq stage=full')])
    assert.equal(session.begin(job,prefix),undefined);
});

test('bad, stale and incomplete revisions stay private, then a later self-contained clip can recover',async()=>{
  const {job,stream,lines,get,end}=fixture();
  stream.write(head({rev:2})+payload+'\n');
  const good=job.preview;
  for(const changes of [{rev:1,step:5},{rev:2,step:3},{rev:3,step:1},{rev:3,total:3}])
    stream.write(head(changes)+'R0hJSktM\r\n');
  for(const corrupt of ['','AAA','AA==','+!++','A中AA',payload+'A','A'.repeat(9000),'QUJD\r\nREVG'])
    stream.write(head({rev:3})+corrupt+'\n');
  stream.write('[magi2.preview] '+'x'.repeat(220)+' rgb='+payload+'\r\n');
  stream.write(ordinary+payload+'\n');
  assert.strictEqual(job.preview,good);
  assert.equal(get().bytes.toString(),'ABCDEF');
  stream.write(head({rev:4,win:2})+'R0hJSktM\n[ordinary] running\n');
  stream.write(head({rev:5,win:3})+'QUJD');
  await end();
  assert.equal(job.preview.rev,4);
  assert.equal(get().bytes.toString(),'GHIJKL');
  assert.deepEqual(lines,['[ordinary] running']);
});

test('only auto fitting permits either format and never switches after first publication',async()=>{
  for(const mode of ['off','auto','manual']){
    const {job,stream,lines,end}=fixture(mode);
    stream.write(ordinary+payload+'\n');
    stream.write(head({rev:4,step:4})+payload+'\n');
    await end();
    assert.equal(job.preview.rev,mode==='manual'?4:undefined);
    assert.equal(job.preview.mode,mode==='manual'?'latent':'turbo');
    assert.deepEqual(lines,[]);
  }
  const {job,stream,end}=fixture('off');
  stream.write(head()+payload+'\n');
  await end();
  assert.equal(job.preview,undefined);
});

test('cancelled, inactive, preflight, disabled and stdout packets never publish or enter logs',async()=>{
  for(const [extra,stderr] of [[{cancelled:true}],[{state:'done'}],[{check:true}],[{previewStep:0}],[{},false]]){
    const {job,stream,lines,get,end}=fixture('auto',extra,stderr);
    stream.write(head()+payload+'\n[ordinary] next\n');
    await end();
    assert.deepEqual(lines,['[ordinary] next']);
    assert.equal(job.preview,undefined);
    assert.equal(get().status,404);
  }
});

test('loopback GET only, with immediate invalidation on cancellation and incomplete packet cleanup',async()=>{
  const {job,session,stream,lines,get,end}=fixture();
  stream.write(head()+payload+'\n');
  const {url}=job.preview;
  assert.equal(get(url,'::1').status,200);
  assert.equal(get(url,'192.168.1.4').status,403);
  assert.equal(get(url,'127.0.0.1','POST').status,405);
  assert.equal(get(url+'?cache=1').status,404);
  assert.equal(get(url,'127.0.0.1','GET',{...job}).status,404);
  stream.write(head({rev:2})+'R0hJ');
  job.cancelled=true;
  assert.equal(get(url).status,404);
  session.clear(job);
  stream.write('SktM\n');
  await end();
  assert.equal(job.preview,undefined);
  assert.equal(get(url).status,404);
  assert.deepEqual(lines,[]);
});
