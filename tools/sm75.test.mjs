// All tests run on in-memory inputs. No system GPU is queried or initialized.
import test from 'node:test';
import assert from 'node:assert/strict';
import {edition,prepareRequest,filterLibrary} from '../ui/edition.mjs';
import {magiGpuStatus,gpuIssue} from '../ui/gpu.mjs';
import {normalize,resourcePlan} from '../ui/magi.mjs';
import {upstreamArgs} from '../ui/upstream.mjs';
import {modelLabels,modelRoles} from '../ui/quant.mjs';
import {vovrInfo} from '../ui/vovr.mjs';
const base={prompt:'a test clip',mode:'t2v',res:'360p',aspect:'16:9',seconds:1,fps:12.5,steps:16,seed:7,vram:'auto',ram:'auto',spark:true,topk:.25};
const gpu={available:true,computeCap:7.5,utilization:1,freeMB:5010,totalMB:6144};
test('renderer accepts only SM75 and only the two enabled roles',()=>{
  const profile=filterLibrary({models:modelLabels,modelLabels,choices:{...modelLabels,encoder:[]},prefs:{selected:{...modelLabels,turbo:'vae'}}});
  assert.deepEqual(Object.keys(profile.models),['w4','i8']);
  assert.deepEqual(Object.keys(profile.modelLabels),['w4','i8']);
  assert.deepEqual(Object.keys(profile.choices),['w4','i8','encoder']);
  assert.deepEqual(Object.keys(profile.prefs.selected),['w4','i8','turbo']);
  for(const model of modelRoles.filter(m=>!edition.roles.includes(m)))assert.throws(()=>prepareRequest({...base,model}),/W4A8/);
  for(const obj of [{engine:'compat'},{engine:'fitq'},{refiner:true},{refine:{}},{rtx:true}])
    assert.throws(()=>prepareRequest({...base,model:'w4',...obj}));
  assert.ok(gpuIssue({computeCap:12}));assert.ok(gpuIssue({computeCap:8.9}));
  assert.ok(gpuIssue({computeCap:null}));assert.equal(gpuIssue(gpu),'');
  assert.match(resourcePlan({...gpu,freeMB:1100},40,0,normalize(prepareRequest({...base,model:'w4'}))).reason,/显存/);
  assert.equal(vovrInfo('missing-runtime',gpu).version,0);
});
test('SM75 both models keep the upstream first + last and 50-image paths',()=>{
  for(const model of edition.roles){
    const p=normalize(prepareRequest({...base,model,mode:'i2v',frame:'start.png',lastFrame:'end.jpg'}));
    assert.equal(p.engine,'upstream');
    assert.equal(p.hasLastFrame,true);
    const files={index:'model',encoder:'enc',tokenizer:'tok',turbo:'turbo',wan:'wan',prompt:'p',output:'o',image:'a.png',lastImage:'b.jpg'};
    const args=upstreamArgs(p,files);
    assert.equal(args[args.indexOf('--first-frame')+1],'a.png');
    assert.equal(args[args.indexOf('--last-frame')+1],'b.jpg');
    assert.ok(!args.includes('--ref'));
    const refs=Array.from({length:50},(_,n)=>({kind:'image',path:'X:/refs/'+n+'.png'}));
    const r2v=normalize(prepareRequest({...base,model,mode:'r2v',prompt:'@图片50',refs}));
    assert.equal(r2v.prompt,'figure_50');
    assert.equal(upstreamArgs(r2v,files).filter(x=>x==='--ref').length,50);
    assert.throws(()=>normalize(prepareRequest({...base,model,mode:'r2v',refs:[...refs,refs[0]]})));
  }
});
test('SM75 chooses a supported card by UUID without switching on utilization or accepting a conflicting mask',async()=>{
  const row=(idx,cap,mb,util)=>[idx,'GPU-1000000'+idx+'-1234-1234-1234-123456789abc','00000000:0'+idx+':00.0','GeForce RTX '+(cap===7.5?'2080 Ti':'4090'),'591.00',mb,1024,mb-1024,util,45,cap];
  const rows=[row(0,8.9,24576,0),row(1,7.5,6144,0),row(2,7.5,11264,70)];
  const get=env=>magiGpuStatus(async()=>({stdout:rows.map(r=>r.join(', ')).join('\n')}),env);
  const chosen=await get({});
  assert.equal(chosen.deviceUUID,rows[2][1]);
  assert.match(resourcePlan(chosen,40,null,base).reason,/正在使用/);
  assert.equal((await get({CUDA_VISIBLE_DEVICES:rows[1][1]})).index,1);
  const forced=await get({CUDA_VISIBLE_DEVICES:rows[0][1]});
  assert.ok(gpuIssue(forced));assert.ok(!JSON.stringify(forced).includes('GPU-1000'));
});
