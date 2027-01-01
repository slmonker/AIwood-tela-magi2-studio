import test from 'node:test';
import assert from 'node:assert/strict';
import {modelLabels} from '../ui/quant.mjs';
import {record,report} from './compare-drives.mjs';

function job(model,dualDisk){
  return {state:'done',model,dualDisk,engine:model==='fitq135'?'fitq':'compat',
    start:1,end:dualDisk?7001:9001,benchmark:{width:848,height:480,seconds:5,fps:12.5,steps:16},
    progress:{completed:16,steps:16,sampleStart:1001,lastStep:dualDisk?6001:8001},
    diskIO:dualDisk?{primary:314,secondary:262,fallback:0}:undefined};
}
test('pair each MAGI-2 option using the model and engine that actually ran',()=>{
  for(const [role,label] of Object.entries(modelLabels)){
    const a=record(job(role,true)),b=record(job(role,false));
    assert.ok(report(a,b).includes(label));
    assert.ok(report(a,b).includes('22.2%'));
    const other=record(job(role==='w4'?'i8':'w4',false));
    assert.throws(()=>report(a,other),/不能配对/);
  }
  assert.throws(()=>report(record(job('gguf',true)),record({...job('gguf',false),engine:'upstream'})),/不能配对/);
});
test('ignore missing secondary IO, fallback, retries and unrecognized formats',()=>{
  for(const changes of [{diskIO:null},{diskIO:{secondary:10,fallback:1}},{retryHint:'retry'},
    {model:'constructor'},{model:'unrecognized'},{check:true},{state:'failed'}]){
    assert.equal(record({...job('nvfp4',true),...changes}),null);
  }
});
