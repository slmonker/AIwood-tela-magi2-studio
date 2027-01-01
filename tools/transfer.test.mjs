import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {EventEmitter} from 'node:events';
import {PassThrough} from 'node:stream';
import {createTransfer} from '../ui/transfer.mjs';

// Only synthetic files underneath the test directory are created. The child
// process and target volumes are simulated, never the system's disk inventory.
function fixture(t){
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'tela-transfer-test-'));
  const root=fs.realpathSync.native(dir);
  const primary=root[0].toUpperCase(),[other,shared,small]=[...'ZYXW'].filter(c=>c!==primary);
  const files=[],dirs=[];
  const dirAdd=p=>{fs.mkdirSync(p);dirs.push(p)};
  const create=(p,data)=>{fs.writeFileSync(p,data,{flag:'wx'});files.push(p)};
  t.after(()=>{
    for(const file of files)fs.unlinkSync(file);
    for(const d of dirs.reverse())fs.rmdirSync(d);
    fs.rmdirSync(root);
  });
  dirAdd(path.join(root,'cache'));dirAdd(path.join(root,'tools'));
  create(path.join(root,'tools','transfer_worker.py'),'');
  const index=path.join(root,'model.safetensors.index.json');
  const weight_map={};
  for(let i=1;i<=41;i++){
    const f='model-'+String(i).padStart(5,'0')+'-of-00041.safetensors';
    weight_map['w'+i+'.weight_codebook']=f;
    create(path.join(root,f),'test');
  }
  create(index,JSON.stringify({weight_map}));
  const original=fs.lstatSync;
  t.mock.method(fs,'lstatSync',function(file,...args){
    if(typeof file==='string'&&[shared,other,small].includes(file[0])&&file[1]===':')return undefined;
    const s=original.call(fs,file,...args);
    if(s&&typeof file==='string'&&file.startsWith(root+path.sep)&&file.endsWith('.safetensors')&&Number(path.basename(file).slice(6,11))>=4&&Number(path.basename(file).slice(6,11))<=39&&typeof s.size==='number')s.size=8*2**30;
    return s;
  });
  const system={occupied:false,process:null,other,shared,small,primary,root};
  const volumes=[[primary,10,800],[shared,10,600],[other,11,500],[small,12,99]].map(([drive,disk,free])=>({drive,disk,free:free*2**30,format:'NTFS'}));
  system.service=createTransfer({root,source:()=>({files:{w4:index},runtime:{python:'mock-python'}}),
    occupied:()=>system.occupied,inventory:async()=>volumes,run:(exe,args,opts)=>{
      const child=Object.assign(new EventEmitter(),{args,stdout:new PassThrough(),stderr:new PassThrough()});
      system.process=child;
      return child;
    }});
  system.body={role:'w4',mode:'stripe',drive:other,cycle:2};
  return system;
}
const winTest=(name,fn)=>test(name,{skip:process.platform!=='win32'},fn);
winTest('Transfer volume choices use physical disk numbers and the remaining capacity',async t=>{
  const {service,other,shared,small,primary}=fixture(t);
  const d=await service.describe('w4');
  const plan=drive=>d.drives.find(item=>item.drive===drive).plans;
  assert.ok(plan(primary).every(x=>x.reason));
  assert.ok(plan(shared)[0].reason.includes('物理硬盘'));
  assert.equal(plan(shared).at(-1).reason,'');
  assert.equal(plan(other)[0].size,144*2**30);
  assert.equal(plan(other)[0].need,144*2**30);
  assert.equal(plan(other).at(-1).count,41);
  assert.ok(plan(small)[0].reason.includes('空间不足'));
  assert.equal(plan(small)[2].reason,'');
});
winTest('Transfer rejects stale, busy, path-based and incompatible choices before launching',async t=>{
  const f=fixture(t);
  const {body,service}=f;
  for(const change of [{drive:f.primary},{role:'i8'},{role:'fitq'},{drive:f.shared},{drive:f.small},{drive:'C:\\'},{drive:'..'},{extra:'dir'},{mode:'full'},{cycle:'2'},{cycle:5}]){
    await assert.rejects(service.start({...body,...change}));
  }
  f.occupied=true;
  await assert.rejects(service.start(body));
  assert.equal(f.process,null);
});
winTest('The transfer lock covers planning, the child and cancellation, and a cancelled job never switches disks',async t=>{
  const f=fixture(t);
  const {body,service}=f;
  const plan=service.start(body);
  assert.ok(service.busy());
  await assert.rejects(service.start(body));
  const job=await plan,worker=f.process;
  const flag=worker.args[worker.args.indexOf('--cancel-file')+1];
  assert.equal(worker.args[0],'-I');
  assert.ok(!fs.existsSync(flag));
  assert.equal(worker.args[worker.args.indexOf('--drive')+1],f.other);
  worker.stdout.write(JSON.stringify({phase:'verify',completed:3,count:36,doneBytes:12,totalBytes:job.totalBytes,message:'校验'})+'\n');
  assert.equal(service.get().completed,3);
  assert.throws(()=>service.cancel('stale'));
  service.cancel(job.id);
  assert.ok(fs.existsSync(flag));
  worker.emit('close',2);
  assert.equal(service.get().state,'cancelled');
  assert.ok(!service.busy()&&!fs.existsSync(flag));
  assert.ok(!fs.existsSync(path.join(f.root,'dual-disk.local.json')));
});
winTest('The server verifies the cache before switching and keeps full copies separate',async t=>{
  const f=fixture(t);
  for(const mode of ['stripe','full']){
    const job=await f.service.start({...f.body,mode,cycle:mode==='full'?1:2});
    f.process.stdout.write(JSON.stringify({phase:'done',completed:job.count,count:job.count,doneBytes:job.totalBytes,totalBytes:job.totalBytes})+'\n');
    f.process.emit('close',0);
    assert.equal(f.service.get().state,mode==='full'?'done':'error');
    assert.ok(!fs.existsSync(path.join(f.root,'dual-disk.local.json')));
  }
});
