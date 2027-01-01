import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {dualStatus,dualCache,setDual,dualLine} from '../ui/dual-disk.mjs';

test('With no local configuration, neither model selects a cache',()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-dual-check-'));
  try{
    const info=dualStatus(root,{w4:'x',i8:'y'},true);
    assert.equal(info.w4.ready,false);assert.equal(info.i8.ready,false);
    const child={tela_magi2_stripes:'unexpected',CUDA_VISIBLE_DEVICES:'0'};
    assert.equal(setDual(child,root,{model:'w4',dualDisk:true},true,['--checkpoint','x']).ready,false);
    assert.deepEqual(child,{CUDA_VISIBLE_DEVICES:'0'});
  }finally{fs.rmdirSync(root)}
});
test('A dry run, disabled setting, other model and non-renderer cannot opt in',()=>{
  for(const [live,model,dualDisk,args] of [[false,'w4',true,['--checkpoint','x']],[true,'w4',false,['--checkpoint','x']],[true,'fitq135',true,['--checkpoint','x']],[true,'i8',true,[]],[true,'i8','true',['--checkpoint','x']]]){
    const child={TELA_MAGI2_STRIPES:'invalid'};
    assert.equal(setDual(child,'.',{model,dualDisk},live,args),null);
    assert.deepEqual(child,{});
  }
});
test('Arbitrary paths in a local drive setting are not accepted',()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-invalid-drive-'));
  const file=path.join(root,'dual-disk.local.json');
  try{
    fs.writeFileSync(file,JSON.stringify({w4:'../unsafe',i8:'\\\\remote\\share'}),{flag:'wx'});
    for(const role of ['w4','i8','../x'])assert.equal(dualCache(root,role,'x',true).ready,false);
  } finally{fs.unlinkSync(file);fs.rmdirSync(root)}
});
test('IO reporting waits for actual secondary reads and handles fallback',()=>{
  const j={};
  assert.equal(dualLine('[magi2.dual] files=36 primary_mib=0 secondary_mib=0 fallback=0',j),'');
  assert.equal(dualLine('[magi2.dual] files=36 primary_mib=12 secondary_mib=10 fallback=0',j),'双盘并行读取已生效');
  assert.equal(dualLine('[magi2.dual] files=36 primary_mib=12 secondary_mib=10 fallback=1',j).includes('主盘重读'),true);
  assert.equal(dualLine('[magi2.dual] files=36 primary_mib=1024 secondary_mib=2048 fallback=1',j).includes('2.0 GiB'),true);
  assert.equal(dualLine('[magi2.dual] files=42 primary_mib=xxx secondary_mib=2048 fallback=1',j),null);
});

