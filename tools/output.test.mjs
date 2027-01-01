import {test} from 'node:test';
import childProcess from 'node:child_process';
import {syncBuiltinESMExports} from 'node:module';
import {EventEmitter} from 'node:events';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {outputStore} from '../ui/output.mjs';

function studio(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-output-'));
  fs.mkdirSync(path.join(root,'outputs'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
const magi='MAGI2_w4_1798652469660_3dedbd.mp4';
const refined='MAGI2_w4_1798652469660_3dedbd_refined.mp4';

test('manual path, Unicode, restart, switching back and keeping both output links',async t=>{
  const root=studio(t),store=outputStore(root),def=store.view().path;
  const next=path.join(root,'有 空格 & 中文','最终作品');
  assert.equal(store.view().isDefault,true);
  const old=store.writable();
  fs.writeFileSync(path.join(old.dir,magi),'default');
  const changed=await store.manage({action:'save',path:'"'+next+'"'});
  assert.equal(changed.path,next);
  assert.ok(changed.available&&!changed.isDefault);
  const current=store.writable();
  assert.deepEqual(fs.readdirSync(next),[]);
  assert.equal(current.dir,next);
  for(const name of [magi,refined,'20261231020103_render_123afe.png','20261231020103_render_123afe.mp4','non-tela.mp4','my.txt'])fs.writeFileSync(path.join(next,name),'new');
  const visible=await store.list();
  assert.deepEqual(visible.map(f=>f.name).sort(),[refined,magi].sort());
  const key=current.key;
  assert.ok(visible.every(f=>f.url==='/files/'+f.name+'?folder='+key));
  const again=outputStore(root);
  assert.equal(again.view().path,next);
  assert.equal(again.resolveFile(key,refined),path.join(next,refined));
  assert.equal(again.resolveFile(key,'20261231020103_render_123afe.png'),null);
  assert.equal(again.resolveFile(key,'20261231020103_render_123afe.mp4'),null);
  assert.equal((await store.manage({action:'save',path:''})).path,def);
  assert.equal(fs.readFileSync(store.resolveFile('',magi),'utf8'),'default');
  assert.equal(fs.readFileSync(store.resolveFile(key,magi),'utf8'),'new');
  assert.equal(outputStore(root).view().path,def);
  assert.equal((await store.list()).length,1);
  assert.equal(fs.readFileSync(path.join(next,'my.txt'),'utf8'),'new');
});

test('only open the active path, allow open while busy, no folder changes on cancel or errors',async t=>{
  const root=studio(t),def=path.join(root,'outputs'),next=path.join(root,'new');
  let opened,busy=false;
  const store=outputStore(root,{open:async p=>{opened=p},busy:()=>busy,pick:async args=>{
    assert.equal(args.start,def);
    assert.equal(args.kind,'folder');
    return {path:''};
  }});
  assert.equal((await store.manage({action:'pick',start:def})).path,'');
  assert.equal(store.target().dir,def);
  busy=true;
  assert.ok(store.view().busy);
  await store.manage({action:'open',path:next});
  assert.equal(opened,def);
  await assert.rejects(store.manage({action:'save',path:next}),/任务/);
  await assert.rejects(store.manage({action:'pick'}),/任务/);
  assert.ok(!fs.existsSync(next));
  busy=false;
  const file=path.join(root,'file');
  fs.writeFileSync(file,'untouched');
  for(const invalid of [null,undefined,'relative/sub','  ',file,'a\0b',...(process.platform==='win32'?['C:invalid',root+'\\NUL','\\\\.\\C:\\']:[])]){
    await assert.rejects(store.manage({action:'save',path:invalid}));
  }
  assert.equal(fs.readFileSync(file,'utf8'),'untouched');
  assert.equal(store.target().dir,def);
  assert.ok(!fs.existsSync(path.join(root,'output.local.json')));
});

test('Explorer opens the selected folder visibly, including during generation', {skip:process.platform!=='win32'}, async t=>{
  const root=studio(t),dir=path.join(root,'视频 输出 & 作品');
  const store=outputStore(root);
  await store.manage({action:'save',path:dir});
  const original=childProcess.spawn;
  let call,failed=false;
  childProcess.spawn=(exe,args,options)=>{
    call={exe,args,options};
    const child=new EventEmitter();
    child.unref=()=>{};
    queueMicrotask(()=>failed ? child.emit('error',Error('spawn failed')) : child.emit('spawn'));
    return child;
  };
  syncBuiltinESMExports();
  try{
    const busy=outputStore(root,{busy:()=>true});
    const response=await busy.manage({action:'open',path:root});
    assert.deepEqual(response,{ok:true,path:dir});
    assert.equal(path.basename(call.exe).toLowerCase(),'explorer.exe');
    assert.deepEqual(call.args,[dir]);
    assert.equal(call.options.shell,false);
    assert.equal(call.options.windowsHide,false);
    failed=true;
    await assert.rejects(busy.manage({action:'open'}),/无法打开资源管理器/);
    fs.renameSync(dir,dir+'-moved');
    call=null;
    await assert.rejects(busy.manage({action:'open'}),/不可用/);
    assert.equal(call,null);
  }finally{
    childProcess.spawn=original;
    syncBuiltinESMExports();
  }
});

test('custom folders cannot serve unrelated data, directory jumps, or hidden fallback output',async t=>{
  const root=studio(t),store=outputStore(root),dir=path.join(root,'location');
  await store.manage({action:'save',path:dir});
  const key=store.target().key;
  fs.writeFileSync(path.join(dir,'private.mp4'),'test');
  fs.writeFileSync(path.join(root,magi),'test');
  for(const name of ['private.mp4','../'+magi,'..\\'+magi,'x/../'+magi,'output.local.json',path.join(root,magi)])
    assert.equal(store.resolveFile(key,name),null);
  assert.equal(store.resolveFile('bad-key',magi),null);
  assert.equal(store.resolveFile('', '../'+magi),null);
  fs.renameSync(dir,path.join(root,'renamed'));
  assert.equal(store.view().available,false);
  assert.throws(()=>store.writable(),/不可写/);
  assert.ok(!fs.existsSync(dir));
  await store.manage({action:'save',path:''});
  assert.ok(store.writable().dir===path.join(root,'outputs'));
});
