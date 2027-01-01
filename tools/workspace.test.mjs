import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
import {randomUUID} from 'node:crypto';
import {File} from 'node:buffer';

const source=fs.readFileSync(new URL('../ui/public/workspace.js',import.meta.url),'utf8');
const key='tela.magi2.workspace.v1';
function store(){
  const memory=new Map(),assets=new Map();
  let puts=0;
  const localStorage={getItem:k=>memory.get(k)??null,setItem:(k,v)=>memory.set(k,v),removeItem:k=>memory.delete(k)};
  const indexedDB={open(){
    const request={};
    queueMicrotask(()=>{
      request.result={transaction(){
        const tx={};
        function read(result){
          const req={result};
          queueMicrotask(()=>req.onsuccess());
          return req;
        }
        tx.objectStore=()=>({
          get:k=>read(assets.get(k)),getAllKeys:()=>read([...assets.keys()]),
          put:(v,k)=>{puts++;assets.set(k,v)},delete:k=>assets.delete(k),clear:()=>assets.clear()
        });
        setImmediate(()=>tx.oncomplete());
        return tx;
      }};
      request.onsuccess();
    });
    return request;
  }};
  return {localStorage,indexedDB,memory,assets,puts:()=>puts};
}
function tab(db,accept=true){
  const el={prompt:{value:'',style:{}},draftState:{dataset:{}},clearDraft:{}};
  const editor={},events={};
  const location={href:'http://localhost/',replace(){this.reloaded=true}};
  const ctx=vm.createContext({document:{getElementById:id=>el[id],querySelector:()=>editor,addEventListener(){}},
    location,localStorage:db.localStorage,indexedDB:db.indexedDB,crypto:{randomUUID},File,Blob,
    window:{addEventListener:(name,f)=>events[name]=f},sessionStorage:{removeItem(){}}});
  vm.runInContext(source,ctx);
  const files=[];
  const draft=ctx.studioDraft.create({ask:()=>accept,
    capture:keep=>({fields:{prompt:el.prompt.value},media:files.map(keep)}),
    apply:(data,resolve)=>{files.push(...data.media.map(resolve));return false}
  });
  return {...draft,el,files,events,location,state:()=>el.draftState.dataset.state};
}
test('draft survives restart with exact text and upload bytes, same-name replacement and removal',async()=>{
  const db=store(),a=tab(db);
  await a.restore();
  a.files.push(new File(['frame-A'],'首帧.png',{type:'image/png'}));
  a.save();
  assert.equal(a.state(),'saving');
  const prompt='  @图片1 近景\n  café 🎬\n';
  a.el.prompt.value=prompt;a.save();
  assert.ok(await a.flush());
  assert.equal(a.state(),'saved');
  assert.equal(db.puts(),1);
  assert.ok(!db.memory.get(key).includes('frame-A'));
  const b=tab(db);
  await b.restore();
  assert.equal(b.state(),'restored');
  assert.equal(b.el.prompt.value,prompt);
  assert.equal(await b.files[0].text(),'frame-A');
  b.files[0]=new File(['frame-B'],'首帧.png',{type:'image/png'});
  b.save();await b.flush();
  assert.equal(db.assets.size,1);
  const c=tab(db);await c.restore();
  assert.equal(await c.files[0].text(),'frame-B');
  c.files.pop();c.el.prompt.value='';c.save();await c.flush();
  const d=tab(db);await d.restore();
  assert.equal(db.assets.size,0);
  assert.equal(d.el.prompt.value,'');
  assert.equal(d.files.length,0);
});
test('clear with confirmation removes only the draft, leaving preferences in place',async()=>{
  const db=store(),a=tab(db,false);
  db.memory.set('language','en');
  await a.restore();
  a.files.push(new File(['img'],'x.png'));a.save();
  await a.flush();
  await a.el.clearDraft.onclick();
  assert.ok(db.memory.has(key));
  const b=tab(db);await b.restore();await b.el.clearDraft.onclick();
  assert.ok(b.location.reloaded);
  assert.equal(db.assets.size,0);
  assert.deepEqual([...db.memory],[['language','en']]);
});
test('published output updates the active draft without clobbering another tab',async()=>{
  const db=store(),a=tab(db);
  await a.restore();a.el.prompt.value='first';a.save();a.published('/files/new.mp4');
  assert.equal(JSON.parse(db.memory.get(key)).output,'/files/new.mp4');
  const b=tab(db);await b.restore();b.el.prompt.value='second';b.save();
  a.published('/files/stale.mp4');
  assert.equal(JSON.parse(db.memory.get(key)).fields.prompt,'second');
  assert.notEqual(JSON.parse(db.memory.get(key)).output,'/files/stale.mp4');
});
test('missing media and disabled storage do not silently claim a complete save',async()=>{
  const db=store(),a=tab(db);await a.restore();
  a.el.prompt.value='preserve me';a.files.push(new File(['photo'],'a.jpg'));a.save();await a.flush();
  db.assets.clear();
  const b=tab(db);await b.restore();
  assert.equal(b.state(),'partial');
  assert.equal(b.el.prompt.value,'preserve me');
  db.localStorage.setItem=()=>{throw Error('quota')};
  b.el.prompt.value='more';b.save();
  assert.equal(b.state(),'error');
  assert.equal(await b.flush(),false);
});
