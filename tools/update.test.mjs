import test from 'node:test';
import assert from 'node:assert/strict';
import {choose} from '../ui/update.mjs';
import {allowed,zipName,versionKey,project,install,restore,pending,newFolder} from '../ui/update-files.mjs';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
function release(tag,fields={}){
  const name=zipName(tag);
  return {tag_name:tag,draft:false,prerelease:false,assets:[{name,state:'uploaded',size:8000,
    browser_download_url:'https://github.com/'+project+'/releases/download/'+tag+'/'+name,
    digest:'sha256:'+'a'.repeat(64)}],...fields};
}
const current='v2027.01.02-r6',latest='v2027.01.02-r10';
test('release updates compare dates and numeric revisions, skip preview, prevent downgrade',()=>{
  assert(versionKey('v2027.01.03')>versionKey(current));
  assert(!versionKey('v2027.02.29-r2')&&!versionKey('v2027.01.04-sm75-test2'));
  assert.equal(choose([release(current),release('v2027.01.01')],current),null);
  assert.equal(choose([release(latest),release('v2027.01.02-r9'),release('v2027.01.07',{draft:true}),release('v2027.01.08',{prerelease:true})],current).tag,latest);
});
test('only one exact public project asset with an authenticated digest is eligible',()=>{
  for(const invalid of [{state:'open'},{size:1e12},{digest:''},{name:'other.zip'},{browser_download_url:'https://example.com/download.zip'}]){
    const item=release(latest); Object.assign(item.assets[0],invalid);
    assert.throws(()=>choose([item],current));
  }
  const dup=release(latest);dup.assets.push(dup.assets[0]);
  assert.throws(()=>choose([dup],current));
});
test('program files only, no settings, weights, private state, devices, absolute or ambiguous names',()=>{
  for(const name of ['config.json','paths.local.json','ui/settings.local.json','ui/../../test.mjs','ui/CON.mjs','bin/tela.exe:bad',
    'bin/x.exe','C:/tmp/x','ui/public/../secret.js','models/w4.safetensors','VOVR/bin/ffmpeg.exe','outputs/clip.mp4','ui/.hidden.mjs',
    'logs/a.log','tools/cache/me.py','licenses/nul.txt','studio-overlay.local.json','cache/a.json'])assert(!allowed(name),name);
  for(const name of ['ui/public/index.html','ui/update.mjs','bin/tela-next.exe','studio-version.json','tools/fitq/vendor/magi2_fitq/model/dit.py'])assert(allowed(name),name);
});
test('rollback restores touched files only, removes new files and keeps local data',()=>{
 const root=fs.mkdtempSync(path.join(os.tmpdir(),'studio-update-'));
 try{
  const dir=newFolder(root);
  fs.mkdirSync(path.join(dir,'new','ui'),{recursive:true});
  fs.writeFileSync(path.join(root,'studio-version.json'),'old');
  fs.writeFileSync(path.join(root,'config.json'),'private');
  fs.writeFileSync(path.join(dir,'new','ui','test.mjs'),'added');
  fs.writeFileSync(path.join(dir,'new','studio-version.json'),'new');
  assert.equal(install(root,dir,['studio-version.json','ui/test.mjs']),2);
  assert(pending(root));
  assert.throws(()=>restore(root));
  restore(root,path.basename(dir));
  assert(!pending(root)&&!fs.existsSync(path.join(root,'ui','test.mjs')));
  assert.equal(fs.readFileSync(path.join(root,'studio-version.json'),'utf8'),'old');
  assert.equal(fs.readFileSync(path.join(root,'config.json'),'utf8'),'private');
 }finally{fs.rmSync(root,{recursive:true,force:true})}
});
