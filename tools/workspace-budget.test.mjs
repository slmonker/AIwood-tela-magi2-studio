import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {memoryDiagnostic} from '../ui/magi.mjs';
import {upstreamInfo} from '../ui/upstream.mjs';
const budget='error: magi2: workspace requires 29.59 GiB VRAM but only 26.12 GiB is usable under --vram-budget 28.00 GiB for window_t=72 (285 frames)';
const english=vm.createContext({document:{readyState:'loading',addEventListener(){}},localStorage:{getItem:()=> 'en'}});
for(const file of ['language','en-service']){
  vm.runInContext(fs.readFileSync(new URL('../ui/public/'+file+'.js',import.meta.url),'utf8'),english);
}
test('v0.6.5 keeps UniPC2 and the separated compatibility renderer',()=>{
  const {release,commit,samplers}=upstreamInfo(true);
  assert.equal(release,'v0.6.5');assert.equal(commit,'3c00e2c');
  assert(samplers.includes('unipc2_logsnr')&&samplers.includes('euler'));
  assert(!memoryDiagnostic(budget,false));
});
test('show the native fit with no allocation retry and no change to requested duration',()=>{
  const note=memoryDiagnostic(budget+'; pass --window-frames 249 or --window-frames auto',true);
  assert.equal(note.priority,2);
  assert.match(note.message,/29\.59.*26\.12.*自动分窗.*249 帧/);
  assert.match(english.studioLexicon.t(note.message),/29\.59.*26\.12.*249 frames/);
});
test('without a supported fit suggest reducing load, never display an invalid frame count',()=>{
  for(const suffix of ['; raise --vram-budget or lower --resolution','; pass --window-frames 17','; pass --window-frames 66']){
    const note=memoryDiagnostic(budget+suffix,true);
    assert.equal(note.priority,2);
    assert.match(note.message,/降低分辨率/);
    assert.match(english.studioLexicon.t(note.message),/Lower the resolution/);
    assert(!note.message.includes('每窗'));
  }
});

// The launch path and the form share one budget policy. Use only simulated GPU readings.
import {normalize as reserveInput, resourcePlan as planFor, renderEnv as envFor} from '../ui/magi.mjs';
const card={available:true,utilization:0,freeMB:30000,totalMB:32607,computeCap:12};
const request={model:'w4',mode:'t2v',engine:'upstream',res:'720p',aspect:'16:9',prompt:'a lake',steps:8,
  seed:42,seconds:10,fps:25,audio:true,spark:true,sparkMode:'grouped',vram:'auto',ram:32};
const headroom='TELA_MAGI2_AUTO_RESERVE_MIB';
test('automatic reserve keeps earlier clients, workload and preview headroom unchanged',()=>{
  const launch=extra=>planFor(card,96,0,reserveInput({...request,...extra})).budgets;
  assert.equal(launch({}).reserveMiB,3008);
  assert.deepEqual(launch({}),launch({reserveMode:'auto',customReserveMiB:1,reserveMiB:1}));
  assert.equal(launch({animatedPreview:true,previewStep:1}).reserveMiB,3520);
});
test('each explicit target includes preview and reaches both native engines and streamed retries',()=>{
  for(const engine of ['upstream','compat']){
    for(const [reserveMode,value] of Object.entries({conservative:3072,balanced:2048,aggressive:1536,custom:1713})){
      const p=reserveInput({...request,engine,reserveMode,customReserveMiB:'1713',animatedPreview:true,previewStep:1});
      const b=planFor(card,96,0,p).budgets;
      assert.equal(b.reserveMiB,value);
      assert.equal(b.vram,engine==='upstream'?'auto':Math.floor((card.freeMB-value)/1024));
      assert.equal(envFor({[headroom]:'123'},b,1,engine)[headroom],String(value));
      assert.equal(envFor({},{...b,streaming:true},1,engine)[headroom],String(value));
      assert.equal(planFor(card,96,0,p,null,true).budgets.reserveMiB,undefined);
    }
  }
});
test('custom reserve is validated before launch, including unknown modes and numeric coercion',()=>{
  for(const raw of [1280,'1280',4096,'4096']){
    const p=reserveInput({...request,reserveMode:'custom',customReserveMiB:raw});
    assert.equal(planFor(card,96,0,p).budgets.reserveMiB,Number(raw));
  }
  for(const raw of [undefined,null,'',1279,4097,1800.5,'1e3',false,{},[1500],'1536MiB'])
    assert.throws(()=>reserveInput({...request,reserveMode:'custom',customReserveMiB:raw}),/1280/);
  for(const mode of ['__proto__','toString','fast',[],1,null])
    assert.throws(()=>reserveInput({...request,reserveMode:mode}),/预留/);
});
test('a fixed reserve never falls back to a smaller target to fit low free VRAM',()=>{
  for(const engine of ['upstream','compat']){
    const p=reserveInput({...request,engine,reserveMode:'balanced'});
    assert.match(planFor({...card,freeMB:3071},96,0,p).reason,/2048/);
    assert.equal(planFor({...card,freeMB:3072},96,0,p).budgets.reserveMiB,2048);
    assert.ok(planFor(card,96,1,p).reason);
  }
});
test('manual budgets, FITQ and independent Refiner plans ignore first-stage reserve settings',()=>{
  const p=reserveInput({...request,vram:12,reserveMode:'custom',customReserveMiB:'1600'});
  assert.equal(p.reserveMode,undefined);
  const b=planFor(card,96,0,p).budgets;
  assert.equal(b.vram,12);
  assert.equal(envFor({[headroom]:'1600'},b)[headroom],undefined);
  for(const special of [{engine:'fitq'},{secondStep:true}]){
    const spec={...request,...special};
    assert.deepEqual(globalThis.magiBudgetPlan(card,spec),globalThis.magiBudgetPlan(card,{...spec,reserveMode:'aggressive'}));
  }
});
