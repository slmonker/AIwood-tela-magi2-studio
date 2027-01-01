import {edition} from '../ui/edition.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {modelLabels,modelRoles} from '../ui/quant.mjs';
import {normalize} from '../ui/magi.mjs';
import {upstreamInfo} from '../ui/upstream.mjs';
import {beginProgress,progressEvent} from '../ui/progress.mjs';

const read=name=>fs.readFileSync(new URL('../ui/public/'+name,import.meta.url),'utf8');
const html=read('index.html'),script=read('magi.js');
const noop=()=>{};

// Feed the form's actual defaults and capability metadata through the real
// browser controls and backend validator. No network, timers or renderer.
function studio(roles=modelRoles,overrides={}){
  const fields=new Map();
  const $=id=>fields.get(id);
  class Option{
    constructor(text,value=text,defaultSelected=false,selected=false){
      Object.assign(this,{text:String(text),value:String(value),selected,defaultSelected});
    }
  }
  for(const [,tag,attrs,id] of html.matchAll(/<([\w-]+)\b([^>]*?\bid="([^"]+)"[^>]*)>/g)){
    fields.set(id,{id,style:{},dataset:{},children:[],classList:{toggle:noop,add:noop,remove:noop},
      addEventListener:noop,setAttribute:noop,removeAttribute:noop,hidden:/\bhidden\b/.test(attrs),
      disabled:/\bdisabled\b/.test(attrs),checked:/\bchecked\b/.test(attrs),
      type:attrs.match(/\btype="([^"]+)"/)?.[1]||'',value:attrs.match(/\bvalue="([^"]*)"/)?.[1]||'',
      replaceChildren(...items){
        this.children=items;
        if(tag==='select'){
          this.options=items;
          this.value=(items.find(o=>o.selected)||items[0])?.value||'';
        }
      }});
  }
  for(const [,id,inner] of html.matchAll(/<select\b[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)){
    const options=[];
    for(const [,attrs,text] of inner.matchAll(/<option\b([^>]*)>([^<]*)<\/option>/g)){
      const chosen=/\bselected\b/.test(attrs);
      options.push(new Option(text,attrs.match(/\bvalue="([^"]*)"/)?.[1],chosen,chosen));
    }
    $(id).replaceChildren(...options);
  }
  const state={pathsVersion:1,modelLabels,sparkVersion:1,previewVersion:1,loraVersion:1,
    models:Object.fromEntries(roles.map(r=>[r,{ok:true}])),
    dualDisk:Object.fromEntries(roles.map(r=>[r,{ready:true}])),
    fitq:{version:1,ready:true},upstream:upstreamInfo(true),maxSeconds:30,...overrides};
  const ui=vm.createContext({state,document:{getElementById:$,addEventListener:noop},
    modelLibrary:{bind:noop},addEventListener:noop,setInterval:noop,Blob,Option,fetch:()=>new Promise(noop)});
  ui.window=ui;
  vm.runInContext(read('budget.js'),ui,{timeout:1500});
  vm.runInContext(script+'\ncurrent=state;',ui,{timeout:1500});
  $('prompt').value='远处的海浪';
  function sync(role){
    if(role)$('model').value=role;
    ui.refreshModels(state);
    ui.syncEngine(state);
    ui.syncPreview(state);
    ui.refreshDuration(state);
    ui.refreshSpark(state);
    return ui.values();
  }
  sync();
  return {$,ui,state,sync};
}

test('window labels follow local steps, overall bar stays monotone and waits for final output',()=>{
  const {$,ui}=studio();
  const job={engine:'upstream',state:'running',benchmark:{window:'auto'},start:Date.now(),stage:''};
  beginProgress(job,16);
  progressEvent(job,'@TELA_PROGRESS sample 0 16 0 40');
  ui.showProgress(job);
  assert.equal($('stepDetail').textContent,'等待首层提交');
  let previous=0;
  for(let unit=0;unit<32;unit++){
    const win=Math.floor(unit/16)+1,step=unit%16+1;
    for(let layer=1;layer<=40;layer++){
      progressEvent(job,['@TELA_WINDOW','seq',win,2,step,16,unit,layer,40].join(' '));
      ui.showProgress(job);
      assert.equal($('stepDetail').textContent,'窗口 '+win+' / 2 · 第 '+step+' / 16 步 · 已提交 '+layer+' / 40 层');
      const percent=parseFloat($('percent').textContent);
      assert.ok(percent>=previous&&percent>0&&percent<100);
      const width=parseFloat($('taskFill').style.width)+parseFloat($('taskLayer').style.width);
      assert.ok(Math.abs(width-Math.min(99.9,100*(40*unit+layer)/1280))<0.0001);
      previous=percent;
    }
    if(unit%2){
      progressEvent(job,'@TELA_PROGRESS step '+(unit+1)/2+' 16 0 40');
      ui.showProgress(job);
      assert.ok(parseFloat($('percent').textContent)>=previous);
    }
  }
  progressEvent(job,'@TELA_PROGRESS decode 0 0 0 0');
  ui.showProgress(job);
  assert.ok($('percent').hidden);
  job.state='done';
  ui.showProgress(job);
  assert.equal($('percent').textContent,'100%');
});

test('one model picker handles all 16 formats including FITQ, preserving dual disk and sampler defaults',()=>{
  assert.doesNotMatch(html,/\bid="(?:engine|engineBox)"|切换引擎|GitHub 新版/);
  assert.doesNotMatch(script,/\$\(['"]engine['"]\)|切换到「GitHub 新版」/);
  const {$,state,sync}=studio();
  assert.equal($('sparkMode').value,'auto');
  assert.equal($('model').options.length,16);
  for(const role of modelRoles){
    const req=sync(role),p=normalize(req);
    const native=state.upstream.modelRoles.includes(role),fitq=role==='fitq135';
    assert.equal(req.model,role);
    assert.equal(req.dualDisk,true,role);
    assert.equal(p.engine,native?'upstream':fitq?'fitq':undefined,role);
    assert.equal($('upstreamOptions').hidden,!native,role);
    assert.equal($('fitqOptions').hidden,!fitq,role);
    assert.equal($('imageMode').disabled,fitq,role);
    assert.equal(p.spark,!fitq,role);
    if(!native&&!fitq)assert.equal(p.sparkMode,'grouped',role);
  }
});

test('switching models restores ordinary controls and keeps advanced options off unsupported requests',()=>{
  const {$,sync,ui}=studio();
  $('stepCache').value='taylor';
  assert.equal(normalize(sync('w4')).stepCache,'taylor');
  $('resumeEnabled').checked=true;
  let p=normalize(sync());
  assert.equal(p.resumeEnabled,true);
  assert.equal(p.stepCache,'off');
  $('resumeEnabled').checked=false;
  assert.equal(normalize(sync()).stepCache,'taylor');
  $('windowMode').value='auto';
  sync();
  assert.equal($('seconds').options.length,120);
  $('seconds').value='75';
  p=normalize(sync());
  assert.equal(p.windowMode,'auto');
  assert.equal(p.seconds,75);
  assert.equal(p.stepCache,'off');
  assert.equal($('previewOption').hidden,false);
  assert.equal($('animatedPreview').disabled,false);
  $('animatedPreview').checked=true;
  $('previewStep').value='2';
  assert.equal(normalize(ui.values()).previewStep,2);
  assert.equal($('singleOptions').hidden,true);
  for(const role of ['fitq135','qmix']){
    const req=sync(role);
    assert.equal(req.windowMode,undefined);
    assert.equal(req.resumeId,undefined);
    assert.equal(req.stepCache,undefined);
    assert.ok(normalize(req).seconds<=30);
  }
  $('windowMode').value='off';
  assert.equal(normalize(sync('i8')).engine,'upstream');
  assert.equal($('previewOption').hidden,false);
  assert.equal($('singleOptions').hidden,false);
  assert.equal($('spark').checked,true);
});

test('explicit Spark layouts and default automatic routing both produce valid requests',()=>{
  const {$,sync}=studio();
  for(const value of ['grouped','classic']){
    $('sparkMode').value=value;
    const p=normalize(sync('w4'));
    assert.equal(p.engine,undefined);
    assert.equal(p.sparkMode,value);
    assert.equal(p.spark,true);
  }
  $('sparkMode').value='auto';
  assert.equal(normalize(sync('w4')).engine,'upstream');
  $('sampler').value='unipc';
  assert.equal(normalize(sync()).sampler,'unipc');
  assert.equal($('resumeToggle').hidden,true);
});

test('advanced features temporarily request automatic Spark and restore the explicit layout',()=>{
  const path='D:\\models\\expert.safetensors';
  const {$,sync}=studio(['w4'],{loras:[{path,upstreamOnly:true}]});
  $('sparkMode').value='classic';
  $('loraStrength').value='1';
  assert.equal(normalize(sync()).sparkMode,'classic');
  assert.equal($('upstreamOptions').hidden,false);
  for(const [id,key,value] of [['windowMode','value','auto'],['sampler','value','unipc'],
    ['stepCache','value','taylor'],['resumeEnabled','checked',true],['lora','value',path]]){
    const original=$(id)[key];
    $(id)[key]=value;
    const p=normalize(sync());
    assert.equal(p.engine,'upstream',id);
    assert.equal(p[id],value,id);
    assert.equal($('sparkMode').value,'auto',id);
    assert.equal($('sparkMode').disabled,true,id);
    $(id)[key]=original;
    const ordinary=normalize(sync());
    assert.equal(ordinary.engine,undefined,id);
    assert.equal(ordinary.sparkMode,'classic',id);
    assert.equal($('sparkMode').disabled,false,id);
  }
});

test('manual Spark keeps its full-attention option, even after default startup and switching models',()=>{
  const {$,sync}=studio();
  const full=$('topk').options.find(o=>o.value==='1');
  assert.ok(full.hidden&&full.disabled);
  $('sparkMode').value='grouped';
  sync();
  assert.ok(!full.hidden&&!full.disabled);
  $('topk').value='1';
  assert.equal(normalize(sync()).topk,1);
  $('stepCache').value='taylor';
  assert.notEqual(normalize(sync()).topk,1);
  $('stepCache').value='off';
  assert.equal(normalize(sync()).topk,1);
  $('sparkMode').value='auto';
  sync();
  assert.equal(normalize(sync('qtip2')).topk,1);
  assert.ok(!full.hidden&&!full.disabled);
});

test('missing advanced components still allow valid ordinary renders',()=>{
  const {$,sync}=studio(['w4'],{upstream:upstreamInfo(false)});
  const p=normalize(sync());
  assert.equal(p.engine,undefined);
  assert.equal(p.sparkMode,'grouped');
  assert.equal($('upstreamOptions').hidden,true);
  assert.ok($('modelHint').textContent);
});

test('selecting FITQ temporarily changes the creation mode and then restores it',()=>{
  const {ui,sync}=studio(['w4','fitq135'],{r2vVersion:1});
  for(const mode of ['i2v','r2v']){
    ui.selectMode(mode);
    assert.equal(sync('w4').mode,mode);
    const p=normalize(sync('fitq135'));
    assert.equal(p.engine,'fitq');
    assert.equal(p.mode,'t2v');
    assert.equal(sync('w4').mode,mode);
  }
});

test('switching back restores a long duration unless a different duration was chosen',()=>{
  const {$,sync}=studio();
  $('windowMode').value='auto';
  sync('w4');
  $('seconds').value='75';
  assert.equal(normalize(sync()).seconds,75);
  assert.equal(normalize(sync('qtip2')).seconds,30);
  assert.equal(normalize(sync('w4')).seconds,75);
  sync('fitq135');
  $('seconds').value='10';
  assert.equal(normalize(sync()).seconds,10);
  assert.equal(normalize(sync('w4')).seconds,10);
});

test('a single installed model can be used on first load without selecting an engine',()=>{
  for(const [role,expected] of [['fitq135','fitq'],['gguf','upstream'],['qtip2',undefined]]){
    const {$,sync}=studio([role]);
    const p=normalize(sync());
    assert.equal($('model').value,role);
    assert.equal(p.engine,expected);
  }
});

test('model changes preserve selected LoRA and flag split/merge layers only on incompatible paths',()=>{
  const {$,sync,state,ui}=studio(modelRoles,{loras:[{path:'extra',steps:6,upstreamOnly:true},{path:'normal'}]});
  $('lora').value='extra';$('loraStrength').value='1';
  for(const role of ['qtip2','w4','fitq135','i8']){
    sync(role);
    const issue=ui.refreshLora(state);
    assert.equal($('lora').value,'extra');
    assert.doesNotMatch($('lora').options[1].text,/GitHub 新版/);
    if(state.upstream.modelRoles.includes(role))assert.equal(issue,'');
    else assert.match(issue,/专家层|分流|合并/);
  }
  sync('qtip2');$('lora').value='normal';
  assert.equal(ui.refreshLora(state),'');
});

test('SM75 browser routes both available models through the single engine at safe first-run settings',()=>{
  const {$,ui,state,sync}=studio(edition.roles,{edition,native:true,checker:true,endFrameVersion:1,maxReferenceImages:50,
    rtx:{version:0,ready:false},vovr:{version:0,ready:false},refinerVersion:0,refiner:null});
  for(const role of edition.roles){
    $('sparkMode').value='classic';$('spark').checked=true;
    const req=sync(role);
    assert.equal(req.engine,'upstream');
    assert.equal(req.model,role);
    assert.equal(req.res,'360p');
    assert.equal(Number(req.seconds),1);
    assert.equal(Number(req.fps),12.5);
    assert.equal(req.vram,'auto');assert.equal(req.ram,'auto');
    assert.equal(req.audio,false);assert.equal(req.refiner,false);
    assert.equal(ui.imageLimit(state),50);
    assert.equal(ui.upstreamIssue(state,req),'');
    assert.equal($('sparkModeField').hidden,true);
    ui.refreshPostProcessing();
    assert.equal($('rtxBox').hidden,true);
    assert.equal($('vovrBox').hidden,true);
  }
  const req=sync('w4');
  assert.match(ui.upstreamIssue({...state,native:false},req),/tela-next/);
});
