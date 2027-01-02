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


test('release defaults stay single window, advanced Euler text mode exposes all four choices',()=>{
  const {$,ui,sync}=studio(['w4']);
  const plain=sync('w4');
  assert.equal(plain.windowMode,'off');
  assert.equal($('windowFrames').value,'49');
  assert.equal($('windowOverlap').value,'0');
  assert.equal(plain.windowJoin,undefined);
  assert.ok($('joinBox').hidden&&$('windowJoin').disabled);
  $('windowMode').value='auto';
  assert.equal(sync().windowJoin,'joint');
  assert.ok(!$('joinBox').hidden&&!$('windowJoin').disabled);
  for(const key of ['joint','warm','pin','legacy']){
    $('windowJoin').value=key;
    const req=sync();
    assert.equal(req.windowJoin,key);
    assert.equal(normalize(req).windowJoin,key==='legacy'?undefined:key);
    assert.ok($('joinHint').textContent);
  }
  $('sampler').value='unipc';
  assert.equal(sync().windowJoin,undefined);
  assert.ok($('joinBox').hidden&&$('windowJoin').disabled);
  $('sampler').value='euler';
  $('windowJoin').value='joint';
  for(const m of ['r2v','i2v']){
    vm.runInContext("mode='"+m+"'",ui);
    assert.equal(sync().windowJoin,undefined);
    assert.ok($('joinBox').hidden&&$('windowJoin').disabled);
  }
});
test('short clip can return to the manual frame count without changing overlap',()=>{
  const {$,ui,sync}=studio(['w4']);
  sync('w4');
  $('seconds').value='10';$('fps').value='25';
  $('windowMode').value='manual';$('windowFrames').value='145';$('windowOverlap').value='40';
  ui.fitWindowToDuration();
  assert.equal(sync().windowMode,'manual');
  $('fps').value='12.5';
  ui.fitWindowToDuration();
  assert.equal(sync().windowMode,'auto');
  assert.ok($('windowHint').textContent.includes('整段视频'));
  $('fps').value='25';
  ui.fitWindowToDuration();
  const p=normalize(sync());
  assert.deepEqual([p.windowMode,p.windowFrames,p.windowOverlap],['manual',145,40]);
});
function load(language){
  const context=vm.createContext({document:{readyState:'loading',addEventListener(){}},
    localStorage:{getItem(){return language}}});
  for(const name of ['language','en-service','en-magi','en-page'])
    vm.runInContext(read(name+'.js'),context,{filename:name+'.js',timeout:2000});
  return context.studioLexicon;
}

test('new log templates and combined hints are available in English',()=>{
  const en=load('en');
  const {$,sync}=studio(['w4']);
  $('windowMode').value='auto';
  for(const key of ['joint','warm','pin','legacy']){
    $('windowJoin').value=key;sync('w4');
    assert.doesNotMatch(en.t($('joinHint').textContent),/[\u4e00-\u9fff]/);
  }
  for(const s of ['自动分窗 · 173 帧调整为 145 帧 · 重叠设置 40 帧 · 2 窗','时间提示词 · 3 段动作分配至 2 窗','分窗衔接 · 先固定再联合'])
    assert.doesNotMatch(en.t(s),/[\u4e00-\u9fff]/);
});
