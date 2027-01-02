import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {modelLabels,modelRoles} from '../ui/quant.mjs';
import {normalize,createStudio,renderEnv,refinerEnv,prefetchSummary} from '../ui/magi.mjs';
import {upstreamInfo} from '../ui/upstream.mjs';
import {setImmediate as tick} from 'node:timers/promises';
import {PassThrough} from 'node:stream';
import {EventEmitter} from 'node:events';
import {syncBuiltinESMExports} from 'node:module';
import childProcess,{spawn} from 'node:child_process';
import os from 'node:os';
import path from 'node:path';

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


function load(language){
  const context=vm.createContext({document:{readyState:'loading',addEventListener(){}},
    localStorage:{getItem(){return language}}});
  for(const name of ['language','en-service','en-magi','en-page'])
    vm.runInContext(read(name+'.js'),context,{filename:name+'.js',timeout:2000});
  return context.studioLexicon;
}


const envKey='TELA_MAGI2_PREFETCH_SLOTS';
const choices=['auto',2,4,6,8];
const sample={engine:'upstream',model:'i8',mode:'t2v',res:'480p',aspect:'16:9',prompt:'海浪',steps:6,
  seed:7,seconds:2,fps:25,vram:12,ram:32};
const plan='[magi2.readahead] requested=auto reserved_slots=8 pin_budget_mib=32768 slot_bytes=720404480 disk_pieces=51';
const buffers='[lab.buffers] disk_slots=2 disk_pinned=1 disk_pin_bytes=1440808960 staging_slots=4 gpu_slots=6';

test('disk read-ahead defaults to auto, validates manual limits and never inherits Windows environment overrides',()=>{
  const env={[envKey]:'8',[envKey.toLowerCase()]:'4',Tela_Magi2_Prefetch_Slots:'6'};
  assert.equal(normalize(sample).prefetchSlots,'auto');
  assert.equal(renderEnv(env,{},0,'upstream')[envKey],'auto');
  for(const choice of [...choices,'2','4','6','8']){
    const p=normalize({...sample,prefetchSlots:choice});
    const child=renderEnv(env,{},0,p.engine,4096,p.prefetchSlots);
    assert.deepEqual(Object.keys(child).filter(k=>k.toUpperCase()===envKey),[envKey]);
    assert.equal(child[envKey],String(choice));
    assert.equal(child.TELA_STUDIO_MOE_CHUNK_ROWS,'4096');
  }
  for(const val of [null,0,1,3,5,7,9,2.1,'AUTO','2.0',' 6','8\n','',true,[],[2],{}]){
    assert.throws(()=>normalize({...sample,prefetchSlots:val}),/磁盘预读/);
    assert.throws(()=>renderEnv(env,{},0,'upstream',0,val),/磁盘预读/);
  }
  for(const engine of ['fitq','compat',undefined])
    assert.throws(()=>normalize({...sample,engine,prefetchSlots:8}),/不支持手动磁盘预读/);
  for(const child of [renderEnv(env,{}),refinerEnv(env,{vram:12}),refinerEnv(env,{},true)])
    assert.ok(!Object.keys(child).some(k=>k.toUpperCase()===envKey));
});

test('read-ahead selection survives draft restore, hides on old engines and locks while busy',()=>{
  const {$,state,ui,sync}=studio(['w4'],{prefetchVersion:1});
  assert.equal(sync('w4').prefetchSlots,'auto');
  assert.deepEqual($('prefetchSlots').options.map(o=>o.value),choices.map(String));
  assert.ok(!$('prefetchField').hidden&&!$('prefetchSlots').disabled);
  for(const value of choices){
    $('prefetchSlots').value=String(value);
    const draft=ui.captureWorkspace(noop);
    assert.equal(draft.fields.prefetchSlots,String(value));
    delete draft.historyLimit;
    $('prefetchSlots').value=value===2?'8':'2';
    ui.applyWorkspace(draft,noop);
    assert.equal(normalize(sync()).prefetchSlots,value);
  }
  state.job={state:'running'};sync();
  assert.ok($('prefetchSlots').disabled);
  delete state.job;state.prefetchVersion=0;
  assert.equal(sync().prefetchSlots,undefined);
  assert.ok($('prefetchField').hidden&&$('prefetchSlots').disabled);
  state.prefetchVersion=1;$('spark').checked=true;$('sparkMode').value='classic';
  assert.equal(sync().prefetchSlots,undefined);
  $('sparkMode').value='auto';assert.equal(sync().prefetchSlots,8);
});

test('disk reservations, live pinned slots and a pageable fallback have distinct reports',()=>{
  const j={},en=load('en');
  assert.match(prefetchSummary(plan,j),/计划预留 8 个/);
  assert.equal(j.effectivePrefetchSlots,undefined);
  assert.match(prefetchSummary(buffers,j),/实际 2 个 · 锁页系统内存 1374 MiB/);
  assert.equal(j.effectivePrefetchSlots,2);
  assert.equal(prefetchSummary(buffers,j),'');
  assert.equal(prefetchSummary(buffers.replace('disk_slots=2','disk_slots=100'),j),'');
  assert.equal(j.effectivePrefetchSlots,2);
  assert.doesNotMatch(en.t(j.prefetchPlan+'\n'+j.prefetchReport),/[\u4e00-\u9fff]/);
  assert.match(en.t(prefetchSummary('[lab.buffers] disk_slots=3 disk_pinned=0 disk_pin_bytes=0',j)),/Pageable RAM/);
  assert.match(en.t(prefetchSummary('[lab.buffers] disk_slots=0 disk_pinned=0 disk_pin_bytes=0',j)),/No active buffers/);
});

test('automatic joint sampling explains grouping and leaves prompt text intact for the final window plan',()=>{
  const {$,sync}=studio(['w4']),en=load('en');
  $('windowJoin').value='joint';$('windowMode').value='auto';
  for(const prompt of ['路边。','他停下脚步。她说：“别走。等等！”\n两人回头。','甲 || 乙',
    '{"dynamic_layer":{"timeline_segments":[{"start":0,"end":1},{"start":1,"end":3}]}}',
    '0—3秒\n升起。\n3—5秒：落下。']){
    $('prompt').value=prompt;
    const p=normalize(sync('w4'));
    assert.equal(p.prompt,prompt);assert.equal($('prompt').value,prompt);
  }
  assert.match($('joinHint').textContent,/无需点「一键分段」/);
  assert.match(en.t($('joinHint').textContent),/Quoted dialogue stays intact/);
  for(const [mode,join] of [['manual','joint'],['auto','warm'],['auto','pin'],['auto','legacy'],['off','joint']]){
    $('windowMode').value=mode;$('windowJoin').value=join;sync();
    assert.doesNotMatch($('joinHint').textContent,/无需点「一键分段」/);
    assert.doesNotMatch(en.t($('joinHint').textContent),/[\u4e00-\u9fff]/);
  }
});
test('mock render reports window assignments without exposing prompt text or confusing the GPU and disk slots',async t=>{
  const {ui}=studio(['w4']),en=load('en');
  // This test runs in its own node:test worker. All models, output files,
  // the queue and child processes below are in-memory fixtures.
  const root=path.join(path.parse(process.cwd()).root,'virtual-studio-test');
  const join=(...p)=>path.join(root,...p),bin=join('bin');
  const children=[],logs=[],files=new Map();
  function header(name,entries){
    const map=Object.fromEntries(Object.entries(entries).map(([k,shape])=>[k,{shape,dtype:'I8',data_offsets:[0,1]}]));
    const stem='block.layers.0.attention.linear_qkv';
    if(map[stem+'.weight'])map.__metadata__={_quantization_metadata:JSON.stringify({layers:{[stem]:{format:'int8_tensorwise',convrot_groupsize:256}}})};
    const json=Buffer.from(JSON.stringify(map)),data=Buffer.alloc(json.length+9);
    data.writeBigUInt64LE(BigInt(json.length));json.copy(data,8);
    files.set(join(name),data);
  }
  const selected={i8:'main.safetensors',encoder:'text.safetensors',tokenizer:'tokenizer.json',turbo:'turbo.safetensors'};
  header(selected.i8,{'block.layers.0.mhc_attn.proj.weight':[1],'block.layers.0.attention.sinks':[1],
    'pre_adapter.video_embedder.weight':[1],'post_adapter.final_linear_audio.weight':[1],
    'block.layers.0.attention.linear_qkv.weight':[30720,6144],'block.layers.0.attention.linear_qkv.weight_scale':[1]});
  header(selected.encoder,{'embed_tokens.weight':[1],'layers.0.input_layernorm.weight':[5120],
    'layers.0.linear_attn.A_log':[1],'layers.63.input_layernorm.weight':[5120]});
  header(selected.turbo,{'decoder.conv_in.conv.weight':[1,48],'decoder.conv_out.conv.weight':[12],
    'decoder.conv_in.conv.bias':[1],'decoder.conv_out.conv.bias':[1]});
  files.set(join('paths.local.json'),Buffer.from(JSON.stringify({selected})));
  files.set(join(selected.tokenizer),Buffer.from('{}'));
  for(const name of ['tela.exe','tela-next.exe','tela-check.exe','ffmpeg.exe','cudart64_12.dll','cublasLt64_12.dll'])
    files.set(join('bin',name),Buffer.alloc(1));
  const folders=new Set([join('cache'),bin]);
  files.set(join('bin','python.exe'),Buffer.alloc(1));
  // Only expected sizes are represented. No model contents or real disks are used.
  files.set(join('models','magi2_refiner_int8_convrot.safetensors'),{length:7010257912});
  files.set(join('models','magi2_refiner_distill_1step_lora.safetensors'),{length:1175492664});
  const mock=(object,method,fn)=>t.mock.method(object,method,fn);
  mock(globalThis,'fetch',async()=>({ok:true,json:async()=>({exec_info:{queue_remaining:0}})}));
  mock(os,'freemem',()=>90*1024**3);
  mock(fs,'existsSync',f=>files.has(f)||folders.has(f));
  const stat=f=>({size:files.get(f)?.length||0,mtimeMs:123,nlink:1,isSymbolicLink:()=>false,isFile:()=>files.has(f),isDirectory:()=>folders.has(f)});
  mock(fs,'statSync',stat);
  mock(fs,'lstatSync',stat);
  mock(fs,'mkdirSync',f=>folders.add(f));
  mock(fs,'rmdirSync',f=>folders.delete(f));
  mock(fs,'renameSync',(a,b)=>{files.set(b,files.get(a));files.delete(a)});
  mock(fs.promises,'unlink',async f=>files.delete(f));
  mock(fs.promises,'rmdir',async f=>folders.delete(f));
  mock(fs.realpathSync,'native',f=>f);
  mock(fs,'readdirSync',dir=>[...folders].filter(f=>path.dirname(f)===dir).map(f=>({name:path.basename(f),isDirectory:()=>true})));
  mock(fs,'readFileSync',f=>files.get(f).toString());
  mock(fs,'openSync',f=>f);
  mock(fs,'readSync',(f,buf,off,len,pos)=>files.get(f).copy(buf,off,pos,pos+len));
  mock(fs,'closeSync',()=>{});
  mock(fs,'writeFileSync',(f,text)=>files.set(f,Buffer.from(text)));
  mock(fs,'unlinkSync',f=>files.delete(f));
  const fakeSpawn=mock(childProcess,'spawn',(exe,args,{env})=>{
    const child=Object.assign(new EventEmitter(),{exe,args,env,stdout:new PassThrough(),stderr:new PassThrough(),
      kill(){this.emit('close',1)}});
    children.push(child);
    return child;
  });
  mock(childProcess,'execFile',()=>assert.fail('no external utilities are needed'));
  syncBuiltinESMExports();
  try{
    assert.equal(spawn,fakeSpawn);
    const selected=join('我的成片','分镜 2');
    const folder=()=>({dir:selected,url:name=>'/files/'+name+'?folder=test'});
    const outputs={view:()=>({path:selected}),target:folder,writable:folder};
    const gpu={available:true,utilization:0,freeMB:30000,computeCap:8.6};
    const studio=createStudio({root,config:{},outputs,gpuStatus:async()=>gpu,
      occupied:()=>false,log:(source,text)=>logs.push(text)});
    const p={...sample,windowMode:'auto',windowJoin:'joint',seconds:25,prompt:'private-prompt'};
    assert.equal((await studio.status()).prefetchVersion,0);
    await assert.rejects(studio.start({...p,prefetchSlots:4},false),/不支持手动磁盘预读/);
    // A tiny in-memory PE image, with a read-ahead marker spanning the scan boundary.
    const pe=Buffer.alloc(145000);
    pe.write('MZ');pe.writeUInt32LE(128,60);pe.write('PE',128);
    pe.writeUInt16LE(1,134);pe.writeUInt16LE(240,148);
    pe.write('.rdata',392);pe.writeUInt32LE(pe.length-4096,408);pe.writeUInt32LE(4096,412);
    pe.write(envKey,4096+128*1024-8);
    files.set(join('bin','tela-next.exe'),pe);
    assert.equal((await studio.status()).prefetchVersion,1);
    const first='window cue-owners mode=timed window=1/2 start_ms=0 end_ms=14280 first=1 last=4';
    const second='window cue-owners mode=timed window=2/2 start_ms=10720 end_ms=25000 first=5 last=9';
    for(const [slots,joinMode] of [['auto','joint'],[2,'joint'],[4,'joint'],[6,'warm'],[8,'legacy']]){
      const job=await studio.start({...p,prefetchSlots:slots,windowJoin:joinMode},false);
      await tick();
      const child=children.at(-1);
      assert.equal(job.state,'running',job.stage);
      assert.equal(child.env[envKey],String(slots));
      assert.equal(child.env.TELA_STUDIO_TIMED_BEATS,joinMode==='legacy'?undefined:'1');
      child.stderr.write(plan.replace('requested=auto','requested='+slots)+'\n'+buffers+'\n');
      assert.equal(job.effectivePrefetchSlots,2);
      child.stderr.write(first+' private-prompt\n'+first.replace('1/2','3/2')+'\n');
      assert.equal(job.cueReports,undefined);
      if(slots==='auto'){
        child.stderr.write('[magi2] window timed-script cues=9 windows=2\n');
        child.stderr.write('[private-prompt] '+first+'\n'+first+'\n'+second+'\n');
        assert.equal(job.timedCues,9);
        assert.deepEqual(job.cueReports,['按时间 · 第 1/2 窗 · 0–14.28 秒 · 第 1–4 段','按时间 · 第 2/2 窗 · 10.72–25 秒 · 第 5–9 段']);
        assert.equal(ui.jobLogText(job).split('按时间').length-1,2);
        for(let i=0;i<70;i++)child.stderr.write('event '+i+'\n');
        assert.equal(job.lines.length,65);
        assert.match(en.t(ui.jobLogText(job)),/Window 2\/2 · 10.72–25 s · Cues 5–9/);
      }else if(slots===2){
        child.stderr.write(first.replace('timed','ordered').replace('last=4','last=1')+'\n');
        child.stderr.write(second.replace('timed','ordered').replace('first=5 last=9','first=0 last=0')+'\n');
        assert.match(en.t(job.cueReports[0]),/Cue 1/);
        assert.match(en.t(job.cueReports[1]),/Continue the previous window/);
      }else if(slots===4){
        child.stderr.write('window cue-owners mode=shared\n');
        assert.match(en.t(job.cueReports[0]),/All windows use the full prompt/);
      }else{
        child.stderr.write(first+'\n');
        assert.equal(job.cueReports,undefined);
      }
      assert(!logs.some(line=>/private-prompt|cue-owners/.test(line)));
      studio.cancel(job.id);
      await tick();
    }
  }finally{
    t.mock.restoreAll();
    syncBuiltinESMExports();
  }
});
