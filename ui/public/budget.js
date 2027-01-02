// Identical calculation in Studio and Node. This is a headroom target, not
// a prediction of model size. Exact layer and codec shapes are measured later.
(function(scope){
  'use strict';
  // Resolution choices are pixel budgets. The original three columns also
  // define the order of existing Refiner sizes in the Studio status response.
  const aspects=Object.freeze(['16:9','9:16','1:1','3:4','4:3','21:9']);
  const dimensions={
    '360p':[[640,352], [352,640], [480,480], [432,576], [576,432], [784,336]],
    '480p':[[848,480], [480,848], [640,640], [576,768], [768,576], [1008,432]],
    '540p':[[896,512], [512,896], [720,720], [624,832], [832,624], [1120,480]],
    '720p':[[1280,720],[720,1280],[960,960], [816,1088],[1088,816],[1456,624]]
  };
  for(const row of Object.values(dimensions)){
    row.forEach(Object.freeze);
    Object.freeze(row);
  }
  Object.freeze(dimensions);
  const size=(res,aspect)=>Object.hasOwn(dimensions,res)?dimensions[res][aspects.indexOf(aspect)]:undefined;
  scope.magiGeometry=Object.freeze({aspects,dimensions,size});
  const up=n=>Math.ceil(n/64)*64;
  // Fixed presets are a total target, including preview. The renderer
  // still enforces its own device floor and rechecks real workspace allocations.
  const fixed=Object.freeze({conservative:3072,balanced:2048,aggressive:1536});
  function fixedMiB(p){
    if(p.secondStep||p.engine==='fitq'||(p.vram!==undefined&&p.vram!=='auto'))return 0;
    const mode=p.reserveMode;
    if(mode===undefined||mode==='auto')return 0;
    if(typeof mode!=='string')return null;
    if(Object.hasOwn(fixed,mode))return fixed[mode];
    if(mode!=='custom')return null;
    let n=p.customReserveMiB;
    if(typeof n==='string'&&/^\d{4}$/.test(n))n=Number(n);
    return Number.isSafeInteger(n)&&n>=1280&&n<=4096?n:null;
  }
  const invalid='自定义显存预留须为 1280 至 4096 MiB 的整数。';
  scope.magiReserve=Object.freeze({fixedMiB,invalid});
  function magiBudgetPlan(gpu={},p={}){
    const free=Number.isFinite(gpu.freeMB)?Math.max(0,gpu.freeMB):0;
    const total=Number.isFinite(gpu.totalMB)&&gpu.totalMB>0?gpu.totalMB:free;
    const desktop=Math.min(2048,Math.max(768,up(total/16)));
    const preview=p.secondStep?0:(p.previewStep>0||p.animatedPreview?512:0);
    const [w,h]=size(p.res,p.aspect??'16:9')||[0,0];
    const area=p.width>0&&p.height>0?p.width*p.height:w*h;
    const frames=Math.round((Number(p.seconds)||0)*(p.secondStep?25:Number(p.fps)||0));
    const pixels=area*frames;
    // A normal 5 s, 540p, 12.5 fps job fits the base allowance. Larger jobs
    // reserve driver slack in 64 MiB steps. The refiner already slices frames.
    const unit=(p.secondStep?96:32)*1024*1024;
    let extra=Math.min(1024,Math.max(0,Math.ceil((pixels-unit)/(unit/2)))*64);
    if(!p.secondStep){
      const images=p.refs?.filter?.(r=>r.kind==='image').length??Number(p.images??0);
      const videos=p.refs?.filter?.(r=>r.kind==='video').length??Number(p.videos??0);
      extra+=64*Math.min(50,Math.max(0,images))+(videos?320:0);
      if(p.mode==='i2v')extra+=p.hasLastFrame||p.lastFrame||p.lastFrameDrop?128:64;
      if(p.audioRef)extra+=64*(1+(p.extraAudioRefs?.length??p.extraAudioCount??0));
      if(p.lora)extra+=128;
      if(pixels>unit){
        if(p.audio)extra+=64;
        if(p.spark&&Number(p.topk??0.25)<1)extra+=p.sparkMode==='grouped'?128:64;
        if(/^i8$|int8/i.test(p.model))extra+=128;
      }
    }else if(pixels>unit){
      extra+=/int8|i8/i.test(p.model)?128:64;
    }
    // Never let optional headroom starve an otherwise viable short render.
    const base=desktop+preview;
    const cap=Math.min(4096,Math.max(base,Math.floor(total/5/64)*64));
    const spare=Math.max(0,Math.floor((free-base-1024)/64)*64);
    const choice=fixedMiB(p);
    if(choice===null)return {vram:0,reserveMiB:0,autoIssue:invalid};
    const reserveMiB=choice||Math.min(cap,base+Math.min(spare,extra));
    const vram=Math.floor(Math.max(0,free-reserveMiB)/1024);
    const result={vram,reserveMiB};
    if(vram<1)result.autoIssue='目标预留 '+reserveMiB+' MiB 后可用显存不足 1 GiB，请先释放显存。';
    return result;
  }
  scope.magiBudgetPlan=magiBudgetPlan;
})(globalThis);

// Shared with the preflight worker. Only reference dimensions, durations and
// text lengths are needed for the estimate. No prompt text leaves the editor.
(function(scope){
'use strict';
// Bounds are always given in long-edge, short-edge order.
const presets={
  '2048': {long:2048,short:2048,count:4},
  '1080p':{long:1920,short:1080,count:8},
  '1024': {long:1024,short:1024,count:16}
};
const refResizeLimits=Object.freeze(Object.fromEntries(Object.entries(presets).map(([id,p])=>[id,p.count])));
function validateRefResize(id,mode,refs){
  if(id===undefined)return;
  if(mode!=='r2v'||typeof id!=='string'||!Object.hasOwn(presets,id))
    throw Error('请选择有效的参考图缩放档位。');
  const limit=presets[id].count;
  if(refs.filter(r=>r.kind==='image').length>limit)
    throw Error('当前缩放档位最多允许 '+limit+' 张图片。请切换档位、关闭缩放或移除多余图片。');
}

// Qwen3.5 merges 2x2 patches of 16x16 pixels. Round ties to even for a
// conservative estimate. Leave room for the reference header and tags.
// Account for the video grid before distributing the remaining space.
function grid(w,h){
  if(even(w/32)*even(h/32)>16384){
    const beta=Math.sqrt(w*h/16777216);
    return Math.max(1,Math.floor(w/beta/32))*Math.max(1,Math.floor(h/beta/32));
  }
  const x=Math.max(1,even(w/32)),y=Math.max(1,even(h/32));
  if(x*y>=64)return x*y;
  const scale=Math.sqrt(65536/(w*h));
  return Math.ceil(w*scale/32)*Math.ceil(h*scale/32);
}
function imagePlan(id,sizes,video=0){
  const preset=presets[id];
  if(!Object.hasOwn(presets,id)||sizes.length>preset.count)throw Error('请选择有效的参考图缩放档位。');
  for(const {width:w,height:h} of sizes)
    if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<1||h<1)
      throw Error('无法读取参考图片尺寸，请检查图片文件。');
  for(let edge=preset.long;edge>=256;edge-=32){
    const short=edge*preset.short/preset.long;
    const targets=sizes.map(({width:w,height:h})=>{
      const ratio=Math.min(1,edge/Math.max(w,h),short/Math.min(w,h));
      const width=Math.max(1,Math.round(w*ratio)),height=Math.max(1,Math.round(h*ratio));
      return {width,height,resize:width!==w||height!==h,tokens:grid(width,height)};
    });
    const tokens=targets.reduce((sum,t)=>sum+t.tokens,0);
    if(tokens+video<=16000)return {targets,tokens,adjusted:edge<preset.long};
  }
  throw Error('参考素材超出缩放范围，请减少图片或缩短参考视频。');
}


function even(x){
  const n=Math.floor(x);
  return x-n===0.5?n+n%2:Math.round(x);
}
function videoEstimate({width:w,height:h,duration:d}){
  const s=Math.min(d,30),n=Math.max(2,Math.ceil(s*2)),pairs=Math.max(1,Math.ceil(Math.round(s*2)/2));
  const ratio=Math.max(1,32/w,32/h);
  w=Math.floor(w*ratio);h=Math.floor(h*ratio);
  let x=Math.max(1,even(w/32)),y=Math.max(1,even(h/32));
  const pixels=2*even(n/2)*x*y*1024;
  if(pixels>25165824||pixels<4096){
    const f=pixels>25165824?Math.floor:Math.ceil;
    const scale=Math.sqrt((pixels>25165824?25165824:4096)/(n*w*h));
    x=Math.max(1,f(w*scale/32));y=Math.max(1,f(h*scale/32));
  }
  return pairs*(x*y+9)+10;
}
function textEstimate(prompt){
  // Lightweight local heuristic for the editor. Punctuation and non-Latin
  // characters usually take more tokens than a run of Latin letters.
  return Math.ceil((prompt.match(/[A-Za-z0-9_]+|[^\s]/gu)||[]).reduce((n,t)=>
    n+(/^\w/.test(t)?Math.ceil(t.length/4):1),0));
}
function estimate(pictures,video,audios,id,prompt){
  const v=video?videoEstimate(video):0;
  const plan=id?imagePlan(id,pictures,v):null;
  const images=plan?.tokens??pictures.reduce((n,r)=>n+grid(r.width,r.height),0);
  const header=(pictures.length||video)?59+12*pictures.length:0;
  const vision=images+v+header;
  // The engine appends audio labels and user text after checking the last
  // vision span. Estimate them separately, never add PCM samples as text.
  const text=textEstimate(prompt);
  return {vision,images,video:v,header,text,audio:audios*13,adjusted:!!plan?.adjusted};
}
function audioIssue(durations,advanced=true){
  if(durations.length>(advanced?10:1))return advanced?'最多可添加 10 段参考音频。':'兼容引擎只支持 1 段参考音频。';
  if(durations.some(d=>d!=null&&(!Number.isFinite(d)||d<=0||d>30.1||(advanced&&d<1.9))))
    return advanced?'每段参考音频需为 2–30 秒。':'参考音频最长 30 秒。';
  if(durations.reduce((a,b)=>a+(b||0),0)>60+durations.length*0.1)return '参考音频总时长不能超过 60 秒。';
  return '';
}
scope.magiReference=Object.freeze({refResizeLimits,validateRefResize,imagePlan,estimate,videoEstimate,audioIssue,textEstimate});
})(globalThis);

