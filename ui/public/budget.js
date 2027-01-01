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
      if(p.audioRef)extra+=64;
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
    const reserveMiB=Math.min(cap,base+Math.min(spare,extra));
    const vram=Math.floor(Math.max(0,free-reserveMiB)/1024);
    const result={vram,reserveMiB};
    if(vram<1)result.autoIssue='目标预留 '+reserveMiB+' MiB 后可用显存不足 1 GiB，请先释放显存。';
    return result;
  }
  scope.magiBudgetPlan=magiBudgetPlan;
})(globalThis);
