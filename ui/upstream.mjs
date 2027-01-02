// sfumato-ai/tela v0.6.5 with Studio patches. The compatible renderer uses its own flags.
const modelRoles=Object.freeze(['w4','i8','i4c','w3','exl2','exl3','exl4','exlm','fp8','nvfp4','bf16','gguf']);
const samplers=Object.freeze(['euler','res_2s','dpmpp_2m','unipc','unipc2_logsnr']);
const stepCaches=Object.freeze(['off','reuse','tea','taylor','reuse+tea','reuse+taylor']);
const sparkTopk=Object.freeze([0.25,0.3,0.4,0.5]);
const modes=Object.freeze(['t2v','i2v','r2v']);
const singleLimit=30;
// Only the older renderer uses four numbered --r2v-image-N flags.
export const maxReferenceImages=50, compatImageLimit=4, mediaHeaderLimit=512*1024;
export function useExtendedInput(body){
  if(body.engine!==undefined||!modelRoles.includes(body.model))return false;
  if(body.mode==='i2v')return !!(body.lastFrame||body.lastFrameDrop);
  return body.mode==='r2v'&&Array.isArray(body.refs)&&body.refs.filter(r=>r?.kind==='image').length>compatImageLimit;
}
export const imageLimit=body=>body.engine==='upstream'||useExtendedInput(body)?maxReferenceImages:compatImageLimit;
const fail=message=>{throw new Error(message)};
const one=(v,set,message)=>set.includes(v)?v:fail(message);
const whole=v=>typeof v==='string'&&/^\d+$/.test(v)?Number(v):v;

export function upstreamInfo(ready,maxSeconds=120){
  return {version:1,commit:'3c00e2c',release:'v0.6.5',ready:!!ready,reason:ready?'':'高级采样组件不可用，请检查 bin 目录。',
    maxSeconds,maxSingleSeconds:singleLimit,modelRoles,modes,samplers,sparkTopk,stepCache:stepCaches,resume:true};
}

// Wan temporal stride is 4. At 25 fps the last tail frame is not counted
// in the window quantum. A positive explicit whole-clip width forces one
// pass: upstream treats both literal "off" and "auto" as automatic fitting.
export function upstreamWindowSpan(fps,seconds){
  const frames=Math.round(seconds*fps);
  // pipeline.cpp converts --frames through float seconds before schedule.h
  // computes latent_lengths in double. Match snap_frames even at 17 s / 25 s.
  const raw=Math.fround(frames/fps)*fps;
  const snapped=Math.abs(raw-frames)<=1e-6?frames:raw;
  return Math.ceil((snapped-1-(fps===25?1:0))/4)*4+1;
}

export function normalizeUpstream(body,p,maxSeconds=120){
  if(body.engine!=='upstream')fail('引擎与当前采样参数不匹配。');
  one(p.mode,modes,'不支持该生成模式。');
  one(p.model,modelRoles,'此量化格式暂不支持高级采样。');
  one(p.fps,[12.5,25],'仅支持 12.5 或 25 fps。');
  const windowMode=one(body.windowMode??'off',['off','auto','manual'],'无效的分窗方式。');
  const sampler=one(body.sampler??'euler',samplers,'无效的采样器。');
  const stepCache=one(body.stepCache??'off',stepCaches,'无效的采样步缓存。');
  const single=windowMode==='off';
  const limit=single?Math.min(singleLimit,maxSeconds):maxSeconds;
  if(!Number.isInteger(p.seconds)||p.seconds<1||p.seconds>limit)
    fail((single?'单窗':'分窗')+'时长应为 1 到 '+limit+' 秒。');
  let windowFrames=0,windowOverlap=0;
  if(windowMode==='manual'){
    windowFrames=whole(body.windowFrames);
    windowOverlap=whole(body.windowOverlap??0);
    if(!Number.isSafeInteger(windowFrames)||windowFrames<33||windowFrames%4!==1||
       windowFrames>=upstreamWindowSpan(p.fps,p.seconds))
      fail('手动分窗需短于整段画面，每窗至少 33 帧，按 4 帧递增。');
    if(!Number.isSafeInteger(windowOverlap)||windowOverlap<0||windowOverlap%4!==0||windowOverlap>=windowFrames)
      fail('重叠帧数填 0 表示自动，手动值应为 4 的倍数并小于每窗帧数。');
  }
  const resumeEnabled=body.resumeEnabled===undefined?false:body.resumeEnabled;
  if(typeof resumeEnabled!=='boolean')fail('保存采样断点开关无效。');
  const resumeId=body.resumeId===undefined?'':body.resumeId;
  if(typeof resumeId!=='string'||(resumeId!==''&&!/^[0-9a-f]{32}$/.test(resumeId)))fail('无效的断点编号。');
  if(resumeId&&!resumeEnabled)fail('选择断点后请保持「保存采样断点」开启。');
  if(!single){
    if(resumeEnabled)fail('分窗不支持断点，请切换到单窗或关闭保存断点。');
    if(p.refine||body.refiner)fail('精修需要单窗原片。');
    if(stepCache!=='off')fail('分窗时请关闭采样步缓存。');
  }
  if((p.refine||body.refiner)&&p.fps!==12.5)fail('精修原片需要 12.5 fps。');
  if(resumeEnabled){
    if(p.steps<2)fail('至少采样两步才能保存中间断点。');
    if(sampler==='unipc'||sampler==='unipc2_logsnr')fail('UniPC 不支持保存断点和续跑。');
    if(stepCache!=='off')fail('使用断点时请关闭采样步缓存。');
  }
  if(sampler==='res_2s'&&!['off','reuse'].includes(stepCache))fail('RES 2S 仅支持关闭缓存或 Reuse。');
  if(p.spark&&!sparkTopk.includes(p.topk))fail('自动 Spark 保留比例请选择 25%、30%、40% 或 50%，全注意力请关闭 Spark。');
  if(p.audioRef&&(!p.audio||p.mode!=='r2v'))fail('请在参考生成中开启生成音频后使用独立参考音频。');
  // The native tokenizer recognises figure_N/video_N/audio_N. Its @imageN
  // shorthand only matches English aliases at a word boundary.
  // Only plain Euler text-to-video. Preserve guide, reference and checkpoint paths.
  const join=(!single&&p.mode==='t2v'&&sampler==='euler')
    ?one(body.windowJoin??'joint',['joint','warm','pin','legacy'],'无效的分窗衔接方式。'):'legacy';
  const prompt=p.mode==='r2v'?p.prompt.replace(/@(图片|视频|音频)(\d+)/g,
    (_,kind,index)=>({图片:'figure_',视频:'video_',音频:'audio_'})[kind]+index):p.prompt;
  return {...p,prompt,engine:'upstream',sampler,windowMode,...(join==='legacy'?{}:{windowJoin:join}),windowFrames,windowOverlap,stepCache,resumeEnabled,resumeId};
}

// MAGI-2 UniPC2 BH2: space the interior samples uniformly in log-SNR.
// The binary applies the video and audio shifts separately, so the CSV
// must contain unshifted values, with pure noise and clean endpoints.
function logSnrKnots(steps){
  if(!Number.isInteger(steps)||steps<1||steps>64)fail('采样步数应为 1 到 64 的整数');
  if(steps<=2)return steps===1?'1,0':'1,0.5,0';
  const bound=Math.log(15);
  const values=[1];
  for(let i=0;i<steps-1;i++){
    const x=bound*(1-2*i/(steps-2));
    values.push(Number((1/(1+Math.exp(-x))).toPrecision(12)));
  }
  values.push(0);
  return values.join(',');
}

function budget(v){
  if(v==='auto')return 'auto';
  if(!Number.isSafeInteger(v)||v<1)fail('显存和内存预算应为自动或正整数 GiB。');
  return v+'gb';
}
function required(value,label){
  if(typeof value!=='string'||!value.trim()||/[\0\r\n]/.test(value))fail('缺少有效的'+label+'路径。');
  return value;
}

// All file paths below come from the server's validated local library,
// reference resolver, or bound resume job, never a raw browser command line.
export function upstreamArgs(p,files,budgets=p){
  if(p.engine!=='upstream')fail('引擎与采样参数不匹配。');
  const logSnr=p.sampler==='unipc2_logsnr';
  const frames=Math.round(p.fps*p.seconds);
  const win=p.windowMode==='off'?upstreamWindowSpan(p.fps,p.seconds):p.windowFrames;
  // Zero is the native stream-only sentinel, never a user-entered budget.
  const stream=budgets!==p&&budgets.streaming===true&&budgets.reserveMiB>0&&budgets.vram==='auto'&&p.vram==='auto';
  const a=['render','--offline','--metadata','none','--preview','off',
    '--checkpoint',required(files.index,'主模型'),'--text-encoder',required(files.encoder,'文本编码器'),
    '--tokenizer',required(files.tokenizer,'Tokenizer'),'--turbo-vae',required(files.turbo,'Turbo VAE'),
    '--size',p.width+'x'+p.height,'--frames',String(frames),'--fps',String(p.fps),
    '--seed',String(p.seed),'--steps',String(p.steps),'--sampler',logSnr?'unipc':p.sampler,
    '--vram-budget',stream?'0':budget(budgets.vram),'--ram-budget',budget(budgets.ram),
    '--step-cache',p.stepCache,'--spark',p.spark?'on':'off','--window-frames',String(win),
    '--prompt','@'+required(files.prompt,'提示词文件'),'-o',required(files.output,'输出文件')];
  if(logSnr)a.push('--knots',logSnrKnots(p.steps),'--shift','7','--audio-shift','3');
  if(p.spark)a.push('--spark-topk',String(p.topk));
  if(p.windowMode==='manual')a.push('--window-overlap',String(p.windowOverlap));
  if(p.windowMode!=='off'&&p.sampler!=='euler')a.push('--window-blend','pin');
  else if(p.windowMode!=='off'&&p.mode==='t2v'&&p.windowJoin){
    const k=Math.max(1,Math.floor(p.steps/2));
    const value=p.windowJoin==='joint'?'average':p.windowJoin==='warm'&&p.steps>1?'warmup:'+k+':17':'pin';
    a.push('--window-blend',value);
  }
  if(p.lora){
    if(!Number.isFinite(p.loraStrength)||p.loraStrength<0.01||p.loraStrength>2)fail('LoRA 强度应为 0.01 到 2。');
    a.push('--lora',required(p.lora,'LoRA')+':'+p.loraStrength+':branch');
  }
  a.push('--audio',p.audio?'generate':'none');
  if(p.audio)a.push('--audio-vae',required(files.ear,'音频 VAE'),'--audio-latent-stats',required(files.stats,'音频统计'));
  if(p.mode==='i2v'||p.mode==='r2v')a.push('--video-vae',required(files.wan,'Wan VAE'));
  if(p.mode==='i2v'){
    a.push('--first-frame',required(files.image,'首帧'));
    if(p.hasLastFrame||p.lastFrame)a.push('--last-frame',required(files.lastImage,'尾帧'));
  }
  if(p.mode==='r2v'){
    if(!Array.isArray(p.refs)||!p.refs.length)fail('参考生成至少需要一张图片或一段视频。');
    if(p.refs.filter(r=>r.kind==='image').length>maxReferenceImages||p.refs.filter(r=>r.kind==='video').length>1)
      fail('最多可选 50 张参考图片和 1 段参考视频。');
    for(const ref of p.refs){
      one(ref.kind,['image','video'],'只支持图片和视频作为视觉参考。');
      a.push('--ref',required(ref.path,'参考素材'));
    }
    // A bare --audio <path> forces playback of that file. A reference must
    // be a --ref, with --audio generate above, to synthesize a new track.
    if(p.audioRef)a.push('--ref',required(p.audioRef,'参考音频'));
    for(const file of p.extraAudioRefs||[])a.push('--ref',required(file,'参考音频'));
  }
  if(p.resumeEnabled)a.push('--resume-dir',required(files.resumeDir,'断点保存目录'));
  if(p.resumeId)a.push('--resume',required(files.resume,'断点文件'));
  return a;
}
