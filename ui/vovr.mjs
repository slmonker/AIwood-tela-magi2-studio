import {gpuIssue} from './gpu.mjs';
// Local offline 2x VOVR processing of Studio outputs.
import fs from 'node:fs';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {readLines} from './progress.mjs';
import {modelRoles} from './quant.mjs';
import {videoInfo} from './rtx.mjs';
const clip=new RegExp('^MAGI2_(?:'+modelRoles.join('|')+')_\\d+_[a-f0-9]{6}(?:_refined)?(?:_rtx2x)?\\.mp4$','i');
const bundleIncomplete='VOVR 组件不完整，请重新解压完整离线包。';
const failed='超清处理失败，请检查显存、驱动和磁盘空间。';
const invalid='超清结果校验失败，原片已保留。';
const collision='该片已有超清版，请在历史作品中查看。';
const cancelled='一键超清已取消。';
const loading='正在加载超清模型', enhance='正在进行 2× 超清', audio='正在保留原声', verify='正在验证超清结果';
const fail=message=>{throw new Error(message)};
const required={
 'app/worker.py':0,'app/engine/ops.py':0,'app/engine/backbones/config.json':0,'runtime/python.exe':0,'runtime/python313._pth':0,
 'runtime/Lib/site-packages/torch/lib/torch_cuda.dll':0,'bin/ffmpeg.exe':0,'bin/ffprobe.exe':0,
 'models/dinov2_vitb14.safetensors':346338168,'models/tae_bi_ema.safetensors':83086148,
 'models/lrdec_4k_ema.safetensors':110399424,'models/vovr_dit_g02_2k_ema.safetensors':5824002328
};
function bundleReady(root){
  try{return Object.entries(required).every(([f,bytes])=>{
    const s=fs.lstatSync(path.join(root,'VOVR',f));
    return s.isFile()&&s.size>0&&(!bytes||s.size===bytes);
  })}catch{return false}
}
export function vovrInfo(root,gpu){
  let reason='';
  if(!bundleReady(root))return {version:0,ready:false,reason:bundleIncomplete};
  else if(!gpu?.available)reason='未检测到 NVIDIA 显卡。';
  else if(gpuIssue(gpu))reason=gpuIssue(gpu);
  else if(!(Number.parseFloat(gpu.driver)>=580))reason='请更新支持 CUDA 13 的 NVIDIA 驱动（建议 580 系或更新）。';
  return {version:1,ready:!reason,reason};
}
export function vovrSource(outputs,url){
  const dest=outputs.target();
  const name=typeof url==='string'&&url.length<240&&url.startsWith('/files/')?url.slice(7).split('?')[0]:'';
  if(!clip.test(name)||url!==dest.url(name))fail('请选择当前输出目录中的 MAGI-2 成片。');
  const file=outputs.resolveFile(dest.key,name);
  if(!file||!fs.lstatSync(file).isFile())fail('请选择当前输出目录中的 MAGI-2 成片。');
  const outputName=name.slice(0,-4)+'_vovr2x.mp4', target=path.join(dest.dir,outputName);
  if(fs.existsSync(target))fail(collision);
  return {file,url,name,dir:dest.dir,outputName,target,outputUrl:dest.url(outputName)};
}
export function verifyVovr(before,after){
  if(!(before.frames>0&&before.frames===after.frames&&after.width===before.width*2&&after.height===before.height*2&&
       Math.abs(after.fps-before.fps)<.025&&before.audio===after.audio&&
       (!(before.seconds>0)||Math.abs(before.seconds-after.seconds)<Math.max(.05,.55/before.fps))))fail(invalid);
}
function worker({base,job,request,track,env}){
  return new Promise((resolve,reject)=>{
    const child=spawn(path.join(base,'runtime/python.exe'),['-B','-X','utf8','-u',path.join(base,'app/worker.py'),request],
      {cwd:base,env,windowsHide:true,stdio:['ignore','pipe','pipe']});
    let result='',problem='',spawnError=false;
    track(child);
    child.once('error',()=>{spawnError=true});
    child.stderr.resume();
    readLines(child.stdout,line=>{
      if(job.cancelled||line.length>8192)return;
      let m;try{m=JSON.parse(line)}catch{return}
      if(!m||typeof m!=='object')return;
      if(typeof m.result==='string')result=m.result;
      if(m.error)problem=/空间不足/.test(m.error)?'输出磁盘空间不足。':failed;
      const st=job.vovr;
      if(Number.isInteger(m.pct))st.pct=Math.max(st.pct,Math.min(99,m.pct));
      if(Number.isSafeInteger(m.total)&&m.total>0)st.total=m.total;
      if(Number.isSafeInteger(m.frames)&&m.frames>0)st.frames=Math.min(st.total,Math.max(st.frames,m.frames));
      st.stage=job.stage=st.pct>=98?audio:st.pct>=5?enhance:loading;
    });
    child.once('close',code=>{
      track(null);
      if(job.cancelled)return reject(Error(cancelled));
      if(code!==0||spawnError||problem||!result)return reject(Error(problem||failed));
      resolve(result);
    });
  });
}
export async function releasedGpu(guard,job){
  let gpu;
  for(let i=0;i<10;i++){
    if(job.cancelled)fail(cancelled);
    gpu=await guard();
    if(gpu?.freeMB>=Math.min(6144,Math.max(3072,(gpu.totalMB||8192)*.45)))return gpu;
    if(i<9)await new Promise(r=>setTimeout(r,500));
  }
  fail('可用显存不足，请关闭其他占用显存的程序后重试。');
}
export async function runVovr({root,source,job,track,append,guard}){
  const active=()=>{if(job.cancelled)fail(cancelled)};
  const base=path.join(root,'VOVR'), probe=path.join(base,'bin/ffprobe.exe');
  if(!bundleReady(root))fail(bundleIncomplete);
  active();
  const before=await videoInfo(probe,source.file);
  if(!Number.isSafeInteger(before.frames)||before.frames<1)fail(invalid);
  if(fs.existsSync(source.target))fail(collision);
  const tmp=fs.mkdtempSync(path.join(source.dir,'.aiwood-sr-'));
  try{
    const request=path.join(tmp,'request.json');
    const cancel=path.join(tmp,'stop');
    const cfg={src:source.file,out:tmp,cancel,scale:2,decoder:'lrdec',mode:'auto',precision:'auto',
      audio:true,tile:0,chunk:0,seed:42,crf:17};
    fs.writeFileSync(request,JSON.stringify(cfg),{encoding:'utf8',flag:'wx'});
    const gpu=await releasedGpu(guard,job);
    active();
    const env={...process.env,HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1',TORCH_HOME:tmp,TEMP:tmp,TMP:tmp};
    for(const k of Object.keys(env))if(/^(PYTHONPATH|PYTHONHOME|QT_PLUGIN_PATH|QT_QPA_PLATFORM_PLUGIN_PATH)$/i.test(k))delete env[k];
    if(gpuIssue(gpu))fail(gpuIssue(gpu));
    if(gpu.deviceUUID&&/^GPU-[0-9a-f-]+$/i.test(gpu.deviceUUID)){
      for(const key of Object.keys(env))if(key.toUpperCase()==='CUDA_VISIBLE_DEVICES')delete env[key];
      env.CUDA_VISIBLE_DEVICES=gpu.deviceUUID;
    }
    job.vovr.stage=job.stage=loading;
    append(job,loading);
    const file=await worker({base,job,track,request,env});
    active();
    job.vovr.stage=job.stage=verify;
    if(path.dirname(path.resolve(file))!==path.resolve(tmp)||!file.endsWith('.mp4')||!fs.lstatSync(file).isFile())fail(invalid);
    verifyVovr(before,await videoInfo(probe,file));
    active();
    if(fs.existsSync(source.target))fail(collision);
    try{fs.linkSync(file,source.target)}
    catch(e){
      if(e.code==='EEXIST')fail(collision);
      fs.copyFileSync(file,source.target,fs.constants.COPYFILE_EXCL);
    }
    return {url:source.outputUrl,name:source.outputName};
  }finally{
    if(path.dirname(tmp)===path.normalize(source.dir)&&path.basename(tmp).startsWith('.aiwood-sr-')){
      try{fs.rmSync(tmp,{recursive:true,force:true,maxRetries:8,retryDelay:120})}catch{}
    }
  }
}

