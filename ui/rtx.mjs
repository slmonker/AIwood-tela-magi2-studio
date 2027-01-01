import {edition,noRtx} from './edition.mjs';
import fs from 'node:fs';
import path from 'node:path';
import {execFile,spawn} from 'node:child_process';
import {promisify} from 'node:util';
import {readLines} from './progress.mjs';
import {modelRoles} from './quant.mjs';
import {gpuIssue} from './gpu.mjs';

const execute=promisify(execFile);
const clip=new RegExp('^MAGI2_(?:'+modelRoles.join('|')+')_\\d+_[a-f0-9]{6}(?:_refined)?(?:_rtx2x)?\\.mp4$','i');
const fail=message=>{throw Error(message)};
export function wantsRtx(body){
  if(body.rtx!==undefined&&typeof body.rtx!=='boolean')fail('补帧开关必须为布尔值。');
  if(body.rtx===true&&!edition.interpolation)fail(noRtx);
  return body.rtx===true;
}
export function rtxInfo(root,runtime,gpu){
  if(!edition.interpolation)return {version:0,ready:false,reason:noRtx,python:''};
  const python=runtime.rtxPython||'';
  let reason='';
  if(!fs.existsSync(path.join(root,'tools','rtx_interpolate.py')))reason='补帧组件不完整，请检查工作台文件。';
  else if(!runtime.ffmpeg||!runtime.ffprobe)reason='需要 FFmpeg 和 FFprobe，请在模型目录中配置工具路径。';
  else if(!python)reason='未找到带有 nvidia-vfx、CUDA 版 PyTorch 和 NumPy 的 Python。';
  else if(!gpu?.available)reason='未检测到 NVIDIA 显卡。';
  else if(gpuIssue(gpu))reason=gpuIssue(gpu);
  else if(gpu.computeCap<8.9)reason='NVIDIA RTX 2× 补帧需要 Ada 或 Blackwell（GeForce RTX 40 / 50 系）。';
  else if(Number.parseFloat(gpu.driver)<570.65)reason='请更新 NVIDIA 驱动后再使用 RTX 补帧。';
  return {version:1,ready:!reason,reason,python};
}

// Accept exactly a URL emitted by this Studio for the active output root.
// Do not interpret client input as a filesystem path or an arbitrary URL.
export function rtxSource(outputs,url,probe=false){
  const dest=outputs.target();
  const name=typeof url==='string'&&url.length<240&&url.startsWith('/files/')?url.slice(7).split('?')[0]:'';
  if(!clip.test(name)||url!==dest.url(name))fail('请从当前输出目录选择 MAGI-2 成片。');
  if(!probe&&/_rtx2x\.mp4$/i.test(name))fail('这条视频已补帧，请选择原片或精修版。');
  const input=outputs.resolveFile(dest.key,name);
  if(!input)fail('找不到视频，请刷新历史作品。');
  const result=name.slice(0,-4)+'_rtx2x.mp4';
  const target=path.join(dest.dir,result);
  if(!probe&&fs.existsSync(target))fail('该片已有 2× 补帧版，请在历史作品或输出目录中查看。');
  return {input,target,url:dest.url(result),sourceUrl:url};
}

export async function videoInfo(exe,input){
  if(!exe)fail('缺少 FFprobe。');
  try{
    const {stdout}=await execute(exe,['-v','error','-protocol_whitelist','file','-f','mov',
      '-show_entries','stream=codec_type,avg_frame_rate,nb_frames,width,height,duration','-of','json','-i',input],
      {windowsHide:true,encoding:'utf8',timeout:10000,maxBuffer:65536});
    const streams=JSON.parse(stdout).streams;
    const v=streams.find(s=>s.codec_type==='video');
    const [n,d]=v.avg_frame_rate.split('/').map(Number);
    const fps=n/d;
    if(!(fps>0&&fps<=240&&v.width>0&&v.height>0))throw Error();
    return {fps,frames:Number(v.nb_frames),width:v.width,height:v.height,seconds:Number(v.duration),
      audio:streams.some(s=>s.codec_type==='audio')};
  }catch{fail('无法读取 MP4 视频信息，请确认成片可播放。')}
}

export function verifyRtx(before,after,stats){
  if(!stats.total||stats.frame!==stats.total||stats.cuts<0||stats.cuts>=stats.total||
    (before.frames>0&&before.frames!==stats.total)||after.frames!==stats.total*2||
    Math.abs(after.fps-before.fps*2)>.001||Math.abs(stats.fps-after.fps)>.01||
    after.width!==before.width||after.height!==before.height||after.audio!==before.audio||
    (before.seconds>0&&!(Math.abs(after.seconds-before.seconds)<.025)))
    fail('补帧结果的帧数、片长、尺寸或音轨校验未通过。');
}

export function parseRtxProgress(text,stats){
  const m=/^\[rtx\] frame=(\d+) total=(\d+) cuts=(\d+) fps=([\d.]+)$/.exec(text.trim());
  if(!m)return false;
  const [frame,total,cuts,fps]=m.slice(1).map(Number);
  if(!(frame>=stats.frame&&frame<=total&&total>0&&total<=100000&&
    (!stats.total||total===stats.total)&&cuts>=stats.cuts&&cuts<=frame&&fps>0&&fps<=240))return false;
  Object.assign(stats,{frame,total,cuts,fps});
  return true;
}

function runWorker(j,exe,args,env,root,track){
  return new Promise((resolve,reject)=>{
    const child=spawn(exe,args,{cwd:root,env,windowsHide:true,stdio:['ignore','pipe','pipe']});
    track(child);
    let problem='';
    readLines(child.stdout,line=>{
      if(!j.cancelled&&parseRtxProgress(line,j.rtx)){
        const {frame,total}=j.rtx;
        j.stage='RTX 2× 补帧 · '+frame+' / '+total+' 帧';
      }
    });
    readLines(child.stderr,line=>{
      if(line.startsWith('[rtx-error] '))problem=line.slice(12,312).trim();
    });
    child.once('error',()=>{problem='无法启动补帧 Python。'});
    child.once('close',code=>{
      track(null);
      if(j.cancelled)return reject(Error('补帧已取消。'));
      if(code!==0||problem)return reject(Error(problem||'NVIDIA RTX 补帧未完成，请检查驱动及 nvidia-vfx 环境。'));
      resolve();
    });
  });
}

// The original file is complete before this stage begins. Never hand the
// worker its destination name. Publish only after a successful mux and probe.
export async function interpolate({root,j,source,runtime,env,track,guard,append,worker=runWorker}){
  if(!edition.interpolation)fail(noRtx);
  const {input,target,url,sourceUrl}=source;
  const partial=target+'.'+j.id+'.part';
  const stats=j.rtx={state:'running',sourceUrl,url:'',frame:0,total:0,cuts:0,fps:0,error:''};
  j.url=sourceUrl;
  j.progress={...j.progress,phase:'rtx'};
  j.stage='RTX 2× · 检查视频和显卡';
  const active=()=>{if(j.cancelled)fail('补帧已取消。')};
  let own=false;
  try{
    active();
    const before=await videoInfo(runtime.ffprobe,input);
    active();
    if(before.frames===1)fail('至少需要两帧画面。');
    if(fs.existsSync(partial)||fs.existsSync(target))fail('补帧文件已存在，本次不会覆盖。');
    const childEnv=await guard(env);
    active();
    j.stage='RTX 2× · 加载 NVIDIA 补帧组件';
    append(j,'RTX 高质量 2× · 自动检测切镜 · '+before.fps+' → '+(before.fps*2)+' fps');
    const args=['-I','-B','-X','utf8',path.join(root,'tools','rtx_interpolate.py'),
      '--input',input,'--output',partial,'--ffmpeg',runtime.ffmpeg,'--ffprobe',runtime.ffprobe];
    own=true;
    await worker(j,runtime.rtxPython,args,childEnv,root,track);
    active();
    j.stage='校验补帧视频和音轨';
    if(!fs.lstatSync(partial).isFile())fail('未找到完整的补帧成片。');
    verifyRtx(before,await videoInfo(runtime.ffprobe,partial),stats);
    active();
    if(fs.existsSync(target))fail('补帧文件已存在，本次不会覆盖。');
    fs.renameSync(partial,target);
    own=false;
    stats.state='done';stats.url=url;j.url=url;
    j.stage='RTX 2× 补帧完成 · '+stats.fps+' fps · 跳过 '+stats.cuts+' 处切镜';
    append(j,j.stage);
  }catch(e){
    stats.state=j.cancelled?'cancelled':'error';
    stats.error=j.cancelled?'补帧已取消。':e.code?'补帧文件读写失败，请检查可用空间和目录权限。':e.message;
    j.stage=stats.error+' 输入视频已保留。';
    append(j,j.stage);
  }finally{
    if(own){
      for(let i=0;i<15;i++){
        try{await fs.promises.unlink(partial);break}
        catch(e){
          if(e.code==='ENOENT')break;
          if(i===14)append(j,'未能清理补帧临时文件，请检查输出目录中的 .part 文件。');
          else await new Promise(r=>setTimeout(r,160));
        }
      }
    }
  }
  j.state=stats.state;
}
