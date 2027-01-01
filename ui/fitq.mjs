import path from 'node:path';
import fs from 'node:fs';
import {beginProgress,progressEvent} from './progress.mjs';

const worker=root=>path.join(root,'tools','fitq','worker.py');
const fail=msg=>{throw Error(msg)};
export function normalizeFitq(body,p){
  if(p.model!=='fitq135'||p.mode!=='t2v'||p.frame||p.refs.length||p.audioRef)
    fail('FITQ 1.35 bpw 当前仅支持文生视频，请切换到文生视频。');
  if(p.refine||p.previewStep||p.spark||body.resumeEnabled||body.resumeId||
     (body.windowMode&&body.windowMode!=='off')||(body.stepCache&&body.stepCache!=='off'))
    fail('FITQ 暂不支持精修、动态预览、Spark、分窗、采样缓存或断点。');
  const sampler=body.sampler??'euler';
  if(!['euler','unipc'].includes(sampler))fail('FITQ 请选择 Euler 或 UniPC。');
  return {...p,engine:'fitq',sampler};
}
export function fitqInfo(root,runtime){
  const python=runtime.fitqPython||'';
  let reason='';
  if(![worker(root),path.join(root,'bin','tela-next.exe')].every(f=>fs.existsSync(f)))reason='FITQ 组件或文字编码器不完整。';
  else if(!python)reason='在「模型目录」选择带有 CUDA 版 PyTorch、NumPy、einops、safetensors 的 Python。';
  return {version:1,ready:!reason,reason,python};
}
export function fitqArgs(root,j,p,f,raw,ffmpeg){
  const args=['-I','-B','-X','utf8',worker(root),j.check?'check':'render',
    '--model',f.index,'--turbo',f.turbo,'--ffmpeg',ffmpeg,'--sampler',p.sampler];
  for(const k of ['vram','ram','width','height','steps','seed','seconds','fps'])args.push('--'+k,String(p[k]));
  if(!j.check)args.push('--text',f.text,'--output',f.output);
  if(p.audio)args.push('--ear',raw.ear,'--stats',raw.stats);
  if(p.lora)args.push('--lora',p.lora,'--lora-strength',String(p.loraStrength));
  return args;
}
export function fitqProgress(j,line){
  if(j.check||j.cancelled||!line.startsWith('[fitq] '))return;
  const m=/^\[fitq\] step=(\d+)\/(\d+) ms=(\d+)$/.exec(line.trim());
  if(line.trim()==='[fitq] 开始采样'&&j.progress){
    progressEvent(j,'@TELA_PROGRESS sample 0 '+j.progress.steps+' 0 0');
    j.stage='FITQ · 正在采样';
  }else if(m&&Number(m[2])===j.progress.steps){
    progressEvent(j,'@TELA_PROGRESS step '+m[1]+' '+m[2]+' 0 0');
    j.stage='FITQ 采样 · '+m[1]+' / '+m[2]+' · '+(Number(m[3])/1000).toFixed(1)+' 秒';
  }else if(/解码|分块解码/.test(line)){
    progressEvent(j,'@TELA_PROGRESS decode 0 0 0 0');
    j.stage='FITQ · '+line.slice(7,86);
  }else if(line.includes('加载分片'))j.stage='FITQ · 正在加载分片';
  else if(line.startsWith('[fitq] 完成 '))progressEvent(j,'@TELA_PROGRESS save 0 0 0 0');
}
export async function fitqRun({root,engine,j,p,f,snapshot,env,run,append}){
  const {runtime,files}=snapshot;
  const info=fitqInfo(root,runtime);
  if(!info.ready)fail(info.reason);
  f.text=path.join(root,'cache',j.id+'-text.safetensors');
  const partial=f.output+'.'+j.id+'.pending.mp4';
  const args=fitqArgs(root,j,p,{...f,output:partial},files,runtime.ffmpeg);
  const hide=[partial,f.prompt,f.encoder,f.tokenizer,f.text,f.index,f.output,f.turbo,files.ear,files.stats,p.lora].filter(Boolean).map(path=>({path}));
  let ownsText=false,ownsPartial=false;
  try{
    if(!j.check){
      if(fs.existsSync(f.output)||fs.existsSync(partial))fail('输出文件已存在，本次不会覆盖。');
      if(fs.existsSync(f.text))fail('文本特征临时文件已存在。');
      ownsText=true;
      beginProgress(j,p.steps);
      j.stage='FITQ · 正在编码提示词';
      const budget=j.budgets.encodeMiB;
      append(j,'Qwen3.5 文本编码 · 最多 '+budget+' MiB · 编码完毕退出进程');
      await run(j,env,engine,['--offline','studio-encode',f.encoder,f.tokenizer,f.prompt,f.text,String(budget)],false,hide);
      j.stage='FITQ · 读取模型';
    }
    ownsPartial=!j.check;
    await run(j,env,info.python,args,j.check,hide);
    if(!j.check){
      if(j.cancelled)fail('本次操作已取消');
      const stat=fs.lstatSync(partial,{throwIfNoEntry:false});
      if(!stat?.isFile()||stat.size<128||stat.nlink!==1)fail('未找到完整的 FITQ 视频。');
      if(fs.existsSync(f.output))fail('输出文件已存在，本次不会覆盖。');
      fs.renameSync(partial,f.output);
      ownsPartial=false;
    }
  }finally{
    if(ownsPartial){
      for(let i=0;i<6;i++){
        try{fs.rmSync(partial,{force:true});break}
        catch{if(i===5)append(j,'部分视频仍被占用，未能清理。');else await new Promise(resolve=>setTimeout(resolve,250))}
      }
    }
    if(ownsText)try{fs.rmSync(f.text,{force:true})}catch{append(j,'临时文本特征被占用，未能清理。')}
  }
}
