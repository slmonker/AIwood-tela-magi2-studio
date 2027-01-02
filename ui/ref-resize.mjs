import fs from 'node:fs/promises';
import path from 'node:path';
import {execFile} from 'node:child_process';

import './public/budget.js';
const {validateRefResize,imagePlan}=globalThis.magiReference;

export async function probeReference(runtime,ref,options={}){
  const {kind,path:source}=ref;
  const image=kind==='image',audio=kind==='audio';
  const formats=audio?'wav,mp3,flac,ogg,mov,aac,mp4,m4a,3gp,3g2,mj2':'mov,mp4,m4a,3gp,3g2,mj2,avi,matroska,webm';
  const args=['-v','error','-protocol_whitelist','file',
    ...(image?['-f','image2','-pattern_type','none']:['-format_whitelist',formats]),
    '-select_streams',audio?'a:0':'V:0','-show_entries','stream=codec_type,width,height,duration:format=duration','-of','json','-i',source];
  const message=audio?'无法读取参考音频时长，请检查文件。':'无法读取参考素材信息，请检查文件。';
  return new Promise((resolve,reject)=>{
    const child=execFile(runtime.ffprobe,args,{windowsHide:true,timeout:15000,maxBuffer:65536,encoding:'utf8',
      signal:options.signal,env:{...(options.env||process.env),CUDA_VISIBLE_DEVICES:'-1'}},(err,out)=>{
      options.track?.(null);
      try{
        if(err)throw err;
        const data=JSON.parse(out),s=data.streams[0];
        const duration=Number(s.duration==='N/A'||s.duration==null?data.format?.duration:s.duration);
        if(!image&&!(Number.isFinite(duration)&&duration>0))throw Error();
        if(!audio&&!(s.width>0&&s.height>0))throw Error();
        resolve({...(audio?{}:{width:s.width,height:s.height}),...(image?{}:{duration})});
      }catch{reject(Error(message))}
    });
    options.track?.(child);
  });
}


export async function prepareImages({cache,refs,id,runtime,env,job,track,report,video=0}){
  const pictures=refs.filter(r=>r.kind==='image');
  validateRefResize(id,'r2v',refs);
  const input=file=>['-v','error','-protocol_whitelist','file','-f','image2','-pattern_type','none','-i',file];
  async function call(exe,args,message){
    if(job.cancelled)throw Error('本次操作已取消');
    try{
      return await new Promise((resolve,reject)=>{
        const child=execFile(exe,args,{windowsHide:true,timeout:30000,maxBuffer:65536,encoding:'utf8',
          env:{...env,CUDA_VISIBLE_DEVICES:'-1'}},(error,result)=>{
          track(null);
          if(job.cancelled)reject(Error('本次操作已取消'));
          else if(error)reject(Error(message));
          else resolve(result);
        });
        track(child);
      });
    }catch{throw Error(job.cancelled?'本次操作已取消':message)}
  }
  const sizes=[];
  for(const r of pictures){
    job.stage='核对参考图片尺寸';
    if(job.cancelled)throw Error('本次操作已取消');
    sizes.push(await probeReference(runtime,r,{env,track}));
  }
  const plan=imagePlan(id,sizes,video);
  const copies=new Map();
  let dir;
  async function cleanup(){
    if(dir)await fs.rm(dir,{recursive:true,force:true,maxRetries:3,retryDelay:100});
    dir=undefined;
  }
  try{
    for(const [i,t] of plan.targets.entries()){
      if(!t.resize)continue;
      if(!dir){
        if((await fs.lstat(cache)).isSymbolicLink()||path.relative(await fs.realpath(cache),cache)!=='')
          throw Error('缓存目录已重定向，无法安全暂存素材。');
        dir=await fs.mkdtemp(path.join(cache,'ref-scale-'));
      }
      const source=pictures[i],dest=path.join(dir,'ref-'+(i+1)+'.png');
      const w=Math.max(t.width,t.height),h=Math.min(t.width,t.height);
      // The decoder applies EXIF rotation before the filter. Keep portrait images upright.
      const filter="scale=w='if(gte(iw,ih),"+w+","+h+")':h='if(gte(iw,ih),"+h+","+w+")':flags=lanczos,setsar=1";
      job.stage='正在缩放参考图片';
      await call(runtime.ffmpeg,['-nostdin','-n','-threads','1','-filter_threads','1',...input(source.path),
        '-map','0:v:0','-frames:v','1','-vf',filter,'-map_metadata','-1','-threads','1','-c:v','png','-pix_fmt','rgba',
        '-compression_level','3','-f','image2','-update','1',dest],'参考图片缩放失败，请检查图片格式和缓存空间。');
      if(!(await fs.stat(dest)).size)throw Error('参考图片缩放失败，请检查图片格式和缓存空间。');
      copies.set(source,{kind:'image',path:dest});
      report('图片 '+(i+1)+' · '+sizes[i].width+'×'+sizes[i].height+' → '+t.width+'×'+t.height);
    }
    if(job.cancelled)throw Error('本次操作已取消');
    if(plan.adjusted)report('已为图片编号和上下文预留空间，略微调低缩放尺寸。');
    report('已缩放 '+copies.size+' 张图片 · 预计图片占用 '+plan.tokens+' 个视觉 Token');
    return {refs:refs.map(r=>copies.get(r)??r),cleanup};
  }catch(e){await cleanup();throw e}
}

