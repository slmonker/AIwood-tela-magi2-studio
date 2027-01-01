import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as sleep} from 'node:timers/promises';
import {modelLabels} from '../ui/quant.mjs';

const file=fileURLToPath(import.meta.url);
const root=path.dirname(path.dirname(file));
const seconds=ms=>(Math.sign(ms)*Math.round(Math.abs(ms)/10)/100).toFixed(2);
export function record(j){
  if(!j?.benchmark||j.check||j.state!=='done'||!j.end||!j.progress?.lastStep||!j.progress.sampleStart)return null;
  const p=j.progress,w=p.weights,b=j.benchmark;
  if(!Object.hasOwn(modelLabels,j.model)||p.completed!==p.steps||j.secondStep||b.rtx||b.refine||
      j.retryHint||b.resumed||(b.window&&b.window!=='off'))return null;
  if(!!j.dualDisk!==!!j.diskIO?.secondary||j.diskIO?.fallback)return null;
  const times=[j.end-j.start,p.sampleStart-j.start,p.lastStep-p.sampleStart,j.end-p.lastStep,(p.lastStep-p.sampleStart)/p.steps];
  if(!times.every(n=>Number.isFinite(n)&&n>=0))return null;
  const spark=!b.spark||j.engine==='fitq'?'':b.spark==='off'?'Spark 关闭':j.engine==='upstream'?'Spark 自动':
    b.spark==='classic'?'Spark 原版顺序':'Spark 相似度重排';
  const label=[modelLabels[j.model],b.sampler,spark,
    Number(b.width)+' × '+Number(b.height),Number(b.seconds)+' 秒',Number(b.fps)+' fps',Number(b.steps)+' 步',
    b.audio?'有音频':'无音频'].filter(Boolean).join(' · ');
  return {dual:!!j.dualDisk,key:JSON.stringify([b,j.model,j.engine,j.budgets]),times,label,
    memory:w?[w.vram,w.pinned,w.streamed].join(' / '):'未报告',
    io:j.diskIO?[j.diskIO.primary,j.diskIO.secondary].map(x=>(x/1024).toFixed(1)).join(' / '):'未单独计数'};
}
export function report(a,b){
  if(a.key!==b.key||!a.dual||b.dual)throw new Error('测试设置不同，不能配对。');
  const labels=['总耗时','开始至采样前','采样耗时','采样后至完成','平均每步（含调度）'];
  const rows=labels.map((s,i)=>{
    const x=a.times[i],y=b.times[i];
    return '| '+s+' | '+seconds(x)+' | '+seconds(y)+' | '+seconds(y-x)+' | '+(y?((1-x/y)*100).toFixed(1)+'%':'—')+' |';
  });
  return ['# MAGI-2 双盘对照实测','',a.label,'','时间单位为秒。节省比例以单盘为基准，负数表示双盘更慢。','',
    '| 阶段 | 双盘 | 单盘 | 双盘节省 | 节省比例 |','|---|---:|---:|---:|---:|',...rows,'',
    '双盘引擎分块读取量（主盘 / 缓存盘）为 '+a.io+' GiB。','',
    '显存权重 / 锁页权重 / 分批读取量，单位为 MiB。','',
    '- 双盘 '+a.memory,'- 单盘 '+b.memory,'',
    a.memory===b.memory?'':'两次权重分配不同，可能影响对照。','',
    '请自行确认提示词、参考素材、LoRA、预览、后台负载和模型版本一致，并在工作台日志中核对是否发生显存重试。每种模式仅取一次完整运行。',''].join('\r\n');
}
async function main(){
  const port=JSON.parse(fs.readFileSync(path.join(root,'config.json'),'utf8')).ui.port;
  if(!Number.isInteger(port)||port<1||port>65535)throw new Error('请检查工作台端口。');
  async function get(url){
    const r=await fetch('http://127.0.0.1:'+port+'/api/'+url,{redirect:'error',signal:AbortSignal.timeout(4500)});
    if(!r.ok)throw new Error('请检查工作台版本。');
    return r.json();
  }
  if((await get('edition')).root!==root)throw new Error('请关闭旧工作台，并启动此测试包中的工作台。');
  console.log('记录已启动。请在工作台用相同参数各生成一次双盘和单盘视频。请关闭分窗、断点续跑、精修和补帧。可按 Ctrl+C 停止。');
  const since=Date.now(),known=new Set();
  let first=null,lastId='';
  for(;;){
    const {job:j}=await get('magi/job');
    if(j&&!j.check&&!known.has(j.id)&&(!j.end||j.end>=since)){
      if(j.state==='running'&&j.id!==lastId){
        console.log('正在计时',j.dualDisk?'双盘':'单盘');lastId=j.id;
      }
      if(j.end){
        known.add(j.id);
        const next=record(j);
        if(!next)console.log('已跳过取消、失败、回退或不符合条件的任务。');
        else{
          console.log(next.dual?'双盘':'单盘',seconds(next.times[0])+' 秒');
          if(first&&first.key===next.key&&first.dual!==next.dual){
            const text=next.dual?report(next,first):report(first,next);
            const dest=path.join(root,'双盘对照实测-'+Date.now()+'.md');
            fs.writeFileSync(dest,'\uFEFF'+text,{flag:'wx'});
            console.log(text,'\n记录已保存到',dest);
            return;
          }
          if(first)console.log('模式相同或设置有变，改用最新一次作为基准。');
          first=next;
          console.log('请仅切换双盘开关，再生成一次。');
        }
      }
    }
    await sleep(1000);
  }
}
if(process.argv[1]&&path.resolve(process.argv[1])===file)main().catch(e=>{
  console.error('请先启动本测试包的工作台并保持运行。',e.message);process.exitCode=1;
});
