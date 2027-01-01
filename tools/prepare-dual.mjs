import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import readline from 'node:readline/promises';
import {setTimeout as sleep} from 'node:timers/promises';
import {library} from '../ui/library.mjs';
import {modelLabels} from '../ui/quant.mjs';
import {edition} from '../ui/edition.mjs';
import {createTransfer} from '../ui/transfer.mjs';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const gib=n=>(n/2**30).toFixed(2)+' GiB';
async function prepare(){
  const prompt=readline.createInterface({input:process.stdin,output:process.stdout});
  const ask=async (s,fallback='')=>(await prompt.question(s)).trim()||fallback;
  const fail=msg=>{throw new Error(msg)};
  let service=null;
  try{
    const cfg=JSON.parse(fs.readFileSync(path.join(root,'config.json'),'utf8'));
    const port=cfg.ui?.port;
    if(!Number.isInteger(port)||port<1||port>65535)fail('请检查工作台端口。');
    async function idle(){
      let r;
      try{r=await fetch('http://127.0.0.1:'+port+'/api/edition',{signal:AbortSignal.timeout(2000),redirect:'error'})}
      catch(e){if(e.cause?.code==='ECONNREFUSED')return;fail('无法确认工作台已退出。')}
      await r.body?.cancel();
      fail('请先退出工作台，或直接在创作页点击「管理缓存」。');
    }
    await idle();
    const lib=library(root,cfg);
    const source=()=>lib.snapshot(true);
    const {files}=source();
    const roles=edition.roles.filter(r=>files[r]);
    if(!roles.length)fail('没有已连接的主模型，请先在工作台完成模型预检。');
    console.log('选择主模型。原文件保留。缓存盘和主盘必须是两块独立的物理硬盘。');
    roles.forEach((r,n)=>console.log('  '+(n+1)+'  '+modelLabels[r]+'   '+files[r]));
    const role=roles[Number(await ask('模型序号 [1]  ','1'))-1];
    if(!role)fail('请选择列表中的主模型。');
    service=createTransfer({root,source,occupied:()=>false});
    const info=await service.describe(role);
    console.log('主盘 '+info.primary+' · 磁盘 '+info.disk+' · '+info.count+' 个权重文件');
    for(const d of info.drives){
      const plans=d.plans.filter(p=>p.mode==='stripe');
      if(d.drive===info.primary)continue;
      const p=plans.find(p=>!p.reason);
      console.log('  '+d.drive+'  磁盘 '+d.disk+'   '+(p?'可用 '+gib(d.free):d.reason||plans.at(-1)?.reason));
    }
    const drive=(await ask('目标盘盘符 '+(info.current?'['+info.current+'] ':'  '),info.current||'')).replace(/:$/,'').toUpperCase();
    const target=info.drives.find(d=>d.drive===drive);
    if(!target||target.disk===info.disk)fail('请选择另一块物理硬盘。');
    const plans=target.plans.filter(p=>p.mode==='stripe'&&!p.reason);
    if(!plans.length)fail(target.reason||target.plans.findLast(p=>p.mode==='stripe')?.reason||'该盘不可用。');
    for(const p of plans)console.log('  1/'+p.cycle+'  缓存 '+gib(p.size)+'，需再写入 '+gib(p.need)+'，已存在 '+p.existing+'/'+p.count);
    const choice=Number(await ask('输入分母 ['+plans[0].cycle+']  ',String(plans[0].cycle)));
    const p=plans.find(x=>x.cycle===choice);
    if(!p)fail('请选择可用比例。');
    console.log('目标目录  '+p.folder);
    if((await ask((p.need?'建立并校验缓存':'回读并校验已有缓存')+'，输入 Y 继续  ')).toUpperCase()!=='Y')fail('已取消。');
    await idle();
    const latest=await service.describe(role);
    if(latest.source!==info.source||latest.disk!==info.disk||!latest.drives.some(d=>d.drive===drive&&d.disk===target.disk&&d.plans.some(q=>!q.reason&&q.folder===p.folder&&q.cycle===choice&&q.size===p.size)))fail('模型或磁盘已改变，请重新选择。');
    await service.start({role,drive,mode:'stripe',cycle:choice});
    const cancel=()=>{const j=service.get();if(j?.state==='running')service.cancel(j.id)};
    process.on('SIGINT',cancel);prompt.on('SIGINT',cancel);
    let last='';
    while(service.busy()){
      const j=service.get();
      const status=j.completed+' / '+j.count+'  '+Math.floor(100*j.doneBytes/Math.max(j.totalBytes,1))+'%';
      if(status!==last)console.log(last=status);
      await sleep(1000);
    }
    const done=service.get();
    if(done.state!=='done')fail(done.message||'准备失败，原文件已保留。');
    console.log(done.message+'。启动工作台，勾选「双盘并行读取」。');
  }catch(e){console.error(e.message);process.exitCode=1}
  finally{if(service?.busy())await service.shutdown();prompt.close()}
}
if(process.argv[2]==='--prepare')await prepare();
