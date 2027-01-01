import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {spawn,execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {createInterface} from 'node:readline';
import {dualCache,invalidateDual} from './dual-disk.mjs';
import {validRole,validDrive,safeStat,readModel,folderFor,cycles,stripeSize,getExisting} from './stripe-layout.mjs';

const gib=2**30;
const requireThat=(ok,message)=>{if(!ok)throw new Error(message)};
async function diskInventory(){
  const exe=path.join(process.env.SystemRoot||'C:\\Windows','System32','WindowsPowerShell','v1.0','powershell.exe');
  const command=[
    "$ErrorActionPreference='Stop'",
    "$v=@(Get-Partition | Where-Object { $_.DriveLetter -match '^[A-Z]$' } | ForEach-Object {",
    "$l=$_.DriveLetter.ToString(); $d=[System.IO.DriveInfo]::new($l+':\\')",
    "if ($d.IsReady -and $d.DriveType -in 'Fixed','Removable') { [pscustomobject]@{drive=$l; disk=[int]$_.DiskNumber; free=$d.AvailableFreeSpace; format=$d.DriveFormat} }",
    "})",
    "ConvertTo-Json -Compress -InputObject $v"
  ].join('\n');
  try{
    const {stdout}=await promisify(execFile)(exe,['-NoProfile','-NonInteractive','-Command',command],{windowsHide:true,timeout:20000});
    const data=JSON.parse(stdout.trim());
    return data.filter(d=>validDrive(d.drive)&&Number.isInteger(d.disk)&&Number.isSafeInteger(d.free)&&d.free>=0);
  }catch{throw new Error('无法读取本机物理磁盘列表，请确认磁盘已连接后重试。')}
}
function planFor(model,d,primaryDisk){
  const {primary,files,indexName,indexSize}=model;
  const {drive,disk,free}=d;
  const reason=drive===primary?'主模型所在盘':!model.python?'请先在运行环境中配置 Python 3.11 或更高版本。':
    /^FAT/i.test(d.format)?'FAT 卷不适合存放大分片。':'';
  const plans=[];
  for(const mode of ['stripe','full']){
    const stripe=mode==='stripe';
    const folder=folderFor(model,drive,mode);
    const targets=stripe?model.targets:files;
    let problem=reason||(stripe&&disk===primaryDisk?'与主模型在同一块物理硬盘，双盘加速请换盘。':
      !targets.length?'没有可分块的权重，双盘加速需要至少一个 32 MiB 以上的权重文件。':'');
    let found=new Map();
    if(!problem){
      try{found=getExisting(folder,model,mode)}
      catch(e){problem=e.code?'无法访问目标目录，请检查权限和磁盘状态。':e.message}
    }
    for(const cycle of stripe?cycles:[1]){
      let err=problem;
      if(!err&&stripe&&new Set(found.values()).size>1)err='已有缓存混用了不同比例，请先检查。';
      if(!err&&stripe&&found.size&&!Array.from(found.values()).includes(cycle))err='该盘已有其他比例的缓存，请选择原比例。';
      let size=stripe?0:indexSize,need=found.has(indexName)?0:size,existing=0;
      for(const file of targets){
        const n=stripe?stripeSize(file,cycle):file.size;
        size+=n;
        if(found.get(file.name)===cycle)existing++;
        else need+=n;
      }
      if(!err&&need&&free-need<26*gib)err='空间不足，按预留 26 GiB 计算还差 '+((26*gib+need-free)/gib).toFixed(1)+' GiB。';
      plans.push({mode,cycle,size,need,folder,reason:err,existing,count:targets.length});
    }
  }
  return {drive,disk,free,reason,plans};
}

// The active cache never changes until the Python worker has verified every shard.
function activate(root,model,drive,cycle){
  const {role,source}=model;
  const done=dualCache(root,role,source,true,drive);
  requireThat(done.ready&&done.cycle===cycle,'新缓存未通过检查，已保留原设置。');
  const file=path.join(root,'dual-disk.local.json');
  const stat=safeStat(file);
  requireThat(!stat||stat.isFile()&&stat.size<=2048,'缓存配置文件异常，请检查。');
  const cfg=stat?JSON.parse(fs.readFileSync(file,'utf8')):{};
  requireThat(cfg&&typeof cfg==='object'&&!Array.isArray(cfg),'缓存配置文件格式异常。');
  const tmp=file+'.'+crypto.randomUUID()+'.tmp';
  try{
    fs.writeFileSync(tmp,JSON.stringify({...cfg,[role]:drive},null,2),{flag:'wx'});
    fs.renameSync(tmp,file);
  }finally{
    try{fs.unlinkSync(tmp)}catch{}
  }
  invalidateDual();
  dualCache(root,role,source,true);
}

export function createTransfer({root,source,occupied,inventory=diskInventory,run=spawn}){
  let job=null,cancelling=false,preparing=false,child=null,flag=null,completion=null;
  const busy=()=>preparing||job?.state==='running';
  const get=()=>job&&{...job};
  async function inspect(role){
    requireThat(validRole(role),'请选择已识别的 MAGI-2 主模型。');
    const disks=await inventory();
    const model=readModel(source(),role);
    const disk=disks.find(d=>d.drive===model.primary)?.disk;
    requireThat(Number.isInteger(disk),'无法确认主模型所在的物理硬盘。');
    const active=dualCache(root,role,model.source,true);
    const drives=disks.map(d=>planFor(model,d,disk)).sort((a,b)=>a.drive.localeCompare(b.drive));
    return {model,options:{role,primary:model.primary,source:model.source,disk,count:model.files.length,cacheCount:model.targets.length,indexed:!!model.indexName,current:active.ready?active.drive:null,
      drives,busy:occupied(),job:get()}};
  }
  async function describe(role){return (await inspect(role)).options}
  async function start(input){
    requireThat(!busy()&&!occupied(),'有任务正在运行，请结束后再传输。');
    requireThat(input&&Object.keys(input).sort().join(',')==='cycle,drive,mode,role','参数不完整或包含未支持的字段。');
    const {role,mode,drive,cycle}=input;
    requireThat(validRole(role)&&validDrive(drive)&&((mode==='stripe'&&cycles.includes(cycle))||(mode==='full'&&cycle===1)),'传输选项无效，请重新选择。');
    preparing=true;
    try{
      const {model,options}=await inspect(role);
      requireThat(!occupied(),'有任务正在运行，请完成后再试。');
      const target=options.drives.find(d=>d.drive===drive);
      const plan=target?.plans.find(p=>p.mode===mode&&p.cycle===cycle);
      requireThat(plan&&!plan.reason,plan?.reason||'目标磁盘已断开，请刷新重试。');
      const id=crypto.randomUUID();
      const cache=path.join(root,'cache');
      requireThat(safeStat(cache)?.isDirectory(),'工作台临时目录不可用。');
      flag=path.join(cache,'transfer-'+id+'.cancel');
      const script=path.join(root,'tools','transfer_worker.py');
      requireThat(safeStat(script)?.isFile(),'传输工具不完整，请检查安装目录。');
      const args=['-I','-B',script,role,'--index',model.source,'--drive',drive,'--mode',mode,'--cancel-file',flag];
      if(mode==='stripe')args.push('--cycle',String(cycle));
      child=run(model.python,args,{cwd:root,windowsHide:true,stdio:['ignore','pipe','pipe']});
      cancelling=false;
      const j={id,state:'running',role,drive,mode,cycle,phase:'prepare',doneBytes:0,totalBytes:2*plan.size,completed:0,count:plan.count,
        message:'正在核对权重文件和目标空间',folder:plan.folder};
      job=j;
      let error='',stderr='',terminal='';
      const output=createInterface({input:child.stdout,crlfDelay:Infinity});
      output.on('line',line=>{
        if(line.length>8192||j.state!=='running'||terminal)return;
        try{
          const e=JSON.parse(line);
          if(!['copy','verify','done','error','cancelled','prepare'].includes(e.phase))return;
          if(['done','error','cancelled'].includes(e.phase))terminal=e.phase;
          for(const key of ['totalBytes','doneBytes','completed','count']){
            if(Number.isSafeInteger(e[key])&&e[key]>=0&&e[key]<=Number.MAX_SAFE_INTEGER)j[key]=e[key];
          }
          if(!cancelling&&typeof e.message==='string')j.message=e.message.slice(0,450);
          if(!terminal)j.phase=e.phase;
          if(terminal==='error')error=j.message;
        }catch{}
      });
      child.stderr.setEncoding('utf8');
      child.stderr.on('data',s=>{stderr=(stderr+s).slice(-700)});
      child.once('error',e=>{error='无法启动传输工具，请检查 Python 环境。'+e.message});
      completion=new Promise(resolve=>child.once('close',code=>{
        try{
          if(cancelling||terminal==='cancelled'){
            j.phase=j.state='cancelled';
            j.message='已取消，已校验的文件可继续使用。原设置保持不变。';
          }else{
            requireThat(!error&&terminal==='done'&&code===0&&j.completed===plan.count&&j.doneBytes===j.totalBytes&&j.totalBytes===2*plan.size,
              error||'传输未完成。'+stderr.slice(-280));
            if(mode==='stripe'){
              const now=readModel(source(),role);
              requireThat(now.source===model.source&&now.version===model.version&&now.targets.length===model.targets.length,'主模型路径已更改，未切换缓存。');
              activate(root,model,drive,cycle);
            }
            j.phase=j.state='done';
            j.message=mode==='stripe'?'分块缓存已校验，可使用 '+model.primary+' + '+drive+' 双盘读取。':'主模型文件已复制并校验。当前模型路径未更改。';
          }
        }catch(e){j.phase=j.state='error';j.message=e.message}
        finally{
          try{fs.unlinkSync(flag)}catch{}
          child=null;flag=null;cancelling=false;resolve();
        }
      }));
      return get();
    }finally{preparing=false}
  }
  function cancel(id){
    requireThat(job?.state==='running'&&id===job.id,'找不到该传输任务。');
    if(!cancelling){
      fs.writeFileSync(flag,'stop',{flag:'wx'});
      cancelling=true;job.message='正在停止并清理未写完的文件…';
    }
    return get();
  }
  async function shutdown(){
    if(job?.state!=='running')return;
    try{cancel(job.id)}catch{}
    const t=setTimeout(()=>{try{child?.kill()}catch{}},10000);
    try{await completion}finally{clearTimeout(t)}
  }
  return {get,busy,describe,start,cancel,shutdown};
}
