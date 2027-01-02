// Windows x64 Studio update format 1. All destinations are program files.
import fs from 'node:fs';
import path from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
export const project='slmonker/AIwood-tela-magi2-studio';
export const top='AIwood-tela-magi2-studio';
export const maxZip=350*1024*1024;
export function requireOk(ok,code='invalid'){if(!ok)throw Error(code)}
const check=requireOk;
const read=f=>JSON.parse(fs.readFileSync(f,'utf8'));
export function versionKey(tag){
  const m=/^v(20\d\d)\.(0[1-9]|1[0-2])\.(0[1-9]|[12]\d|3[01])(?:-r([1-9]\d{0,4}))?$/.exec(tag);
  if(!m)return 0;
  const [y,mo,d]=m.slice(1,4).map(Number);
  if(new Date(Date.UTC(y,mo-1,d)).getUTCDate()!==d)return 0;
  return (y*10000+mo*100+d)*100000+Number(m[4]||0);
}
export function zipName(tag){
  check(versionKey(tag));
  return top+'-Windows-x64-'+tag.slice(1).replaceAll('.','')+'.zip';
}
export function allowed(name){
  if(typeof name!=='string'||name.length>185||/[\\:\x00-\x1f<>|?*"~]/.test(name)||
     name.split('/').some(n=>!n||n.startsWith('.')||/[. ]$/.test(n)||/^(?:com\d|lpt\d|con|prn|aux|nul)(\.|$)/i.test(n)))return false;
  if(/\.local\.|(^|\/)(models|loras?|output[s]?|logs?|uploads?|cache|runtime|vovr)\//i.test(name))return false;
  if(['launch.mjs','studio-version.json','config.default.json','Start-Studio.cmd','启动工作台.cmd','记录双盘测速.cmd',
      '可选-补齐CUDA12运行库.cmd','准备双盘缓存.cmd','使用说明.md','先读我-测试步骤.txt','README-English.txt',
      'README.en.md','README.md','LICENSE','bin/tela.exe','bin/tela-check.exe','bin/tela-next.exe'].includes(name))return true;
  return /^ui\/(?:[\w.-]+\.mjs|public\/[\w.-]+\.(js|css|html))$/.test(name)||
    /^(?:tools|licenses)\/(?:[\w.-]+\/)*(?:[\w.-]+\.(?:md|txt|mjs|cpp|cu|py|patch|json)|LICENSE|NOTICE)$/.test(name);
}
function safe(root,key,dir=false){
  const parts=key.split('/');
  let pos=root;
  for(let i=0;i<parts.length;i++){
    pos=path.join(pos,parts[i]);
    const st=fs.lstatSync(pos,{throwIfNoEntry:false});
    if(st)check(!st.isSymbolicLink()&&(i<parts.length-1||dir?st.isDirectory():st.isFile()),'unsafe');
  }
  return pos;
}
export function sha(file){
  const h=createHash('sha256'),buf=Buffer.allocUnsafe(1024*1024),fd=fs.openSync(file,'r');
  try{for(;;){const n=fs.readSync(fd,buf);if(!n)return h.digest('hex');h.update(buf.subarray(0,n))}}
  finally{fs.closeSync(fd)}
}
const work='.studio-updates';
export function area(root){return safe(root,work,true)}
export function newFolder(root){
  const folder=area(root);
  fs.mkdirSync(folder,{recursive:true});
  const dst=path.join(folder,randomUUID());
  fs.mkdirSync(dst);
  return dst;
}
// ZipFile is provided by Windows. File names are validated before creating any files.
// No command from the downloaded archive is executed by this extractor.
const extractCode=String.raw`$ErrorActionPreference="Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$dir=$env:STUDIO_EXTRACT
$z=[IO.Compression.ZipFile]::OpenRead([IO.Path]::Combine($dir,"release.zip"))
try {
  if($z.Entries.Count -gt 1200) {throw "count"}
  $sum=[long]0
  $seen=@{}
  foreach($e in $z.Entries){
    $n=$e.FullName
    if($n -cnotmatch "^AIwood-tela-magi2-studio/[^/]" -or $n.Length -gt 215 -or
       $n -match "[\\:\x00-\x1f<>|?*~]|//|/\.|[. ](/|$)|/(con|prn|aux|nul|com\d|lpt\d)(\.|/|$)" -or
       $seen.ContainsKey($n) -or $e.Length -gt 300MB -or ($e.ExternalAttributes -band 0xf0000000) -eq 0xa0000000) {throw "path"}
    $sum+=$e.Length
    if($sum -gt 750MB) {throw "bytes"}
    $seen[$n]=$true
  }
  foreach($e in $z.Entries){
    if($e.FullName.EndsWith("/")){continue}
    $file=[IO.Path]::Combine($dir,"new",$e.FullName.Substring($e.FullName.IndexOf("/")+1))
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file))
    $src=$e.Open()
    try {
      $dst=[IO.File]::Open($file,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
      try {
        $buf=New-Object byte[] 262144
        $left=$e.Length
        while(($n=$src.Read($buf,0,$buf.Length)) -gt 0){
          $left-=$n
          if($left -lt 0){throw "oversize"}
          $dst.Write($buf,0,$n)
        }
        if($left -ne 0){throw "truncated"}
      } finally {$dst.Dispose()}
    } finally {$src.Dispose()}
  }
} finally {$z.Dispose()}`;
export async function extract(dir){
  const exe=path.join(process.env.SystemRoot,'System32','WindowsPowerShell','v1.0','powershell.exe');
  await promisify(execFile)(exe,['-NoLogo','-NoProfile','-NonInteractive','-Command',extractCode],
    {windowsHide:true,timeout:180000,env:{...process.env,STUDIO_EXTRACT:dir,TEMP:dir,TMP:dir,TMPDIR:dir}});
}
export function verify(dir,tag){
  const incoming=path.join(dir,'new'),list=[];
  function walk(folder,prefix=''){
    for(const d of fs.readdirSync(folder,{withFileTypes:true})){
      const n=prefix+d.name;
      if(d.isDirectory())walk(path.join(folder,d.name),n+'/');
      else {check(d.isFile());list.push(n)}
    }
  }
  walk(incoming);
  const file=safe(incoming,'studio-manifest.json');
  check(fs.statSync(file).size<=512000);
  const m=read(file);
  check(m.project===project&&m.tag===tag&&m.schema===1&&m.platform==='win32-x64'&&versionKey(tag));
  const keys=Object.keys(m.files);
  check(keys.length+1===list.length&&new Set(list.map(n=>n.toLowerCase())).size===list.length);
  for(const key of ['ui/server.mjs','ui/magi.mjs','ui/upstream.mjs','ui/public/index.html','ui/public/magi.js',
      'ui/update.mjs','ui/update-files.mjs','ui/public/update.js','ui/public/update.css','launch.mjs','studio-version.json',
      'bin/tela-next.exe','bin/tela.exe','bin/tela-check.exe'])check(keys.includes(key));
  for(const name of keys){
    check(allowed(name)&&list.includes(name));
    const f=safe(incoming,name);
    check((name.startsWith('bin/')||fs.statSync(f).size<=24*1024*1024)&&sha(f)===m.files[name]);
  }
  const v=read(safe(incoming,'studio-version.json'));
  check(v.project===project&&v.tag===tag&&v.schema===1);
  return keys;
}
// A private build may retain local integrations. Never discard these on a conflict.
function adapt(root,dir,keys){
  const file=safe(root,'studio-overlay.local.json');
  if(!fs.existsSync(file))return keys;
  const local=read(file);
  for(const [k,hunks] of Object.entries(local.edits)){
    check(keys.includes(k)&&k.startsWith('ui/'),'variant');
    const f=safe(dir,k);
    let text=fs.readFileSync(f,'utf8').replace(/\r\n/g,'\n');
    for(const [from,to] of hunks){
      check(from&&text.split(from).length===2,'variant');
      text=text.replace(from,()=>to);
    }
    fs.writeFileSync(f,text);
  }
  return keys.filter(k=>!local.keep.includes(k));
}
function journal(root){return safe(root,work+'/active.json')}
export function pending(root){return fs.existsSync(journal(root))}
export function install(root,dir,keys){
  const incoming=path.join(dir,'new');
  const names=adapt(root,incoming,keys);
  const changes=[];
  for(const k of names){
    check(allowed(k));
    const f=safe(root,k);
    const before=fs.existsSync(f)?sha(f):null,after=sha(safe(incoming,k));
    if(before===after)continue;
    if(before){
      const copy=path.join(dir,'backup',k);
      fs.mkdirSync(path.dirname(copy),{recursive:true});
      fs.copyFileSync(f,copy,fs.constants.COPYFILE_EXCL);
      check(sha(copy)===before,'backup');
    }
    changes.push({k,before,after});
  }
  check(changes.some(c=>c.k==='studio-version.json'));
  changes.sort((a,b)=>Number(a.k==='studio-version.json')-Number(b.k==='studio-version.json'));
  const txn={pid:process.pid,id:path.basename(dir),changes};
  const plan=path.join(dir,'transaction.json');
  fs.writeFileSync(plan,JSON.stringify(txn),{flag:'wx'});
  fs.copyFileSync(plan,journal(root),fs.constants.COPYFILE_EXCL);
  for(const {k,before,after} of changes){
    const target=safe(root,k);
    check(before?sha(target)===before:!fs.existsSync(target),'conflict');
    fs.mkdirSync(path.dirname(target),{recursive:true});
    fs.renameSync(safe(incoming,k),target);
    check(sha(target)===after,'verify');
  }
  return changes.length;
}
export function restore(root,owner=null){
  if(!pending(root))return;
  const txn=read(journal(root));
  check(/^[0-9a-f-]{36}$/.test(txn.id)&&Number.isSafeInteger(txn.pid)&&txn.pid>0,'recovery');
  if(owner)check(owner===txn.id,'recovery');
  else {
    try{process.kill(txn.pid,0);throw Error('正在更新，请稍后重新打开工作台。')}
    catch(e){if(e.code!=='ESRCH')throw e}
  }
  const dir=safe(root,work+'/'+txn.id,true);
  for(const {k,before,after} of txn.changes.reverse()){
    check(allowed(k),'recovery');
    const target=safe(root,k);
    const now=fs.existsSync(target)?sha(target):null;
    if(now===before)continue;
    check(now===after,'recovery');
    if(before){
      const src=safe(dir,'backup/'+k);
      check(sha(src)===before,'recovery');
      const tmp=path.join(dir,randomUUID());
      fs.copyFileSync(src,tmp);
      fs.renameSync(tmp,target);
      check(sha(target)===before,'recovery');
    }else fs.unlinkSync(target);
  }
  fs.unlinkSync(journal(root));
}
export function commit(root,dir){
  check(read(journal(root)).id===path.basename(dir));
  fs.unlinkSync(journal(root));
}
