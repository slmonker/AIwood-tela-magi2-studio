import {createUpdate} from './update.mjs';
import {mediaHeaderLimit} from './upstream.mjs';
import {createStudio} from './magi.mjs';
import {createTransfer} from './transfer.mjs';
import {magiGpuStatus} from './gpu.mjs';
import {previewEnv} from './preview.mjs';
import {outputStore} from './output.mjs';
import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawn, execFile } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const PUBLIC = path.join(__dirname, 'public');

const MODELS = path.join(ROOT, 'models');
const OUTPUTS = path.join(ROOT, 'outputs');
const UPLOADS = path.join(ROOT, 'uploads');
const LOGS = path.join(ROOT, 'logs');
const CACHE = path.join(ROOT, 'cache');
for (const dir of [PUBLIC, MODELS, OUTPUTS, UPLOADS, LOGS, CACHE]) fs.mkdirSync(dir, { recursive: true });

const CONFIG_PATH = path.join(ROOT, 'config.json');
const config = JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
const UI_HOST = '127.0.0.1';
config.studio=config.studio?path.resolve(ROOT,config.studio):'';
const UI_PORT = Number(process.env.TELA_UI_PORT || config.ui?.port || 3000);
const TELA_LOG = path.join(LOGS, 'tela-server.log');
const UI_LOG = path.join(LOGS, 'ui-server.log');
const runFile = promisify(execFile);
const execFileAsync = (exe,args,options={}) => runFile(exe,args,{...options,env:previewEnv(options.env||process.env)});
let shuttingDown = false;
const telaLogStream = fs.createWriteStream(TELA_LOG, { flags: 'a' });

function log(source, text) {
  const stamp = new Date().toISOString();
  const chunk = String(text ?? '');
  for (const raw of chunk.split(/\r?\n/)) {
    if (!raw) continue;
    const line = `[${stamp}] [${source}] ${raw}`;
    telaLogStream.write(line + '\n');
  }
}
log('ui', `TELA Studio starting. root=${ROOT}`);
function safeJson(res, code, value) {
  const body = JSON.stringify(value);
  res.writeHead(code, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store', 'content-length': Buffer.byteLength(body) });
  res.end(body);
}
async function readBody(req, limit = 16 * 1024 * 1024) {
  return await new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > limit) { reject(new Error(`request body exceeds ${limit} bytes`)); req.destroy(); return; }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}
async function readJson(req, limit = 16 * 1024 * 1024) {
  const raw = await readBody(req, limit);
  if (!raw.length) return {};
  try { return JSON.parse(raw.toString('utf8')); } catch (e) { throw new Error(`invalid JSON: ${e.message}`); }
}

// Older clients submit just the first frame separately. Other references use
// the bounded, job-scoped upload path in /api/magi/run.
const frameExt = /^\.(?:png|jpe?g|webp)$/i;
async function uploadFrame(req,url) {
  const ext=path.extname(url.searchParams.get('name')||'').toLowerCase();
  const limit=25*1024*1024;
  const size=Number(req.headers['content-length']);
  if(!frameExt.test(ext))throw Error('首帧仅支持 PNG、JPG 或 WebP 图片。');
  if(!Number.isSafeInteger(size)||size<1||size>limit)throw Error('首帧不能为空或超过 25 MiB。');
  const name=crypto.randomUUID()+ext;
  const bytes=await readBody(req,limit);
  if(bytes.length!==size)throw Error('首帧图片上传不完整。');
  await fsp.writeFile(path.join(UPLOADS,name),bytes,{flag:'wx'});
  return {ok:true,name,type:'image',size,url:'/uploads/'+name};
}

async function shutdownStudio() {
  if(shuttingDown)return;
  shuttingDown=true;
  try { magi.shutdown(); } catch(error) { log('ui',error.message); }
  try { await transfer.shutdown(); } catch(error) { log('ui',error.message); }
  server.close(()=>telaLogStream.end(()=>process.exit(0)));
  setTimeout(()=>process.exit(0),1500).unref();
}

// Serve only files belonging to this UI, including on upgrades of older folders.
const publicFiles = new Set([
  'index.html','update.js','update.css','budget.js','en-magi.js','en-page.js','en-service.js','language.css',
  'language.js','library.css','library.js','magi.css','magi.js','prompt-split.js','workspace.js'
]);
const MIME = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json; charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif', '.mp4': 'video/mp4', '.webm': 'video/webm', '.svg': 'image/svg+xml' };
async function serveFile(res, filePath, req) {
  let stat;
  try { stat = await fsp.lstat(filePath); } catch { return false; }
  if (!stat.isFile()) return false;
  const range = req.headers.range;
  const type = MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
  if (range && /^bytes=\d*-\d*$/.test(range)) {
    const [startRaw, endRaw] = range.replace('bytes=', '').split('-');
    let start = startRaw ? Number(startRaw) : 0;
    let end = endRaw ? Number(endRaw) : stat.size - 1;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end || start >= stat.size) { res.writeHead(416, { 'content-range': `bytes */${stat.size}` }); res.end(); return true; }
    end = Math.min(end, stat.size - 1);
    res.writeHead(206, { 'content-type': type, 'content-length': end - start + 1, 'content-range': `bytes ${start}-${end}/${stat.size}`, 'accept-ranges': 'bytes' });
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return true;
  }
  res.writeHead(200, { 'content-type': type, 'content-length': stat.size, 'cache-control': (type.startsWith('text/')||type.includes('javascript')) ? 'no-cache' : 'public, max-age=3600' });
  fs.createReadStream(filePath).pipe(res);
  return true;
}
const outputs=outputStore(ROOT,{busy:()=>Boolean(magi.busy()||shuttingDown)});
const transfer=createTransfer({root:ROOT,source:()=>magi.transferSource(),occupied:()=>Boolean(magi.busy()||shuttingDown)});
const magi=createStudio({root:ROOT,config,gpuStatus:()=>magiGpuStatus(execFileAsync),
  occupied:()=>Boolean(transfer.busy()||shuttingDown),log,outputs});
let activeWrites=0;
const updater=createUpdate({root:ROOT,port:UI_PORT,server:()=>server,log,
  occupied:()=>Boolean(activeWrites||shuttingDown||magi.busy()||transfer.busy())});
const server = http.createServer(async (req, res) => {
  let writing=false;
  try {
    res.setHeader('X-Content-Type-Options','nosniff');
    const expected=UI_HOST+':'+UI_PORT;
    if(req.headers.host!==expected||(req.headers.origin && req.headers.origin!=='http://'+expected)||
       (req.headers['sec-fetch-site'] && !['none','same-origin'].includes(req.headers['sec-fetch-site'])))return safeJson(res,403,{error:'仅允许本机工作台访问'});
    const url=new URL(req.url||'/','http://'+expected);
    if(url.pathname==='/api/studio/update'){
      if(req.method==='GET')return safeJson(res,200,updater.view());
      if(req.method!=='POST'||req.headers.origin!=='http://'+expected||req.headers['x-studio-update']!=='1'||
         !/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return safeJson(res,403,{error:'origin'});
      const input=await readJson(req,64);
      if(!input||Array.isArray(input)||typeof input!=='object'||Object.keys(input).length||url.search)
        return safeJson(res,400,{error:'invalid'});
      if(!updater.start())return safeJson(res,409,{error:'busy'});
      return safeJson(res,202,updater.view());
    }
    if(!['GET','HEAD'].includes(req.method)){
      if(updater.blocked())return safeJson(res,409,{error:'正在更新工作台，请稍后重试。'});
      activeWrites++;writing=true;
    }
    if(url.pathname==='/api/edition')return safeJson(res,200,{edition:'TELA-MAGI2-RTX',version:'0.6.5',root:ROOT});
    if(url.pathname==='/api/magi/status'&&req.method==='GET'){
      const result=await magi.status(url.searchParams.has('refresh'));
      return safeJson(res,200,{...result,transferVersion:1,transfer:transfer.get()});
    }
    if(url.pathname==='/api/magi/transfer'&&req.method==='GET'){
      try{return safeJson(res,200,url.searchParams.has('role')?await transfer.describe(url.searchParams.get('role')):{job:transfer.get()})}
      catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(['/api/magi/transfer/start','/api/magi/transfer/cancel'].includes(url.pathname)&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||'')||req.headers['x-tela-transfer']!=='1')
        return safeJson(res,403,{error:'请从本机工作台管理传输。'});
      try{
        const body=await readJson(req,1024);
        const job=url.pathname.endsWith('/start')?await transfer.start(body):transfer.cancel(body?.id);
        return safeJson(res,202,{job});
      }catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(url.pathname==='/api/magi/job'&&req.method==='GET')return safeJson(res,200,{job:magi.getJob()});
    if(url.pathname.startsWith('/api/magi/preview/'))return magi.servePreview(req,res);
    if(url.pathname==='/api/output-folder'&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))return safeJson(res,415,{error:'请使用工作台更改输出目录。'});
      const controller=new AbortController();
      const abort=()=>controller.abort();
      res.once('close',abort);
      try{
        const body=await readJson(req,20000);
        const result=await outputs.manage(body,controller.signal);
        if(!res.destroyed)return safeJson(res,200,result);
      }catch(e){if(!res.destroyed)return safeJson(res,400,{error:e.message})}
      finally{res.off('close',abort)}
      return;
    }
    if((url.pathname==='/api/magi/paths'||url.pathname==='/api/magi/refs')&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||'')||req.headers['x-tela-paths']!=='1')
        return safeJson(res,403,{error:'请在本机工作台内选择模型或素材'});
      try{
        const refs=url.pathname==='/api/magi/refs';
        const body=await readJson(req,refs?16384:65536);
        // Only this HTTP request owns its native picker. Closing a tab or
        // cancelling the fetch must not leave a modal process behind.
        const picker=body?.action==='pick'||(refs&&body?.action==='probe')?new AbortController():null;
        const disconnect=()=>picker?.abort();
        if(res.destroyed)return;
        if(picker)res.once('close',disconnect);
        try{
          const result=refs?await magi.manageRefs(body,picker?.signal):await magi.managePaths(body,picker?.signal);
          if(!res.destroyed)return safeJson(res,200,result);
        }finally{res.off('close',disconnect)}
      }
      catch(e){if(!res.destroyed)return safeJson(res,400,{error:e.message})}
      return;
    }
    if(url.pathname==='/api/magi/resume'&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))return safeJson(res,415,{error:'请从本机工作台管理断点。'});
      try{return safeJson(res,200,magi.resume(await readJson(req,4096)))}
      catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(url.pathname==='/api/magi/rtx'&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))return safeJson(res,415,{error:'请从本机工作台使用 RTX 补帧。'});
      try{
        const data=await readJson(req,4096);
        return safeJson(res,data?.action==='probe'?200:202,await magi.rtx(data));
      }catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(url.pathname==='/api/magi/vovr'&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))return safeJson(res,415,{error:'请从本机工作台使用 VOVR 超分。'});
      try{return safeJson(res,202,await magi.vovr(await readJson(req,4096)))}
      catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(url.pathname==='/api/magi/refiner'&&req.method==='POST'){
      if(!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))return safeJson(res,415,{error:'请从本机工作台使用精修。'});
      try{return safeJson(res,202,await magi.secondStep(await readJson(req,4096)))}
      catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(url.pathname==='/api/magi/run'&&req.method==='POST'){
      if(req.headers['content-type']==='application/x-tela-media'){
        if(req.headers['x-tela-drop']!=='1'){
          req.resume();return safeJson(res,403,{error:'请从本机工作台拖入素材。'});
        }
        try{return safeJson(res,202,await magi.startDrop(req))}
        catch(e){req.resume();return safeJson(res,400,{error:e.message})}
      }
      const body=await readJson(req,mediaHeaderLimit);
      if((body.mode==='r2v'||body.lastFrame||body.lora||body.refiner||body.rtx)&&!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type']||''))
        return safeJson(res,403,{error:'请从本机工作台提交参考素材'});
      if(!['check','render'].includes(body.action))throw new Error('未知操作');
      try{return safeJson(res,202,await magi.start(body,body.action==='check'))}
      catch(e){return safeJson(res,400,{error:e.message})}
    }
    if(url.pathname==='/api/magi/cancel'&&req.method==='POST')return safeJson(res,200,magi.cancel((await readJson(req)).id));
    if (url.pathname === '/api/outputs' && req.method === 'GET') return safeJson(res, 200, { files: await outputs.list() });
    if(url.pathname==='/api/upload'&&req.method==='POST'){
      try{return safeJson(res,200,await uploadFrame(req,url))}
      catch(e){req.resume();return safeJson(res,400,{error:e.message})}
    }
    if (url.pathname === '/api/shutdown' && req.method === 'POST') {
      safeJson(res, 200, { ok: true, message: 'TELA Studio backend is shutting down' });
      setTimeout(() => shutdownStudio(), 75);
      return undefined;
    }
    if(req.method!=='GET'&&req.method!=='HEAD')return safeJson(res,404,{error:'not found'});
    if (url.pathname.startsWith('/files/')) {
      const rel = decodeURIComponent(url.pathname.slice('/files/'.length));
      const file = outputs.resolveFile(url.searchParams.get('folder')||'',rel);
      if (!file) return safeJson(res,404,{error:'未找到该作品'});
      return (await serveFile(res, file, req)) ? undefined : safeJson(res, 404, { error: 'not found' });
    }
    if (url.pathname.startsWith('/uploads/')) {
      const rel = decodeURIComponent(url.pathname.slice('/uploads/'.length));
      if(!/^[-\w.]+\.(?:png|jpe?g|webp)$/i.test(rel))return safeJson(res,404,{error:'not found'});
      const file = path.resolve(UPLOADS, rel);
      if (!file.startsWith(path.resolve(UPLOADS) + path.sep)) return safeJson(res, 403, { error: 'forbidden' });
      return (await serveFile(res, file, req)) ? undefined : safeJson(res, 404, { error: 'not found' });
    }
    const publicRel = url.pathname === '/' ? 'index.html' : decodeURIComponent(url.pathname.slice(1));
    if(!publicFiles.has(publicRel))return safeJson(res,404,{error:'not found'});
    const publicFile = path.resolve(PUBLIC, publicRel);
    if (!publicFile.startsWith(path.resolve(PUBLIC) + path.sep) && publicFile !== path.join(PUBLIC, 'index.html')) return safeJson(res, 403, { error: 'forbidden' });
    if (await serveFile(res, publicFile, req)) return;
    return safeJson(res, 404, { error: 'not found' });
  } catch (e) {
    const message = e?.message || String(e);
    log('error', e?.stack || message);
    if (!res.headersSent) safeJson(res, 500, { ok: false, error: message });
    else res.end();
  } finally {
    if(writing)activeWrites--;
  }
});
server.listen(UI_PORT, UI_HOST, () => {
  const line = `TELA Studio UI running at http://${UI_HOST}:${UI_PORT}`;
  console.log(line);
  if(process.argv.includes('--open'))spawn('explorer.exe', ['http://127.0.0.1:'+UI_PORT+'/'],{windowsHide:true,stdio:'ignore',env:previewEnv(process.env)}).unref();
  fs.appendFileSync(UI_LOG, `[${new Date().toISOString()}] ${line}\n`);
  if(process.env.TELA_UPGRADE_BOOT==='1'&&process.send){
    delete process.env.TELA_UPGRADE_BOOT;
    process.send({root:ROOT,port:UI_PORT,tag:updater.current});
  }
});
process.on('SIGINT',shutdownStudio);
process.on('SIGTERM',shutdownStudio);
