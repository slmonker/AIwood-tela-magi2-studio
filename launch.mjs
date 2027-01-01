import {edition} from './ui/edition.mjs';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import fs from 'node:fs';
import path from 'node:path';
const root=path.dirname(fileURLToPath(import.meta.url));
const config=JSON.parse(fs.readFileSync(path.join(root,'config.json'),'utf8'));
delete process.env.TELA_UI_PORT;
delete process.env.TELA_PORT;
const url='http://127.0.0.1:'+config.ui.port+'/';
let occupied;
try{
 const r=await fetch(url+'api/edition',{signal:AbortSignal.timeout(1800),redirect:'error'});
 occupied=await r.json();
}catch(e){
 if(e.cause?.code!=='ECONNREFUSED'){console.error('无法确认本机端口空闲，未启动。 Could not verify the local port.');process.exit(1)}
}
if(occupied){
 if(occupied.edition!==edition.id||occupied.root!==root){console.error('端口被其他程序占用，未操作该程序。 The port is in use by another program.');process.exit(1)}
 spawn('explorer.exe',[url],{windowsHide:true,stdio:'ignore'}).unref();
}else{
 process.argv.push('--open');
 await import('./ui/server.mjs');
}
