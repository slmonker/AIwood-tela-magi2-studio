// A preview belongs to a single live render. Job snapshots expose playback
// metadata and a URL for the latest complete clip. RGB stays in this closure.
const envKey='TELA_MAGI2_PREVIEW_STEP';
export const autoReserveKey='TELA_MAGI2_AUTO_RESERVE_MIB';
const route='/api/magi/preview/';
const header=/^\[magi2\.preview\] step=([1-9]\d?) width=([1-9]\d{0,2}) height=([1-9]\d{0,2}) frames=([1-9]\d?) mode=(turbo|latent) /;
const windowHeader=/^rev=([1-9]\d{0,8}) win=([1-9]\d{0,3}) total=([1-9]\d{0,3}) stage=(seq|mix|full) offset=(0|[1-9]\d?) count=([1-9]\d?) rgb=$/;

function metadata(job,prefix){
  const match=header.exec(prefix);
  if(!match)return;
  const [step,width,height,frames]=match.slice(1,5).map(Number),mode=match[5];
  if(step<job.previewStep||step>job.progress.steps)return;
  const rest=prefix.slice(match[0].length),previous=job.preview,window=job.benchmark?.window;
  // Automatic fitting can still produce an ordinary single-window render.
  // Once a format is known, never reuse its URLs for the other format.
  if(rest==='rgb='){
    if(window==='manual'||previous?.rev||step<=(previous?.step||0)||
       width>448||height>448||frames>12)return;
    return {step,width,height,frames,mode};
  }
  const fields=windowHeader.exec(rest);
  if(!fields||window==='off'||mode!=='latent'||width>192||height>192||frames>48)return;
  const [rev,win,total]=fields.slice(1,4).map(Number);
  const stage=fields[4],offset=Number(fields[5]),count=Number(fields[6]);
  // Steps restart per window. Each revision replaces the entire composite,
  // so gaps after a dropped packet are safe and do not require a reset.
  if(total<2||total>1024||win>total||offset+count>frames||
     (stage==='full'&&(win!==total||offset!==0||count!==frames))||
     (previous&&(previous.total!==total||rev<=previous.rev)))return;
  return {step,width,height,frames,mode,rev,win,total,stage,offset,count};
}

export function previewEnv(source,step=0){
  const env={...source};
  // Both switches are scoped to one Studio render. Also strip inherited
  // mixed-case variants for CPU preflights and the independent Refiner.
  for(const k of Object.keys(env))if([envKey,autoReserveKey].includes(k.toUpperCase()))delete env[k];
  if(Number.isInteger(step)&&step>0&&step<=64)env[envKey]=String(step);
  return env;
}

export function previewSettings(input,steps){
  const {animatedPreview=false}=input;
  if(typeof animatedPreview!=='boolean')throw Error('动态预览开关必须为布尔值。');
  if(!animatedPreview)return {animatedPreview:false,previewStep:0};
  const {previewStep=Math.min(2,steps)}=input;
  if(!Number.isInteger(previewStep)||previewStep<1||previewStep>steps)
    throw Error('预览起始步应为 1 到 '+steps+' 的整数。');
  return {animatedPreview,previewStep};
}

export function previewSession(){
  let latest=null,pending=null;
  const active=job=>job?.state==='running'&&!job.check&&!job.cancelled&&job.previewStep>0;
  function begin(job,prefix){
    if(!active(job))return;
    const meta=metadata(job,prefix);
    if(!meta)return;
    const {width,height,frames}=meta;
    // Decode directly into the next frame buffer. Every RGB pixel produces
    // four unpadded base64 characters. Hold at most three across pipe reads.
    const packet={job,bytes:Buffer.allocUnsafe(width*height*frames*3)};
    let offset=0,tail='';
    pending=packet;
    return {
      write(part){
        if(pending!==packet||!active(job))return false;
        const available=packet.bytes.length-offset;
        if(part.length+tail.length>available/3*4||/[^A-Za-z0-9+/]/.test(part))return false;
        const text=tail+part,n=text.length-text.length%4;
        tail=text.slice(n);
        if(n){
          const wrote=packet.bytes.write(text.slice(0,n),offset,n/4*3,'base64');
          if(wrote!==n/4*3)return false;
          offset+=wrote;
        }
        return true;
      },
      finish(){
        if(pending!==packet)return false;
        pending=null;
        if(!active(job)||tail||offset!==packet.bytes.length)return false;
        const key=meta.rev??meta.step,url=route+job.id+'/'+key;
        latest={job,key,url,bytes:packet.bytes};
        job.preview={...meta,url};
        return true;
      },
      discard(){
        if(pending===packet)pending=null;
        packet.bytes=null;
      }
    };
  }
  function clear(job){
    if(pending?.job===job){pending.bytes=null;pending=null}
    if(latest?.job===job)latest=null;
    delete job.preview;
  }
  function respond(req,res,job){
    const headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Cross-Origin-Resource-Policy':'same-origin'};
    const reject=status=>{res.writeHead(status,headers);res.end()};
    if(!['127.0.0.1','::1','::ffff:127.0.0.1'].includes(req.socket?.remoteAddress))return reject(403);
    if(req.method!=='GET')return reject(405);
    if(!latest||!active(job)||latest.job!==job||latest.key!==(job.preview?.rev??job.preview?.step)||
       req.url!==latest.url||req.url!==route+job.id+'/'+latest.key)return reject(404);
    res.writeHead(200,{...headers,'Content-Type':'application/octet-stream','Content-Length':latest.bytes.length});
    res.end(latest.bytes);
  }
  return {begin,clear,respond};
}
