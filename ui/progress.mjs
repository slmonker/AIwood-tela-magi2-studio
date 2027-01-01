// Demultiplex before truncating any log line. A preview can span hundreds of
// pipe reads. Never send its tail to the normal log, even when not enabled.
const previewHeaderLimit=192; // Includes optional window metadata and " rgb=".
export function readLines(stream,receive,openPreview){
  let text='',packet=null,privateLine=false,skip=false,orphan=false;
  function discard(){
    packet?.discard();
    packet=null;
    text='';
    skip=true;
  }
  function piece(part){
    if(skip||!part)return;
    if(!packet&&text.length<previewHeaderLimit){
      const head=text+part.slice(0,previewHeaderLimit-text.length);
      if(head.startsWith('[magi2.preview]')){
        privateLine=true;
        const start=head.indexOf(' rgb=');
        if(start<0){
          if(head.length===previewHeaderLimit)return discard();
          text=head;
          return;
        }
        const end=start+5;
        packet=openPreview?.(head.slice(0,end));
        if(!packet)return discard();
        part=part.slice(end-text.length);
        text='';
      }
    }
    if(packet){
      if(!packet.write(part))discard();
    }else if(text.length+part.length>8192)discard();
    else text+=part;
  }
  function flush(){
    if(privateLine){
      try{orphan=!packet?.finish()}catch{discard();orphan=true}
    }else if(skip||/magi2\.prev|rgb=|[A-Za-z0-9+/]{128}/i.test(text)){
      orphan=true;
    }else if(text&&!(orphan&&/^[A-Za-z0-9+/=]+$/.test(text))){
      orphan=false;
      receive(text);
    }
    text='';
    packet=null;
    privateLine=skip=false;
  }
  stream.setEncoding('utf8');
  stream.on('data',chunk=>{
    const parts=chunk.split(/[\r\n]+/);
    for(let i=0;i<parts.length;i++){
      if(i)flush();
      try{piece(parts[i])}catch{discard()}
    }
  });
  stream.once('end',flush);
  stream.once('close',discard);
}

const stages={
  start:'原生引擎运行中',load:'正在加载模型',encode:'正在编码输入',prepare:'正在准备采样',
  sample:'正在采样',decode:'正在解码',save:'正在保存视频'
};
const order=Object.keys(stages);
export function beginProgress(job,steps){
  job.progress={phase:'start',steps,completed:0,layer:0,layers:0};
  job.stage=stages.start;
}

// A unit is one local sampling step in one window. Its place in the
// timeline depends on whether this pass traverses steps or windows first.
function windowLayer(job,line){
  const p=job.progress;
  if(job.state!=='running'||job.cancelled||job.engine!=='upstream'||job.check||
     !['auto','manual'].includes(job.benchmark?.window)||p?.phase!=='sample'||p.completed>=p.steps)return;
  const packet=/^@TELA_WINDOW (seq|mix) ([1-9]\d{0,3}) ([1-9]\d{0,3}) ([1-9]\d{0,2}) (\d{1,3}) (\d{1,6}) ([1-9]\d{0,3}) ([1-9]\d{0,3})$/.exec(line);
  if(!packet)return;
  const phase=packet[1], [win,total,step,seqSteps,unit,layer,layers]=packet.slice(2).map(Number);
  if(total<2||total>1024||win>total||step>p.steps||seqSteps>p.steps||
     layers!==p.layers||layer>layers||(step<=seqSteps)!==(phase==='seq'))return;
  const expected=phase==='seq'?(win-1)*seqSteps+step-1:(step-1)*total+win-1;
  if(unit!==expected||Math.floor(unit/total)!==p.completed)return;
  const prev=p.window;
  if(prev&&(prev.total!==total||prev.seqSteps!==seqSteps||unit<prev.unit||
     (unit===prev.unit&&layer<=prev.layer)))return;
  if(!prev&&p.layer>0)return;
  // Only the engine's synchronized @TELA_PROGRESS step changes completed,
  // sample timing or ETA. Keep the physical layer count for Spark stats.
  p.window={phase,win,total,step,seqSteps,unit,layer,layers};
  p.layer=layer;
}

// MAGI-2 emits the zero-based step while weights stream, then the count of
// completed steps after GPU synchronization. Never count the last layer as a step.
export function progressEvent(job,line,now=Date.now()){
  if(line.startsWith('@TELA_WINDOW')){
    windowLayer(job,line);
    return true;
  }
  const event=/^@TELA_PROGRESS (load|encode|prepare|sample|layer|step|decode|save) (\d{1,3}) (\d{1,3}) (\d{1,4}) (\d{1,4})$/.exec(line);
  const p=job.progress;
  if(!event){
    if(!p||job.state!=='running'||job.cancelled)return false;
    // Keep both messages in the log. The engine reports each dispatch after
    // synchronization, immediately before it advances the completed-step count.
    const weights=/^\[magi2\.memory\] vram_mib=(\d{1,8}) pinned_mib=(\d{1,8}) streamed_mib=(\d{1,8})$/.exec(line);
    if(weights&&!p.weights&&p.completed===0){
      const [vram,pinned,streamed]=weights.slice(1).map(Number);
      p.weights={vram,pinned,streamed};
    }
    if(p.phase!=='sample')return false;
    const report=/^\[magi2\.spark\] step=(\d{1,3})\/(\d{1,3}) mode=(grouped|classic|warmup|off|full|unsupported) path=(spark_fp8|spark_int8|dense) routed=(\d{1,4})\/(\d{1,4}) ms=(\d{1,10})$/.exec(line);
    if(report){
      const [,n,total,mode,path,r,count,time]=report;
      const step=+n,routed=+r,layers=+count,ms=+time;
      const expected=mode==='grouped'?layers-1:mode==='classic'?layers:0;
      if(+total===p.steps&&step===p.completed+1&&step<=p.steps&&step>(p.dispatch?.step||0)&&
         layers>0&&(!p.layers||layers===p.layers)&&routed===expected&&(path==='dense')===(routed===0)){
        p.dispatch={step,mode,path,routed,layers,ms};
        const bucket=mode==='warmup'?'warmup':routed?'sparse':'dense';
        p.timing??={};
        const stats=p.timing[bucket]??={steps:0,ms:0};
        stats.steps++;
        stats.ms+=ms;
      }
    }
    return false;
  }
  if(!p||job.state!=='running'||job.cancelled)return true;
  const kind=event[1], [step,total,layer,layers]=event.slice(2).map(Number);
  const phase=kind==='step'||kind==='layer'?'sample':kind;
  if(order.indexOf(phase)<order.indexOf(p.phase))return true;
  if(phase==='sample'){
    if(total!==p.steps||step>total||step<p.completed)return true;
    if(kind==='sample'&&(step!==0||p.phase==='sample'))return true;
    if(kind==='layer'&&(p.window||step>=total||layer<1||layer>layers||(step===p.completed&&layer<=p.layer)))return true;
    if(kind==='step'&&step<=p.completed)return true;
    if(!p.sampleStart)p.sampleStart=now;
    if(step>p.completed){
      p.completed=step;
      p.lastStep=now;
      p.layer=0;
      if(p.window&&(step===p.steps||p.window.unit+1!==step*p.window.total||p.window.layer!==p.window.layers))delete p.window;
    }
    if(layers)p.layers=layers;
    if(kind==='layer')p.layer=layer;
  }else if(phase==='decode'||phase==='save'){
    p.completed=p.steps;
    p.layer=0;
    delete p.window;
  }
  p.phase=phase;
  job.stage=stages[phase];
  return true;
}
