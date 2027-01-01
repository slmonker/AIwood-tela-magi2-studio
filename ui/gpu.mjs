// Only nvidia-smi is needed for the Studio monitor. Do not initialize CUDA,
// load a checkpoint or reserve VRAM just to display the controls.
const targets = new Set([8.6,8.9,12]);
const number = value => /^\d+(?:\.\d+)?$/.test(value) ? Number(value) : null;
const uuidPattern = /^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
const common = ['index','uuid','pci.bus_id','name','driver_version',
  'memory.total','memory.used','memory.free','utilization.gpu','temperature.gpu'];

export function inferGeForce(name) {
  // Only use the name when an older driver cannot report compute_cap.
  // Do not confuse RTX 4000 Ada / Quadro RTX 5000 with GeForce 40 / 50.
  const id = /^(?:NVIDIA\s+)?(?:GeForce\s+)?RTX\s*(20|30|40|50)[1-9]\d(?:\s|Ti|$)/i.exec(name)?.[1];
  return ({20:7.5,30:8.6,40:8.9,50:12})[id] ?? null;
}

function parseRows(stdout, fields) {
  const rows=[];
  for (const line of stdout.split(/\r?\n/)) {
    const parts=line.split(',').map(x=>x.trim());
    if(parts.length!==fields.length || !/^\d+$/.test(parts[0])) continue;
    const record=Object.fromEntries(fields.map((key,i)=>[key,parts[i]]));
    const cap=number(record.compute_cap);
    rows.push({
      available:true,index:Number(record.index),name:record.name,
      uuid:uuidPattern.test(record.uuid)?record.uuid:null,bus:record['pci.bus_id'],
      computeCap:cap||inferGeForce(record.name),inferred:!cap,
      driver:record.driver_version,totalMB:number(record['memory.total']),
      usedMB:number(record['memory.used']),freeMB:number(record['memory.free']),
      utilization:number(record['utilization.gpu']),temperatureC:number(record['temperature.gpu'])
    });
  }
  return rows;
}

function select(rows,env) {
  if(!rows.length)return {available:false,error:'未读取到 NVIDIA 显卡，请检查驱动和 nvidia-smi。'};
  const visible=env.CUDA_VISIBLE_DEVICES;
  let selected;
  if(visible!==undefined){
    const first=visible.split(',')[0].trim();
    if(/^GPU-[a-f0-9-]+$/i.test(first)){
      const found=rows.filter(row=>row.uuid?.toLowerCase().startsWith(first.toLowerCase()));
      if(found.length===1)selected=found[0];
    }else if(/^\d+$/.test(first)){
      // CUDA's default FASTEST_FIRST ordinal can differ from nvidia-smi.
      // Never override a numeric multi-GPU mask with a guessed device.
      if(rows.length>1 && (env.CUDA_DEVICE_ORDER!=='PCI_BUS_ID' ||
         rows.some(r=>!/^\w+:\w+:\w+\.\d+$/.test(r.bus))))
        return {available:false,error:'多卡环境下请使用 GPU UUID 指定 CUDA_VISIBLE_DEVICES，或设置 CUDA_DEVICE_ORDER=PCI_BUS_ID。'};
      selected=[...rows].sort((a,b)=>a.bus.localeCompare(b.bus))[Number(first)];
    }
    if(!selected)return {available:false,error:'CUDA_VISIBLE_DEVICES 未指向可用显卡，请检查设备设置。'};
  }else{
    // Rank by installed memory, never current load. A busy device must not
    // cause Studio to switch GPUs between the resource check and the render.
    selected=[...rows].sort((a,b)=>
      Number(targets.has(b.computeCap))-Number(targets.has(a.computeCap)) ||
      (b.totalMB||0)-(a.totalMB||0) || b.computeCap-a.computeCap || a.index-b.index)[0];
  }
  if(rows.length>1&&!selected.uuid)return {available:false,error:'无法确认当前显卡的 UUID，请检查 NVIDIA 驱动。'};
  const {uuid,bus,...gpu}=selected;
  gpu.count=rows.length;
  // NVIDIA CUDA 12.8 release notes, Table 2 (Windows minor compatibility).
  // https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/
  const version=number(gpu.driver);
  gpu.driverHint=version!==null&&version<528.33
    ? '驱动较旧，建议更新 NVIDIA 驱动后再生成。' : '';
  // The render process sees precisely the card checked here. Keep the UUID
  // out of HTTP responses, user logs and the stored configuration.
  if(uuid)Object.defineProperty(gpu,'deviceUUID',{value:uuid});
  return gpu;
}

export async function magiGpuStatus(run,env=process.env){
  for(const fields of [[...common,'compute_cap'],common]){
    try{
      const {stdout}=await run('nvidia-smi',['--query-gpu='+fields.join(','),'--format=csv,noheader,nounits'],
        {timeout:5000,windowsHide:true});
      const rows=parseRows(stdout,fields);
      if(rows.length)return select(rows,env);
    }catch{}
  }
  return {available:false,error:'无法读取显卡状态，请检查 NVIDIA 驱动和 nvidia-smi。'};
}

export function gpuIssue(gpu){
  if(gpu.computeCap===7.5)
    return '此版本不支持 RTX 20 系列（计算能力 7.5）生成视频。可以预检模型，生成需使用 RTX 30、40 或 50 系列。';
  if(!targets.has(gpu.computeCap))return gpu.computeCap
    ?'当前显卡的计算能力为 '+gpu.computeCap.toFixed(1)+'，此版本支持 8.6、8.9 和 12.0。'
    :'无法识别显卡计算能力，请更新 NVIDIA 驱动后重试。';
  return '';
}
