import fs from 'node:fs';
import path from 'node:path';

const sub=(base,...parts)=>base?path.join(base,...parts):'';
const parent=file=>file?path.dirname(file):'';
const unique=items=>[...new Map(items.filter(Boolean).map(p=>[p.toLowerCase(),p])).values()];
const clean=v=>typeof v==='string'?v.trim().replace(/^"(.*)"$/,'$1'):'';
const modelFolder=/(?:^|[\\/])(?:models?|checkpoints|diffusion_models|text_encoders|vae|loras|MAGI-?2-(?:W[34]A8|INT4|INT8|NVFP4|FP8|BF16|QTIP|Q2|E8P|EXL3|GGUF)[^\\/]*)(?:[\\/]|$)/i;

// Resolve only named programs and dependency files. Never enumerate a model tree
// or execute a candidate to learn its version during status checks.
export function resolveRuntime(root,config={},overrides={},env=process.env){
  root=path.resolve(root);
  const absolute=value=>{
    const p=clean(value);
    if(!p||/[;\0\r\n]/.test(p)||/^[a-z]:(?![\\/])/i.test(p))return '';
    return path.resolve(root,p);
  };
  const comfy=absolute(config.comfy);
  const blocked=unique([absolute(config.magi),sub(comfy,'models'),sub(root,'models')]);
  const safe=p=>{
    if(!p||modelFolder.test(p)||/[\\/]WindowsApps[\\/]/i.test(p))return false;
    const key=p.toLowerCase();
    return !blocked.some(dir=>key===dir.toLowerCase()||key.startsWith(dir.toLowerCase()+path.sep));
  };
  const exists=(p,directory=false)=>{
    if(!safe(p))return false;
    try{
      const st=fs.statSync(p);
      return (directory?st.isDirectory():st.isFile())&&safe(fs.realpathSync.native(p));
    }catch{return false}
  };
  const first=list=>unique(list).find(p=>exists(p))||'';
  const bin=sub(root,'bin');
  const pathDirs=unique((env.PATH||'').split(path.delimiter).map(clean)
    .filter(p=>path.isAbsolute(p)&&!/^\\\\/.test(p)).map(absolute).filter(safe));
  const programs=absolute(env.ProgramFiles),local=absolute(env.LOCALAPPDATA);
  const drive=path.parse(absolute(env.SystemRoot)||root).root;
  const studioOverride=absolute(overrides.studio),studioConfig=absolute(config.studio);
  const studios=unique([studioOverride,studioConfig,sub(root,'TELA-Studio-NoModels'),
    absolute(env.TELA_STUDIO_ROOT),absolute(env.TELA_STUDIO),sub(parent(root),'TELA-Studio-NoModels'),
    sub(programs,'TELA Studio'),sub(programs,'TELA-Studio-NoModels'),
    ...pathDirs.filter(p=>path.basename(p).toLowerCase()==='bin'&&/tela.*studio/i.test(parent(p))).map(parent)]);
  const studio=studios.find(dir=>dir.toLowerCase()!==root.toLowerCase()&&exists(sub(dir,'bin','tela.exe')))||'';

  const pythonNames=dir=>!dir?[]:/[\\/]python3?\.exe$/i.test(dir)?[dir]:
    [sub(dir,'python.exe'),sub(dir,'python3.exe')];
  const embedded=dir=>['python_embeded','python_embedded'].map(name=>sub(dir,name));
  const envPython=dir=>[dir,sub(dir,'Scripts'),...embedded(dir),sub(dir,'.venv','Scripts'),sub(dir,'venv','Scripts')];
  const specified=unique([absolute(overrides.python),absolute(config.python)].flatMap(envPython));
  const pythonCandidates=unique([
    ...specified,
    ...embedded(comfy),...embedded(parent(comfy)),sub(comfy,'.venv','Scripts'),sub(comfy,'venv','Scripts'),
    bin,sub(root,'python'),...embedded(root),sub(root,'runtime','python'),
    absolute(env.TELA_PYTHON),absolute(env.PYTHONHOME),sub(absolute(env.VIRTUAL_ENV),'Scripts'),
    absolute(env.CONDA_PREFIX),sub(absolute(env.USERPROFILE),'miniconda3'),sub(absolute(env.ProgramData),'miniconda3'),
    ...['314','313','312','311','310','39'].flatMap(v=>[sub(local,'Programs','Python','Python'+v),sub(programs,'Python'+v)]),
    ...pathDirs,sub(root,'.venv','Scripts'),sub(root,'venv','Scripts')
  ].flatMap(pythonNames));
  const python=first(pythonCandidates);

  const tools=absolute(overrides.tools);
  const media=name=>{
    const exe=name+'.exe',key=name.toUpperCase();
    const envFiles=[env['TELA_'+key],env[key+'_PATH'],env[key]].map(absolute)
      .filter(p=>path.basename(p).toLowerCase()===exe);
    const dirs=[tools,sub(tools,'bin'),sub(studioOverride,'bin'),sub(studioConfig,'bin'),bin];
    const fallback=[sub(studio,'bin'),sub(absolute(env.FFMPEG_HOME),'bin'),sub(drive,'ffmpeg','bin'),
      sub(programs,'ffmpeg','bin'),sub(local,'Microsoft','WinGet','Links'),...pathDirs];
    return first([...dirs.map(d=>sub(d,exe)),...envFiles,...fallback.map(d=>sub(d,exe))]);
  };
  const ffmpeg=media('ffmpeg'),ffprobe=media('ffprobe');

  const refinerPython=first([absolute(overrides.python),absolute(config.refinerPython)].flatMap(envPython).flatMap(pythonNames))||python;
  // Both native executables import these exact names. A driver reporting CUDA
  // 13 does not tell us whether the CUDA 12 runtime is installed alongside it.
  const dlls=['cudart64_12.dll','cublasLt64_12.dll'];
  const toolkit=sub(programs,'NVIDIA GPU Computing Toolkit','CUDA');
  const versions=major=>Array.from({length:10},(_,i)=>major+'.'+(9-i));
  const toolkitBins=(base,major)=>versions(major).map(v=>sub(base,'v'+v,'bin'));
  const envBins=major=>versions(major).map(v=>absolute(env['CUDA_PATH_V'+v.replace('.','_')]));
  const groups=[];
  const add=(...dirs)=>{
    const group=unique(dirs.filter(safe));
    if(group.length)groups.push(group);
  };
  const addSite=site=>{
    add(sub(site,'torch','lib'));
    add(sub(site,'nvidia','cuda_runtime','bin'),sub(site,'nvidia','cublas','bin'));
  };
  const addPrefix=prefix=>{
    add(sub(prefix,'Library','bin')); // Conda
    addSite(sub(prefix,'Lib','site-packages'));
  };
  const addPython=exe=>{
    const dir=parent(exe);
    addPrefix(path.basename(dir).toLowerCase()==='scripts'?parent(dir):dir);
  };
  const addLocation=location=>{
    const dir=absolute(location);
    if(!dir)return;
    add(sub(dir,'bin'));add(dir);
    if(/^cuda$/i.test(path.basename(dir)))toolkitBins(dir,12).forEach(d=>add(d));
    // A folder chosen in the CUDA field may be an existing portable Python
    // installation. Reuse its libraries without changing the active interpreter.
    addPrefix(dir);
    for(const p of [...embedded(dir),sub(dir,'python'),sub(dir,'.venv'),sub(dir,'venv')])addPrefix(p);
    if(/^scripts$/i.test(path.basename(dir)))addPrefix(parent(dir));
    if(/^site-packages$/i.test(path.basename(dir)))addSite(dir);
    if(/^torch$/i.test(path.basename(dir)))add(sub(dir,'lib'));
    if(/^nvidia$/i.test(path.basename(dir)))addSite(parent(dir));
    if(/^nvidia$/i.test(path.basename(parent(dir))))addSite(parent(parent(dir)));
    if(/^nvidia$/i.test(path.basename(parent(parent(dir)))))addSite(parent(parent(parent(dir))));
  };
  addLocation(overrides.cuda);
  const selectedDirs=new Set(groups.flat().map(d=>d.toLowerCase()));
  add(sub(studioOverride,'bin'));
  addLocation(config.cuda);
  add(sub(studioConfig,'bin'));add(bin);
  if(overrides.python&&python)addPython(python);
  addLocation(env.TELA_CUDA);
  for(const v of [...envBins(12),absolute(env.CUDA_PATH),absolute(env.CUDA_HOME)]){
    add(sub(v,'bin'));add(v);
  }
  toolkitBins(toolkit,12).forEach(d=>add(d));
  add(sub(studio,'bin'));add(sub(root,'cuda12','bin'));
  pathDirs.forEach(d=>add(d));
  // The first system python.exe may not be the one that contains cu12.
  // Probe only known paths. Do not activate any environment or import torch.
  unique([python,refinerPython,...pythonCandidates]).filter(p=>exists(p)).forEach(addPython);
  const available=new Map();
  const has=(dir,dll)=>{
    const file=sub(dir,dll);
    if(!available.has(file))available.set(file,exists(file));
    return available.get(file);
  };
  const candidates=unique(groups.flat());
  const locate=dirs=>dlls.map(dll=>dirs.find(d=>has(d,dll)));
  // Prefer a self-contained distribution, including two separate NVIDIA wheels
  // under the same site-packages, before falling back to a split PATH.
  const chosen=groups.find(dirs=>locate(dirs).every(Boolean));
  const found=locate(chosen||candidates);
  const cudaDirs=unique(found);
  const cudaMissing=dlls.filter((_,i)=>!found[i]);
  const cudaReady=!cudaMissing.length;
  const cudaFiles=Object.fromEntries(dlls.map((dll,i)=>[dll,sub(found[i],dll)]));
  const cudaFallback=!!clean(overrides.cuda)&&cudaReady&&cudaDirs.some(d=>!selectedDirs.has(d.toLowerCase()));
  const cuda13Only=!cudaDirs.length&&unique([...candidates,...toolkitBins(toolkit,13),
    ...toolkitBins(absolute(overrides.cuda),13),
    ...envBins(13).map(v=>sub(v,'bin'))]).some(dir=>[dir,sub(dir,'x64')].some(d=>
      has(d,'cudart64_13.dll')||has(d,'cublasLt64_13.dll')));
  const binDirs=unique([bin,...cudaDirs,parent(ffmpeg),parent(ffprobe),sub(studio,'bin')])
    .filter(d=>exists(d,true));
  const lib=cudaReady?cudaDirs[0]:'';
  const cuda=path.basename(lib).toLowerCase()==='bin'?parent(lib):lib;
  // NVIDIA's Python wheel is optional. Discover it without starting Python,
  // loading CUDA, or changing the interpreter used for generation.
  const rtxCandidates=unique([absolute(env.TELA_RTX_PYTHON),absolute(config.rtxPython),refinerPython,python,
    ...embedded(root),...embedded(parent(comfy)),...embedded(comfy),sub(root,'runtime','python'),
    sub(root,'python'),sub(root,'.venv','Scripts'),sub(comfy,'.venv','Scripts'),
    ...pathDirs].flatMap(pythonNames));
  const rtxPython=rtxCandidates.find(exe=>{
    if(!exists(exe))return false;
    const dir=parent(exe);
    const prefix=path.basename(dir).toLowerCase()==='scripts'?parent(dir):dir;
    const site=sub(prefix,'Lib','site-packages');
    return ['nvvfx/effects/video_frame_generation.py','nvvfx/libs/nvVFXVideoFrameGeneration.dll',
      'numpy/__init__.py','torch/lib/torch_cuda.dll'].every(part=>exists(sub(site,part)));
  })||'';
  const fitqPython=unique([absolute(env.TELA_FITQ_PYTHON),refinerPython,python,rtxPython,...pythonCandidates]).find(exe=>{
    if(!exists(exe))return false;
    const dir=parent(exe),site=sub(path.basename(dir).toLowerCase()==='scripts'?parent(dir):dir,'Lib','site-packages');
    return ['torch/lib/torch_cuda.dll','numpy/__init__.py','einops/__init__.py','safetensors/__init__.py'].every(name=>exists(sub(site,name)));
  })||'';
  return {python,refinerPython,rtxPython,fitqPython,ffmpeg,ffprobe,cuda,studio,binDirs,cudaReady,cudaMissing,cudaDirs,cudaFiles,cuda13Only,cudaFallback};
}

// Called only by the optional CUDA launcher. Read runtime preferences directly,
// without creating a Studio session, opening model files or starting a server.
export function savedRuntime(root){
  const read=name=>JSON.parse(fs.readFileSync(path.join(root,name),'utf8'));
  const overrides=fs.existsSync(path.join(root,'paths.local.json'))?read('paths.local.json').runtime:{};
  return resolveRuntime(root,read('config.json'),overrides);
}
