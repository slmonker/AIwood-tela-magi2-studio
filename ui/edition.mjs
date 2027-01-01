// Capabilities of this binary distribution. No request, GPU name override,
// editable configuration value or environment variable can relax these gates.
import {modelRoles} from './quant.mjs';
export const edition=Object.freeze({
  id:'TELA-MAGI2-SM75',compute:7.5,experimental:true,hardwareVerified:false,
  engine:'upstream',binary:'tela-next.exe',roles:Object.freeze(['w4','i8']),
  interpolation:false,refiner:false,fitq:false,optionalVovr:true
});
export const noRtx='RTX 20 系测试版不支持 NVIDIA RTX 补帧。';
export const noRefine='此版未启用需要 BF16 的精修。';
export const wrongModel='此测试包仅开放 W4A8 和 INT8 主模型。';
export const missingEngine='SM75 引擎文件不完整，请检查 bin 中的 tela-next.exe 和 tela-check.exe。';
export const kernelError='此任务使用的 CUDA 算子与 SM75 不兼容。请确认使用 RTX 20 系测试包，并查看运行日志。';
export function prepareRequest(input){
  if(!input||typeof input!=='object'||Array.isArray(input))throw Error('生成请求无效。');
  if(input.rtx===true&&!edition.interpolation)throw Error(noRtx);
  if((input.refiner||input.refine)&&!edition.refiner)throw Error(noRefine);
  if(!edition.roles.includes(input.model))throw Error(wrongModel);
  if(input.engine!==undefined&&input.engine!==edition.engine)
    throw Error('请使用 SM75 测试版的采样设置，刷新页面后重试。');
  return {...input,engine:edition.engine,sparkMode:'grouped'};
}
export function availableRoles(items){
  return Object.fromEntries(Object.entries(items||{}).filter(([role])=>edition.roles.includes(role)));
}
export function filterLibrary(result){
  const blocked=new Set(modelRoles.filter(role=>!edition.roles.includes(role)));
  const filter=items=>Object.fromEntries(Object.entries(items).filter(([role])=>!blocked.has(role)));
  const res={...result};
  if(res.modelLabels)res.modelLabels=availableRoles(res.modelLabels);
  if(res.models)res.models=availableRoles(res.models);
  if(res.paths)res.paths=filter(res.paths);
  if(res.pathErrors)res.pathErrors=filter(res.pathErrors);
  if(res.choices)res.choices=filter(res.choices);
  if(res.prefs?.selected)res.prefs={...res.prefs,selected:filter(res.prefs.selected)};
  return res;
}
