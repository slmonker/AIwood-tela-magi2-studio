// File names and folder names are not a quantization contract. Look at the
// ordinary layers AND expert banks, including mixed and renamed distributions.
export const modelLabels=Object.freeze({
  w4:'W4A8', i8:'INT8', i4c:'INT4C · ConvRot', w3:'W3A8 · 3 bit',
  fitq135:'FITQ · 1.35 bpw', qtip2:'QTIP · 2 bit', e8p2:'E8P · 2 bit', qmix:'QTIP · 1.5 / 2 bit',
  exl2:'EXL3 · 2 bit',exl3:'EXL3 · 3 bit',exl4:'EXL3 · 4 bit',exlm:'EXL3 · 混合',
  fp8:'FP8 · E4M3', nvfp4:'NVFP4', bf16:'BF16 / FP16 / FP32', gguf:'GGUF'
});
export const modelRoles=Object.freeze(Object.keys(modelLabels));
const qkv='block.layers.0.attention.linear_qkv';
const fail=msg=>{throw Error(msg)};
const formats=Object.freeze({convrot_w4a4:'i4c',asym_w4a8_int8:'w4',w3a8_int8:'w3',
  int8_tensorwise:'i8',int8_rowwise:'i8',qtip_tcq_2bit:'qtip2',qtip_tcq_15bit:'qmix',
  quip_e8p_2bit:'e8p2',nvfp4:'nvfp4',float8_e4m3fn:'fp8',fp8_e4m3:'fp8'});
export function inspectMain(map,tensor,quant){
  const keys=Object.keys(map),has=k=>Object.hasOwn(map,k);
  if(keys.some(k=>/ep_slab_|\.codes_2bit$/.test(k)))fail('此 EntroPack 或渐进式分层权重需要专用解码器。');
  if(keys.some(k=>/\.experts\.w(?:13|2)_[qsz]$/.test(k)))fail('检测到 GPTQ 分组 INT4，暂不支持这种专家布局。请选择 INT4C 或 W4A8。');
  if(keys.some(k=>/\.W_(?:gate_up|down)\.part_\d+\./.test(k)))fail('暂不支持分块交错的 NVFP4 专家，请使用标准 NVFP4。');
  const full=keys.some(k=>k.startsWith('block.layers.39.'));
  const expert=keys.filter(k=>/^(?:block\.layers\.\d+\.mlp\.moe_mlp\.W_gate_up)(?:\.weight_idx|\.trellis|\.weight)?$/.test(k))
      .map(k=>k.replace(/\.(?:weight_idx|trellis|weight)$/,'')).sort((a,b)=>Number(a.split('.')[2])-Number(b.split('.')[2]));
  if(keys.some(k=>k.includes('.mlp.moe_mlp.'))&&!expert.length)fail('无法识别该模型的专家权重布局，请使用完整的 MAGI-2 格式。');
  function identify(base){
    const key=suffix=>base+'.'+suffix,exists=suffix=>has(key(suffix));
    const take=suffix=>tensor(key(suffix)),require=(ok,reason)=>{if(!ok)fail(base+' · '+reason)};
    function checkExperts(shape,spec){
      if(!base.includes('.moe_mlp.'))return;
      require((!full||shape?.[0]===4096)&&(spec?.num_experts==null||spec.num_experts===shape?.[0]),'专家数量不匹配，暂不支持变长剪枝模型');
    }
    if(exists('trellis')){
      const t=take('trellis'),bits=t.shape?.at(-1)/16;
      require(t.dtype==='I16'&&[2,3,4].includes(bits)&&[3,4].includes(t.shape.length)&&exists('suh')&&exists('svh'),'EXL3 分块或缩放向量不完整');
      checkExperts(t.shape);
      return 'exl'+bits;
    }
    const k=exists('weight_idx')?key('weight_idx'):exists('weight')?key('weight'):base;
    const w=tensor(k),spec=quant(base),shape=w?.shape;
    require(w&&Array.isArray(shape)&&[2,3].includes(shape.length)&&shape.every(n=>Number.isSafeInteger(n)&&n>0),'权重维度不匹配');
    checkExperts(shape,spec);
    let id;
    if(spec){
      if(!Object.hasOwn(formats,spec.format))fail('主模型暂不支持 '+String(spec.format??'未知格式').slice(0,70));
      id=formats[spec.format];
    }else if(['BF16','F16','F32'].includes(w.dtype))id='bf16';
    else if(w.dtype==='F8_E4M3')id='fp8';
    else fail('未识别量化结构，需保留原始 .comfy_quant 标记及配套文件');
    if(['i4c','w3','qtip2','qmix','e8p2'].includes(id)){
      require(spec?.convrot_groupsize===256&&spec.convrot!==false,'缺少 256 列 ConvRot 参数');
      require(['I8','U8'].includes(w.dtype),'需要打包整数权重');
      const width=shape.at(-1),cols=width*({i4c:2,w3:8/3,qtip2:4,qmix:16/3,e8p2:8})[id];
      require(cols%256===0,'列数不符合压缩布局');
      const same=(a,b)=>a?.length===b.length&&a.every((v,i)=>v===b[i]);
      const rows=shape.slice(0,-1);
      const sc=take(id==='i4c'?'weight_scale':'weight_s_channel');
      require(['F32','BF16','F16'].includes(sc?.dtype)&&(same(sc.shape,rows)||same(sc.shape,[...rows,1])),'行缩放缺失或维度错误');
      if(id!=='i4c'){
        const g=id==='w3'?16:64,rel=take('weight_s_rel');
        require(spec.group_size===g&&rel?.dtype==='F8_E4M3'&&same(rel.shape,[...rows,cols/g]),'分组缩放不匹配');
        const book=take(id==='w3'?'weight_codebook':id==='e8p2'?'weight_codebook_e8p':'weight_codebook_qtip');
        require(book?.dtype==='F32'&&same(book.shape,id==='w3'?[8]:id==='e8p2'?[256,8]:[1024,2]),'码本不匹配');
        if(id==='e8p2')require(exists('weight_idx')&&take('weight_signs')?.dtype==='U8'&&same(take('weight_signs').shape,shape),'E8P 符号面不完整');
      }
    }
    if(id==='w4')require(['I8','U8'].includes(w.dtype)&&['weight_s_rel','weight_s_channel','weight_codebook'].every(exists),'W4A8 权重不完整');
    if(id==='i8')require(w.dtype==='I8'&&exists('weight_scale'),'INT8 权重或缩放缺失');
    if(id==='nvfp4')require(w.dtype==='U8'&&exists('weight_scale')&&exists('weight_scale_2'),'NVFP4 缩放缺失');
    if(id==='fp8')require(w.dtype==='F8_E4M3','需要 E4M3 格式');
    return id;
  }
  const ordinary=identify(qkv),experts=new Set();
  // Read at most three expert shard headers for identification. The engine
  // validates all projections before sampling.
  for(const base of new Set([expert[0],expert[Math.floor(expert.length/2)],expert.at(-1)].filter(Boolean))){
    const down=base.replace(/W_gate_up$/,'W_down');
    const up=identify(base),dn=identify(down);
    if(up.startsWith('exl')!==dn.startsWith('exl'))fail('EXL3 专家上、下投影不配对');
    const group=id=>['qtip2','qmix','e8p2'].includes(id)?64:['w3','w4'].includes(id)?16:0;
    if(group(up)&&group(dn)&&group(up)!==group(dn))fail('同层专家的上、下投影使用不同的量化分组大小。');
    experts.add(up);experts.add(dn);
  }
  let role=experts.has('qmix')?'qmix':experts.size?[...experts][0]:ordinary;
  const all=new Set([ordinary,...experts]);
  if([...all].some(k=>k.startsWith('exl'))&&all.size>1)role='exlm';
  const label=all.size===1?modelLabels[role]:role==='qmix'?modelLabels.qmix+' + '+modelLabels[ordinary]:
    [...new Set([...experts,ordinary])].map(k=>modelLabels[k]).join(' + ');
  return {role,label};
}

