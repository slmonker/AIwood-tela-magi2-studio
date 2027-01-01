import fs from 'node:fs';
import path from 'node:path';

// GGUF v3, matching Seppia's gguf.cpp and format_spec. Numbers are the GGML
// wire type, elements per block and bytes per block (including block scales).
const blocks=new Map([
  [0,'F32',1,4],[1,'F16',1,2],[30,'BF16',1,2],
  [2,'Q4_0',32,18],[3,'Q4_1',32,20],[6,'Q5_0',32,22],[7,'Q5_1',32,24],[8,'Q8_0',32,34],
  [10,'Q2_K',256,84],[11,'Q3_K',256,110],[12,'Q4_K',256,144],[13,'Q5_K',256,176],[14,'Q6_K',256,210],
  [16,'IQ2_XXS',256,66],[17,'IQ2_XS',256,74],[18,'IQ3_XXS',256,98],[19,'IQ1_S',256,50],
  [20,'IQ4_NL',32,18],[21,'IQ3_S',256,110],[22,'IQ2_S',256,82],[23,'IQ4_XS',256,136],
  [29,'IQ1_M',256,56],[39,'MXFP4',32,17],[42,'Q2_0',64,18]
].map(([id,name,group,bytes])=>[id,{name,group,bytes,float:[0,1,30].includes(id)}]));
const fail=message=>{throw Error('GGUF · '+message)};
const scalarBytes=[1,1,2,2,4,4,4,1,0,0,8,8,8];
const utf8=new TextDecoder('utf-8',{fatal:true});
const maxHeader=32*1024**2;

// Bounded, positional input. Skip token strings, numeric arrays and chat
// templates without allocating their contents. Charge the actual I/O to cap.
function readHeader(fd,size,cap){
  let cursor=0,base=0,end=0;
  const page=Buffer.alloc(16384);
  function check(n){
    if(!Number.isSafeInteger(n)||n<0||n>size-cursor)fail('文件头不完整');
    if(n>maxHeader-cursor)fail('文件头超过 32 MiB 上限');
  }
  function take(n){
    check(n);
    if(cursor+n>end){
      base=cursor;
      const count=Math.min(page.length,size-base,maxHeader-base,cap.left);
      if(count<n){cap.truncated=true;fail('本次扫描已达到读取上限，请缩小目录范围')}
      const bytes=fs.readSync(fd,page,0,count,base);
      cap.left-=bytes;
      if(bytes<n)fail('文件头不完整');
      end=base+bytes;
    }
    const index=cursor-base;
    cursor+=n;
    return index;
  }
  const skip=n=>{check(n);cursor+=n};
  const u32=()=>page.readUInt32LE(take(4));
  const u64=()=>{
    const value=Number(page.readBigUInt64LE(take(8)));
    if(!Number.isSafeInteger(value))fail('整数越界');
    return value;
  };
  function name(){
    const n=u64();
    if(n<1||n>2048)fail('字段名称长度无效');
    const start=take(n);
    const s=utf8.decode(page.subarray(start,start+n));
    if(s.includes('\0'))fail('字段名称无效');
    return s;
  }
  let arrayBudget=2000000;
  function readArray(depth=1){
    const type=u32(),count=u64();
    if(type>12||depth>4||(arrayBudget-=count)<0)fail('元数据数组过大或类型无效');
    if(type===8){
      for(let i=0;i<count;i++)skip(u64());
    }else if(type===9){
      for(let i=0;i<count;i++)readArray(depth+1);
    }else skip(scalarBytes[type]*count);
  }
  function value(type,key){
    if(type>12)fail('未知元数据类型');
    if(type===9){readArray();return}
    if(type===8){
      if(key==='general.architecture')return name();
      skip(u64());return;
    }
    if(type===7){if(page[take(1)]>1)fail('无效布尔值');return}
    if(type===6||type===12){skip(scalarBytes[type]);return}
    const n=scalarBytes[type], at=take(n);
    if(n===8)return Number(type===10?page.readBigUInt64LE(at):page.readBigInt64LE(at));
    return type%2===0?page.readUIntLE(at,n):page.readIntLE(at,n);
  }
  if(u32()!==0x46554747)fail('文件标识错误');
  if(u32()!==3)fail('当前引擎仅支持 GGUF v3');
  const nt=u64(),nk=u64();
  if(!nt||nt>65536||nk>8192)fail('张量或元数据数量无效');
  const kv=new Map();
  for(let i=0;i<nk;i++){
    const key=name();
    if(kv.has(key))fail('重复的元数据字段');
    kv.set(key,value(u32(),key));
  }
  if((kv.has('split.count')&&kv.get('split.count')!==1)||
     (kv.has('split.no')&&kv.get('split.no')!==0)||
     (kv.has('split.tensors.count')&&kv.get('split.tensors.count')!==nt))
    fail('暂不支持分片 GGUF，请选择完整单文件');
  const align=kv.has('general.alignment')?kv.get('general.alignment'):32;
  if(!Number.isSafeInteger(align)||align<1||align>65536||(align&(align-1)))fail('数据对齐无效');
  const tensors=new Map();
  for(let i=0;i<nt;i++){
    const key=name(),rank=u32();
    if(!rank||rank>4||tensors.has(key))fail('张量维度或名称重复异常');
    const dims=Array.from({length:rank},u64);
    const wire=u32(),type=blocks.get(wire),offset=u64();
    if(!type)fail('当前引擎不支持此 GGML 类型 '+wire);
    const elements=dims.reduce((a,b)=>a*b,1);
    const bytes=elements/type.group*type.bytes;
    if(!Number.isSafeInteger(elements)||!elements||dims[0]%type.group||!Number.isSafeInteger(bytes))
      fail('张量分块或维度无效 '+key);
    tensors.set(key,{type,dims,offset,bytes,elements});
  }
  const dataBytes=size-Math.ceil(cursor/align)*align;
  let next=0;
  for(const {offset,bytes} of [...tensors.values()].sort((a,b)=>a.offset-b.offset)){
    if(offset<next||offset>dataBytes-bytes)fail('张量重叠或文件未下载完整');
    next=offset+bytes;
  }
  return {kv,tensors};
}

// Only projection matrices are quantizable. The native loaders ask for the
// other entries as float vectors, with exact counts irrespective of rank.
function modelType({kv,tensors}){
  const used=new Map();
  const has=key=>tensors.has(key);
  function need(key){
    const t=tensors.get(key);
    if(!t)fail('缺少 '+key);
    return t;
  }
  function vec(key,count){
    const t=need(key);
    if(!t.type.float||t.elements!==count)fail('浮点参数不匹配 '+key);
  }
  function mat(key,...dims){
    const t=need(key);
    if(t.dims.length!==dims.length||dims.some((v,i)=>v!==t.dims[i]))fail('矩阵维度不匹配 '+key);
    used.set(t.type,(used.get(t.type)||0)+t.elements);
  }
  let role;
  if(has('pre_adapter.video_embedder.weight')||has('block.layers.0.mhc_attn.proj.weight')){
    role='gguf';
    magi(has,vec,mat);
  }else if(has('token_embd.weight')&&has('blk.0.ssm_a')&&tensors.get('token_embd.weight').dims[0]===5120){
    role='encoder';
    qwen(kv,has,vec,mat,need);
  }else return null;
  let types=[...used].sort((a,b)=>b[1]-a[1]).map(([t])=>t);
  if(types.some(t=>!t.float))types=types.filter(t=>!t.float);
  const label='GGUF · '+types.slice(0,3).map(t=>t.name).join(' / ')+(types.length>3?' 等':'');
  return {role,label};
}

function magi(has,vec,mat){
  const mhc=24576;
  for(const [kind,dim] of [['video',48],['audio',64],['text',5120]]){
    vec('pre_adapter.'+kind+'_embedder.weight',mhc*dim);
    vec('pre_adapter.'+kind+'_embedder.bias',mhc);
    if(kind!=='text')vec('post_adapter.final_linear_'+kind+'.weight',mhc*dim);
  }
  for(let i=0;i<40;i++){
    const p='block.layers.'+i+'.',modal=i<2||i>=38?3:1;
    function projection(name,...dims){
      const key=p+name;
      mat(has(key+'.weight')?key+'.weight':key,...dims);
    }
    vec(p+'attention.pre_norm.weight',modal*6144);
    vec(p+'attention.linear_g.weight',modal*64*6144);
    vec(p+'attention.q_norm.weight',modal*128);
    vec(p+'attention.k_norm.weight',modal*128);
    vec(p+'attention.sinks',64);
    for(const group of ['mhc_attn','mhc_mlp']){
      vec(p+group+'.proj.weight',modal*24*mhc);
      vec(p+group+'.bias',24);
    }
    projection('attention.linear_qkv',6144,modal*10240);
    projection('attention.linear_proj',8192,modal*6144);
    vec(p+'mlp.pre_norm.weight',3*6144);
    if(modal===3){
      projection('mlp.gate_up_proj',6144,98304);
      projection('mlp.down_proj',16384,18432);
    }else{
      projection('mlp.split_linear',6144,8192);
      projection('mlp.merge_linear',8192,6144);
      projection('mlp.shared_gate_up_proj',6144,4096);
      projection('mlp.shared_down_proj',2048,6144);
      projection('mlp.modality_gate_up_proj',6144,12288);
      projection('mlp.modality_down_proj',2048,18432);
      vec(p+'mlp.moe_mlp.router.weight',4096*512);
      vec(p+'mlp.moe_mlp.router.expert_bias',4096);
      projection('mlp.moe_mlp.W_gate_up',512,4096,4096);
      projection('mlp.moe_mlp.W_down',2048,512,4096);
    }
  }
}

function qwen(kv,has,vec,mat,need){
  const prefix=(kv.get('general.architecture')??'qwen35')+'.';
  function field(key,want,fallback){
    const value=kv.get(prefix+key)??fallback;
    if(value!==want)fail('需要 Qwen3.5 27B 编码器，配置不匹配 '+key);
  }
  field('block_count',64);
  field('embedding_length',5120,5120);
  field('feed_forward_length',17408);
  field('attention.head_count',24);
  field('attention.head_count_kv',4);
  field('attention.key_length',256,256);
  field('ssm.group_count',16,16);
  field('ssm.time_step_rank',48,48);
  field('ssm.state_size',128,128);
  field('ssm.conv_kernel',4,4);
  const vocab=need('token_embd.weight').dims[1];
  if(!(vocab>=248320))fail('Qwen3.5 词表维度不兼容');
  mat('token_embd.weight',5120,vocab);
  if(has('output_norm.weight'))vec('output_norm.weight',5120);
  const qNorm=has('blk.3.attn_q_norm.weight')&&has('blk.3.attn_k_norm.weight');
  const qWidth=need('blk.3.attn_q.weight').dims[1]===12288?12288:6144;
  for(let i=0;i<64;i++){
    const p='blk.'+i+'.';
    vec(p+'attn_norm.weight',5120);
    vec(p+(has(p+'post_attention_norm.weight')?'post_attention_norm.weight':'ffn_norm.weight'),5120);
    if(i%4!==3){
      if(has(p+'attn_qkv_gate.weight'))mat(p+'attn_qkv_gate.weight',5120,16384);
      else {mat(p+'attn_qkv.weight',5120,10240);mat(p+'attn_gate.weight',5120,6144)}
      if(has(p+'ssm_beta_alpha.weight'))mat(p+'ssm_beta_alpha.weight',5120,96);
      else {mat(p+'ssm_beta.weight',5120,48);mat(p+'ssm_alpha.weight',5120,48)}
      mat(p+'ssm_out.weight',6144,5120);
      vec(p+'ssm_conv1d.weight',10240*4);
      vec(p+'ssm_a',48);
      vec(p+'ssm_dt.bias',48);
      vec(p+'ssm_norm.weight',128);
    }else{
      if(has(p+'ssm_a')||has(p+'ssm_conv1d.weight'))fail('Qwen3.5 注意力层排列不匹配');
      mat(p+'attn_q.weight',5120,qWidth);
      mat(p+'attn_k.weight',5120,1024);
      mat(p+'attn_v.weight',5120,1024);
      mat(p+'attn_output.weight',6144,5120);
      if(qNorm){vec(p+'attn_q_norm.weight',256);vec(p+'attn_k_norm.weight',256)}
    }
    mat(p+'ffn_gate.weight',5120,17408);
    mat(p+'ffn_up.weight',5120,17408);
    mat(p+'ffn_down.weight',17408,5120);
  }
}

export function readGGUF(file,cap){
  if(/-\d+-of-\d+\.gguf$/i.test(path.basename(file)))fail('暂不支持分片 GGUF，请选择完整单文件');
  if(fs.existsSync(file+'.aria2'))fail('文件尚未下载完成');
  if((cap.headers??0)>=192){cap.truncated=true;fail('文件太多，请缩小目录范围')}
  cap.headers=(cap.headers??0)+1;
  const fd=fs.openSync(file,'r');
  try{
    const stat=fs.fstatSync(fd);
    if(!stat.isFile()||!Number.isSafeInteger(stat.size)||stat.size<24)fail('文件头不完整');
    return modelType(readHeader(fd,stat.size,cap));
  }finally{fs.closeSync(fd)}
}

