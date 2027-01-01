import fs from 'node:fs';
import path from 'node:path';

export const fitqManifest='magi2_fitq_manifest.json';
export const isFitqManifest=file=>path.basename(file).toLowerCase()===fitqManifest;
export const isFitqPart=file=>/^(?:core|moe_layer_\d+)\.safetensors$/i.test(path.basename(file));
const layers=Array.from({length:36},(_,i)=>i+2);
const check=(ok,message)=>{if(!ok)throw Error(message)};
const regular=file=>{
  const stat=fs.lstatSync(file,{throwIfNoEntry:false});
  check(stat?.isFile()&&!stat.isSymbolicLink(),stat?.isSymbolicLink()?
    '不能用链接代替模型或清单 '+path.basename(file):'缺少 '+path.basename(file));
  check(!fs.existsSync(file+'.aria2'),'文件仍在下载 '+path.basename(file));
  return stat.size;
};

// The 1.35 bpw release is a mixed-code FITQ 2.0 flagship checkpoint. The
// configuration is embedded in the manifest; a separate config.json is optional.
function checkConfig(doc){
  check(doc?.format==='magi2-fitq2-v1'&&doc.variant==='flagship'&&doc.quant_summary?.preset==='ultra',
    '仅支持 MAGI-2 FITQ 1.35 bpw 的旗舰版 Ultra 权重');
  const cfg=doc.model_config,moe=cfg?.moe;
  check(cfg?.num_layers===40&&cfg.hidden_size===6144&&cfg.video_in_channels===48&&
    cfg.text_in_channels===5120&&moe?.enabled===true&&moe.num_heads===16&&moe.num_experts===256&&
    Array.isArray(moe.moe_layers)&&moe.moe_layers.length===36&&layers.every((l,i)=>moe.moe_layers[i]===l),
    'model_config 与 MAGI-2 的 40 层旗舰版不符');
}
const codes=idx=>[[12,16,20,34].includes(idx)?'fq1':'fq1p25',idx===12||idx===37?'fq1p5':'fq1p25'];

function validate(doc){
  checkConfig(doc);
  check(Array.isArray(doc.moe_shards)&&doc.moe_shards.length===36,'需包含第 02 至 37 层共 36 个专家分片');
  const entries=new Map();
  function add(entry,name){
    check(entry?.file===name,'分片名必须是 '+name+'，且文件需与清单位于同一目录');
    check(Number.isSafeInteger(entry.bytes)&&entry.bytes>0&&typeof entry.sha256==='string'&&
      /^[a-f0-9]{64}$/i.test(entry.sha256),'分片大小或 SHA-256 字段无效 '+name);
    entries.set(name,entry.bytes);
  }
  add(doc.core_shard,'core.safetensors');
  const banks=new Map(doc.moe_shards.map(e=>[e?.layer_idx,e]));
  let moeBytes=0;
  for(const idx of layers){
    const entry=banks.get(idx),name='moe_layer_'+String(idx).padStart(2,'0')+'.safetensors';
    check(entry,'专家分片编号重复或缺少 '+name);
    const [w13,w2]=codes(idx);
    check(entry.num_heads===16&&entry.code_w13===w13&&entry.code_w2===w2,
      '该分片不符合 1.35 bpw 的混合量化布局 '+name);
    add(entry,name);
    moeBytes+=entry.bytes;
  }
  check(Number.isSafeInteger(doc.total_bytes)&&doc.total_moe_bytes===moeBytes&&
    doc.total_bytes===doc.core_shard.bytes+moeBytes,'清单中的分片字节数总和不一致');
  return entries;
}

// Discovery never opens the 37 weight files. Only stat canonical local names
// after validating every manifest entry. The worker checks tensors on load.
export function inspectFitq(file,cap){
  const role='fitq135',dir=path.dirname(file);
  const result={role,file,idx:file,expected:37,found:0,total:0,ok:false,error:''};
  try{
    check(isFitqManifest(file),'请选择 '+fitqManifest);
    const resolved=fs.realpathSync.native(dir);
    check(!/^[\\/]{2}/.test(resolved)&&resolved!==path.parse(resolved).root,'请使用本机的 FITQ 模型目录');
    const size=regular(file);
    check(size>0&&size<=256*1024,'清单为空或超过 256 KiB');
    if(cap){
      if(cap.headers++>=192||cap.left<size){cap.truncated=true;throw Error('本次扫描已达到读取上限')}
      cap.left-=size;
    }
    let doc;
    try{doc=JSON.parse(fs.readFileSync(file,'utf8'))}catch{throw Error('清单不是有效的 UTF-8 JSON 文件')}
    const entries=validate(doc);
    for(const [name,expected] of entries){
      try{
        const actual=regular(path.join(dir,name));
        check(actual===expected,name+' 大小不符，应为 '+expected+' 字节，实际为 '+actual+' 字节');
        result.total+=actual;
        result.found++;
      }catch(error){result.error||=error.message}
    }
    result.ok=result.found===result.expected;
  }catch(error){result.error=error.message}
  return result;
}

// Unified files carry the same model_config and quant_summary as JSON strings.
// Reuse the library's bounded safetensors header; never open or scan the payload.
export function inspectFitqSingle(file,header){
  const result={role:'fitq135',file,idx:file,expected:1,found:0,total:0,ok:false,error:''};
  try{
    const meta=header.__metadata__;
    check(meta?.layout==='unified_single_file','请选择合并后的 FITQ 单文件或 '+fitqManifest);
    let config,summary;
    try{
      config=JSON.parse(meta.model_config);
      summary=JSON.parse(meta.quant_summary);
    }catch{throw Error('FITQ 单文件缺少有效的 model_config 或 quant_summary')}
    checkConfig({...meta,model_config:config,quant_summary:summary});
    const size=regular(file);
    check(size===99167968404,'FITQ 1.35 bpw 官方单文件应为 99,167,968,404 字节，实际为 '+size+' 字节');
    // FITQ packs each 16 x 16 tile as 8, 10 or 12 32-bit words. Different
    // layers use different codes in the Ultra preset, common to their 16 heads.
    const words={fq1:8,fq1p25:10,fq1p5:12};
    const tensor=(name,types,shape)=>{
      const t=header[name];
      check(t&&types.includes(t.dtype)&&Array.isArray(t.shape)&&t.shape.length===shape.length&&
        shape.every((n,i)=>t.shape[i]===n)&&t.data_offsets[1]-t.data_offsets[0]===shape.reduce((a,b)=>a*b,4),
        'FITQ 分块缺失或维度不匹配 '+name);
    };
    for(const idx of layers){
      const [up,down]=codes(idx);
      for(let h=0;h<16;h++){
        for(const [key,code,n,k] of [['w13',up,4096,512],['w2',down,512,2048]]){
          const p='block.layers.'+idx+'.mlp.heads.'+h+'.'+key;
          tensor(p+'.streams',['I32','U32'],[256,n/16,k/16*words[code]]);
          tensor(p+'.s_row',['F32'],[256,n]);
          const tag=header[p+'.comfy_quant'];
          check(tag?.dtype==='U8'&&tag.shape?.length===1&&tag.shape[0]>0&&
            tag.shape[0]===tag.data_offsets[1]-tag.data_offsets[0],'FITQ 缺少量化描述 '+p);
        }
      }
    }
    result.found=1;result.total=size;result.ok=true;
  }catch(error){result.error=error.message}
  return result;
}
