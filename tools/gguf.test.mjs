import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {readGGUF} from '../ui/gguf.mjs';

function u32(n){const b=Buffer.alloc(4);b.writeUInt32LE(n);return b}
function u64(n){const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b}
function str(text){const data=Buffer.from(text);return Buffer.concat([u64(data.length),data])}
function kv(key,v){
  return Buffer.concat([str(key),...(typeof v==='number'?[u32(4),u32(v)]:[u32(8),str(v)])]);
}
const round=n=>Math.ceil(n/32)*32;
const blockBytes={0:[1,4],1:[1,2],2:[32,18],8:[32,34],10:[256,84],11:[256,110],12:[256,144],14:[256,210],16:[256,66],17:[256,74],22:[256,82]};
function header(items,meta=[]){
  const parts=[Buffer.from('GGUF'),u32(3),u64(items.length),u64(meta.length),...meta];
  let size=0;
  for(const [name,type,dims,offset=size] of items){
    parts.push(str(name),u32(dims.length),...dims.map(u64),u32(type),u64(offset));
    const [elements,bytes]=blockBytes[type]??[1,1];
    size=round(offset+dims.reduce((a,n)=>a*n,1)/elements*bytes);
  }
  const data=Buffer.concat(parts);
  return {data,virtualSize:round(data.length)+size};
}

// Provide only a header, never create a real or sparse model. Trap reads
// past the virtual header so the scanner must not load tensor contents.
function inspect({data,virtualSize},cap={left:48*1024**2}){
  const saved={openSync:fs.openSync,fstatSync:fs.fstatSync,readSync:fs.readSync,closeSync:fs.closeSync};
  const f='unrelated-name.gguf';
  const fd=Symbol('GGUF header');
  let closed=false;
  try{
    fs.openSync=(name,mode)=>{assert.equal(name,f);assert.equal(mode,'r');return fd};
    fs.fstatSync=id=>{assert.equal(id,fd);return {size:virtualSize,isFile:()=>true}};
    fs.readSync=(id,b,off,n,pos)=>{
      assert.equal(id,fd);assert.ok(pos<data.length);
      return data.copy(b,off,pos,pos+n);
    };
    fs.closeSync=id=>{assert.equal(id,fd);closed=true};
    return readGGUF(f,cap);
  }finally{
    Object.assign(fs,saved);
    assert.ok(closed);
  }
}

function magi(expertType=10){
  const items=[];
  const vec=(name,size)=>items.push([name,1,[size]]);
  for(const [stream,width] of [['text',5120],['video',48],['audio',64]]){
    vec('pre_adapter.'+stream+'_embedder.weight',24576*width);
    vec('pre_adapter.'+stream+'_embedder.bias',24576);
    if(stream!=='text')vec('post_adapter.final_linear_'+stream+'.weight',24576*width);
  }
  for(let i=0;i<40;i++){
    const p='block.layers.'+i+'.',m=i<2||i>=38?3:1;
    for(const [k,count] of Object.entries({
      'attention.pre_norm.weight':m*6144,'attention.linear_g.weight':m*393216,'attention.q_norm.weight':m*128,
      'attention.k_norm.weight':m*128,'attention.sinks':64,'mhc_attn.proj.weight':m*589824,'mhc_attn.bias':24,
      'mhc_mlp.proj.weight':m*589824,'mhc_mlp.bias':24,'mlp.pre_norm.weight':18432
    }))vec(p+k,count);
    items.push([p+'attention.linear_qkv.weight',1,[6144,m*10240]],[p+'attention.linear_proj.weight',1,[8192,m*6144]]);
    if(m===3){
      items.push([p+'mlp.gate_up_proj.weight',1,[6144,98304]],[p+'mlp.down_proj.weight',1,[16384,18432]]);
    }else{
      for(const [k,dims] of Object.entries({
        split_linear:[6144,8192],merge_linear:[8192,6144],shared_gate_up_proj:[6144,4096],shared_down_proj:[2048,6144],
        modality_gate_up_proj:[6144,12288],modality_down_proj:[2048,18432]
      }))items.push([p+'mlp.'+k+'.weight',1,dims]);
      const e=p+'mlp.moe_mlp.';
      vec(e+'router.weight',2097152);vec(e+'router.expert_bias',4096);
      items.push([e+'W_gate_up',expertType,[512,4096,4096]],[e+'W_down.weight',expertType,[2048,512,4096]]);
    }
  }
  return items;
}

function qwen(){
  const meta=[kv('general.architecture','qwen35'),kv('qwen35.block_count',64),kv('qwen35.embedding_length',5120),
    kv('qwen35.feed_forward_length',17408),kv('qwen35.attention.head_count',24),kv('qwen35.attention.head_count_kv',4),
    Buffer.concat([str('tokenizer.ggml.tokens'),u32(9),u32(8),u64(3),str('sample'),str('中'),str('')]),
    Buffer.concat([str('tokenizer.ggml.token_type'),u32(9),u32(5),u64(250000),Buffer.alloc(1000000)])];
  const items=[['token_embd.weight',12,[5120,248320]],['output_norm.weight',0,[5120]]];
  for(let i=0;i<64;i++){
    const p='blk.'+i+'.';
    const m=(name,k,n)=>items.push([p+name+'.weight',12,[k,n]]);
    const v=(name,n)=>items.push([p+name,0,[n]]);
    v('attn_norm.weight',5120);v('ffn_norm.weight',5120);
    m('ffn_gate',5120,17408);m('ffn_up',5120,17408);m('ffn_down',17408,5120);
    if(i%4===3){
      m('attn_q',5120,12288);m('attn_k',5120,1024);m('attn_v',5120,1024);m('attn_output',6144,5120);
      v('attn_q_norm.weight',256);v('attn_k_norm.weight',256);
    }else{
      if(i%2){m('attn_qkv_gate',5120,16384);m('ssm_beta_alpha',5120,96)}
      else {m('attn_qkv',5120,10240);m('attn_gate',5120,6144);m('ssm_beta',5120,48);m('ssm_alpha',5120,48)}
      m('ssm_out',6144,5120);
      v('ssm_conv1d.weight',40960);v('ssm_a',48);v('ssm_dt.bias',48);v('ssm_norm.weight',128);
    }
  }
  return {items,meta};
}

test('GGUF verifies full MAGI-2 layout and detects expert types regardless of file name',()=>{
  for(const [wire,name] of [[10,'Q2_K'],[11,'Q3_K'],[16,'IQ2_XXS'],[17,'IQ2_XS'],[22,'IQ2_S'],[8,'Q8_0']]){
    const fixture=header(magi(wire));
    assert.deepEqual(inspect(fixture),{role:'gguf',label:'GGUF · '+name});
  }
  const mix=magi();
  mix.find(([k])=>k.endsWith('linear_qkv.weight'))[1]=14;
  assert.equal(inspect(header(mix)).label,'GGUF · Q2_K / Q6_K');
});
test('GGUF accepts a Qwen3.5 27B encoder and skips token metadata within the scan budget',()=>{
  const {items,meta}=qwen(),cap={left:160000};
  assert.deepEqual(inspect(header(items,meta),cap),{role:'encoder',label:'GGUF · Q4_K'});
  assert.ok(cap.left<160000&&cap.left>0);
  assert.equal(cap.headers,1);
  items.pop();
  assert.throws(()=>inspect(header(items,meta)),/缺少 blk.63/);
});
test('GGUF rejects partial models, wrong dimensions, unsupported types, incomplete payloads and split files',()=>{
  const items=magi();
  const one=header(items);
  assert.throws(()=>inspect({...one,virtualSize:one.virtualSize-32}),/未下载完整/);
  assert.throws(()=>inspect(header(items,[kv('split.count',2)])),/分片/);
  assert.throws(()=>readGGUF('magi-00001-of-00002.gguf',{left:10000}),/分片/);
  items.at(-1)[2]=[512,6144];
  assert.throws(()=>inspect(header(items)),/矩阵维度/);
  items.pop();
  assert.throws(()=>inspect(header(items)),/缺少/);
  assert.throws(()=>inspect(header([['unsupported',999,[512]]])),/不支持/);
});
test('GGUF rejects malformed input, bounds reads and ignores unrelated models',()=>{
  const item=['other',1,[32]];
  assert.equal(inspect(header([item])),null);
  const fixture=header([item]);
  const cap={left:12};
  assert.throws(()=>inspect(fixture,cap),/读取上限/);
  assert.equal(cap.truncated,true);
  assert.throws(()=>inspect(header([item,item])),/重复/);
  assert.throws(()=>inspect(header([item,['overlap',1,[32],0]])),/重叠/);
  assert.throws(()=>inspect(header([['bad',10,[15]]])),/分块/);
  assert.throws(()=>inspect(header([item],[kv('general.alignment',3)])),/对齐/);
  fixture.data.writeUInt32LE(2,4);
  assert.throws(()=>inspect(fixture),/v3/);
  fixture.data.fill(0,0,4);
  assert.throws(()=>inspect(fixture),/标识/);
});

