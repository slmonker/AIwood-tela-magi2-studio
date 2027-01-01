import assert from 'node:assert/strict';
import {test} from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {discover,library,validateLora} from '../ui/library.mjs';

const split=['block.layers.2.mlp.split_linear',6144,8192];
const merge=['lora_transformer_block_layers_37_mlp_merge_linear',8192,6144];
const common=['block.layers.7.attention.linear_qkv',6144,10240];
function studio(t){
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'tela-lora-check-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
function adapter(root,name,...targets){
  const dir=path.join(root,'models','loras');
  fs.mkdirSync(dir,{recursive:true});
  const file=path.join(dir,name+'.safetensors');
  const header={__metadata__:{method:'dmd2_6step'}};
  let offset=0;
  for(const [stem,input,output] of targets){
    for(const [suffix,shape] of [['.lora_A.weight',[1,input]],['.lora_B.weight',[output,1]]]){
      const start=offset;
      offset+=shape[0]*shape[1]*2;
      header[stem+suffix]={dtype:'BF16',shape,data_offsets:[start,offset]};
    }
  }
  const text=Buffer.from(JSON.stringify(header)),prefix=Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(text.length));
  fs.writeFileSync(file,Buffer.concat([prefix,text,Buffer.alloc(offset)]));
  return file;
}

test('split/merge and mixed LoRA require the upstream engine, existing adapters stay usable',t=>{
  const root=studio(t);
  const standard=adapter(root,'普通',common);
  const specials=[adapter(root,'分流',split),adapter(root,'合并',merge),adapter(root,'混合',common,split,merge)];
  const pref=discover(root,{selected:{lora:specials[2]}});
  assert.equal(pref.choices.lora.find(x=>x.file===specials[2]).upstreamOnly,true);
  const {loras}=library(root,{}).snapshot().info;
  assert.equal(loras.length,4);
  for(const item of loras){
    assert.equal(!!item.upstreamOnly,specials.includes(item.path));
    assert.equal(validateLora(item.path,'upstream'),item.path);
    for(const engine of [undefined,'compat','fitq']){
      if(item.path===standard)assert.equal(validateLora(item.path,engine),item.path);
      else assert.throws(()=>validateLora(item.path,engine),/专家层|分流|合并/);
    }
  }
  // Re-read the actual file on submission, even for a formerly compatible item.
  adapter(root,'普通',split);
  assert.throws(()=>validateLora(standard,'compat'),/专家层|分流|合并/);
});

test('split/merge: reject edge layers, sliced factors and reversed projection dimensions',t=>{
  const root=studio(t);
  for(const [index,config] of [
    ['layers.1.mlp.split_linear',6144,8192],['layers.38.mlp.merge_linear',8192,6144],
    ['layers.5.mlp.split_linear.m0',6144,8192],['layers.8.mlp.merge_linear',6144,8192],
    ['layers.7.mlp.split_linear',8192,6144]
  ].entries()){
    const bad=adapter(root,'invalid-'+index,config);
    assert.throws(()=>validateLora(bad,'upstream'),/未识别|维度/);
  }
});

