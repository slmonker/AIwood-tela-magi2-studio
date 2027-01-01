import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import fs from 'node:fs';
const read=file=>fs.readFileSync(new URL('../ui/public/'+file,import.meta.url),'utf8');
const html=read('index.html');
function load(language){
  const context=vm.createContext({document:{readyState:'loading',addEventListener(){}},
    localStorage:{getItem(){return language}}});
  for(const name of ['language','en-service','en-magi','en-page'])
    vm.runInContext(read(name+'.js'),context,{filename:name+'.js',timeout:2000});
  return context.studioLexicon;
}
test('local language menu offers Chinese and English without external scripts',()=>{
  assert.equal(html.match(/id="languageButton"/g).length,1);
  assert.match(html,/aria-controls="languageMenu"/);
  assert.match(html,/data-lang="zh-CN"/);
  assert.match(html,/data-lang="en"/);
  for(const name of ['language','en-magi','en-service','en-page'])assert.ok(html.includes('/'+name+'.js?'));
  assert.doesNotMatch(html,/<script[^>]+src="https?:/);
});
test('default stays Chinese and switching language covers all static labels and hints',()=>{
  const zh=load(null),en=load('en');
  assert.equal(zh.language,'zh-CN');
  assert.equal(zh.t('生成视频'),'生成视频');
  assert.equal(en.t('生成视频'),'Generate video');
  const fields=[...html.matchAll(/>([^<>]*[\u4e00-\u9fff][^<>]*)<|(?:placeholder|title|alt|aria-label)="([^"]+)"/g)];
  let count=0;
  for(const m of fields){
    const key=(m[1]||m[2]||'').replaceAll('&nbsp;','\u00a0').trim();
    if(!/[\u4e00-\u9fff]/.test(key)||['语言','语言 / Language','简体中文'].includes(key))continue;
    assert.doesNotMatch(en.t(key),/[\u4e00-\u9fff]/,key);
    count++;
  }
  assert.ok(count>195);
});
test('reference aliases, resource messages and Chinese filenames survive translation',()=>{
  const {t}=load('en');
  assert.equal(t('@图片1'),'@image1');
  assert.equal(t('@视频1'),'@video1');
  assert.equal(t('@音频1'),'@audio1');
  assert.equal(t('F:\\模型\\自动\\风景.safetensors'),'F:\\模型\\自动\\风景.safetensors');
  assert.match(t('分片为空或尚未下载完成：中文.safetensors'),/中文\.safetensors$/);
  assert.doesNotMatch(t('分片为空或尚未下载完成：中文.safetensors'),/分片为空/);
  assert.match(t('W4A8 · 41 个分片 · 主盘 F · 磁盘 1'),/41 shards/);
  assert.match(t('第 3 / 16 步 · 已提交 5 / 40 层'),/Step 3 of 16/);
  assert.equal(t('显存 自动 · 内存 自动'),'VRAM Auto · RAM Auto');
});

