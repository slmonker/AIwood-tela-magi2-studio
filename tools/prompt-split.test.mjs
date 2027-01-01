import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {normalize} from '../ui/magi.mjs';

const source=fs.readFileSync(new URL('../ui/public/prompt-split.js',import.meta.url),'utf8');
const context=vm.createContext({Event});
vm.runInContext(source,context);
const {convert,bind}=context.studioPromptSplit;
const check=(raw,expected)=>{
  const result=convert(raw);
  assert.equal(result.text,expected.join(' || '));
  assert.equal(result.count,expected.length);
  assert.equal(convert(result.text).text,result.text);
  return result;
};

test('explicit lines take precedence over sentence marks and empty lines',()=>{
  const parts=['@图片1 看向镜头。对白：“停！等一下。”','然后走进 @视频1 的街道。','保留 @音频1 和 @image1。'];
  assert.equal(check(' \r\n'+parts.join(' \r\n\n \t\r\n')+' \n',parts).reason,'按换行');
  check('日出 || \n\n日落',['日出','日落']);
  check('甲||乙 || || 丙',['甲','乙','丙']);
  check('甲 ｜｜ 乙',['甲','乙']);
  check('甲 | 乙',['甲','乙']);
  check('甲。乙。 || 丙。丁。',['甲。乙。','丙。丁。']);
});

test('sentence fallback respects quotes, decimal points, URLs and punctuation',()=>{
  check('雨停了。她低声说：“等等！别走。”然后回头。镜头拉远？！天色渐暗；灯亮了。',
    ['雨停了。','她低声说：“等等！别走。”然后回头。','镜头拉远？！','天色渐暗；','灯亮了。']);
  check('Zoom to 1.25x. Dr. Lee says "Wait! Stay there." and smiles. Hold; Fade.',
    ['Zoom to 1.25x.','Dr. Lee says "Wait! Stay there." and smiles.','Hold;','Fade.']);
  check('看向 example.org（1.5 秒；特写）。她点头。',['看向 example.org（1.5 秒；特写）。','她点头。']);
});

test('unstructured fragments, JSON timelines and overlength edits are non-destructive',()=>{
  for(const raw of ['','  ','一条街，城市的夜景','一行。','只有一个镜头 || ','{\n"dynamic_layer":{"timeline_segments":[]}\n}',
    '  [{"x":"A. B."}]','甲'.repeat(5999)+'\n'+'乙'.repeat(6000)]){
    assert.ok(convert(raw).error);
    assert.equal(convert(raw).text,undefined);
  }
  assert.equal(convert('甲'.repeat(5996)+'\n'+'乙'.repeat(6000)).text.length,12000);
});

test('every split and undo sends a single ordinary input event, later user edits invalidate undo',()=>{
  const field=Object.assign(new EventTarget(),{value:'  A\n\n B \n',maxLength:12000,
    selectionStart:1,selectionEnd:3,selectionDirection:'backward',scrollTop:17,
    setSelectionRange(a,b,d){this.selectionStart=a;this.selectionEnd=b;this.selectionDirection=d}});
  const button={},undo={},feedback={},row={},changes=[];
  field.addEventListener('input',e=>{assert.ok(e.bubbles);changes.push(field.value)});
  const sync=bind({field,button,undo,row,feedback,windowMode:()=>''});
  const original=field.value;
  button.onclick();button.onclick();
  assert.deepEqual(changes,['A || B']);
  assert.equal(undo.hidden,false);
  undo.onclick();
  assert.deepEqual(changes,['A || B',original]);
  assert.equal(field.scrollTop,17);
  assert.equal(undo.hidden,true);
  button.onclick();
  field.value+='  edited';sync();undo.onclick();
  assert.equal(field.value,'A || B  edited');
  assert.equal(undo.hidden,true);
});

test('native upstream request keeps the exact spaced delimiter in both window modes',()=>{
  const prompt=convert('首个镜头。第二个镜头。').text;
  for(const windowMode of ['auto','manual']){
    const p=normalize({engine:'upstream',mode:'t2v',model:'w4',res:'480p',aspect:'16:9',
      fps:12.5,seconds:50,steps:16,seed:42,ram:'auto',vram:'auto',windowMode,windowFrames:65,windowOverlap:8,prompt});
    assert.equal(p.prompt,'首个镜头。 || 第二个镜头。');
    assert.equal(p.windowMode,windowMode);
  }
});
