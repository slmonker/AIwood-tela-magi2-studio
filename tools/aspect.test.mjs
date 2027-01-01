import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {normalize,nativeArgs} from '../ui/magi.mjs';
import {upstreamArgs} from '../ui/upstream.mjs';
import {fitqArgs} from '../ui/fitq.mjs';

const ratios=['16:9','9:16','1:1','3:4','4:3','21:9'];
const presets={
  '360p':['640x352','352x640','480x480','432x576','576x432','784x336'],
  '480p':['848x480','480x848','640x640','576x768','768x576','1008x432'],
  '540p':['896x512','512x896','720x720','624x832','832x624','1120x480'],
  '720p':['1280x720','720x1280','960x960','816x1088','1088x816','1456x624']
};
const base={prompt:'明亮的山谷',model:'w4',mode:'t2v',steps:8,seed:42,seconds:5,fps:12.5,vram:12,ram:32};
const files={index:'weights',tokenizer:'tokenizer',turbo:'turbo',encoder:'encoder',wan:'wan',image:'input.png',prompt:'prompt.txt',output:'out.mp4',text:'features',resumeDir:'resume'};
const argument=(args,k)=>{
  assert.equal(args.filter(x=>x===k).length,1);
  return args[args.indexOf(k)+1];
};
test('aspect selector and server expose the same ordered list, reject unknown values',()=>{
  const html=fs.readFileSync(new URL('../ui/public/index.html',import.meta.url),'utf8');
  const menu=html.match(/<select id="aspect"[^>]*>([\s\S]*?)<\/select>/)[1];
  assert.deepEqual(Array.from(menu.matchAll(/<option value="([^"]+)"/g),m=>m[1]),ratios);
  assert.deepEqual(globalThis.magiGeometry.aspects,ratios);
  for(const aspect of ['4:5','7:3','21：9','constructor',null,undefined,[],{}])
    assert.throws(()=>normalize({...base,res:'480p',aspect}),/不支持的参数/);
  assert.throws(()=>normalize({...base,res:'1920x1080',aspect:'3:4'}),/不支持的参数/);
});
for(const [res,sizes] of Object.entries(presets)){
  test(res+' preset dimensions in native, FITQ, preview, budgeting and resume',()=>{
    for(const [i,aspect] of ratios.entries()){
      const selected={...base,res,aspect};
      const [w,h]=sizes[i].split('x').map(Number);
      const [x,y]=aspect.split(':').map(Number);
      assert.equal(w%16+h%16,0);
      if(i>=3)assert.equal(w*y,h*x);
      for(const engine of ['compat','upstream']){
        for(const mode of ['t2v','i2v','r2v']){
          const refs=mode==='r2v'?[{kind:'image',path:'D:/test/first.png'}]:[];
          const p=normalize({...selected,engine,mode,refs,animatedPreview:true,previewStep:2});
          assert.deepEqual([p.width,p.height,p.aspect],[w,h,aspect]);
          const args=engine==='upstream'?upstreamArgs(p,files):nativeArgs(p,files);
          assert.equal(argument(args,'--size'),sizes[i]);
        }
      }
      const normal=normalize({...selected,engine:'upstream',resumeEnabled:true});
      assert.equal(argument(upstreamArgs(normal,files),'--size'),sizes[i]);
      const win=normalize({...selected,engine:'upstream',windowMode:'auto',seconds:46});
      assert.equal(argument(upstreamArgs(win,files),'--size'),sizes[i]);
      const fit=normalize({...selected,engine:'fitq',model:'fitq135'});
      const args=fitqArgs('studio',{check:false},fit,files,{},'ffmpeg');
      assert.deepEqual([+argument(args,'--width'),+argument(args,'--height')],[w,h]);
      const gpu={totalMB:32768,freeMB:31000};
      for(const seconds of [5,10,15,30]){
        const p={...selected,seconds};
        assert.deepEqual(globalThis.magiBudgetPlan(gpu,p),globalThis.magiBudgetPlan(gpu,{...p,width:w,height:h}));
      }
    }
  });
}
