import assert from 'node:assert/strict';
import {test} from 'node:test';
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {resolveRuntime} from '../ui/runtime.mjs';

const join=path.join;
const libs=['cudart64_12.dll','cublasLt64_12.dll'];
function studio(t){
  const root=fs.mkdtempSync(join(os.tmpdir(),'cuda12-test-'));
  t.after(()=>fs.rmSync(root,{recursive:true,force:true}));
  return root;
}
function put(dir,...files){
  fs.mkdirSync(dir,{recursive:true});
  for(const file of files)fs.writeFileSync(join(dir,file),'fixture');
  return dir;
}
test('recognize every CUDA 12.x toolkit and versioned environment variable',t=>{
  const root=studio(t);
  for(let n=0;n<=9;n++){
    const ProgramFiles=join(root,'Programs '+n);
    const bin=put(join(ProgramFiles,'NVIDIA GPU Computing Toolkit','CUDA','v12.'+n,'bin'),...libs);
    for(const env of [{ProgramFiles},{['CUDA_PATH_V12_'+n]:path.dirname(bin)}]){
      const r=resolveRuntime(root,{},{},env);
      assert.equal(r.cudaReady,true);
      assert.deepEqual(r.cudaDirs,[bin]);
      assert.deepEqual(r.cudaMissing,[]);
    }
  }
});
test('CUDA 13 alone never satisfies 12, and a partial 12 reports the exact missing name',t=>{
  const root=studio(t);
  const v13=join(root,'v13.1');
  const bin=put(join(v13,'bin','x64'),'cudart64_13.dll','cublasLt64_13.dll');
  const env={CUDA_PATH:v13};
  const r=resolveRuntime(root,{},{},env);
  assert.ok(!r.cudaReady&&r.cuda13Only);
  assert.deepEqual(r.cudaMissing,libs);
  assert.ok(!r.binDirs.includes(bin));
  const py=put(join(root,'python'),'python.exe');
  const location=put(join(py,'Lib','site-packages','torch','lib'),libs[0],'cublas64_12.dll');
  const partial=resolveRuntime(root,{},{},env);
  assert.equal(partial.cuda13Only,false);
  assert.equal(partial.cudaFiles[libs[0]],join(location,libs[0]));
  assert.deepEqual(partial.cudaMissing,[libs[1]]);
  const patch=put(join(root,'cuda12','bin'),libs[1]);
  const complete=resolveRuntime(root,{},{},env);
  assert.ok(complete.cudaReady);
  assert.deepEqual(complete.cudaDirs,[location,patch]);
  assert.equal(fs.readFileSync(join(bin,'cudart64_13.dll'),'utf8'),'fixture');
});
test('use a single pip pair in a chosen portable environment without changing Python',t=>{
  const root=studio(t);
  const python=join(put(join(root,'other'),'python.exe'),'python.exe');
  const portable=join(root,'便携 界面');
  const interpreter=put(join(portable,'python_embeded'),'python.exe');
  const site=join(interpreter,'Lib','site-packages'),nvidia=join(site,'nvidia');
  const rt=put(join(nvidia,'cuda_runtime','bin'),libs[0]);
  const blas=put(join(nvidia,'cublas','bin'),libs[1]);
  const system=put(join(root,'system'),...libs);
  const env={PATH:system};
  for(const cuda of [portable,interpreter,site,nvidia,rt,blas]){
    const result=resolveRuntime(root,{python},{cuda},env);
    assert.equal(result.python,python);
    assert.deepEqual(result.cudaDirs,[rt,blas]);
    assert.ok(result.binDirs.includes(rt)&&result.binDirs.includes(blas));
    assert.equal(result.cudaFallback,false);
  }
  const selected=resolveRuntime(root,{python},{python:portable},env);
  assert.deepEqual(selected.cudaDirs,[rt,blas]);
  assert.equal(selected.python,join(interpreter,'python.exe'));
  assert.equal(selected.refinerPython,selected.python);
  assert.deepEqual(resolveRuntime(root,{python,comfy:join(portable,'ComfyUI')},{},{}).cudaDirs,[rt,blas]);
});
test('recognize venv, Conda, torch, custom PATH, and avoid model directories',t=>{
  const root=studio(t);
  const venv=join(root,'custom');
  const scripts=put(join(venv,'Scripts'),'python.exe');
  const lib=put(join(venv,'Lib','site-packages','torch','lib'),...libs);
  const conda=put(join(root,'conda'),'python.exe');
  const bindir=put(join(conda,'Library','bin'),...libs);
  for(const python of [venv,scripts,join(scripts,'python.exe')]){
    const r=resolveRuntime(root,{},{python},{CONDA_PREFIX:conda});
    assert.equal(r.python,join(scripts,'python.exe'));
    assert.deepEqual(r.cudaDirs,[lib]);
  }
  assert.deepEqual(resolveRuntime(root,{},{},{CONDA_PREFIX:conda}).cudaDirs,[bindir]);
  const bad=put(join(root,'models','bin'),...libs);
  assert.equal(resolveRuntime(root,{},{cuda:bad},{PATH:bad}).cudaReady,false);
  const r=resolveRuntime(root,{},{cuda:bad},{PATH:scripts});
  assert.deepEqual(r.cudaDirs,[lib]);
  assert.ok(r.cudaFallback);
  const a=put(join(root,'a'),libs[0]),b=put(join(root,'b'),libs[1]);
  assert.deepEqual(resolveRuntime(root,{},{},{PATH:[a,b].join(path.delimiter)}).cudaDirs,[a,b]);
});
test('optional helper uses only verified dummy wheels and respects cancellation, licenses and preexisting files',t=>{
  const root=studio(t);
  const src=fileURLToPath(new URL('./portable_cuda.py',import.meta.url));
  const code=String.raw`
import builtins, hashlib, io, runpy, sys, urllib.request, zipfile
from pathlib import Path
app=runpy.run_path(sys.argv[1])
root=Path(sys.argv[2])
dest=root/'cuda12'/'bin'
dll='cudart64_12.dll'
calls=[]
data=io.BytesIO()
with zipfile.ZipFile(data,'w') as wheel:
    wheel.writestr('nvidia/cuda_runtime/bin/'+dll,b'dummy')
    wheel.writestr('runtime.dist-info/LICENSE.txt',b'license')
    wheel.writestr('../not-extracted.dll',b'ignore')
payload=data.getvalue()
class Reply(io.BytesIO):
    def geturl(self): return calls[-1]
def mock(url,**kw):
    calls.append(url)
    return Reply(payload)
urllib.request.urlopen=mock
builtins.input=lambda _: ''
app['install'](root,[dll])
assert not calls and not dest.exists()
builtins.input=lambda _: 'Y'
app['PACKAGES'][dll]=('test',len(payload),'a'*64,'folder')
try:
    app['install'](root,[dll])
except ValueError as e:
    assert 'SHA-256' in str(e)
else: raise AssertionError('hash mismatch')
assert not dest.exists() and not list(root.iterdir())
app['PACKAGES'][dll]=('test',len(payload),hashlib.sha256(payload).hexdigest(),'folder')
app['install'](root,[dll])
assert sorted(p.name for p in dest.iterdir())==[dll,'test-LICENSE-1.txt']
assert (dest/dll).read_bytes()==b'dummy'
assert (dest/'test-LICENSE-1.txt').read_bytes()==b'license'
(dest/dll).write_bytes(b'existing')
app['install'](root,[dll])
assert (dest/dll).read_bytes()==b'existing' and len(calls)==2
assert not (root/'not-extracted.dll').exists()
`;
  execFileSync('python',['-I','-S','-B','-X','utf8','-c',code,src,root],{windowsHide:true});
  assert.deepEqual(resolveRuntime(root,{},{},{}).cudaMissing,[libs[1]]);
});
