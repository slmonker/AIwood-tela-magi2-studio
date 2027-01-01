@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
title TELA - Optional CUDA 12 runtime for this folder
set "TELA_NODE="
for %%N in ("node.exe" "bin\node.exe" "node\node.exe" "nodejs\node.exe" "runtime\node.exe" "runtime\node\node.exe" "runtime\nodejs\node.exe") do if not defined TELA_NODE if exist "%%~fN" (
  "%%~fN" -e "process.exit(Number(process.versions.node.split('.')[0])>=18?0:1)" >nul 2>&1
  if not errorlevel 1 set "TELA_NODE=%%~fN"
)
if not defined TELA_NODE for /f "delims=" %%N in ('"%SystemRoot%\System32\where.exe" $PATH:node.exe 2^>nul') do if not defined TELA_NODE (
  "%%~fN" -e "process.exit(Number(process.versions.node.split('.')[0])>=18?0:1)" >nul 2>&1
  if not errorlevel 1 set "TELA_NODE=%%~fN"
)
if not defined TELA_NODE (
  echo Node.js 18 or newer is required. Add Node to PATH or place node.exe in the bin folder.
  popd
  pause
  exit /b 1
)
"%TELA_NODE%" --input-type=module -e "import {savedRuntime} from './ui/runtime.mjs'; import {spawnSync} from 'node:child_process'; const r=savedRuntime(process.cwd()); if(r.cudaReady){ console.log('CUDA 12 already found. No download needed.',...r.cudaDirs); } else if(!r.python){ console.error('Select Python in Studio first. No download started.'); process.exitCode=1; } else { const p=spawnSync(r.python,['-I','-S','-B','-X','utf8','tools/portable_cuda.py','--missing',...r.cudaMissing],{stdio:'inherit'}); if(p.error)console.error(p.error.message); process.exitCode=p.status??1; }"
set "RESULT=%ERRORLEVEL%"
popd
pause
exit /b %RESULT%
