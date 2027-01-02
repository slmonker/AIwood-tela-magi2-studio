@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
title TELA Studio - MAGI-2
if not exist "%CD%\cache\tmp" mkdir "%CD%\cache\tmp"
if not exist "%CD%\cache\tmp" exit /b 1
set "TEMP=%CD%\cache\tmp"
set "TMP=%TEMP%"
set "TMPDIR=%TEMP%"
set "PYTHONDONTWRITEBYTECODE=1"
set "NODE_COMPILE_CACHE=%CD%\cache\node"
set "CUDA_CACHE_PATH=%CD%\cache\cuda"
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
"%TELA_NODE%" "%CD%\launch.mjs"
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
