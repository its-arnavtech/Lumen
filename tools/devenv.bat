@echo off
rem Lumen developer shell for Windows: MSVC + the pip-installed CUDA toolchain.
rem
rem   tools\devenv.bat                      opens nothing, just sets up this cmd.exe
rem   tools\devenv.bat cmake --build build  runs one command inside the environment
rem
rem Expects the venvs described in ENVIRONMENT.md at the repository root:
rem   .cuda  nvcc 13.5 + cmake + ninja (pip wheels)
rem   .venv  Python with PyTorch (denoiser) - optional, only added to PATH
rem Override the Visual Studio location with LUMEN_VCVARS if it is not the default.

set "LUMEN_ROOT=%~dp0.."
for %%I in ("%LUMEN_ROOT%") do set "LUMEN_ROOT=%%~fI"

if not defined LUMEN_VCVARS set "LUMEN_VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VSCMD_VER (
  if exist "%LUMEN_VCVARS%" (
    call "%LUMEN_VCVARS%" >nul
  ) else (
    echo devenv: vcvars64.bat not found at "%LUMEN_VCVARS%"; set LUMEN_VCVARS 1>&2
    exit /b 1
  )
)

if exist "%LUMEN_ROOT%\.cuda\Lib\site-packages\nvidia\cu13\bin\nvcc.exe" (
  set "CUDA_PATH=%LUMEN_ROOT%\.cuda\Lib\site-packages\nvidia\cu13"
)
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\nvvm\bin;%PATH%"
if exist "%LUMEN_ROOT%\.cuda\Scripts\cmake.exe" set "PATH=%LUMEN_ROOT%\.cuda\Scripts;%PATH%"
if exist "%LUMEN_ROOT%\.venv\Scripts\python.exe" set "PATH=%LUMEN_ROOT%\.venv\Scripts;%PATH%"

if "%~1"=="" exit /b 0
%*
