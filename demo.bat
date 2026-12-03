@echo off
rem Lumen demo: CPU vs GPU path tracing, 1 sample per pixel vs the learned denoiser, then the live viewer.
rem
rem   demo.bat           the whole demo: four stills (opened when done), then the live viewer
rem   demo.bat live      only the live viewer
rem   demo.bat stills    only the stills, without opening them
rem   demo.bat replay    the replay viewer: noisy | denoised | reference for the demo orbit
rem
rem Set LUMEN_RES (default 1280x720) or LUMEN_SCENE (default demo; any name from
rem "build\apps\lumen_render --list-scenes" or a JSON file under scenes\) to change them.
setlocal
cd /d "%~dp0"
if not defined LUMEN_RES set "LUMEN_RES=1280x720"
if not defined LUMEN_SCENE set "LUMEN_SCENE=demo"
set "MODEL=models\v1_lean.lwt"
set "BIN=build\apps"
set "OUT=renders\demo_stills"

if not exist "%BIN%\lumen_render.exe" call :build || exit /b 1
if not exist "%BIN%\lumen_live.exe" call :build || exit /b 1
if /i "%~1"=="live" goto live
if /i "%~1"=="replay" goto replay

if not exist "%OUT%" mkdir "%OUT%"
echo.
echo [1/4] CPU back end, all cores, 64 samples per pixel
"%BIN%\lumen_render.exe" --scene %LUMEN_SCENE% --backend cpu --res %LUMEN_RES% --spp 64 --png "%OUT%\1_cpu_64spp.png" || exit /b 1
echo.
echo [2/4] GPU back end, the same 64 samples per pixel
"%BIN%\lumen_render.exe" --scene %LUMEN_SCENE% --backend gpu --res %LUMEN_RES% --spp 64 --png "%OUT%\2_gpu_64spp.png" || exit /b 1
echo.
echo [3/4] GPU, 1 sample per pixel, then the learned denoiser (%MODEL%)
"%BIN%\lumen_render.exe" --scene %LUMEN_SCENE% --backend gpu --res %LUMEN_RES% --spp 1 --denoise %MODEL% --png-noisy "%OUT%\3_noisy_1spp.png" --png "%OUT%\4_denoised_1spp.png" || exit /b 1
echo.
echo [4/4] GPU reference, 4096 samples per pixel
"%BIN%\lumen_render.exe" --scene %LUMEN_SCENE% --backend gpu --res %LUMEN_RES% --spp 4096 --png "%OUT%\5_reference_4096spp.png" || exit /b 1
echo.
echo Stills written to %OUT%
if /i "%~1"=="stills" exit /b 0
start "" "%OUT%\3_noisy_1spp.png"
start "" "%OUT%\4_denoised_1spp.png"

:live
echo.
echo Live viewer (%LUMEN_SCENE%, %LUMEN_RES%): drag to orbit, wheel to zoom, D denoiser on/off, A accumulation on/off,
echo 1-4 beauty/albedo/normal/depth, S screenshot, R reset camera, Esc quit. The title bar shows spp, ms and fps.
"%BIN%\lumen_live.exe" --scene %LUMEN_SCENE% --res %LUMEN_RES% --denoise %MODEL%
exit /b %errorlevel%

:replay
rem renders\demo: hero still + 48-frame orbit (noisy, AOVs, references), then the denoiser on every frame.
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "renders\demo\orbit\manifest.json" (
  echo Rendering the demo orbit and hero frame, about 30 s...
  "%PY%" tools\render_demo.py --frames 48 || exit /b 1
)
echo Denoising the demo frames with %MODEL%...
"%BIN%\lumen_denoise.exe" --weights %MODEL% --data renders\demo\orbit --out renders\demo\denoised\lumen_unet --warmup 0 --repeats 1 || exit /b 1
"%BIN%\lumen_denoise.exe" --weights %MODEL% --frame renders\demo\hero --out renders\demo\denoised\lumen_unet\demo\hero --warmup 0 --repeats 1 || exit /b 1
echo.
echo Replay viewer: click "Add folder..." and pick %CD%\renders\demo
echo (noisy, lumen_unet and reference side by side; Split view, wheel zoom, arrow keys step frames).
start "" "%CD%\viewer\index.html"
exit /b 0

:build
echo Building Lumen (first run only; needs the toolchain from ENVIRONMENT.md)...
call tools\devenv.bat cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
call tools\devenv.bat cmake --build build || exit /b 1
exit /b 0
