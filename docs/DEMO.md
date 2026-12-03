# Final demo (G5)

The demo scene (`demo`, `src/lumen/scene/builtin.cpp`) is built for the
three-minute story: rays, noise, GPU, AI cleanup (PDD §3). A mirror ball and a
glass ball make 1-spp noise dramatic (reflections, a caustic under the glass),
coloured diffuse objects show colour bleeding, and a gold GGX sphere has a soft
highlight the denoiser must keep. One large key light and a small warm rim
light sit above the frame on every orbit position.

## Three-minute demo on the Windows laptop

Before sharing your screen, open `file:///C:/Lumen/viewer/index.html` in Chrome.
Click **Add folder…** and select `C:\Lumen\renders\demo_replay`. The prepared
folder contains two scenes, 49 frames, and one method (`lumen_unet`). Select
**hero** for the opening and check that the three panels show **Noisy (beauty)**,
**lumen_unet**, and **Reference**. Keep the seed at **s0**, the exposure at zero,
and Gamma 2.2 selected. Open `C:\Lumen\renders\demo_stills\comparison.png`
in Photos as a fallback.

| Time | Action | What to say |
| --- | --- | --- |
| 0:00–0:40 | Start on **hero** in **Side by side**. Click **Split** and drag the divider across the mirror reflection and glass ball. | “Lumen traces paths for reflections, refraction and indirect light. One sample per pixel is fast and noisy. The U-Net uses the noisy image, albedo, normals and depth to recover a cleaner frame. The 4096-sample reference shows where fine reflections still differ.” |
| 0:40–1:10 | Show the terminal output from `demo.bat stills`, or quote the measured times below. | “The CPU and CUDA back ends both traced 64 samples per pixel for the same 1280×720 image. The CPU took 2.47 seconds and the GPU took 116 milliseconds. That’s about 21× faster for this render.” |
| 1:10–2:00 | Return to **Side by side**, select scene **demo**, click **PSNR chart**, and wait for the chart to finish. Click the chart to jump to a frame, then click **Play** at **4 fps**. Pause after a few seconds. | “Across this 48-frame orbit, average gamma PSNR went from 16.21 to 31.36 dB against the 1024-sample references. The denoiser improved every frame in this sequence.” |
| 2:00–3:00 | Launch the native viewer with `demo.bat live`. Press **A**, **D**, then **D** again after showing the noise. Left-drag to orbit, scroll to zoom, and use **2**, **3**, and **4** to show albedo, normals, and depth. Press **1**, **R**, and **A** to return to beauty, reset the camera, and resume accumulation. | “The native viewer is rendering on the GPU now. The title bar stays at one sample per pixel while I toggle the model. These are the three auxiliary buffers it uses.” |

Run the batch commands from PowerShell in the project folder. Run the first
command before the demo if you want a fresh terminal timing. The stills are
already generated on this laptop.

```powershell
Set-Location C:\Lumen
.\demo.bat stills
.\demo.bat live
```

**Rehearsal on December 3, 2026.** Five fresh 1280×720 stills rendered on the
RTX 4060 Laptop GPU system. The CPU and GPU 64-spp renders took 2471.6 ms and
116.4 ms, the 1-spp render plus denoiser took 25.20 ms end to end, and the
4096-spp reference took 5705.6 ms to render. In the native viewer I disabled
accumulation, toggled the denoiser off and on, orbited, zoomed, viewed normals,
albedo and depth, returned to beauty, reset the camera, resumed accumulation,
and closed with **Esc**. I decoded and measured all 48 orbit frames and the hero
on disk. A separate 128×128 smoke run generated and denoised two new orbit
frames and a hero frame from scratch. The prepared folder makes the hero a separate scene and uses seed s0
throughout so every comparison has all three images. The browser automation
tool blocked the local Chrome tab, so the Chrome folder picker, playback, and
chart still need a manual pass. The CTest run passed all 19 targets, with
the browser tests inside the Python target skipped.

## Running it

`demo.bat` (repository root, Windows) runs the story in order; measured at 1280x720 on the
development laptop (RTX 4060 Laptop GPU, 22 CPU threads):

| Step | Command it runs | Time |
| --- | --- | --- |
| 1. CPU back end, 64 spp | `lumen_render --backend cpu --spp 64` | 2.4 s |
| 2. GPU back end, 64 spp | `lumen_render --backend gpu --spp 64` | 0.12 s (20x) |
| 3. 1 spp, then the denoiser | `lumen_render --backend gpu --spp 1 --denoise models/v1_lean.lwt` | 28 ms end to end |
| 4. Reference | `lumen_render --backend gpu --spp 4096` | 5.7 s |
| 5. Live viewer | `lumen_live --res 1280x720 --denoise models/v1_lean.lwt` | about 30 fps |

The stills land in `renders/demo_stills/`, and the noisy and denoised ones open when the renders finish.
`demo.bat live` starts only the viewer, `demo.bat stills` only renders. `demo.bat replay` renders the
demo orbit if `renders/demo` is missing (about 30 s), denoises its 49 frames into
`renders/demo/denoised/lumen_unet/` and opens the replay viewer: choose **Add folder...** and pick
`renders/demo` to get noisy, denoised and reference side by side (Split view, wheel zoom, arrow keys step frames). `LUMEN_RES` and `LUMEN_SCENE`
override the resolution and the scene.

Live viewer controls: left drag orbits, the wheel dollies, `D` toggles the denoiser, `A` toggles
accumulation (off: every frame is a fresh 1-spp render), `1`-`4` show beauty, albedo, normal and
depth, `S` saves `lumen_live_NNN.png`, `R` resets the camera, `Esc` quits. The title bar shows
samples per pixel, render and denoise milliseconds and frames per second. The window is centred
and shrunk to fit the screen if needed (a 1024x768 frame does not fit a 1440x810 desktop at 200%).
Headless frame rates (`--frames 120`) with the denoiser: 89 fps at 640x480, 36 at 1024x768, 31 at
1280x720; without it, about 100 fps at 1280x720. The window measured 29 fps at 1280x720.

## Assets

```
python tools/render_demo.py                    # renders/demo/ (git-ignored), ~20 s on the dev laptop at --frames 12
python tools/render_demo.py --frames 48        # longer orbit for the replay viewer
```

| Output | Contents | Used by |
| --- | --- | --- |
| `hero/` | 512x512 still from the composed camera in the data-contract layout: `beauty_s0..s7` (1 spp), `albedo`/`normal`/`depth`, `ref.exr` (4096 spp) | slides; denoise with the inference script (#28) |
| `orbit/` | camera orbit (manifest + frames: 2 noisy seeds, 1024-spp references) | replay viewer (#26) and live demo |
| `previews/` | `hero_noisy_vs_reference.png`, `hero_noisy_1spp.png`, `hero_reference.png`, `hero_aovs.png`, `orbit_contact_sheet.png` | slides, README |

Open the results with the replay viewer ([`viewer/index.html`](../viewer/README.md)): choose **Add folder…** for `renders/demo`
and for the folder of denoised outputs.

Hand-off: run the denoiser on `hero/` and on each `orbit/demo/<frame>/`
folder (inputs `beauty_s0.exr` + AOVs), then open the folders in the replay
viewer for noisy | denoised | reference with the split slider (PDD §10).
`lumen_render --scene demo --backend gpu --res 1024 --spp 4096 --png demo.png`
renders a high-resolution still for posters.

Both back ends render the scene (`gpu.demo_scene_matches_host`: MAE < 1% of the
mean against the host renderer).

![1 spp vs 4096 spp](images/demo_noisy_vs_reference.png)
![orbit](images/demo_orbit.png)
