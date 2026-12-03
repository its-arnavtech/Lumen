# Final demo (G5)

The demo scene (`demo`, `src/lumen/scene/builtin.cpp`) is built for the
three-minute story: rays, noise, GPU, AI cleanup (PDD §3). A mirror ball and a
glass ball make 1-spp noise dramatic (reflections, a caustic under the glass),
coloured diffuse objects show colour bleeding, and a gold GGX sphere has a soft
highlight the denoiser must keep. One large key light and a small warm rim
light sit above the frame on every orbit position.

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
