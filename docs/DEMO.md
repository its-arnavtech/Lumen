# Final demo (G5)

The demo scene (`demo`, `src/lumen/scene/builtin.cpp`) is built for the
three-minute story: rays, noise, GPU, AI cleanup (PDD §3). A mirror ball and a
glass ball make 1-spp noise dramatic (reflections, a caustic under the glass),
coloured diffuse objects show colour bleeding, and a gold GGX sphere has a soft
highlight the denoiser must keep. One large key light and a small warm rim
light sit above the frame on every orbit position.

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
