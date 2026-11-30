# Replay viewer v1 (FR-12, #26)

`viewer/index.html` is one self-contained page (no server, no network, no build step): open it in Chrome, Edge,
Firefox or Safari, then **Add folder…** (or drop folders on the window).

It compares noisy renders, denoised outputs and the reference of the same frame, and steps along a camera path.

| Feature | How |
| --- | --- |
| Open any result set | pick a dataset folder (`<scene>/<frame>/ref.exr`, `beauty_s*.exr`, `albedo/normal/depth.exr`), method output folders (`<method>/<scene>/<frame>/denoised_s*.exr`) and optionally an `evaluation.csv`, in one go or one after another; a single frame directory works too. Files are read in the tab and never uploaded |
| Views | side by side (noisy, denoised, reference by default; three sources), split slider (drag the handle), single image; pick any source per slot: noisy, any method, reference, albedo, normal, depth |
| Zoom and pan | wheel zooms at the cursor, drag pans, shared by all panels; Fit, 1:1, 2:1, 4:1 (nearest-neighbour above 1:1) |
| Exposure and tonemapping | exposure slider in stops; gamma 2.2 (the metrics' definition, default), sRGB, linear, Reinhard, ACES fit |
| Frames | scene selector, prev/next, play at 1-24 fps, click the chart to jump; keys `←` `→` `space` `1` `2` `3` `F` `[` `]` |
| Per-frame metrics overlay | each panel shows gamma PSNR and linear RMSE against the reference, computed in the page with the same definition as `tools/lumen_metrics.py`; SSIM appears when an `evaluation.csv` row exists for that image |
| PSNR chart | **PSNR chart** decodes every frame of the scene and plots gamma PSNR per frame for the shown images; the marker follows the current frame |
| Pixel inspector | hover: pixel coordinates and the linear RGB of every shown source |

## EXR support

Scanline OpenEXR with HALF or FLOAT channels, uncompressed, ZIP or ZIPS (what `lumen_render`, `lumen_dataset`,
`tools/lumen_exr.py` and PR #58's `exr.py` write, and what OpenEXR writes by default). RLE, PIZ, PXR24, B44 and DWA, tiled
and deep files are refused with a message naming the compression; re-save those as ZIP.

## Tests

`tools/tests/test_viewer.py` drives the page in headless Chrome through Playwright (skipped when either is missing; set
`LUMEN_CHROME` for a non-standard Chrome path): it opens a synthetic dataset, a method folder and a CSV through the folder
input, checks the decoder against the NumPy reader for uncompressed, ZIP and ZIPS files in HALF and FLOAT, compares the
page's PSNR with Python's, checks pixels in each view mode, exposure and tonemapping, zoom, pan, frame stepping and the PSNR
chart. The decoder was also checked by hand against files written by the OpenEXR library (all of the above, byte-exact
values; RLE and PIZ are refused as documented).

## Limits

Everything is decoded in the tab, so very long sequences at high resolution are limited by memory (the cache holds 48
decoded images). Large folders take a moment to index. Not yet: video export, a live denoiser, A/B flicker, SSIM computed
in the page.
