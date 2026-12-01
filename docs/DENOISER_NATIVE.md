# Native denoiser (C++ / CUDA)

The U-Net trained by the Python package (`python/src/lumen`) also runs inside the C++ renderer:
hand-written CUDA kernels on the GPU, and an fp32 reference on the CPU. Rendering and denoising
then happen in one process, with no Python or PyTorch at run time.

```
lumen-export-weights outputs/full_v1/checkpoints/best.pt models/v1_lean.lwt     # once per model

build/apps/lumen_render --scene demo --backend gpu --res 1024x768 --spp 1 \
    --denoise models/v1_lean.lwt --png demo.png --png-noisy demo_1spp.png
build/apps/lumen_denoise --weights models/v1_lean.lwt --data data/v1_lean --split test --out OUT/unet_cuda
build/apps/lumen_live --scene demo --denoise models/v1_lean.lwt                  # interactive (Windows)
```

## Weight file (`.lwt`)

`python/src/lumen/export.py` writes a self-contained file: an 8-byte magic `LUMENWT1`, a JSON header
(network shape, encodings, tensor list, provenance: checkpoint, epoch, commit) and the fp32
tensors in execution order. `denoise::load_weights` (`src/lumen/denoise/weights.cpp`) checks
every tensor shape against the architecture the header declares and rejects truncated or non-finite
files with the path and the problem.

The header carries everything inference needs, so a model always decodes the way it was trained:
`demodulate`, `albedo_eps`, `firefly_clamp`, `input_transform` (`none` / `log1p`),
`depth_normalize`, `use_normal`, `use_depth`.

## What runs

Same steps, in the same order, as `python/src/lumen/infer.py`:

1. Features per pixel: beauty clamped at `firefly_clamp`, divided by `albedo + albedo_eps`,
   `log1p`-encoded; camera-space normal; depth divided by the frame's largest depth.
2. Replicate padding to a multiple of the network stride (8 for a 4-level U-Net).
3. U-Net: 3x3 convolutions with LeakyReLU(0.1), 2x2 max pooling, nearest upsampling and
   skip concatenation, 1x1 output convolution.
4. Decode (`expm1`, capped at 10.5 so fp16 cannot overflow), multiply by albedo, clamp at 0, crop.

## CUDA kernels (`src/lumen/gpu/denoise_gpu.cu`)

* Activations are NHWC fp16 with channels padded to multiples of 32. Padded channels have zero
  weights and stay zero.
* Each 3x3 convolution is an implicit GEMM on tensor cores (WMMA 16x16x16, fp16 inputs, fp32
  accumulation). A 256-thread block computes 128 pixels x 64 (or 32) output channels, and each
  warp a 32x32 tile. Bias and LeakyReLU are fused into the epilogue, which stores 8 channels per
  16-byte write.
* The decoder's nearest upsampling and concatenation are fused into the convolution's input loads.
  The kernel reads the skip tensor at full resolution and the coarser tensor at
  `(y/2, x/2)`, so the concatenated tensor is never built. The second convolution of each decoder
  level writes back into the skip buffer it no longer needs.
* Feature preparation, the depth maximum (a warp-shuffle reduction) and the output 1x1
  convolution with decode and remodulation are one small kernel each.

Numerics: fp16 activations against the fp32 reference, within 3% relative
(`tests/test_denoise_gpu.cpp`). On the toy model the CUDA output scores the same as PyTorch:
gamma PSNR equal to 0.01 dB, mean absolute pixel difference 3e-5.

## Speed (dev laptop, RTX 4060 Laptop GPU, 512x512, toy model: 1.95 M parameters, ~85 GFLOP)

| Path | Median ms | Notes |
| --- | --- | --- |
| CUDA kernels (`lumen_denoise`) | 5.85 | CUDA events around features -> output, no host copies |
| PyTorch 2.10 fp16, cuDNN, channels-last (`lumen-infer`) | 7.29 | synchronized wall clock, same span |
| CPU reference, 22 threads (`--device cpu`) | 5,294 | correctness oracle and no-GPU fallback; plain loops, not tuned |

Both GPU paths meet the PDD target (under 20 ms at 512x512). These are development-laptop numbers.
Re-measure on the RTX 4070 Ti SUPER for the report.

## Tests

* `tools/make_denoiser_fixture.py` writes `tests/fixtures/denoiser/`: two small random networks
  (log1p + depth normalisation + demodulation, and the plain encodings without depth or
  demodulation), a 20x28 frame (not a multiple of the stride) with a firefly and a background block,
  and the PyTorch fp32 outputs.
* `denoise.*` (CPU, ctest group `denoise`): weight loading, CPU reference against PyTorch
  (1e-4 relative), thread-count independence, clean errors for bad files.
* `denoise_gpu.*` (ctest group `denoise_gpu`): CUDA against the CPU reference on the fixture and on
  a real 133x77 render, determinism, reallocation when the resolution changes, benchmark API.

The CUDA emulation build (`-DLUMEN_CUDA_EMU=ON`) leaves the CUDA denoiser out, because its kernels
need tensor cores and shared memory. `lumen_render --denoise` then uses the CPU reference.
