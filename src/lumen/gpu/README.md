# src/lumen/gpu/

CUDA back end (FR-4). `gpu_render.h` is a plain C++ interface; `kernels.cuh` is compiled twice, as the tuned kernel (`gpu_kernels_tuned.cu`) and the simple reference kernel (`gpu_kernels_simple.cu`). See docs/GPU_PERFORMANCE.md.

`emu/` is a CPU emulation of the CUDA runtime (`-DLUMEN_CUDA_EMU=ON`) for checking this code without a GPU; see `emu/README.md`.
