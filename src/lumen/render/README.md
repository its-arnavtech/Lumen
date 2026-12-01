# src/lumen/render/

Back-end-independent rendering pieces: `framebuffer.h` (beauty + AOV buffers, stats), `host_render.h` (the serial reference renderer and test oracle), `cpu_render.h` (the multithreaded CPU back end, bit-identical to it, see [docs/CPU_BACKEND.md](../../../docs/CPU_BACKEND.md)), `metrics.h` (image comparison for the harnesses).
