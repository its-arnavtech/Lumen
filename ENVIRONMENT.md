# Environment

Record the exact measurement environment before logging benchmark results.

| Item | Value |
| --- | --- |
| GPU | Not available on this development machine (Apple M4); target NVIDIA RTX 4070 Ti SUPER 16 GB |
| GPU driver | N/A here |
| CUDA toolkit | N/A here |
| C++ compiler and CMake | fill in on measurement host |
| Python | fill in from `python --version` |
| PyTorch | fill in from `python -c 'import torch; print(torch.__version__)'` |
| CPU model, cores, RAM | fill in |
| Operating system | fill in |
| Image I/O | internal uncompressed scanline EXR fallback; optional OpenEXR backend |

Every result in `results/` must include the commit hash. Use `python tools/record_environment.py` on the measurement host to regenerate this file.
