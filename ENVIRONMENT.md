# Environment

Pinned per PoC §4. Every logged result must name the commit hash and the
machine it ran on (PDD NFR-6). Regenerate a block with:

```
python tools/capture_env.py          # markdown
python tools/capture_env.py --json   # for experiment CSVs
```

## Machines

The PDD compute target is one RTX 4070 Ti SUPER (16 GB). Development and the
first builds happen on a laptop with the same GPU architecture (Ada, `sm_89`),
so kernels built for one run unchanged on the other. **Numbers from the dev
laptop are for development only**: anything that goes into the results log or
the report is re-measured on the target machine.

| Item | Target machine (measurements) | Dev laptop (captured 2026-11-29) |
| --- | --- | --- |
| GPU | NVIDIA RTX 4070 Ti SUPER, 16 GB | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB (`sm_89`) |
| GPU driver | capture on the target machine | 610.74 |
| CUDA toolkit | 13.5 (pin to the dev version) | 13.5.37 |
| C++ compiler | MSVC 19.44 or GCC 13+ | MSVC 19.44.35228 (Visual Studio 2022 Community, toolset 14.44) |
| CMake | 3.24 or newer | 4.4.5 (+ Ninja 1.13.2) |
| Python | 3.10 | 3.10.11 |
| NumPy | 2.2 | 2.2.6 |
| PyTorch (CUDA build) | pinned by the denoiser package (#5) | not installed yet |
| CPU, cores, RAM | capture on the target machine | Intel Core Ultra 9 185H, 16 cores / 22 threads, 23.4 GiB |
| Operating system | capture on the target machine | Windows 11 Home (10.0.26300) |
| Image I/O | built-in half-float EXR reader/writer (C++ and NumPy), no external library | same |

Fill the target column by running `tools/capture_env.py` on the 4070 Ti SUPER
machine and pasting the output here in the same PR as the first target-machine
result.

## Getting a CUDA compiler without a system install

The CUDA 13 compiler ships as pip wheels, which is handy on machines where you
cannot run the NVIDIA installer. This is how the dev laptop builds:

```
python -m venv .cuda
.cuda\Scripts\pip install "nvidia-cuda-nvcc>=13.5,<13.6" "nvidia-cuda-runtime>=13.5,<13.6" "nvidia-nvvm>=13.5,<13.6" "nvidia-cuda-cccl>=13" cmake ninja
set CUDA_PATH=%CD%\.cuda\Lib\site-packages\nvidia\cu13
set PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\nvvm\bin;%PATH%
```

Run these from a "x64 Native Tools Command Prompt for VS 2022" (or after
`vcvars64.bat`) so `nvcc` can find `cl.exe`. A regular CUDA Toolkit install
works the same way; CMake picks up whichever `nvcc` is on `PATH`.

## Python and PyTorch (denoiser)

The denoiser package (`python/`) pins its dependencies in
`python/pyproject.toml`. Install it into `.venv` with the CUDA build of PyTorch
from the PyTorch index, then `pip install -e "python/[dev]"`.
`python tools/record_environment.py` prints the Python/PyTorch side of the
environment block for training and inference results.
