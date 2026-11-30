# tests/

C++ unit tests on a tiny built-in framework (`test_framework.h`), one ctest entry per group (`ctest -N` lists them). GPU groups (`core_cuda`, `gpu`, `golden_gpu`) build only with CUDA. `golden/` holds the regression images; regenerate with `tools/update_goldens.py`.
