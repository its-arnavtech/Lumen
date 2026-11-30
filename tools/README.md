# tools/

Python helpers (standard library + NumPy): `capture_env.py` (environment block, NFR-6), `lumen_exr.py` (EXR I/O), `make_dataset.py` (dataset driver), `run_poc.py` (PoC E2-E4), `run_sweep.py` (RQ1/RQ2 sweeps), `run_cpu_scaling.py` (CPU thread scaling), `run_e1.py` (PoC E1: furnace and RMSE-vs-spp, H1), `make_meshes.py` (procedural OBJ meshes for `scenes/`), `render_scene_library.py` (scene previews), `render_demo.py` (demo assets), `update_goldens.py`, `g3_check.py`. Tests in `tools/tests/` run under ctest as `python_tools`.
