#!/usr/bin/env python3
"""Dataset -> trained model -> evaluation, in one resumable command.

    python tools/run_denoiser_pipeline.py                       # dataset v1 lean, configs/train/full.yaml
    python tools/run_denoiser_pipeline.py --dataset-config configs/datasets/poc_toy.json \\
        --train-config configs/train/poc_toy.yaml --name poc_toy

Steps (each is skipped when its output exists; --force STEP redoes one):

  render    tools/make_dataset.py (GPU)                          -> data/<name>/
  validate  lumen-validate-dataset                               (contract check, data/<name>/validation.json)
  convert   lumen-convert-dataset                                -> data/memmaps/<name>/
  train     lumen-train <config> (resumes from last.pt)           -> outputs/<run>/checkpoints/best.pt
  export    lumen-export-weights                                 -> models/<name>.lwt
  denoise   lumen_denoise (CUDA) and lumen-infer (PyTorch) on the test split
  baselines tools/baselines.py on the test split (seed 0)
  evaluate  tools/evaluate.py                                    -> results/eval/<name>_<split>/

Needs a CUDA build of the renderer (build/apps) and the denoiser package in the running Python.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
STEPS = ("render", "validate", "convert", "train", "export", "denoise", "baselines", "evaluate")


def exe(bin_dir: Path, name: str) -> Path:
    for candidate in (bin_dir / f"{name}.exe", bin_dir / name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"{name} not found in {bin_dir}; build the project first (README: Building)")


def script(name: str) -> list[str]:
    """A console script of the denoiser package, run through this interpreter."""
    modules = {"lumen-validate-dataset": "lumen.validate", "lumen-convert-dataset": "lumen.convert",
               "lumen-train": "lumen.train", "lumen-infer": "lumen.infer", "lumen-export-weights": "lumen.export"}
    return [sys.executable, "-m", modules[name]]


def run(cmd: list, step: str) -> None:
    print(f"[{step}] {' '.join(str(c) for c in cmd)}", flush=True)
    started = time.perf_counter()
    proc = subprocess.run([str(c) for c in cmd], cwd=REPO)
    if proc.returncode != 0:
        raise SystemExit(f"[{step}] failed with exit code {proc.returncode}")
    print(f"[{step}] done in {time.perf_counter() - started:.1f} s", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", type=Path, default=REPO / "configs/datasets/v1_lean.json")
    ap.add_argument("--train-config", type=Path, default=REPO / "configs/train/full.yaml")
    ap.add_argument("--name", default="v1_lean", help="dataset name: data/<name>, data/memmaps/<name>, models/<name>.lwt")
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build/apps")
    ap.add_argument("--split", default="test", help="split to denoise and evaluate")
    ap.add_argument("--only", nargs="*", choices=STEPS, help="run only these steps")
    ap.add_argument("--force", nargs="*", choices=STEPS, default=[], help="redo these steps even if done")
    a = ap.parse_args(argv)

    data = REPO / "data" / a.name
    memmaps = REPO / "data" / "memmaps" / a.name
    cfg = yaml.safe_load(a.train_config.read_text(encoding="utf-8"))
    run_dir = REPO / cfg["output_dir"]
    best = run_dir / "checkpoints" / "best.pt"
    model = REPO / "models" / f"{a.name}.lwt"
    methods = REPO / "outputs" / f"{a.name}_methods"
    eval_dir = REPO / "results" / "eval" / f"{a.name}_{a.split}"

    def want(step: str, done: bool) -> bool:
        if a.only and step not in a.only:
            return False
        if step in a.force:
            return True
        if done:
            print(f"[{step}] skipped (already done)")
        return not done

    if want("render", (data / "manifest.json").is_file()):
        run([sys.executable, REPO / "tools/make_dataset.py", "--config", a.dataset_config, "--out", data,
             "--bin-dir", a.bin_dir], "render")
    if want("validate", (data / "validation.json").is_file()):
        out = subprocess.run(script("lumen-validate-dataset") + [str(data), "--json"], cwd=REPO, capture_output=True,
                             text=True)
        (data / "validation.json").write_text(out.stdout, encoding="utf-8")
        result = json.loads(out.stdout)
        print(f"[validate] ok={result['ok']} files={result['checked_files']} errors={len(result['errors'])}")
        if not result["ok"]:
            raise SystemExit("[validate] dataset violates the data contract: " + "; ".join(result["errors"][:5]))
    if want("convert", (memmaps / "index.json").is_file()):
        run(script("lumen-convert-dataset") + [data, memmaps, "--force"], "convert")
    if want("train", best.is_file() and (run_dir / "training_summary.json").is_file()):
        cmd = script("lumen-train") + [a.train_config, "--set", f"data_root={memmaps.relative_to(REPO).as_posix()}"]
        last = run_dir / "checkpoints" / "last.pt"
        if last.is_file() and "train" not in a.force:
            cmd += ["--resume", last]
        run(cmd, "train")
    if want("export", model.is_file() and model.stat().st_mtime >= best.stat().st_mtime if best.is_file() else False):
        run(script("lumen-export-weights") + [best, model], "export")
    if want("denoise", (methods / "unet_cuda").is_dir() and (methods / "unet_torch").is_dir()):
        for d in ("unet_cuda", "unet_torch"):
            shutil.rmtree(methods / d, ignore_errors=True)
        run([exe(a.bin_dir, "lumen_denoise"), "--weights", model, "--data", data, "--split", a.split, "--out",
             methods / "unet_cuda"], "denoise")
        run(script("lumen-infer") + [best, data, "--split", a.split, "--output", methods / "unet_torch"], "denoise")
    if want("baselines", (methods / "atrous").is_dir()):
        run([sys.executable, REPO / "tools/baselines.py", "run", "--data", data, "--out", methods, "--split", a.split,
             "--seeds", "0", "--repeats", "1"], "baselines")
    if want("evaluate", (eval_dir / "summary.md").is_file()):
        run([sys.executable, REPO / "tools/evaluate.py", "--data", data, "--split", a.split, "--methods-root", methods,
             "--out", eval_dir], "evaluate")
        print((eval_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
