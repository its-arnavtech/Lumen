#!/bin/sh
# Loader benchmark: same config, CPU vs GPU crop loader, worktree code.
cd /c/Lumen
export PYTHONPATH=/c/Lumen/.worktrees/gpu-crops/python/src
for loader in cpu gpu; do
  rm -rf outputs/loader_bench/$loader
  start=$(date +%s)
  .venv/Scripts/python -m lumen.train outputs/loader_bench/$loader.yaml > outputs/loader_bench/$loader.log 2>&1 || echo "FAILED $loader"
  echo "$loader wall $(( $(date +%s) - start )) s"
done
