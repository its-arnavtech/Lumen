"""Gate G2 end-to-end held-out-scene pipeline orchestration."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .evaluate import evaluate_dataset, summarize, write_csv
from .infer import infer_split
from .synthetic import generate_dataset
from .train import git_commit
from .validate import validate_dataset


def _append_decision(decisions: Path, entry: str) -> None:
    text = decisions.read_text(encoding="utf-8") if decisions.exists() else "# Lumen decision log\n"
    decisions.write_text(text.rstrip() + "\n\n" + entry.strip() + "\n", encoding="utf-8")


def run_e2e(
    dataset_root: str | Path,
    checkpoint: str | Path,
    output_root: str | Path,
    split: str = "test",
    renderer_command: str | None = None,
    allow_synthetic_smoke: bool = False,
    device: str = "auto",
    record_decision: bool = False,
    decisions_path: str | Path = "DECISIONS.md",
) -> dict[str, object]:
    """Run validate -> denoise -> evaluate for held-out frames.

    ``renderer_command`` may contain ``{output}`` and is executed before validation.
    Without it, an existing dataset is used. Synthetic smoke mode is explicitly
    labelled and cannot count as a real G2 pass because it is not renderer output.
    """

    dataset_root = Path(dataset_root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    synthetic_used = bool(allow_synthetic_smoke)
    if renderer_command:
        command = renderer_command.format(output=str(dataset_root))
        proc = subprocess.run(command, shell=True, text=True, capture_output=True, check=False)
        (output_root / "renderer_stdout.txt").write_text(proc.stdout, encoding="utf-8")
        (output_root / "renderer_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"renderer command failed with exit {proc.returncode}")
    elif not (dataset_root / "manifest.json").is_file():
        if not allow_synthetic_smoke:
            raise FileNotFoundError(
                f"{dataset_root} has no manifest.json; provide --renderer-command or an existing rendered dataset"
            )
        generate_dataset(dataset_root, force=True)
        synthetic_used = True

    validation = validate_dataset(dataset_root)
    (output_root / "validation.json").write_text(
        json.dumps(
            {
                "ok": validation.ok,
                "checked_files": validation.checked_files,
                "errors": validation.errors,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not validation.ok:
        raise RuntimeError("held-out dataset failed validation; see validation.json")

    denoised_root = output_root / "denoised"
    inference = infer_split(
        checkpoint,
        dataset_root,
        split,
        denoised_root,
        device_name=device,
        warmup=3,
        repeats=20,
    )
    rows = evaluate_dataset(
        dataset_root,
        {"lumen_unet": denoised_root},
        split=split,
        output=output_root / "evaluation.csv",
        include_noisy=True,
    )
    summary = summarize(rows)
    write_csv(summary, output_root / "evaluation_summary.csv")

    by_method = {str(row["method"]): row for row in summary}
    noisy_psnr = float(by_method.get("noisy", {}).get("psnr_linear_mean", float("nan")))
    ours_psnr = float(by_method.get("lumen_unet", {}).get("psnr_linear_mean", float("nan")))
    missing = [row for row in rows if row.get("status") != "ok"]
    pipeline_complete = bool(inference) and not missing
    gate_status = "pass" if pipeline_complete and not synthetic_used else "not_passed"
    result: dict[str, object] = {
        "gate": "G2",
        "status": gate_status,
        "pipeline_complete": pipeline_complete,
        "synthetic_smoke": synthetic_used,
        "dataset_root": str(dataset_root),
        "checkpoint": str(checkpoint),
        "split": split,
        "frames_denoised": len(inference),
        "noisy_psnr_linear_mean": noisy_psnr,
        "lumen_unet_psnr_linear_mean": ours_psnr,
        "psnr_improvement_db": ours_psnr - noisy_psnr,
        "summary": summary,
        "commit_hash": git_commit(),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (output_root / "g2_result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    if record_decision:
        entry = f"""
### Gate G2 pipeline run — {result["utc"]}

- Commit: `{result["commit_hash"]}`
- Dataset: `{dataset_root}`; checkpoint: `{checkpoint}`; split: `{split}`
- Status: **{gate_status}** ({"synthetic smoke only; not renderer evidence" if synthetic_used else "renderer-backed dataset"})
- Frames denoised: {len(inference)}; pipeline complete: {pipeline_complete}
- Mean linear PSNR: noisy {noisy_psnr:.3f} dB, Lumen U-Net {ours_psnr:.3f} dB, improvement {result["psnr_improvement_db"]:.3f} dB
- Raw results: `{output_root}`
- Decision: no Could item is enabled by this pipeline run; any Could item threatening G2 remains dropped.
"""
        _append_decision(Path(decisions_path), entry)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--renderer-command", help="shell command; may use {output}")
    parser.add_argument("--allow-synthetic-smoke", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--record-decision", action="store_true")
    parser.add_argument("--decisions", type=Path, default=Path("DECISIONS.md"))
    args = parser.parse_args(argv)
    try:
        result = run_e2e(
            args.dataset,
            args.checkpoint,
            args.output,
            split=args.split,
            renderer_command=args.renderer_command,
            allow_synthetic_smoke=args.allow_synthetic_smoke,
            device=args.device,
            record_decision=args.record_decision,
            decisions_path=args.decisions,
        )
    except Exception as exc:
        print(f"G2 pipeline failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["pipeline_complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
