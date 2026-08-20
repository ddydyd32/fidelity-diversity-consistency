"""
step1_train.py — Training orchestrator for the correlation study.

Runs 100 subsets × 3 training seeds = 300 training jobs, distributed
across 6 GPUs using a partition scheme (--subset-start / --subset-end).

Each job:
  1. Loads the coreset indices from correlation/subsets_{dataset}.json
  2. Calls train_with_opencd() with the given training seed
  3. Evaluates the final checkpoint on the test set
  4. Saves metrics to correlation/results/{dataset}/{subset_id}/seed{s}/metrics.json

After all 3 seeds for a subset finish, averages F1 and mIoU and writes
correlation/results/{dataset}/{subset_id}/avg_metrics.json.

Usage (GPU 0 of 6, LEVIR-CD):
    CUDA_VISIBLE_DEVICES=0 python correlation/step1_train.py \\
        --data-root downloads/LEVIR-CD \\
        --results-dir correlation/results \\
        --subsets-json correlation/subsets_levir_cd.json \\
        --dataset levir_cd \\
        --backbone tinycd \\
        --subset-start 0 --subset-end 17 \\
        --train-seeds 0 1 2

Usage (REDDPlus):
    CUDA_VISIBLE_DEVICES=1 python correlation/step1_train.py \\
        --data-root downloads/exports_reddplus_cloud0.10 \\
        --csv-path downloads/exports_reddplus_cloud0.10/forest_train.csv \\
        --results-dir correlation/results \\
        --subsets-json correlation/subsets_reddplus.json \\
        --dataset reddplus \\
        --backbone tinycd \\
        --subset-start 0 --subset-end 17 \\
        --train-seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import evaluate_checkpoint
from train import train_with_opencd, TOTAL_EPOCHS_LEVIR, TOTAL_EPOCHS_REDDPLUS


# ── Training epochs ───────────────────────────────────────────────────────────

EPOCHS_BY_DATASET = {
    "levir_cd": TOTAL_EPOCHS_LEVIR,
    "reddplus":  TOTAL_EPOCHS_REDDPLUS,
}

# Training seeds used for each subset (controls model init / DataLoader shuffle)
DEFAULT_TRAIN_SEEDS = [0, 1, 2]


# ── Per-subset helpers ────────────────────────────────────────────────────────

def run_one_training(
    subset_id:    int,
    train_seed:   int,
    indices:      list[int],
    dataset_name: str,
    backbone_name: str,
    data_root:    str,
    results_dir:  Path,
    csv_path:     Optional[str] = None,
    device:       str = "cuda",
    batch_size:   int = 8,
    num_workers:  int = 4,
) -> dict:
    """
    Train and evaluate one (subset_id, train_seed) pair.

    Returns the metrics dict (F1_change, mIoU, …).
    Saves metrics.json in the job's output directory.
    Skips if metrics.json already exists (idempotent).
    """
    out_dir = (
        results_dir
        / dataset_name
        / f"subset_{subset_id:04d}"
        / f"seed_{train_seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        print(f"[step1_train] SKIP (exists): subset={subset_id} seed={train_seed}")
        return json.loads(metrics_path.read_text())

    print(f"\n{'='*70}")
    print(f"[step1_train] subset={subset_id:04d} | train_seed={train_seed} | "
          f"dataset={dataset_name} | backbone={backbone_name}")
    print(f"  Coreset indices: {indices}")
    print(f"{'='*70}")

    coreset_indices = np.array(indices, dtype=np.int64)

    # ── Train ─────────────────────────────────────────────────────────────────
    total_epochs = EPOCHS_BY_DATASET[dataset_name]
    last_ckpt    = out_dir / f"epoch_{total_epochs}.pth"

    if not last_ckpt.exists():
        train_with_opencd(
            backbone_name=backbone_name,
            dataset_name=dataset_name,
            data_root=data_root,
            work_dir=str(out_dir),
            coreset_indices=coreset_indices,
            csv_path=csv_path,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=train_seed,
        )
    else:
        print(f"[step1_train] Training checkpoint exists, skipping training.")

    # ── Pick last checkpoint ───────────────────────────────────────────────────
    candidates = sorted(out_dir.glob("epoch_*.pth"),
                        key=lambda x: x.stat().st_ctime)
    if not candidates:
        raise FileNotFoundError(f"No epoch_*.pth found in {out_dir}")
    best_ckpt = candidates[-1]
    print(f"[step1_train] Using checkpoint: {best_ckpt.name}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    if dataset_name == "reddplus":
        if csv_path is None:
            raise ValueError("--csv-path is required for reddplus")
        eval_csv = csv_path.replace("train", "test")
        ds_kwargs = {"csv_path": eval_csv}
    else:
        ds_kwargs = {}

    metrics = evaluate_checkpoint(
        backbone_name=backbone_name,
        dataset_name=dataset_name,
        data_root=data_root,
        checkpoint_path=str(best_ckpt),
        split="test",
        device=device,
        **ds_kwargs,
    )
    metrics["subset_id"]  = subset_id
    metrics["train_seed"] = train_seed
    metrics["indices"]    = indices

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[step1_train] F1={metrics['F1_change']:.4f} "
          f"mIoU={metrics['mIoU']:.4f}")
    return metrics


def average_seeds(
    subset_id:    int,
    train_seeds:  list[int],
    dataset_name: str,
    results_dir:  Path,
) -> dict | None:
    """
    Average F1 and mIoU across training seeds for one subset.
    Writes avg_metrics.json.  Returns None if any seed is missing.
    """
    seed_metrics = []
    for s in train_seeds:
        p = (
            results_dir
            / dataset_name
            / f"subset_{subset_id:04d}"
            / f"seed_{s}"
            / "metrics.json"
        )
        if not p.exists():
            return None
        seed_metrics.append(json.loads(p.read_text()))

    avg = {
        "subset_id":   subset_id,
        "train_seeds": train_seeds,
        "F1_change":   float(np.mean([m["F1_change"] for m in seed_metrics])),
        "F1_std":      float(np.std( [m["F1_change"] for m in seed_metrics])),
        "mIoU":        float(np.mean([m["mIoU"]      for m in seed_metrics])),
        "mIoU_std":    float(np.std( [m["mIoU"]      for m in seed_metrics])),
        "indices":     seed_metrics[0]["indices"],
    }

    out_path = (
        results_dir / dataset_name / f"subset_{subset_id:04d}" / "avg_metrics.json"
    )
    with open(out_path, "w") as f:
        json.dump(avg, f, indent=2)

    print(f"[step1_train] AVG subset={subset_id:04d}: "
          f"F1={avg['F1_change']:.4f}±{avg['F1_std']:.4f} "
          f"mIoU={avg['mIoU']:.4f}±{avg['mIoU_std']:.4f}")
    return avg


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train Tiny-CD on 100 random subsets for the correlation study."
    )
    parser.add_argument("--dataset", default="levir_cd",
                        choices=["levir_cd", "reddplus"])
    parser.add_argument("--backbone", default="tinycd",
                        help="Backbone name (default: tinycd)")
    parser.add_argument("--data-root", required=True,
                        help="Dataset root directory")
    parser.add_argument("--csv-path", default=None,
                        help="REDDPlus train CSV path")
    parser.add_argument("--subsets-json", required=True,
                        help="Path to subsets JSON (from step1_generate_subsets.py)")
    parser.add_argument("--results-dir", default="correlation/results",
                        help="Root directory for results")
    parser.add_argument("--subset-start", type=int, default=0,
                        help="First subset_id to process (inclusive)")
    parser.add_argument("--subset-end", type=int, default=100,
                        help="Last subset_id to process (exclusive)")
    parser.add_argument("--train-seeds", type=int, nargs="+",
                        default=DEFAULT_TRAIN_SEEDS,
                        help="Training seeds (default: 0 1 2)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    subsets_path = Path(args.subsets_json)
    if not subsets_path.exists():
        print(f"[step1_train] ERROR: subsets JSON not found: {subsets_path}")
        print("  Run step1_generate_subsets.py first.")
        sys.exit(1)

    with open(subsets_path) as f:
        all_subsets = json.load(f)

    results_dir = Path(args.results_dir)

    # Filter to the partition assigned to this GPU
    my_subsets = [
        s for s in all_subsets
        if args.subset_start <= s["subset_id"] < args.subset_end
    ]
    print(f"[step1_train] Processing {len(my_subsets)} subsets "
          f"(ids {args.subset_start}–{args.subset_end - 1}) "
          f"× {len(args.train_seeds)} seeds "
          f"= {len(my_subsets) * len(args.train_seeds)} jobs")

    for subset_info in my_subsets:
        sid     = subset_info["subset_id"]
        indices = subset_info["indices"]

        for train_seed in args.train_seeds:
            try:
                run_one_training(
                    subset_id=sid,
                    train_seed=train_seed,
                    indices=indices,
                    dataset_name=args.dataset,
                    backbone_name=args.backbone,
                    data_root=args.data_root,
                    results_dir=results_dir,
                    csv_path=args.csv_path,
                    device=args.device,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )
            except Exception as e:
                print(f"[step1_train] ERROR subset={sid} seed={train_seed}: {e}")
                import traceback
                traceback.print_exc()

        # Try to write avg_metrics.json (only succeeds when all 3 seeds done)
        average_seeds(
            subset_id=sid,
            train_seeds=args.train_seeds,
            dataset_name=args.dataset,
            results_dir=results_dir,
        )

    print(f"\n[step1_train] Done.  Partition {args.subset_start}–{args.subset_end} complete.")


if __name__ == "__main__":
    main()
