"""
prune.py — Apply a coreset selection method to produce a coreset index file.

For EL2N: loads pre-computed scores from score.py.
For all other methods: computes selection directly on the dataset.

Output:
  <work_dir>/coreset_indices.npy   <- int64 array of selected sample indices
  <work_dir>/coreset_meta.json     <- provenance info (pruner, keep_ratio, etc.)

Usage:
    # Random / k-Center / FA / FD (no warm-up needed):
    python prune.py --dataset levir_cd --backbone bit --pruner kcenter \
        --keep-ratio 0.10 --data-root downloads/LEVIR-CD --work-dir results/...

    # EL2N (needs pre-computed scores):
    python prune.py --dataset levir_cd --backbone bit --pruner el2n \
        --keep-ratio 0.10 --data-root downloads/LEVIR-CD \
        --scores-path results/.../scores.npy --work-dir results/...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from backbones import BACKBONE_CHOICES
from datasets import get_dataset
from pruning import get_pruner, PRUNER_REGISTRY


def main():
    parser = argparse.ArgumentParser(
        description="Coreset selection for coreset-cd."
    )
    parser.add_argument("--dataset",    required=True, choices=["levir_cd", "glad_s2_forest", "reddplus"])
    parser.add_argument("--backbone",   required=True, choices=BACKBONE_CHOICES)
    parser.add_argument("--pruner",     required=True, choices=list(PRUNER_REGISTRY.keys()))
    parser.add_argument("--keep-ratio", required=True, type=float,
                        help="Fraction of training samples to keep (e.g. 0.10 for 10%%)")
    parser.add_argument("--data-root",  required=True)
    parser.add_argument("--work-dir",   required=True)
    parser.add_argument("--csv-path",   default=None,  help="REDDPlus only")
    parser.add_argument("--split",      default="train")
    parser.add_argument("--scores-path", default=None,
                        help="Path to scores.npy from score.py (EL2N only)")
    parser.add_argument("--aggregation", default="change_weighted",
                        choices=["mean", "change_only", "change_weighted"])
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # ── Load dataset ──────────────────────────────────────────────────────────
    ds_kwargs = {"root": args.data_root, "split": args.split}
    if args.dataset == "reddplus":
        if args.csv_path is None:
            raise ValueError("--csv-path is required for the reddplus dataset.")
        ds_kwargs = {"root": args.data_root, "csv_path": args.csv_path}

    dataset = get_dataset(args.dataset, **ds_kwargs)
    print(f"[prune.py] Dataset: {args.dataset}  N={len(dataset)}")
    print(f"[prune.py] Pruner: {args.pruner}  keep_ratio={args.keep_ratio:.2%}")

    # ── Build pruner ──────────────────────────────────────────────────────────
    pruner_kwargs = dict(
        keep_ratio=args.keep_ratio,
        seed=args.seed,
    )

    if args.pruner == "el2n":
        pruner_kwargs.update(
            aggregation=args.aggregation,
            batch_size=args.batch_size,
            device=args.device,
            num_workers=args.num_workers,
        )
    elif (
        args.pruner in ("kcenter", "fa", "fd", "la", "ld")
        or args.pruner.startswith(("kcenter-", "fa-", "fd-", "gwfd", "sbds", "drc"))
    ):
        pruner_kwargs.update(
            batch_size=args.batch_size,
            device=args.device,
            num_workers=args.num_workers,
        )

    pruner = get_pruner(args.pruner, **pruner_kwargs)

    # ── EL2N: inject pre-computed scores ─────────────────────────────────────
    if args.pruner == "el2n":
        if args.scores_path is None or not Path(args.scores_path).exists():
            raise FileNotFoundError(
                "EL2N requires pre-computed scores from score.py. "
                "Pass --scores-path pointing to scores.npy."
            )
        scores = np.load(args.scores_path)
        print(f"[prune.py] Loaded EL2N scores from {args.scores_path}")
        n_keep = max(1, int(np.ceil(args.keep_ratio * len(scores))))
        indices = np.argsort(scores)[::-1][:n_keep].copy()
    else:
        indices = pruner.select(dataset, model=None)

    # ── Save results ──────────────────────────────────────────────────────────
    out_idx  = work_dir / "coreset_indices.npy"
    out_meta = work_dir / "coreset_meta.json"

    np.save(out_idx, indices.astype(np.int64))
    print(f"[prune.py] Selected {len(indices)}/{len(dataset)} samples "
          f"({100*len(indices)/len(dataset):.1f}%)")
    print(f"[prune.py] Saved coreset indices to {out_idx}")

    meta = {
        "dataset":     args.dataset,
        "backbone":    args.backbone,
        "pruner":      args.pruner,
        "keep_ratio":  args.keep_ratio,
        "n_total":     len(dataset),
        "n_kept":      int(len(indices)),
        "split":       args.split,
        "seed":        args.seed,
        "aggregation": args.aggregation if args.pruner == "el2n" else None,
    }
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[prune.py] Saved metadata to {out_meta}")


if __name__ == "__main__":
    main()
