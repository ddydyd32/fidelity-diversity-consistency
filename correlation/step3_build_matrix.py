"""
step3_build_matrix.py — Collect training results and descriptors into (X, Y) matrices.

Reads:
  - correlation/results/{dataset}/subset_XXXX/avg_metrics.json  (one per subset)
  - correlation/descriptors_{dataset}_{encoder}.npy              (100×11)

Writes:
  - correlation/analysis/{dataset}/X.npy           float32 [n_valid, 11]
  - correlation/analysis/{dataset}/Y.npy           float32 [n_valid, 2]  (F1, mIoU)
  - correlation/analysis/{dataset}/descriptor_names.json
  - correlation/analysis/{dataset}/subset_ids.json              which subset_ids are included
  - correlation/analysis/{dataset}/summary.json                 missing/failed counts

Usage:
    python correlation/step3_build_matrix.py \\
        --dataset levir_cd \\
        --results-dir correlation/results \\
        --descriptors-path correlation/descriptors_levir_cd_resnet18.npy \\
        --out-dir correlation/analysis/levir_cd_resnet18
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Descriptor names (must match step2_descriptors.py)
from step2_descriptors import DESCRIPTOR_NAMES


METRIC_NAMES = ["F1_change", "mIoU"]


def build_matrix(
    dataset_name:      str,
    results_dir:       Path,
    descriptors_path:  Path,
    out_dir:           Path,
    subsets_json:      Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    Collect results and descriptors into aligned (X, Y) matrices.

    If ``subsets_json`` is provided, it is used to map subset_id → descriptor
    row index (position in JSON array).  This is required when stratified
    subsets are present (IDs are non-sequential, e.g. 1000+).
    Without it the function falls back to assuming subset_id == row_index.

    Returns:
        X: [n_valid, 11] descriptor matrix
        Y: [n_valid, 2]  metric matrix (F1, mIoU)
        included_ids: list of subset_ids that had avg_metrics.json
    """
    X_raw   = np.load(descriptors_path)     # [n_rows, 11]
    n_rows  = X_raw.shape[0]

    # Build subset_id → row_index mapping
    if subsets_json is not None and Path(subsets_json).exists():
        with open(subsets_json) as f:
            subsets_list = json.load(f)
        id_to_row = {s["subset_id"]: i for i, s in enumerate(subsets_list)}
        id_to_sampling = {s["subset_id"]: s.get("sampling", "random")
                          for s in subsets_list}
        all_ids = [s["subset_id"] for s in subsets_list]
        print(f"[step3_build_matrix] Loaded {len(all_ids)} subset entries from {subsets_json}")
    else:
        # Legacy fallback: subset_id == row index
        id_to_row = {i: i for i in range(n_rows)}
        id_to_sampling = {i: "random" for i in range(n_rows)}
        all_ids = list(range(n_rows))
        if subsets_json is not None:
            print(f"[step3_build_matrix] WARNING: --subsets-json not found ({subsets_json}); "
                  "falling back to sequential id→row mapping.")

    X_rows, Y_rows, subset_ids, sampling_tags = [], [], [], []
    missing, failed = [], []

    for subset_id in all_ids:
        avg_path = (
            results_dir
            / dataset_name
            / f"subset_{subset_id:04d}"
            / "avg_metrics.json"
        )
        if not avg_path.exists():
            missing.append(subset_id)
            continue

        with open(avg_path) as f:
            avg = json.load(f)

        f1   = avg.get("F1_change")
        miou = avg.get("mIoU")

        if f1 is None or miou is None or not np.isfinite(f1) or not np.isfinite(miou):
            failed.append(subset_id)
            continue

        row_idx  = id_to_row[subset_id]
        desc_row = X_raw[row_idx]
        if not np.all(np.isfinite(desc_row)):
            print(f"[step3] WARNING subset {subset_id} (row {row_idx}): "
                  "descriptor has NaN — skipping.")
            failed.append(subset_id)
            continue

        X_rows.append(desc_row)
        Y_rows.append([f1, miou])
        subset_ids.append(subset_id)
        sampling_tags.append(id_to_sampling.get(subset_id, "random"))

    X = np.array(X_rows, dtype=np.float32)
    Y = np.array(Y_rows, dtype=np.float32)

    n_random_ok     = sum(1 for t in sampling_tags if t == "random")
    n_stratified_ok = sum(1 for t in sampling_tags if t == "stratified")

    print(f"\n[step3_build_matrix] Results for dataset={dataset_name}")
    print(f"  Total subset entries : {len(all_ids)}")
    print(f"  Complete (in X, Y)   : {len(subset_ids)} "
          f"(random={n_random_ok}, stratified={n_stratified_ok})")
    print(f"  Missing results      : {len(missing)} — "
          f"{missing[:10]}{'...' if len(missing) > 10 else ''}")
    print(f"  Failed / NaN         : {len(failed)}")

    if len(subset_ids) == 0:
        raise RuntimeError(
            "No valid (X, Y) pairs found. "
            "Run step1_train.py and step2_descriptors.py first."
        )

    # Y summary
    print(f"\n  Y summary ({len(subset_ids)} rows):")
    for j, name in enumerate(METRIC_NAMES):
        col = Y[:, j]
        print(f"    {name}: mean={col.mean():.4f}  std={col.std():.4f}  "
              f"[{col.min():.4f}, {col.max():.4f}]")

    # X summary
    print(f"\n  X summary:")
    for j, name in enumerate(DESCRIPTOR_NAMES):
        col = X[:, j]
        print(f"    {name:30s}: mean={col.mean():.4f}  std={col.std():.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "Y.npy", Y)

    with open(out_dir / "descriptor_names.json", "w") as f:
        json.dump(DESCRIPTOR_NAMES, f, indent=2)

    with open(out_dir / "metric_names.json", "w") as f:
        json.dump(METRIC_NAMES, f, indent=2)

    with open(out_dir / "subset_ids.json", "w") as f:
        json.dump(subset_ids, f, indent=2)

    # Save sampling tag alongside for downstream use
    with open(out_dir / "sampling_tags.json", "w") as f:
        json.dump(sampling_tags, f, indent=2)

    summary = {
        "dataset":            dataset_name,
        "n_total":            len(all_ids),
        "n_valid":            len(subset_ids),
        "n_valid_random":     n_random_ok,
        "n_valid_stratified": n_stratified_ok,
        "n_missing":          len(missing),
        "n_failed":           len(failed),
        "missing_ids":        missing,
        "failed_ids":         failed,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[step3_build_matrix] Saved to {out_dir}")
    print(f"  X.npy: {X.shape}")
    print(f"  Y.npy: {Y.shape}")

    return X, Y, subset_ids


def main():
    parser = argparse.ArgumentParser(
        description="Collect training results and descriptors into (X, Y) matrices."
    )
    parser.add_argument("--dataset", default="levir_cd",
                        choices=["levir_cd", "reddplus"])
    parser.add_argument("--results-dir", default="correlation/results",
                        help="Root results directory from step1_train.py")
    parser.add_argument("--descriptors-path", required=True,
                        help="Path to descriptors .npy from step2_descriptors.py")
    parser.add_argument("--subsets-json", default=None,
                        help="Path to subsets JSON from step1_generate_subsets.py. "
                             "Required when stratified subsets are present so that "
                             "subset_id → descriptor row mapping is correct.")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: correlation/analysis/{dataset})")
    args = parser.parse_args()

    results_dir      = Path(args.results_dir)
    descriptors_path = Path(args.descriptors_path)

    if not descriptors_path.exists():
        print(f"ERROR: descriptors file not found: {descriptors_path}")
        sys.exit(1)

    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(__file__).parent / "analysis" / args.dataset
    )

    build_matrix(
        dataset_name=args.dataset,
        results_dir=results_dir,
        descriptors_path=descriptors_path,
        out_dir=out_dir,
        subsets_json=Path(args.subsets_json) if args.subsets_json else None,
    )


if __name__ == "__main__":
    main()
