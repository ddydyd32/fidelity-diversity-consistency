"""
step1_generate_subsets.py — Generate random + stratified subsets for the correlation study.

Two complementary sampling strategies are combined into a single JSON:

  1. **Random subsets** (n_subsets entries)
     Pure uniform random draws — seeds 0 … n_subsets-1.

  2. **Stratified subsets** (appended after random ones)
     The full training set is split into `n_strata` equal-width bins of
     change_ratio.  For each bin, random subsets are drawn exclusively from
     samples whose change_ratio falls in that bin.  Only bins that are
     *not already well-covered* by the random pool are added.  This
     guarantees the descriptor cloud spans the full change_ratio range
     rather than clustering around the dataset mean.

     A stratum is considered "covered" by the random pool if ≥ min_coverage_frac
     of random subsets have a mean change_ratio inside that bin.

For LEVIR-CD (445 train images): 1% → 4 samples per subset.
For REDDPlus: 1% → ~10 samples per subset (depends on train split size).

Usage:
    # Random only (backward-compatible):
    python correlation/step1_generate_subsets.py \\
        --dataset levir_cd \\
        --data-root downloads/LEVIR-CD \\
        --keep-ratio 0.01 \\
        --n-subsets 1000 \\
        --out-json correlation/subsets_levir_cd.json

    # Random + stratified (recommended):
    python correlation/step1_generate_subsets.py \\
        --dataset levir_cd \\
        --data-root downloads/LEVIR-CD \\
        --keep-ratio 0.01 \\
        --n-subsets 1000 \\
        --n-strata 10 \\
        --strata-per-bin 20 \\
        --out-json correlation/subsets_levir_cd.json

Output:
    correlation/subsets_levir_cd.json:
        [
          {
            "subset_id": 0, "seed": 0, "keep_ratio": 0.01,
            "sampling": "random",         # or "stratified"
            "stratum": null,              # or {"bin": 3, "lo": 0.3, "hi": 0.4}
            "indices": [123, 45, 67, 89]
          },
          ...
        ]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import get_dataset


# ── Pure random generation ───────────────────────────────────────────────────

def generate_subsets(
    dataset_name: str,
    data_root: str,
    keep_ratio: float,
    n_subsets: int,
    csv_path: str | None = None,
) -> list[dict]:
    """
    Draw ``n_subsets`` uniform-random coreset subsets from the training split.

    Each subset uses a different seed (0 … n_subsets-1) for reproducibility.

    Returns:
        List of dicts: subset_id, seed, keep_ratio, n_total, sampling, stratum, indices.
    """
    train_ds = _load_dataset(dataset_name, data_root, csv_path)
    n_total  = len(train_ds)
    n_keep   = max(1, int(np.ceil(keep_ratio * n_total)))

    print(f"[step1_generate_subsets] Dataset: {dataset_name}")
    print(f"  Total training samples : {n_total}")
    print(f"  keep_ratio             : {keep_ratio:.1%} → {n_keep} per subset")
    print(f"  Generating {n_subsets} random subsets …")

    subsets = []
    for i in range(n_subsets):
        rng     = np.random.default_rng(i)
        indices = rng.choice(n_total, size=n_keep, replace=False).tolist()
        indices.sort()
        subsets.append(_make_entry(i, i, keep_ratio, n_total, "random", None, indices))

    _print_uniqueness(subsets, n_subsets)
    return subsets


# ── Stratified augmentation ──────────────────────────────────────────────────

def add_stratified_subsets(
    existing_subsets: list[dict],
    dataset_name: str,
    data_root: str,
    keep_ratio: float,
    n_strata: int = 10,
    strata_per_bin: int = 20,
    min_coverage_frac: float = 0.01,
    csv_path: str | None = None,
) -> list[dict]:
    """
    Append stratified subsets to ``existing_subsets`` for bins of change_ratio
    that are under-represented in the existing random pool.

    Algorithm
    ---------
    1. Compute change_ratio for every training sample (fast: mask.mean()).
    2. Define ``n_strata`` equal-width bins over [0, 1].
    3. For each stratum, count how many *random* subsets have a mean
       change_ratio inside that bin.  A stratum is "uncovered" when this
       count < ceil(min_coverage_frac × n_existing_random).
    4. For each uncovered stratum, draw ``strata_per_bin`` subsets by
       sampling exclusively from samples in that bin (with replacement of the
       whole bin if the bin is smaller than n_keep).

    Args:
        existing_subsets:  Output of generate_subsets() — may already contain
                           stratified entries; only "random" ones are counted
                           for coverage.
        n_strata:          Number of equal-width change_ratio bins (default 10).
        strata_per_bin:    How many stratified subsets to add per uncovered bin
                           (default 20).
        min_coverage_frac: A bin needs at least this fraction of the random
                           pool to be considered covered (default 0.01 = 1%).

    Returns:
        Extended list (existing + new stratified subsets).
        Subset IDs continue from max(existing) + 1.
        Seeds are offset by 100_000 to avoid collision with random seeds.
    """
    train_ds = _load_dataset(dataset_name, data_root, csv_path)
    n_total  = len(train_ds)
    n_keep   = max(1, int(np.ceil(keep_ratio * n_total)))

    # ── Step 1: compute per-sample change_ratio ───────────────────────────────
    print(f"\n[step1_generate_subsets] Computing change_ratio for all {n_total} samples …")
    change_ratios = np.array(
        [train_ds[i]["change_ratio"] for i in range(n_total)],
        dtype=np.float32,
    )
    cr_min, cr_max = float(change_ratios.min()), float(change_ratios.max())
    cr_mean, cr_std = float(change_ratios.mean()), float(change_ratios.std())
    print(f"  change_ratio range : [{cr_min:.4f}, {cr_max:.4f}]")
    print(f"  mean ± std         : {cr_mean:.4f} ± {cr_std:.4f}")

    # ── Step 2: define equal-width bins over [global_min, global_max] ─────────
    # Extend slightly so the max value falls inside the last bin.
    bin_edges = np.linspace(cr_min, cr_max + 1e-8, n_strata + 1)
    bin_labels = np.digitize(change_ratios, bin_edges[1:])  # 0 … n_strata-1

    print(f"\n  Stratum layout ({n_strata} bins, equal width in [{cr_min:.4f}, {cr_max:.4f}]):")
    bin_sizes = []
    for b in range(n_strata):
        members = np.where(bin_labels == b)[0]
        lo, hi  = float(bin_edges[b]), float(bin_edges[b + 1])
        print(f"    bin {b:2d}  [{lo:.4f}, {hi:.4f})  → {len(members)} samples")
        bin_sizes.append(len(members))

    # ── Step 3: count coverage by existing random subsets ─────────────────────
    random_subsets = [s for s in existing_subsets if s.get("sampling") == "random"]
    n_random = len(random_subsets)
    min_count = max(1, int(np.ceil(min_coverage_frac * n_random)))

    # For each random subset, compute its mean change_ratio → assign to a bin
    bin_coverage = np.zeros(n_strata, dtype=int)
    for s in random_subsets:
        idx   = np.array(s["indices"])
        s_cr  = change_ratios[idx].mean()
        b     = int(np.digitize(s_cr, bin_edges[1:]))
        b     = min(b, n_strata - 1)
        bin_coverage[b] += 1

    print(f"\n  Coverage by {n_random} random subsets "
          f"(min_count={min_count}, min_coverage_frac={min_coverage_frac:.1%}):")
    uncovered_bins = []
    for b in range(n_strata):
        lo, hi  = float(bin_edges[b]), float(bin_edges[b + 1])
        covered = bin_coverage[b] >= min_count
        flag    = "✓" if covered else "✗ → ADD"
        print(f"    bin {b:2d}  [{lo:.4f}, {hi:.4f})  coverage={bin_coverage[b]:4d}  {flag}")
        if not covered and bin_sizes[b] > 0:
            uncovered_bins.append(b)

    if not uncovered_bins:
        print("\n  All strata already covered — no stratified subsets needed.")
        return existing_subsets

    print(f"\n  Adding {strata_per_bin} subsets × {len(uncovered_bins)} uncovered bins "
          f"= {strata_per_bin * len(uncovered_bins)} new subsets …")

    # ── Step 4: draw stratified subsets for uncovered bins ────────────────────
    next_id   = max(s["subset_id"] for s in existing_subsets) + 1
    seed_base = 100_000   # offset from random seeds (0 … n_subsets-1)
    new_subsets = []

    for b in uncovered_bins:
        lo, hi      = float(bin_edges[b]), float(bin_edges[b + 1])
        members     = np.where(bin_labels == b)[0]
        n_available = len(members)
        replace     = n_available < n_keep    # if bin is tiny, sample with replacement
        stratum_info = {"bin": b, "lo": lo, "hi": hi, "n_bin_samples": n_available}

        for j in range(strata_per_bin):
            seed    = seed_base + b * strata_per_bin + j
            rng     = np.random.default_rng(seed)
            chosen  = rng.choice(members, size=n_keep, replace=replace).tolist()
            chosen.sort()
            new_subsets.append(
                _make_entry(next_id, seed, keep_ratio, n_total,
                            "stratified", stratum_info, chosen)
            )
            next_id += 1

    print(f"  Generated {len(new_subsets)} stratified subsets.")
    return existing_subsets + new_subsets


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_dataset(dataset_name, data_root, csv_path):
    if dataset_name == "reddplus":
        if csv_path is None:
            raise ValueError("--csv-path is required for reddplus.")
        return get_dataset(dataset_name, root=data_root, csv_path=csv_path)
    return get_dataset(dataset_name, root=data_root, split="train")


def _make_entry(
    subset_id: int,
    seed: int,
    keep_ratio: float,
    n_total: int,
    sampling: str,
    stratum: dict | None,
    indices: list[int],
) -> dict:
    return {
        "subset_id":  subset_id,
        "seed":       seed,
        "keep_ratio": keep_ratio,
        "n_total":    n_total,
        "sampling":   sampling,
        "stratum":    stratum,
        "indices":    indices,
    }


def _print_uniqueness(subsets: list[dict], expected: int) -> None:
    all_idx_sets = [frozenset(s["indices"]) for s in subsets]
    n_unique = len(set(all_idx_sets))
    print(f"  Unique subsets: {n_unique}/{len(subsets)}")
    if n_unique < expected:
        print(f"  [WARNING] {expected - n_unique} duplicate subsets — "
              f"increase n_total or decrease keep_ratio.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate random + stratified subsets for the correlation study. "
            "Stratified subsets cover change_ratio ranges that are not yet "
            "represented by the random pool."
        )
    )
    parser.add_argument(
        "--dataset", default="levir_cd",
        choices=["levir_cd", "reddplus"],
    )
    parser.add_argument("--data-root", required=True,
                        help="Dataset root directory")
    parser.add_argument("--csv-path", default=None,
                        help="REDDPlus train CSV path (only for reddplus)")
    parser.add_argument("--keep-ratio", type=float, default=0.01,
                        help="Fraction of training set to keep per subset (default: 0.01)")
    parser.add_argument("--n-subsets", type=int, default=1000,
                        help="Number of random subsets to generate (default: 1000)")

    # Stratified options
    parser.add_argument("--n-strata", type=int, default=10,
                        help="Number of equal-width change_ratio bins for stratification "
                             "(default: 10). Set to 0 to disable stratified augmentation.")
    parser.add_argument("--strata-per-bin", type=int, default=20,
                        help="Stratified subsets to add per uncovered bin (default: 20)")
    parser.add_argument("--min-coverage-frac", type=float, default=0.01,
                        help="A bin must have at least this fraction of the random pool "
                             "to be considered covered (default: 0.01 = 1%%)")

    parser.add_argument("--out-json", default=None,
                        help="Output JSON path (default: correlation/subsets_{dataset}.json)")
    args = parser.parse_args()

    out_json = Path(args.out_json or (
        Path(__file__).parent / f"subsets_{args.dataset}.json"
    ))

    if out_json.exists():
        print(f"[step1_generate_subsets] Output already exists: {out_json}")
        print("  Delete it to regenerate.  Exiting.")
        return

    # ── Phase 1: random subsets ───────────────────────────────────────────────
    subsets = generate_subsets(
        dataset_name=args.dataset,
        data_root=args.data_root,
        keep_ratio=args.keep_ratio,
        n_subsets=args.n_subsets,
        csv_path=args.csv_path,
    )

    # ── Phase 2: stratified augmentation ─────────────────────────────────────
    if args.n_strata > 0:
        subsets = add_stratified_subsets(
            existing_subsets=subsets,
            dataset_name=args.dataset,
            data_root=args.data_root,
            keep_ratio=args.keep_ratio,
            n_strata=args.n_strata,
            strata_per_bin=args.strata_per_bin,
            min_coverage_frac=args.min_coverage_frac,
            csv_path=args.csv_path,
        )
    else:
        print("[step1_generate_subsets] Stratified augmentation disabled (--n-strata 0).")

    # ── Save ──────────────────────────────────────────────────────────────────
    n_random     = sum(1 for s in subsets if s.get("sampling") == "random")
    n_stratified = sum(1 for s in subsets if s.get("sampling") == "stratified")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(subsets, f, indent=2)

    print(f"\n[step1_generate_subsets] Saved {len(subsets)} subsets → {out_json}")
    print(f"  Random     : {n_random}")
    print(f"  Stratified : {n_stratified}")


if __name__ == "__main__":
    main()
