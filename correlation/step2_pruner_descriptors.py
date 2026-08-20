"""
step2_pruner_descriptors.py — Compute the 14-dimensional descriptor vector for
the subdatasets selected by each coreset method in pruning/*pruner.py.

Unlike step2_descriptors.py (which operates on *random* subsets), this script
runs each registered pruner against the full training set, obtains its selected
index set, and then computes the same 14 descriptors.

The output can be overlaid on the scatter plots produced by step4_analysis.py
to visually compare where the pruners land in descriptor space relative to the
cloud of random subsets.

─── Supported pruners ──────────────────────────────────────────────────────────
Model-free  (no --checkpoint required):
  random, range-0.2, range-0.1, range-0.05,
  kcenter-diff, kcenter-cat, kcenter-change,
  fa-diff, fa-cat, fa-change,
  fd-diff, fd-cat, fd-change,
  la, ld,
  cdi-a1b0c0d0, cdi-a1b1c0d0, cdi-a1b1c1d0,
  cdi-s, cdi-s-d0, cdi-s-nostrat

Model-required  (must pass --checkpoint or --checkpoint-dir):
  el2n, d2

─── Usage ──────────────────────────────────────────────────────────────────────
# All model-free pruners at 1% keep ratio:
python correlation/step2_pruner_descriptors.py \\
    --dataset levir_cd \\
    --data-root downloads/LEVIR-CD \\
    --keep-ratio 0.01 \\
    --centroid-path correlation/levir_cd_centroid_resnet18.npy \\
    --encoder resnet18 \\
    --out-json correlation/pruner_descriptors_levir_cd_resnet18.json

# Specific pruners:
python correlation/step2_pruner_descriptors.py \\
    --dataset levir_cd \\
    --data-root downloads/LEVIR-CD \\
    --keep-ratio 0.01 \\
    --pruners cdi-s fa-diff kcenter-diff random \\
    --centroid-path correlation/levir_cd_centroid_resnet18.npy \\
    --encoder resnet18 \\
    --out-json correlation/pruner_descriptors_levir_cd_resnet18.json

# Model-required pruner (el2n / d2) — pass a directory of checkpoint .pth files:
python correlation/step2_pruner_descriptors.py \\
    --dataset levir_cd \\
    --data-root downloads/LEVIR-CD \\
    --keep-ratio 0.01 \\
    --pruners el2n \\
    --checkpoint-dir work_dirs/warmup/checkpoints \\
    --backbone tinycd \\
    --centroid-path correlation/levir_cd_centroid_resnet18.npy \\
    --encoder resnet18 \\
    --out-json correlation/pruner_descriptors_levir_cd_resnet18.json

─── Output ─────────────────────────────────────────────────────────────────────
{out_json}  :  JSON mapping pruner_name → {
    "indices":    [int, ...],          # selected training indices
    "n_selected": int,
    "descriptors": [float × 14],      # 14 descriptor values
    "descriptor_names": [str × 14],
    "pruner_name": str,
    "keep_ratio": float,
}
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import get_dataset
from pruning import PRUNER_REGISTRY, get_pruner
from correlation.encoder_utils import build_encoder
from correlation.step2_descriptors import (
    compute_descriptors_for_subset,
    _precompute_dataset_pre_feats,
    DESCRIPTOR_NAMES,
    N_DESCRIPTORS,
    LEGACY_N_DESCRIPTORS,
)


# ── Pruner categories ─────────────────────────────────────────────────────────

_MODEL_FREE_PRUNERS = [
    name
    for name, spec in PRUNER_REGISTRY.items()
    if not spec.get("requires_model", False)
]

_MODEL_REQUIRED_PRUNERS = [
    name
    for name, spec in PRUNER_REGISTRY.items()
    if spec.get("requires_model", False)
]


# ── Descriptor resume helpers ─────────────────────────────────────────────────

def _descriptor_row_from_record(rec: dict) -> np.ndarray:
    desc = rec.get("descriptors", [])
    row = np.full(N_DESCRIPTORS, np.nan, dtype=np.float32)
    if not desc:
        return row
    if len(desc) == LEGACY_N_DESCRIPTORS:
        legacy = np.asarray(desc, dtype=np.float32)
        row[0:11] = legacy[0:11]
        row[12] = legacy[11]
        row[13] = legacy[12]
        return row
    n = min(len(desc), N_DESCRIPTORS)
    row[:n] = np.asarray(desc[:n], dtype=np.float32)
    return row


def _descriptor_mask_from_record(rec: dict) -> np.ndarray:
    row = _descriptor_row_from_record(rec)
    return ~np.isfinite(row)


def _record_needs_descriptor_update(rec: dict) -> bool:
    return _descriptor_mask_from_record(rec).any()


# ── Checkpoint loading ────────────────────────────────────────────────────────

def _load_checkpoints(
    backbone_name: str,
    checkpoint_dir: Optional[str],
    checkpoint_paths: Optional[list[str]],
    device: str,
) -> list:
    """
    Load one or more model checkpoints for model-required pruners (EL2N, D2).

    Returns:
        List of torch.nn.Module instances.
    """
    try:
        from train import get_backbone, load_opencd_config, patch_config
        from mmengine.runner import Runner
    except ImportError:
        raise ImportError(
            "mmengine / Open-CD is required to load model checkpoints.\n"
            "  pip install mmengine mmcv mmsegmentation"
        )

    paths: list[str] = []
    if checkpoint_paths:
        paths.extend(checkpoint_paths)
    if checkpoint_dir:
        ckpt_dir = Path(checkpoint_dir)
        paths.extend(sorted(str(p) for p in ckpt_dir.glob("*.pth")))

    if not paths:
        raise ValueError(
            "No checkpoint files found. "
            "Pass --checkpoint or --checkpoint-dir."
        )

    models = []
    for path in paths:
        print(f"  [checkpoints] Loading {path} …")
        # Use torch.load with mmengine Runner's model extraction pattern
        ckpt = torch.load(path, map_location=device)
        state = ckpt.get("state_dict", ckpt)
        # Build a fresh model and load weights
        backbone = get_backbone(backbone_name)
        from mmengine.config import Config
        cfg_path = backbone["config"]
        cfg = Config.fromfile(cfg_path)
        cfg.work_dir = '_temp'
        model = Runner.from_cfg(cfg).model
        model.load_state_dict(state, strict=False)
        model.eval().to(device)
        models.append(model)

    print(f"  [checkpoints] Loaded {len(models)} checkpoint(s).")
    return models


# ── Main logic ────────────────────────────────────────────────────────────────

def run_pruner_and_compute_descriptors(
    pruner_name:           str,
    dataset,
    encoder,
    centroid:              torch.Tensor,
    centroid_diff:         torch.Tensor,
    dataset_change_ratios: np.ndarray,
    keep_ratio:            float,
    device:                str,
    seed:                  int,
    models:                Optional[list] = None,
    pruner_kwargs:         dict | None = None,
    dataset_pre_feats:     torch.Tensor | None = None,
    existing_record:       dict | None = None,
) -> dict:
    """
    Run one pruner on the full dataset, then compute descriptors on the
    selected subset.

    Args:
        pruner_name:           Name from PRUNER_REGISTRY.
        dataset:               Loaded training dataset.
        encoder:               Frozen encoder module.
        centroid:              [d] centroid tensor.
        centroid_diff:         [d] feature-diff centroid tensor.
        dataset_change_ratios: [N] change ratios for the full dataset (for X2).
        keep_ratio:            Fraction to keep.
        device:                CUDA/CPU device string.
        seed:                  RNG seed passed to the pruner.
        models:                Pre-loaded model(s) for model-required pruners.
        pruner_kwargs:         Extra kwargs forwarded to the pruner constructor.

    Returns:
        Dict with keys: pruner_name, indices, n_selected, descriptors,
        descriptor_names, keep_ratio.
    """
    kwargs = dict(keep_ratio=keep_ratio, seed=seed, device=device)
    if pruner_kwargs:
        kwargs.update(pruner_kwargs)

    descriptor_mask = None
    existing_row = None
    if existing_record is not None:
        existing_row = _descriptor_row_from_record(existing_record)
        descriptor_mask = _descriptor_mask_from_record(existing_record)
        if not descriptor_mask.any():
            existing_record["descriptor_names"] = DESCRIPTOR_NAMES
            return existing_record

    print(f"\n{'─'*60}")
    if existing_record is not None and existing_record.get("indices"):
        indices = [int(i) for i in existing_record["indices"]]
        print(
            f"[pruner_descriptors] Updating descriptors for: {pruner_name}  "
            f"(keep_ratio={keep_ratio}, reusing saved indices)"
        )
    else:
        print(f"[pruner_descriptors] Running pruner: {pruner_name}  (keep_ratio={keep_ratio})")
        pruner = get_pruner(pruner_name, **kwargs)

        spec = PRUNER_REGISTRY[pruner_name]
        if spec.get("requires_model", False):
            if models is None:
                raise ValueError(
                    f"Pruner '{pruner_name}' requires model checkpoints. "
                    "Pass --checkpoint or --checkpoint-dir."
                )
            indices = pruner.select(dataset, model=models)
        else:
            indices = pruner.select(dataset, model=None)

        indices = [int(i) for i in indices]
        print(f"  → Selected {len(indices)} samples from {len(dataset)}")

    print(f"  Computing descriptors …")
    descriptors = compute_descriptors_for_subset(
        indices=indices,
        dataset=dataset,
        encoder=encoder,
        centroid=centroid,
        centroid_diff=centroid_diff,
        dataset_change_ratios=dataset_change_ratios,
        device=device,
        dataset_pre_feats=dataset_pre_feats,
        descriptor_mask=descriptor_mask,
        existing=existing_row,
    )

    print(f"  Descriptors: {descriptors.round(4)}")

    return {
        "pruner_name":      pruner_name,
        "keep_ratio":       keep_ratio,
        "n_selected":       len(indices),
        "indices":          indices,
        "descriptors":      descriptors.tolist(),
        "descriptor_names": DESCRIPTOR_NAMES,
    }


def compute_full_dataset_descriptors(
    dataset,
    encoder,
    centroid:              torch.Tensor,
    centroid_diff:         torch.Tensor,
    dataset_change_ratios: np.ndarray,
    device:                str,
    dataset_pre_feats:     torch.Tensor | None = None,
    existing_record:       dict | None = None,
) -> dict:
    """
    Compute the descriptors treating the **entire** training set as a single
    subset (keep_ratio = 1.0).  Stored under the key ``"full"``.

    Progress is shown with a tqdm bar because the full dataset can be large.
    X2 (KL divergence) will be 0 because subset == full dataset.

    Returns:
        Dict with the same schema as :func:`run_pruner_and_compute_descriptors`.
    """
    n = len(dataset)
    indices_iter = tqdm(
        range(n),
        desc="full dataset descriptors",
        unit="sample",
        ncols=90,
    )

    print(f"\n{'─'*60}")
    print(f"[pruner_descriptors] Computing descriptors for full dataset ({n} samples) …")

    descriptor_mask = None
    existing_row = None
    if existing_record is not None:
        existing_row = _descriptor_row_from_record(existing_record)
        descriptor_mask = _descriptor_mask_from_record(existing_record)

    descriptors = compute_descriptors_for_subset(
        indices=indices_iter,
        dataset=dataset,
        encoder=encoder,
        centroid=centroid,
        centroid_diff=centroid_diff,
        dataset_change_ratios=dataset_change_ratios,
        device=device,
        dataset_pre_feats=dataset_pre_feats,
        descriptor_mask=descriptor_mask,
        existing=existing_row,
    )

    print(f"  Descriptors: {descriptors.round(4)}")

    return {
        "pruner_name":      "full",
        "keep_ratio":       1.0,
        "n_selected":       n,
        "indices":          list(range(n)),
        "descriptors":      descriptors.tolist(),
        "descriptor_names": DESCRIPTOR_NAMES,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute 14-dimensional descriptor vectors for the subdatasets "
            "selected by coreset/pruning methods."
        ),
    )

    # ── Dataset ──────────────────────────────────────────────────────────────
    parser.add_argument("--dataset", default="levir_cd",
                        choices=["levir_cd", "reddplus"])
    parser.add_argument("--data-root", required=True,
                        help="Root directory of the dataset")
    parser.add_argument("--csv-path", default=None,
                        help="REDDPlus train CSV path")

    # ── Pruner selection ─────────────────────────────────────────────────────
    parser.add_argument(
        "--pruners", nargs="*", default=None,
        metavar="PRUNER",
        help=(
            "Names of pruners to run (from PRUNER_REGISTRY). "
            "Default: all model-free pruners. "
            f"Model-free: {_MODEL_FREE_PRUNERS}. "
            f"Model-required (need --checkpoint): {_MODEL_REQUIRED_PRUNERS}."
        ),
    )
    parser.add_argument("--keep-ratio", type=float, default=0.01,
                        help="Keep ratio passed to every pruner (default: 0.01 = 1%%)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed passed to every pruner (default: 42)")

    # ── Encoder / centroid ───────────────────────────────────────────────────
    parser.add_argument("--encoder", default="resnet18",
                        choices=["resnet18", "dinov3-vitb-lvd1689m",
                                 "dinov3-vitl-lvd1689m", "dinov3-vitl-sat493m"],
                        help="Frozen encoder for feature-space descriptors (default: resnet18)")
    parser.add_argument("--centroid-path", default=None,
                        help="Path to the full-dataset centroid .npy from compute_centroid.py")

    # ── Model-required pruners ───────────────────────────────────────────────
    parser.add_argument("--backbone", default="tinycd",
                        help="Backbone name (for loading Open-CD config), e.g. tinycd")
    parser.add_argument("--checkpoint", nargs="*", default=None,
                        metavar="PATH",
                        help="Checkpoint .pth file(s) for EL2N / D2")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Directory of *.pth checkpoints for EL2N / D2")

    # ── Output ───────────────────────────────────────────────────────────────
    parser.add_argument("--out-json", default=None,
                        help="Output JSON path (default: correlation/pruner_descriptors"
                             "_{dataset}_{encoder}.json)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--include-full", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Also compute descriptors for the full dataset (key='full', "
                             "keep_ratio=1.0) using tqdm. Default: True. "
                             "Use --no-include-full to skip.")

    args = parser.parse_args()

    # ── Resolve output path ───────────────────────────────────────────────────
    out_json = Path(args.out_json) if args.out_json else (
        Path(__file__).parent
        / f"pruner_descriptors_{args.dataset}_{args.encoder}.json"
    )

    # ── Resolve pruner list ───────────────────────────────────────────────────
    if args.pruners is None:
        pruner_names = _MODEL_FREE_PRUNERS
        print(f"[pruner_descriptors] No --pruners specified; "
              f"running all {len(pruner_names)} model-free pruners.")
    else:
        pruner_names = args.pruners
        unknown = [n for n in pruner_names if n not in PRUNER_REGISTRY]
        if unknown:
            parser.error(
                f"Unknown pruner(s): {unknown}. "
                f"Available: {list(PRUNER_REGISTRY.keys())}"
            )

    # ── Load existing results (to allow resuming) ─────────────────────────────
    existing: dict[str, dict] = {}
    if out_json.exists():
        with open(out_json) as f:
            existing = json.load(f)
        print(f"[pruner_descriptors] Loaded {len(existing)} existing results from {out_json}")

    # ── Load dataset ──────────────────────────────────────────────────────────
    print(f"\n[pruner_descriptors] Loading dataset '{args.dataset}' …")
    if args.dataset == "reddplus":
        if args.csv_path is None:
            parser.error("--csv-path is required for reddplus.")
        train_ds = get_dataset(args.dataset, root=args.data_root, csv_path=args.csv_path)
    else:
        train_ds = get_dataset(args.dataset, root=args.data_root, split="train")
    print(f"  Dataset size: {len(train_ds)}")

    # ── Build encoder ─────────────────────────────────────────────────────────
    print(f"\n[pruner_descriptors] Building encoder '{args.encoder}' …")
    encoder = build_encoder(args.encoder, args.device)

    # ── Load centroid ─────────────────────────────────────────────────────────
    centroid_path = args.centroid_path or str(
        Path(__file__).parent / f"{args.dataset}_centroid_{args.encoder}.npy"
    )
    if not Path(centroid_path).exists():
        parser.error(
            f"Centroid file not found: {centroid_path}\n"
            "Run compute_centroid.py first."
        )
    centroid = torch.from_numpy(np.load(centroid_path)).float()
    print(f"[pruner_descriptors] Centroid: {centroid.shape}")
    centroid_diff = torch.from_numpy(
        np.load(Path(centroid_path).with_name(
            f"{args.dataset}_centroid_diff_{args.encoder}.npy"
        ))
    ).float()
    print(f"[pruner_descriptors] Centroid diff: {centroid_diff.shape}")

    # ── Precompute full-dataset change ratios (for X2) ────────────────────────
    print(f"\n[pruner_descriptors] Precomputing dataset change ratios ({len(train_ds)} samples) …")
    dataset_change_ratios = np.array(
        [
            float(train_ds[i]["gt_semantic_seg"].squeeze(0).numpy().mean())
            for i in tqdm(range(len(train_ds)), desc="Dataset change ratios", leave=False)
        ],
        dtype=np.float32,
    )

    # ── Load model checkpoints (for EL2N / D2) ───────────────────────────────
    needs_model = any(
        PRUNER_REGISTRY[n].get("requires_model", False) for n in pruner_names
    )
    models = None
    if needs_model:
        print("\n[pruner_descriptors] Loading model checkpoints …")
        models = _load_checkpoints(
            backbone_name=args.backbone,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_paths=args.checkpoint,
            device=args.device,
        )

    def _needs_f6() -> bool:
        f6_idx = DESCRIPTOR_NAMES.index("F6_mmd")
        for name in pruner_names:
            rec = existing.get(name)
            if rec is None:
                return True
            if _descriptor_mask_from_record(rec)[f6_idx]:
                return True
        if args.include_full:
            rec = existing.get("full")
            if rec is None:
                return True
            if _descriptor_mask_from_record(rec)[f6_idx]:
                return True
        return False

    need_f6 = _needs_f6()
    dataset_pre_feats = None
    if need_f6:
        print("\n[pruner_descriptors] Precomputing full-dataset pre-image features for F6 …")
        dataset_pre_feats = _precompute_dataset_pre_feats(train_ds, encoder, args.device)

    # ── Run pruners ───────────────────────────────────────────────────────────
    results: dict[str, dict] = dict(existing)
    failed: list[str] = []

    for pruner_name in pruner_names:
        prior = results.get(pruner_name)
        if prior is not None and not _record_needs_descriptor_update(prior):
            print(f"\n[pruner_descriptors] Skipping '{pruner_name}' (already computed).")
            continue

        try:
            result = run_pruner_and_compute_descriptors(
                pruner_name=pruner_name,
                dataset=train_ds,
                encoder=encoder,
                centroid=centroid,
                centroid_diff=centroid_diff,
                dataset_change_ratios=dataset_change_ratios,
                keep_ratio=args.keep_ratio,
                device=args.device,
                seed=args.seed,
                models=models,
                dataset_pre_feats=dataset_pre_feats,
                existing_record=prior,
            )
            results[pruner_name] = result

            # Save incrementally after each pruner (crash-safe)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2)

        except Exception as e:
            print(f"\n[pruner_descriptors] ERROR pruner '{pruner_name}': {e}")
            traceback.print_exc()
            failed.append(pruner_name)

    # ── Full-dataset pseudo-pruner ─────────────────────────────────────────────
    if args.include_full:
        prior_full = results.get("full")
        if prior_full is not None and not _record_needs_descriptor_update(prior_full):
            print("\n[pruner_descriptors] Skipping 'full' (already computed).")
        else:
            try:
                full_result = compute_full_dataset_descriptors(
                    dataset=train_ds,
                    encoder=encoder,
                    centroid=centroid,
                    centroid_diff=centroid_diff,
                    dataset_change_ratios=dataset_change_ratios,
                    device=args.device,
                    dataset_pre_feats=dataset_pre_feats,
                    existing_record=prior_full,
                )
                results["full"] = full_result

                # Crash-safe incremental save
                out_json.parent.mkdir(parents=True, exist_ok=True)
                with open(out_json, "w") as f:
                    json.dump(results, f, indent=2)
            except Exception as e:
                print(f"\n[pruner_descriptors] ERROR computing full-dataset descriptors: {e}")
                traceback.print_exc()
                failed.append("full")

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"[pruner_descriptors] Done.  Results saved → {out_json}")
    print(f"  Completed : {len(results)}")
    print(f"  Failed    : {len(failed)}  {failed}")

    print(f"\n── Descriptor summary ───────────────────────────────────────────")
    print(f"  {'Pruner':<28}  " + "  ".join(f"{n[:8]:<8}" for n in DESCRIPTOR_NAMES))
    print(f"  {'─'*28}  " + "  ".join("─"*8 for _ in DESCRIPTOR_NAMES))
    for pname, rec in sorted(results.items()):
        desc = rec["descriptors"]
        vals = "  ".join(f"{v:8.4f}" for v in desc)
        print(f"  {pname:<28}  {vals}")


if __name__ == "__main__":
    main()
