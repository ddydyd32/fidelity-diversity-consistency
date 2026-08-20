"""
run_experiment.py — Orchestrates the full score → prune → train → eval pipeline.

Runs the complete experiment matrix:
  3 backbones × 3 datasets × (1 full-data + 5 pruners × 3 keep ratios) = 138 runs

The 100% keep ratio baseline is trained once per backbone × dataset and
shared across all pruners (it is the ceiling for F1_vs_full computation).

Usage — single experiment:
    python run_experiment.py \
        --dataset levir_cd --backbone bit --pruner el2n --keep-ratio 0.10 \
        --data-root downloads/LEVIR-CD --results-dir results

Usage — full matrix sweep (sequentially):
    python run_experiment.py --sweep \
        --levir-root  downloads/LEVIR-CD \
        --glad-root   downloads/glad_s2_forest \
        --reddplus-root downloads/exports_reddplus_cloud0.10 \
        --reddplus-csv-train downloads/exports_reddplus_cloud0.10/forest_train.csv \
        --reddplus-csv-val   downloads/exports_reddplus_cloud0.10/forest_val.csv \
        --reddplus-csv-test  downloads/exports_reddplus_cloud0.10/forest_test.csv \
        --results-dir results

All logs and artefacts are written to:
  <results-dir>/<dataset>/<backbone>/<pruner>/k<keep_ratio>/
"""

import argparse, gc, torch
import json
import subprocess
import sys, os
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from backbones import get_backbone
from datasets import get_dataset
from pruning import get_pruner, PRUNER_REGISTRY

# ── Experiment matrix ─────────────────────────────────────────────────────────
VAL_INTERVAL = 1
WARMUP_EPOCHS = 10   # 10% warm-up for EL2N

KEEP_RATIOS = [1.0, 0.10, 0.05, 0.01]
BACKBONES   = ["ttp", "bit", "tinycd", 'snunet', 'changer']
PRUNERS     = list(PRUNER_REGISTRY.keys())
DATASETS    = ["levir_cd", "glad_s2_forest", "reddplus"]

# ── Single-experiment logic ───────────────────────────────────────────────────

def run_single_experiment(
    dataset_name: str,
    backbone_name: str,
    pruner_name: str,
    keep_ratio: float,
    data_root: str,
    results_dir: str,
    csv_path: Optional[str] = None,
    device: str = "cuda",
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
    full_f1: Optional[float] = None,
) -> dict:
    """
    Run one complete experiment:
      [EL2N only] Phase 1: warm-up → scores.npy
      Phase 2: prune → coreset_indices.npy
      Phase 3: train on coreset for TOTAL_ITERS steps → best.pth
      Phase 4: evaluate on test set → metrics.json

    Returns:
        dict of evaluation metrics.
    """
    out_dir = (
        Path(results_dir)
        / dataset_name
        / backbone_name
        / pruner_name
        / f"k{keep_ratio}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        print(f"[run_experiment] Skipping (already done): {out_dir}")
        return json.loads(metrics_path.read_text())

    print(f"\n{'='*70}")
    print(f"[run_experiment] {dataset_name} | {backbone_name} | "
          f"{pruner_name} | keep={keep_ratio:.0%}")
    print(f"{'='*70}")

    # ── Dataset kwargs ────────────────────────────────────────────────────────
    ds_kwargs_train = (
        {"root": data_root, "csv_path": csv_path}
        if dataset_name == "reddplus"
        else {"root": data_root, "split": "train"}
    )

    # ── Phase 1 (EL2N only): warm-up + scoring ────────────────────────────────
    coreset_indices = None

    if pruner_name == "el2n":
        scores_path = Path(results_dir) / dataset_name / backbone_name / "el2n_scores.npy"
        if not scores_path.exists():
            print(f"[run_experiment] WARNING EL2N scores not found at {scores_path}, running warm-up and scoring.")
            _run_score_phase(
                backbone_name=backbone_name,
                dataset_name=dataset_name,
                data_root=data_root,
                results_dir=results_dir,
                csv_path=csv_path,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
            )
        scores = np.load(scores_path)
        n_keep = max(1, int(np.ceil(keep_ratio * len(scores))))
        coreset_indices = np.argsort(scores)[::-1][:n_keep].copy()

    elif (pruner_name == "d2") and keep_ratio < 1.0:
        # BiTeD² needs the actual checkpoint models (not just scores) so it can
        # run the dual forward pass (pair + static) for TC-EL2N scoring.
        # Warm-up checkpoints are shared with EL2N at:
        #   <results_dir>/<dataset>/<backbone>/warmup/epoch_*.pth
        checkpoints = _load_warmup_checkpoint_models(
            backbone_name=backbone_name,
            dataset_name=dataset_name,
            data_root=data_root,
            results_dir=results_dir,
            csv_path=csv_path,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        pruner = get_pruner(
            pruner_name,
            keep_ratio=keep_ratio,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
        )
        train_dataset = get_dataset(dataset_name, **ds_kwargs_train)
        coreset_indices = pruner.select(train_dataset, model=checkpoints)
        # delete checkpoints
        for checkpoint in checkpoints:
            del checkpoint
        gc.collect()
        torch.cuda.empty_cache()

    elif keep_ratio < 1.0:
        pruner = get_pruner(
            pruner_name,
            keep_ratio=keep_ratio,
            device=device,
            batch_size=batch_size if pruner_name != "random" else 32,
            num_workers=num_workers,
            seed=seed,
        )
        train_dataset = get_dataset(dataset_name, **ds_kwargs_train)
        coreset_indices = pruner.select(train_dataset, model=None)

    if coreset_indices is not None:
        np.save(out_dir / "coreset_indices.npy", coreset_indices.astype(np.int64))
        train_dataset = get_dataset(dataset_name, **ds_kwargs_train)
        print(f"[run_experiment] Coreset: {len(coreset_indices)}/{len(train_dataset)} "
              f"({100*keep_ratio:.0f}%)")
        from visualization.coreset_viz import save_coreset_images
        save_coreset_images(train_dataset, coreset_indices, out_dir)

    # ── Phase 2: train ────────────────────────────────────────────────────────
    from train import TOTAL_EPOCHS_LEVIR, TOTAL_EPOCHS_GLAD, TOTAL_EPOCHS_REDDPLUS
    if dataset_name == "levir_cd":
        total_epochs = TOTAL_EPOCHS_LEVIR
    elif dataset_name == "glad_s2_forest":
        total_epochs = TOTAL_EPOCHS_GLAD
    elif dataset_name == "reddplus":
        total_epochs = TOTAL_EPOCHS_REDDPLUS
        
    if os.path.exists(out_dir / f"epoch_{total_epochs}.pth"):
        print(f"[run_experiment] Training already completed for {out_dir}, skip training.")
    else:
        print(f"[run_experiment] Training to {out_dir} with seed={int(os.environ.get('EXPERIMENT_SEED', seed))}...")
        from train import train_with_opencd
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
            seed=int(os.environ.get("EXPERIMENT_SEED", seed)),
        )

    # ── Phase 3: evaluate ─────────────────────────────────────────────────────
    # Fallback to last checkpoint, sorted by time created
    candidates = sorted(out_dir.glob("epoch_*.pth"), key=lambda x: x.stat().st_ctime)
    best_ckpt  = candidates[-1] if candidates else None
    print(f"[run_experiment] Best checkpoint: {best_ckpt}")

    from evaluate import evaluate_checkpoint
    ds_kwargs_test = (
        {"root": data_root, "csv_path": csv_path.replace("train", "test")}
        if dataset_name == "reddplus"
        else {"root": data_root, "split": "test"}
    )
    metrics = evaluate_checkpoint(
        backbone_name=backbone_name,
        dataset_name=dataset_name,
        data_root=data_root,
        checkpoint_path=str(best_ckpt),
        split="test",
        csv_path=ds_kwargs_test.get("csv_path"),
        device=device,
        full_f1=full_f1,
    )

    print(f"[run_experiment] evaluate metrics for dataset={dataset_name} backbone={backbone_name} pruner={pruner_name} keep_ratio={keep_ratio}:")
    s = ""
    m = ""
    for k in ["F1_change", "Recall_change", "mIoU", "Kappa"]:
        s += f" {k}"
        if k == "Kappa":
            m += f"& {metrics[k]:.2f} "
        else:
            m += f"& {metrics[k] * 100:.1f} "
    print(s)
    print(m)

    metrics["experiment"] = {
        "dataset":    dataset_name,
        "backbone":   backbone_name,
        "pruner":     pruner_name,
        "keep_ratio": keep_ratio,
        "n_kept":     int(len(coreset_indices)) if coreset_indices is not None else None,
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def _run_score_phase(backbone_name, dataset_name, data_root, results_dir,
                     csv_path, device, batch_size, num_workers):
    """Run score.py as a subprocess for cleaner memory management."""
    cmd = [
        sys.executable, "score.py",
        "--dataset", dataset_name,
        "--backbone", backbone_name,
        "--data-root", data_root,
        "--results-dir", results_dir,
        "--device", device,
        "--batch-size", str(batch_size),
        "--num-workers", str(num_workers),
    ]
    if csv_path:
        cmd += ["--csv-path", csv_path]
    print(f"[run_experiment] Running warm-up scoring: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _load_warmup_checkpoint_models(
    backbone_name: str,
    dataset_name: str,
    data_root: str,
    results_dir: str,
    csv_path: Optional[str] = None,
    device: str = "cuda",
    batch_size: int = 8,
    num_workers: int = 4,
) -> list:
    """
    Load warm-up checkpoint models from disk for BiTeD² scoring.

    Looks for checkpoints at:
        <results_dir>/<dataset>/<backbone>/warmup/epoch_*.pth

    If none exist yet, runs score.py to generate them (this also produces
    el2n_scores.npy as a side effect, which is fine for EL2N's later use).

    Each returned model is a distinct copy with the weights of one snapshot,
    so averaging TC-EL2N scores across checkpoints is meaningful.

    Args:
        backbone_name: One of "ttp", "bit", "tinycd".
        dataset_name:  One of "levir_cd", "glad_s2_forest", "reddplus".
        data_root:     Dataset root directory.
        results_dir:   Experiment results root.
        csv_path:      REDDPlus TSV path (None for other datasets).
        device:        "cuda" or "cpu".
        batch_size:    (Used when triggering score.py if needed.)
        num_workers:   DataLoader workers.

    Returns:
        List of nn.Module instances (one per checkpoint, distinct weights).
    """
    import copy
    import torch

    shared_dir = Path(results_dir) / dataset_name / backbone_name
    warmup_dir = shared_dir / "warmup"

    ckpt_paths = sorted(warmup_dir.glob("epoch_*.pth")) if warmup_dir.exists() else []
    print(f"[run_experiment/_load_warmup_checkpoint_models] ckpt_paths: {ckpt_paths}")
    if not ckpt_paths:
        # Warm-up not yet run — trigger it via score.py (shares the run with EL2N).
        _run_score_phase(
            backbone_name=backbone_name,
            dataset_name=dataset_name,
            data_root=data_root,
            results_dir=results_dir,
            csv_path=csv_path,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        ckpt_paths = sorted(warmup_dir.glob("epoch_*.pth"))

    if not ckpt_paths:
        raise FileNotFoundError(
            f"No warm-up checkpoints found in {warmup_dir} after running score.py. "
            f"Check score.py output above for errors."
        )

    # Build model architecture via the runner (no training; runner.train() not called).
    from score import build_opencd_runner

    runner = build_opencd_runner(
        backbone_name=backbone_name,
        dataset_name=dataset_name,
        work_dir=str(shared_dir / "_tmp_model_load"),
        max_epochs=1,
        data_root=data_root,
        csv_path=csv_path,
    )

    checkpoints = []
    for ckpt_path in ckpt_paths:
        ckpt  = torch.load(str(ckpt_path), map_location=device)
        state = ckpt.get("state_dict", ckpt)
        runner.model.load_state_dict(state, strict=False)
        # deepcopy so each list entry has INDEPENDENT weights from its snapshot.
        checkpoints.append(copy.deepcopy(runner.model.to(device)))

    print(f"[run_experiment] Loaded {len(checkpoints)} warm-up checkpoint(s) "
          f"from {warmup_dir}")
    return checkpoints


# ── Full sweep ────────────────────────────────────────────────────────────────

def run_sweep(
    results_dir: str,
    levir_root:  str,
    glad_root:   Optional[str] = None,
    reddplus_root: Optional[str] = None,
    reddplus_csv_train: Optional[str] = None,
    reddplus_csv_val:   Optional[str] = None,
    reddplus_csv_test:  Optional[str] = None,
    device: str = "cuda",
    batch_size: int = 8,
    num_workers: int = 4,
):
    """
    Run the full 138-experiment matrix sequentially.

    The 100% keep ratio baseline is trained once per backbone × dataset
    combination and reused across all pruners for F1_vs_full computation.
    """
    all_results = {}

    # ── Map dataset → data_root / csv_path ───────────────────────────────────
    dataset_roots = {"levir_cd": levir_root}
    if glad_root:
        dataset_roots["glad_s2_forest"] = glad_root
    if reddplus_root and reddplus_csv_train:
        dataset_roots["reddplus"] = reddplus_root

    for dataset_name, data_root in dataset_roots.items():
        csv_train = reddplus_csv_train if dataset_name == "reddplus" else None

        for backbone_name in BACKBONES:
            full_f1 = None

            # ── 100% baseline (shared across pruners) ─────────────────────────
            baseline_key = f"{dataset_name}/{backbone_name}/random/k1.0"
            if baseline_key not in all_results:
                baseline_metrics = run_single_experiment(
                    dataset_name=dataset_name,
                    backbone_name=backbone_name,
                    pruner_name="random",
                    keep_ratio=1.0,
                    data_root=data_root,
                    results_dir=results_dir,
                    csv_path=csv_train,
                    device=device,
                    batch_size=batch_size,
                    num_workers=num_workers,
                )
                all_results[baseline_key] = baseline_metrics
                full_f1 = baseline_metrics.get("F1_change")
            else:
                full_f1 = all_results[baseline_key].get("F1_change")

            # ── Pruned runs ───────────────────────────────────────────────────
            for pruner_name in PRUNERS:
                pruned_ratios = [r for r in KEEP_RATIOS if r < 1.0]

                for keep_ratio in pruned_ratios:
                    key = f"{dataset_name}/{backbone_name}/{pruner_name}/k{keep_ratio}"
                    try:
                        metrics = run_single_experiment(
                            dataset_name=dataset_name,
                            backbone_name=backbone_name,
                            pruner_name=pruner_name,
                            keep_ratio=keep_ratio,
                            data_root=data_root,
                            results_dir=results_dir,
                            csv_path=csv_train,
                            device=device,
                            batch_size=batch_size,
                            num_workers=num_workers,
                            full_f1=full_f1,
                        )
                        all_results[key] = metrics
                    except Exception as e:
                        print(f"[run_experiment] ERROR in {key}: {e}")
                        all_results[key] = {"error": str(e)}

    # ── Save combined results ─────────────────────────────────────────────────
    summary_path = Path(results_dir) / "all_results.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[run_experiment] All results saved to {summary_path}")

    return all_results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Orchestrate coreset-cd experiments."
    )
    parser.add_argument("--sweep", action="store_true",
                        help="Run the full 138-experiment matrix")

    # Single-run args
    parser.add_argument("--dataset",    choices=DATASETS)
    parser.add_argument("--backbone",   choices=BACKBONES)
    parser.add_argument("--pruner",     choices=PRUNERS)
    parser.add_argument("--keep-ratio", type=float)
    parser.add_argument("--data-root")
    parser.add_argument("--csv-path",   default=None, help="REDDPlus train CSV")
    parser.add_argument("--full-f1",    type=float, default=None)

    # Sweep args
    parser.add_argument("--levir-root",          default=None)
    parser.add_argument("--glad-root",           default=None)
    parser.add_argument("--reddplus-root",       default=None)
    parser.add_argument("--reddplus-csv-train",  default=None)
    parser.add_argument("--reddplus-csv-val",    default=None)
    parser.add_argument("--reddplus-csv-test",   default=None)

    # Common
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--batch-size",  type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    if args.sweep:
        run_sweep(
            results_dir=args.results_dir,
            levir_root=args.levir_root,
            glad_root=args.glad_root,
            reddplus_root=args.reddplus_root,
            reddplus_csv_train=args.reddplus_csv_train,
            reddplus_csv_val=args.reddplus_csv_val,
            reddplus_csv_test=args.reddplus_csv_test,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    else:
        if not all([args.dataset, args.backbone, args.pruner,
                    args.keep_ratio is not None, args.data_root]):
            parser.error(
                "Single-run mode requires: --dataset, --backbone, --pruner, "
                "--keep-ratio, --data-root"
            )
        run_single_experiment(
            dataset_name=args.dataset,
            backbone_name=args.backbone,
            pruner_name=args.pruner,
            keep_ratio=args.keep_ratio,
            data_root=args.data_root,
            results_dir=args.results_dir,
            csv_path=args.csv_path,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            full_f1=args.full_f1,
        )


if __name__ == "__main__":
    main()
