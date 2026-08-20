"""
Pruning methods module for coreset-cd.

Usage:
    from pruning import get_pruner, PRUNER_REGISTRY
    pruner = get_pruner("el2n", keep_ratio=0.10, device="cuda")
    indices = pruner.select(train_dataset, model=checkpoint_list)
"""

from .base_pruner import BasePruner
from .random_pruner import RandomPruner
from .el2n_pruner import EL2NPruner
from .kcenter_pruner import KCenterPruner
from .fa_pruner import FAPruner
from .fd_pruner import FDPruner
from .la_pruner import LAPruner
from .ld_pruner import LDPruner
from .d2_pruner import D2Pruner
from .utils import aggregate_score
from .rtpg_pruner import FDCPrunePruner, FDCGrowPruner, COEF_LEVIR, COEF_REDD


PRUNER_REGISTRY: dict = {
    "random": {
        "class":          RandomPruner,
        "requires_model": False,
    },
    "el2n": {
        "class":          EL2NPruner,
        "requires_model": True,    # needs warm-up checkpoints
    },
    # ── k-Center variants ─────────────────────────────────────────────────────
    "kcenter-diff": {
        "factory":        lambda *args, **kw: KCenterPruner(*args, **kw, structure="diff"),
        "requires_model": False,
    },
    "kcenter-cat": {
        "factory":        lambda *args, **kw: KCenterPruner(*args, **kw, structure="cat"),
        "requires_model": False,
    },
    "kcenter-change": {
        "factory":        lambda *args, **kw: KCenterPruner(*args, **kw, structure="change"),
        "requires_model": False,
    },
    # ── Feature Activation (FA) variants ──────────────────────────────────────
    "fa-diff": {
        "factory":        lambda *args, **kw: FAPruner(*args, **kw, structure="diff"),
        "requires_model": False,
    },
    "fa-cat": {
        "factory":        lambda *args, **kw: FAPruner(*args, **kw, structure="cat"),
        "requires_model": False,
    },
    "fa-change": {
        "factory":        lambda *args, **kw: FAPruner(*args, **kw, structure="change"),
        "requires_model": False,
    },
    # ── Feature Diversity (FD) variants ───────────────────────────────────────
    "fd-diff": {
        "factory":        lambda *args, **kw: FDPruner(*args, **kw, structure="diff"),
        "requires_model": False,
    },
    "fd-cat": {
        "factory":        lambda *args, **kw: FDPruner(*args, **kw, structure="cat"),
        "requires_model": False,
    },
    "fd-change": {
        "factory":        lambda *args, **kw: FDPruner(*args, **kw, structure="change"),
        "requires_model": False,
    },
    "la": {
        "class":          LAPruner,
        "requires_model": False,
    },
    "ld": {
        "class":          LDPruner,
        "requires_model": False,
        "description":    "I randomly came up with this method.",
    },
    "d2": {
        "class":          D2Pruner,
        "requires_model": True,    # needs warm-up checkpoints (same as EL2N)
    },

    "fdc-g-of2-a100b100c010d010": {
        "factory":        lambda *a, **kw: FDCGrowPruner(
            *a, **kw, alpha=1, beta=1, gamma=0.1, delta=0.1,
        ),
        "requires_model": False,
    },
    "fdc-p-of2-a100b100c010d010": {
        "factory":        lambda *a, **kw: FDCPrunePruner(
            *a, **kw, oversample_factor=2, alpha=1, beta=1, gamma=0.1, delta=0.1,
        ),
        "requires_model": False,
    },
    "fdc-g-of2-a010b100c010d010": {
        "factory":        lambda *a, **kw: FDCGrowPruner(
            *a, **kw, alpha=0.1, beta=1, gamma=0.1, delta=0.1,
        ),
        "requires_model": False,
    },
    "fdc-p-of2-a010b100c010d010": {
        "factory":        lambda *a, **kw: FDCPrunePruner(
            *a, **kw, oversample_factor=2, alpha=0.1, beta=1, gamma=0.1, delta=0.1,
        ),
        "requires_model": False,
    },


    # ── ablate p in prune ─────────────────────────────────
    "fdc-p-levir-paper-1.8": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.8, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.8": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.8, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.6": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.6, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.6": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.6, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.4": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.4, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.4": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.4, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.2": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.2": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.2-noI1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=0, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.2-noI1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=0, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.2-noL1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=1, beta=0, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.2-noL1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=0.1, beta=0, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.2-noF1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=1, beta=1, gamma=0, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.2-noF1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=0.1, beta=1, gamma=0, delta=0.1),
        "requires_model": False,
    },
    "fdc-p-levir-paper-1.2-noF2": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=1, beta=1, gamma=0.1, delta=0),
        "requires_model": False,
    },
    "fdc-p-redd-paper-1.2-noF2": {
        "factory":        lambda *a, **kw: FDCPrunePruner(*a, **kw, oversample_factor=1.2, alpha=0.1, beta=1, gamma=0.1, delta=0),
        "requires_model": False,
    },
    # ── ablate g in prune ─────────────────────────────────
    "fdc-g-levir-paper-0.8": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.8, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-redd-paper-0.8": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.8, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-levir-paper-0.6": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.6, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-redd-paper-0.6": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.6, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-levir-paper-0.4": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.4, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-redd-paper-0.4": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.4, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-levir-paper-0.2": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.2, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-redd-paper-0.2": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.2, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-levir-paper-0.0": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.0, alpha=1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },
    "fdc-g-redd-paper-0.0": {
        "factory":        lambda *a, **kw: FDCGrowPruner(*a, **kw, init_fraction=0.0, alpha=0.1, beta=1, gamma=0.1, delta=0.1),
        "requires_model": False,
    },

    # ── DCA-Prune: single-signal ablations ────────────────────────────────────
    "fdc-p-i3": {
        "factory":        lambda *a, **kw: FDCPrunePruner(
            *a, use_i3=True, use_l1=False, use_f1=False, use_f4=False, oversample_factor=1.2, alpha=1, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Prune ablation: I3 (image diversity) only.",
    },
    "fdc-p-l1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(
            *a, use_i3=False, use_l1=True,  use_f1=False, use_f4=False, oversample_factor=1.2, beta=1, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Prune ablation: L1 (change ratio) only.",
    },
    "fdc-p-f1": {
        "factory":        lambda *a, **kw: FDCPrunePruner(
            *a, use_i3=False, use_l1=False, use_f1=True,  use_f4=False, oversample_factor=1.2, gamma=0.1, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Prune ablation: F1 (feature diversity) only.",
    },
    "fdc-p-f4": {
        "factory":        lambda *a, **kw: FDCPrunePruner(
            *a, use_i3=False, use_l1=False, use_f1=False, use_f4=True,  oversample_factor=1.2, delta=0.1, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Prune ablation: F4 (label–feat consistency) only.",
    },

    # ── DCA-Grow: single-signal ablations ─────────────────────────────────────
    "fdc-g-i3": {
        "factory":        lambda *a, **kw: FDCGrowPruner(
            *a, use_i3=True,  use_l1=False, use_f1=False, use_f4=False, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Grow ablation: I3 (image diversity) only.",
    },
    "fdc-g-l1": {
        "factory":        lambda *a, **kw: FDCGrowPruner(
            *a, use_i3=False, use_l1=True,  use_f1=False, use_f4=False, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Grow ablation: L1 (change ratio) only.",
    },
    "fdc-g-f1": {
        "factory":        lambda *a, **kw: FDCGrowPruner(
            *a, use_i3=False, use_l1=False, use_f1=True,  use_f4=False, **kw
        ),
        "requires_model": False,
        "description":    "DCA-Grow ablation: F1 (feature diversity) only.",
    },
    "fdc-g-f4": {
        "factory":        lambda *a, **kw: FDCGrowPruner(
            *a, use_i3=False, use_l1=False, use_f1=False, use_f4=True,  **kw
        ),
        "requires_model": False,
        "description":    "DCA-Grow ablation: F4 (label–feat consistency) only.",
    },

}


def get_pruner(name: str, **kwargs) -> BasePruner:
    """
    Instantiate a pruner by name.

    Args:
        name:     Key in PRUNER_REGISTRY (e.g. ``"el2n"``, ``"kcenter-cat"``).
        **kwargs: Passed to the pruner class __init__
                  (must include at least `keep_ratio`).

    Returns:
        Instantiated BasePruner subclass.
    """
    if name not in PRUNER_REGISTRY:
        raise ValueError(
            f"Unknown pruner '{name}'. "
            f"Available: {list(PRUNER_REGISTRY.keys())}"
        )
    entry = PRUNER_REGISTRY[name]
    if "factory" in entry:
        return entry["factory"](**kwargs)
    return entry["class"](**kwargs)


__all__ = [
    "BasePruner",
    "RandomPruner",
    "EL2NPruner",
    "KCenterPruner",
    "FAPruner",
    "FDPruner",
    "LAPruner",
    "LDPruner",
    "D2Pruner",
    "FDCPrunePruner",
    "FDCGrowPruner",
    "COEF_LEVIR",
    "COEF_REDD",
    "aggregate_score",

    "PRUNER_REGISTRY",
    "get_pruner",
]
