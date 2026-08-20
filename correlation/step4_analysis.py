"""
step4_analysis.py — Full regression analysis pipeline for the correlation study.

Reads:
    correlation/analysis/{tag}/X.npy           [n, 11]  descriptors
    correlation/analysis/{tag}/Y.npy           [n, 2]   (F1, mIoU)
    correlation/analysis/{tag}/descriptor_names.json
    correlation/analysis/{tag}/metric_names.json

Produces (in --out-dir):
    1. correlation_heatmap.png — Descriptor × descriptor Pearson correlation (full set)
    2. dropped_descriptors.json — Redundant descriptors removed before regression
    3. univariate_r2.png      — Bar chart: R² of each kept descriptor vs target
    4. scatter/*.png          — One scatter per descriptor (full set, incl. pruned)
    5. lasso_coefficients.png  — Lasso on non-redundant descriptors only
    6. rf_importance.png       — Random Forest permutation importance
    7. cv_r2_table.csv         — Cross-validated R² for all models
    8. cv_r2_table.png         — Bar chart of cross-validated R²

Step 4.3 (pairwise correlation) runs first. Highly correlated descriptor
pairs (|r| > --corr-threshold) are pruned before regression (4.1, 4.4–4.6).
Step 4.2 scatter plots always use the full descriptor set.
When both members of a pair exceed the threshold, the one with lower univariate R²
vs the target is dropped.

Usage:
    python correlation/step4_analysis.py \\
        --analysis-dir correlation/analysis/levir_cd_resnet18 \\
        --target F1_change \\
        --out-dir correlation/figures/levir_cd_resnet18
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

Avenir_FONT_DIR = Path(".")
Avenir_TITLE_FONT = Avenir_FONT_DIR / "Avenir Heavy.ttf"
Avenir_FALLBACK_FAMILY = "DejaVu Sans"

_EXCLUDE_DESCRIPTORS = [
#   "L1_change_ratio",
  "L2_morpho_complexity",
  "L3_cc_density",
  "I1_mean_abs_diff",
  "I2_diff_entropy",
#   "I3_image_diversity",
#   "F1_feature_diversity",
  "F2_prepost_feat_dist",
  "F3_centroid_dist",
#   "F4_label_feat_consistency",
  "F5_centroid_diff_dist",
  "X1_mask_diff_calibration",
  "X2_compression_fidelity"    
]


def _filter_descriptors(
    X: np.ndarray,
    desc_names: list[str],
    exclude: list[str],
) -> tuple[np.ndarray, list[str], list[int]]:
    if not exclude:
        return X, desc_names, list(range(len(desc_names)))

    exclude_set = set(exclude)
    missing = [name for name in exclude if name not in desc_names]
    if missing:
        print(f"[step4_analysis] Exclude descriptors not found: {missing}")

    keep_indices = [i for i, name in enumerate(desc_names) if name not in exclude_set]
    dropped = [name for name in desc_names if name in exclude_set]
    if dropped:
        print(f"[step4_analysis] Excluding descriptors: {dropped}")

    if not keep_indices:
        raise RuntimeError("All descriptors were excluded; nothing left to analyze.")

    if len(keep_indices) == len(desc_names):
        return X, desc_names, keep_indices

    X_filtered = X[:, keep_indices]
    desc_filtered = [desc_names[i] for i in keep_indices]
    return X_filtered, desc_filtered, keep_indices


def _filter_pruner_records(
    pruner_records: dict | None,
    keep_indices: list[int],
) -> None:
    if not pruner_records or not keep_indices:
        return

    max_idx = max(keep_indices)
    for rec in pruner_records.values():
        descs = rec.get("descriptors")
        if descs is None or len(descs) <= max_idx:
            continue
        rec["descriptors"] = [descs[i] for i in keep_indices]

        names = rec.get("descriptor_names")
        if names is not None and len(names) > max_idx:
            rec["descriptor_names"] = [names[i] for i in keep_indices]


def _apply_full_baseline(
    X: np.ndarray,
    desc_names: list[str],
    pruner_records: dict | None,
    target_desc: str = "L1_change_ratio",
    baseline_pruner: str = "full",
) -> float | None:
    if target_desc not in desc_names:
        return None

    if pruner_records is None:
        raise RuntimeError(
            f"Cannot shift {target_desc} without pruner records. "
            "Provide --pruner-json containing a 'full' entry."
        )

    col_idx = desc_names.index(target_desc)
    baseline = None

    if baseline_pruner in pruner_records:
        descs = pruner_records[baseline_pruner].get("descriptors")
        if descs is not None and len(descs) > col_idx:
            baseline = float(descs[col_idx])

    if baseline is None:
        for rec in pruner_records.values():
            if rec.get("pruner_name") == baseline_pruner:
                descs = rec.get("descriptors")
                if descs is not None and len(descs) > col_idx:
                    baseline = float(descs[col_idx])
                    break

    if baseline is None:
        raise RuntimeError(
            f"Full baseline not found for {target_desc}. "
            "Ensure pruner JSON includes a 'full' descriptor entry."
        )

    X[:, col_idx] = 1 - np.abs((X[:, col_idx] - baseline))
    for rec in pruner_records.values():
        descs = rec.get("descriptors")
        if descs is None or len(descs) <= col_idx:
            continue
        descs[col_idx] = 1 - np.abs((float(descs[col_idx]) - baseline))

    print(
        f"[step4_analysis] {target_desc} shifted by full baseline "
        f"({baseline:.6f})."
    )
    return baseline

def _register_custom_fonts(font_dir: Path = Avenir_FONT_DIR) -> str:
    """
    Register Avenir .ttf files and return the family name to use.
    Falls back to Avenir_FALLBACK_FAMILY if the files aren't found.
    """
    if not font_dir.exists():
        print(f"[WARN] Avenir font directory not found: {font_dir}")
        return Avenir_FALLBACK_FAMILY

    found: List[str] = []
    for ttf in sorted(font_dir.rglob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))
        found.append(ttf.name)

    if not found:
        print(f"[WARN] No Avenir .ttf files found in {font_dir}; falling back to {Avenir_FALLBACK_FAMILY}")
        return Avenir_FALLBACK_FAMILY

    print(f"[INFO] Registered fonts: {found}")
    return "Avenir"

class PlotConfig:
    # figure_size: Tuple[float, float] = (32.0, 4) # necessity-monet
    # margin_left: float = 0.04 # necessity-monet
    # margin_right: float = 0.995 # necessity-monet
    # wspace: float = 0.2 # necessity-monet
    figure_size: Tuple[float, float] = (36.0, 3.5) # contribution-monet
    margin_left: float = 0.04 # contribution-monet
    margin_right: float = 0.99 # contribution-monet
    wspace: float = 0.2 # contribution-monet

    margin_top: float = 0.92
    margin_bottom: float = 0.16
    title_fontsize: int = 18
    label_fontsize: int = 18
    tick_fontsize: int = 14
    legend_size: int = 20
    line_width: float = 3
    fill_alpha: float = 0.18
    font_family: str = "Avenir"
    colors: Tuple[str, ...] = (
        "#753742",
        "#CEA07E",
        '#646F58',
    )

CONFIG = PlotConfig()
def _apply_style() -> None:
    family = _register_custom_fonts()
    plt.rcParams["text.usetex"]      = False   # switch to True (+ install cm-super) for real LaTeX
    plt.rcParams["mathtext.fontset"] = "cm"    # Computer Modern — same look as LaTeX
    plt.rcParams["font.family"]      = family
    plt.rcParams["font.size"]        = CONFIG.label_fontsize
    plt.rcParams["axes.titlesize"]   = CONFIG.title_fontsize
    plt.rcParams["axes.labelsize"]   = CONFIG.label_fontsize
    plt.rcParams["xtick.labelsize"]  = CONFIG.tick_fontsize
    plt.rcParams["ytick.labelsize"]  = CONFIG.tick_fontsize
    plt.xticks([])
    plt.yticks([])
_apply_style()
# ── Lazy sklearn imports (so the script gives a clean error if missing) ───────

def _import_sklearn():
    try:
        from sklearn.linear_model import LassoCV, RidgeCV
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import cross_val_score, KFold
        from sklearn.preprocessing import StandardScaler
        return (LassoCV, RidgeCV, RandomForestRegressor,
                permutation_importance, cross_val_score, KFold,
                StandardScaler)
    except ImportError:
        print(
            "ERROR: scikit-learn is not installed.\n"
            "  pip install scikit-learn\n"
        )
        sys.exit(1)


# ── Plot helpers ──────────────────────────────────────────────────────────────

PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
    "#CCB974", "#64B5CD", "#76c893",
]
FIGSIZE_WIDE  = (14, 5)
FIGSIZE_SQUARE = (8, 7)


def _savefig(fig: plt.Figure, path: Path, dpi: int = 150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    # print(f"  → {path}")


# ── Step 4.1: Univariate R² ───────────────────────────────────────────────────

def plot_univariate_r2(
    X: np.ndarray,
    Y: np.ndarray,
    desc_names: list[str],
    metric_names: list[str],
    out_dir: Path,
    target_idx: int,
):
    """
    Compute and plot R² from simple linear regression of each descriptor vs target.
    Also prints the ranking.
    """
    target_name = metric_names[target_idx]
    y = Y[:, target_idx]
    n, p = X.shape

    r2_list = []
    for j in range(p):
        x = X[:, j]
        slope, intercept, r, pval, _ = stats.linregress(x, y)
        r2_list.append((desc_names[j], r ** 2, r, pval))

    r2_list.sort(key=lambda t: t[1], reverse=True)

    print(f"\n── Univariate R² ranking vs {target_name} ───────────────────────")
    for i, (name, r2, r, pval) in enumerate(r2_list):
        sig = " *" if pval < 0.05 else ("  " if pval < 0.1 else "")
        print(f"  {i+1:2d}. {name:30s}  R²={r2:.4f}  r={r:+.3f}  p={pval:.3f}{sig}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    names  = [t[0] for t in r2_list]
    r2vals = [t[1] for t in r2_list]
    pvals  = [t[3] for t in r2_list]
    colors = [PALETTE[i % len(PALETTE)] for i in range(p)]
    edge_colors = ["black" if pv < 0.05 else "none" for pv in pvals]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bars = ax.barh(names[::-1], r2vals[::-1], color=colors[::-1],
                   edgecolor=edge_colors[::-1], linewidth=1.2)
    ax.set_xlabel(f"R² (univariate OLS vs {target_name})", fontsize=12)
    ax.set_title(f"Univariate R² Ranking — {target_name}\n"
                 f"(black border = p < 0.05, n={n})", fontsize=13)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(left=0)

    # Annotate bars
    for bar, r2v in zip(bars, r2vals[::-1]):
        ax.text(r2v + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{r2v:.3f}", va="center", ha="left", fontsize=9)

    fig.tight_layout()
    _savefig(fig, out_dir / f"univariate_r2_{target_name}.png")

    return r2_list


# ── Step 4.2: Scatter plots ───────────────────────────────────────────────────

def plot_scatter_top3(
    X: np.ndarray,
    Y: np.ndarray,
    r2_ranking: list[tuple],
    metric_names: list[str],
    out_dir: Path,
    target_idx: int,
    n_top: int = 3,
):
    target_name = metric_names[target_idx]
    y = Y[:, target_idx]

    # Map descriptor names to column indices
    desc_to_col = {name: j for j, name in
                   enumerate([t[0] for t in sorted(r2_ranking, key=lambda t: t[0])])}
    # Rebuild column-index mapping from original order
    desc_names = [t[0] for t in r2_ranking]   # sorted by R², high first
    # We need the original X column order
    # r2_ranking stores names in the order of X columns? No — we need to map back.
    # Store desc_name → X_col in a separate pass.
    pass

    top_names = [t[0] for t in r2_ranking[:n_top]]

    fig, axes = plt.subplots(1, n_top, figsize=(5 * n_top, 5))
    if n_top == 1:
        axes = [axes]

    for ax, desc_name in zip(axes, top_names):
        # Find X column
        col_idx = next(j for j, t in enumerate(r2_ranking)
                       if t[0] == desc_name)
        # r2_ranking is sorted; we need original column index
        # We'll find it differently: match by name in desc_names_orig
        # Actually we should pass desc_names_orig — let's extract from r2_ranking
        # r2_ranking item = (name, r2, r, pval). We need the original X column.
        # This is tricky. Let's just recompute from sorted names.
        pass

    plt.close(fig)

    # Rebuild with correct column mapping
    # r2_ranking was built from enumerate(desc_names) where desc_names is in
    # X column order. So r2_ranking[i] corresponds to X[:, i] (before sorting).
    # After sorting by R², the original column index is lost.
    # Solution: store (name, r2, r, pval, col_idx) in the ranking.
    pass

    # (Re-done below in the actual implementation without the confusion)


def plot_scatter_all(
    X: np.ndarray,
    Y: np.ndarray,
    r2_sorted: list[tuple],    # (name, r2, r, pval, reg_col_idx, orig_col_idx)
    metric_names: list[str],
    out_dir: Path,
    target_idx: int,
    pruner_records: dict | None = None,
    results_dir: Path | None = None,
    dataset: str | None = None,
    backbone: str | None = None,
    pruner_name_map: dict[str, str] | None = None,
    sampling_tags: list[str] | None = None,
):
    """
    Save one scatter plot PNG per descriptor (X-axis) vs the target metric (Y-axis).

    Files are named:  scatter_{desc_name}_{target_name}.png
    They are saved in ``out_dir / "scatter"`` to avoid cluttering the main figures dir.

    If ``pruner_records`` is provided (from step2_pruner_descriptors.py JSON),
    each pruner is overlaid as a **distinct labelled dot** when its
    ``results/{dataset}/{backbone}/{pruner}/k{ratio}/metrics.json`` exists,
    or as a **vertical dashed line** otherwise.
    """
    # ═══════════════════════════════════════════════════════════════════════════
    # PLOT CONFIGURATION — edit these values to restyle all scatter plots at once
    # ═══════════════════════════════════════════════════════════════════════════
    CFG = dict(
        # Figure
        fig_w          = 6,      # inches — single-panel width
        fig_h          = 6,      # inches — single-panel height
        dpi            = 300,      # output resolution

        # Fonts
        title_fontsize  = 13,
        axis_fontsize   = 12,
        tick_fontsize   = 10,
        legend_fontsize = 12,
        annot_fontsize  = 10,      # R², r, p annotation inside the plot

        # Margins / layout
        left_margin    = 0.13,     # figure left margin (fraction)
        right_margin   = 0.97,
        bottom_margin  = 0.13,
        top_margin     = 0.88,     # leaves room for title

        # Random-subset cloud
        cloud_alpha    = 0.50,
        cloud_size     = 40,       # marker area (pts²)
        cloud_edgecolor = "white",
        cloud_linewidth = 0.35,
        cloud_zorder   = 2,

        # OLS regression line
        ols_color      = "#c0392b",   # deep crimson
        ols_linewidth  = 2.0,
        ols_zorder     = 3,

        # Pruner dots (when Y is known)
        pruner_dot_size     = 200,    # pts²
        pruner_dot_edge_lw  = 0.9,
        pruner_dot_edgecolor = "black",
        pruner_dot_zorder   = 5,

        # Pruner vlines (when Y is unknown)
        pruner_vline_lw     = 1.4,
        pruner_vline_alpha  = 0.75,
        pruner_vline_style  = "--",
        pruner_vline_zorder = 4,

        # Stat-significance annotation box
        annot_boxstyle   = "round,pad=0.3",
        annot_facecolor  = "white",
        annot_edgecolor  = "#cccccc",
        annot_alpha      = 0.85,

        # R² rank label in subplot title  ("#1", "#2", ...)
        show_rank        = True,
    )
    # ═══════════════════════════════════════════════════════════════════════════

    # Pruner colour / marker palette (set independently from PALETTE above)
    _PRUNER_COLORS = [
        "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
        "#a65628", "#f781bf", "#555555", "#e6ab02", "#1b9e77", "#d95f02",
        "#7570b3", "#e7298a", "#66a61e", "#a6761d", "#666666",
    ]
    _PRUNER_MARKERS = [
        "*", "D", "^", "s", "P", "X", "v", "<", ">", "h", "p",
        "H", "+", "x", "4", "3",
    ]
    _PRUNER_COLORS = {
        'full': '#472D30',
        'el2n': '#C9CBA3',
        'd2': '#B3B67C',
        'fa-diff': '#681E12',
        'fd-diff': '#FFB01F',
        'kcenter-diff': '#644044',
        'la': '#C6959D',
        # 'RRTPPrunePruner': 'O',
        'RRTPGrowPruner': '#E26D5C',
    }
    _PRUNER_MARKERS = {
        'full': 's',
        'el2n': 'p',
        'd2': 'h',
        'fa-diff': '<',
        'fd-diff': '^',
        'kcenter-diff': 'v',
        'la': 'o',
        # 'RRTPPrunePruner': 'O',
        'RRTPGrowPruner': '*',
    }
    cloud_color_random = '#b5c99a'
    cloud_color_stratified = '#B2C171'

    target_name = metric_names[target_idx]
    y = Y[:, target_idx]
    n = len(y)

    # Build rank lookup: reg_col_idx → rank (1-based, 1 = highest R²)
    rank_of = {t[4]: i + 1 for i, t in enumerate(r2_sorted)}

    # ── Resolve per-pruner Y values from results/ ─────────────────────────────
    pruner_dots:   dict[str, dict] = {}   # name → {descriptors, y}
    pruner_vlines: dict[str, dict] = {}   # name → {descriptors}   (no Y)

    if pruner_records:
        expected_p = X.shape[1]
        for pname, rec in sorted(pruner_records.items()):
            descs = rec.get("descriptors")
            if 'casp' in pname or ('random' in pname and rec.get("keep_ratio", 0.01) != 1):
                continue
            if descs is None or len(descs) != expected_p:
                continue
            keep_ratio = rec.get("keep_ratio", 0.01)
            k_str      = f"k{keep_ratio:g}" if keep_ratio != 1 else "k1.0"
            y_val      = None
            if results_dir is not None and dataset and backbone:
                mp = (
                    Path(results_dir) / dataset / backbone
                    / (pname if pname != 'full' else 'random') / k_str / "metrics.json"
                )
                if mp.exists():
                    with open(mp) as fh:
                        mj = json.load(fh)
                    y_val = mj.get(target_name)
                    if y_val is not None and not np.isfinite(y_val):
                        y_val = None
                    # print(mp, y_val)
                # else:
                    # print('mp:', mp)
            # else:
                # print('res:', results_dir)

            if y_val is not None:
                pruner_dots[pname]   = {"descriptors": descs, "y": float(y_val)}
            else:
                pruner_vlines[pname] = {"descriptors": descs}

    # ── One plot per descriptor ───────────────────────────────────────────────
    scatter_dir = out_dir / "scatter"
    scatter_dir.mkdir(parents=True, exist_ok=True)

    # Iterate in R²-descending order so logs read nicely
    for rank, (desc_name, r2, r_val, pval, reg_col, orig_col) in enumerate(
        r2_sorted, start=1
    ):
        x = X[:, reg_col]
        x_mean, x_std = x.mean(), x.std()
        inlier = (x >= x_mean - 2 * x_std) & (x <= x_mean + 2 * x_std)

        fig, ax = plt.subplots(
            figsize=(CFG["fig_w"], CFG["fig_h"]),
        )
        ax.tick_params(axis="both", which="both", length=0)
        fig.subplots_adjust(
            left   = CFG["left_margin"],
            right  = CFG["right_margin"],
            bottom = CFG["bottom_margin"],
            top    = CFG["top_margin"],
        )
        ax.tick_params(labelsize=CFG["tick_fontsize"])

        # Random-subset cloud (x outliers beyond mean ± 2σ removed)
        tags = np.asarray(sampling_tags) if sampling_tags is not None else None
        cloud_layers = (
            ("random",     cloud_color_random,     "Random\ncoresets"),
            ("stratified", cloud_color_stratified, "Stratified\ncoresets"),
        )
        if tags is not None and len(tags) == n:
            for sampling, color, label in cloud_layers:
                mask = inlier & (tags == sampling)
                if not mask.any():
                    continue
                x_pts = x[mask]
                y_pts = y[mask]
                if 'x2' in desc_name.lower():
                    x_pts = np.where(x_pts > 0, 6 - x_pts, 0)
                ax.scatter(
                    x_pts, y_pts,
                    alpha      = CFG["cloud_alpha"],
                    s          = CFG["cloud_size"],
                    color      = color,
                    edgecolors = CFG["cloud_edgecolor"],
                    linewidth  = CFG["cloud_linewidth"],
                    zorder     = CFG["cloud_zorder"],
                    label      = label,
                )
        else:
            x_plot, y_plot = x[inlier], y[inlier]
            if 'x2' in desc_name.lower():
                x_plot = np.where(x_plot > 0, 6 - x_plot, 0)
            ax.scatter(
                x_plot, y_plot,
                alpha      = CFG["cloud_alpha"],
                s          = CFG["cloud_size"],
                color      = cloud_color_random,
                edgecolors = CFG["cloud_edgecolor"],
                linewidth  = CFG["cloud_linewidth"],
                zorder     = CFG["cloud_zorder"],
                label      = "Random\ncoresets",
            )

        # OLS regression line
        m, b, _, _, _ = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 200)
        # ax.plot(
        #     x_line, m * x_line + b,
        #     color     = CFG["ols_color"],
        #     linewidth = CFG["ols_linewidth"],
        #     zorder    = CFG["ols_zorder"],
        #     label     = f"OLS:  {m:+.4f}x + {b:.4f}",
        # )

        # Pruner dots (real X, Y)
        for k, (pname, info) in enumerate(pruner_dots.items()):
            px     = float(info["descriptors"][orig_col])
            if 'x2' in desc_name.lower():
                px = max(0, 6 - px)
            py     = info["y"]
            color  = _PRUNER_COLORS.get(pname, '#ffffff')
            marker = _PRUNER_MARKERS.get(pname, 'x')
            # Apply pretty-name map (identity if not in map)
            display_name = (pruner_name_map or {}).get(pname, pname)
            ax.scatter(
                [px], [py],
                marker     = marker.replace('la', 'LC'),
                s          = CFG["pruner_dot_size"],
                color      = color,
                edgecolors = CFG["pruner_dot_edgecolor"],
                linewidth  = CFG["pruner_dot_edge_lw"],
                zorder     = CFG["pruner_dot_zorder"],
                label      = display_name,
            )

        # Axis labels
        t = desc_name
        if t == "L1_change_ratio":
            t = "L1_change_distribution_fidelity"
        if t == "I3_image_diversity":
            t = "I1_intra-set_image_diversity"
        t = t.split('_')
        t = f"{t[0]} ({' '.join(t[1:])})"
        ax.set_xlabel(t, fontsize=CFG["axis_fontsize"])
        ax.set_ylabel(target_name)

        # Title
        # rank_prefix = f"[R² rank #{rank}]  " if CFG["show_rank"] else ""
        # ax.set_title(
        #     f"{rank_prefix}{desc_name}  vs  {target_name}",
        #     fontsize=CFG["title_fontsize"],
        # )

        ax.legend(
            fontsize  = CFG["legend_fontsize"],
            loc       = "best",
            framealpha= 0.80,
            ncol      = 2 if (pruner_dots or pruner_vlines) else 1,
            borderpad =0.2,       # Internal padding inside the legend box
            labelspacing=0.5,
        )

        fname = f"scatter_{desc_name}_{target_name}.pdf"
        _savefig(fig, scatter_dir / fname, dpi=CFG["dpi"])

    print(f"  [{len(r2_sorted)} plots] saved in {scatter_dir}")

# ── Step 4.3: Pairwise correlation heatmap + redundancy pruning ──────────────

def compute_descriptor_correlation(X: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix of descriptor columns."""
    return np.corrcoef(X.T)


def print_high_correlation_pairs(
    corr: np.ndarray,
    desc_names: list[str],
    threshold: float,
):
    p = len(desc_names)
    print(f"\n── High pairwise correlations (|r| > {threshold}) ───────────────────────")
    found = False
    for i in range(p):
        for j in range(i + 1, p):
            if abs(corr[i, j]) > threshold:
                found = True
                print(
                    f"  {desc_names[i]:30s} × {desc_names[j]:30s}  "
                    f"r={corr[i, j]:+.3f}"
                )
    if not found:
        print("  (none)")


def prune_redundant_descriptors(
    X: np.ndarray,
    desc_names: list[str],
    y: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, list[str], list[int], list[dict]]:
    """
    Iteratively drop one member of each highly correlated pair.

    When |r| > *threshold*, the descriptor with lower univariate R² vs *y* is
    removed. Returns filtered X, names, original column indices kept, and a log
    of dropped descriptors.
    """
    corr = compute_descriptor_correlation(X)
    p = X.shape[1]
    r2 = []
    for j in range(p):
        _, _, r, _, _ = stats.linregress(X[:, j], y)
        r2.append(float(r ** 2))

    keep = list(range(p))
    dropped: list[dict] = []

    changed = True
    while changed:
        changed = False
        for ii, i in enumerate(keep):
            for j in keep[ii + 1:]:
                if abs(corr[i, j]) <= threshold:
                    continue
                drop = i if r2[i] < r2[j] else j
                keep_idx = j if drop == i else i
                dropped.append({
                    "dropped": desc_names[drop],
                    "kept": desc_names[keep_idx],
                    "pearson_r": float(corr[i, j]),
                    "dropped_univariate_r2": r2[drop],
                    "kept_univariate_r2": r2[keep_idx],
                })
                print(
                    f"  drop {desc_names[drop]:30s}  "
                    f"(|r|={abs(corr[i, j]):.3f} with {desc_names[keep_idx]}, "
                    f"R² {r2[drop]:.4f} < {r2[keep_idx]:.4f})"
                )
                keep.remove(drop)
                changed = True
                break
            if changed:
                break

    X_out = X[:, keep]
    names_out = [desc_names[k] for k in keep]
    return X_out, names_out, keep, dropped


def plot_correlation_heatmap(
    X: np.ndarray,
    desc_names: list[str],
    out_dir: Path,
    threshold: float = 0.6,
):
    """Pearson correlation matrix of descriptors (always on the full set)."""
    try:
        import seaborn as sns
        use_seaborn = True
    except ImportError:
        use_seaborn = False
    p = len(desc_names)
    corr = compute_descriptor_correlation(X)
    print_high_correlation_pairs(corr, desc_names, threshold)

    fig, ax = plt.subplots(figsize=(11, 9))
    if use_seaborn:
        import seaborn as sns
        mask = np.zeros_like(corr, dtype=bool)
        mask[np.triu_indices_from(mask, k=1)] = False  # show all
        sns.heatmap(
            corr, ax=ax,
            xticklabels=desc_names, yticklabels=desc_names,
            annot=True, fmt=".2f", annot_kws={"size": 8},
            cmap="coolwarm", vmin=-1, vmax=1,
            linewidths=0.5, linecolor="white",
        )
    else:
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(p))
        ax.set_xticklabels(desc_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(p))
        ax.set_yticklabels(desc_names, fontsize=9)
        plt.colorbar(im, ax=ax)
        # Annotate
        for i in range(p):
            for j in range(p):
                ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                        fontsize=7, color="black" if abs(corr[i,j]) < 0.7 else "white")

    ax.set_title("Descriptor Pairwise Pearson Correlation", fontsize=13)
    fig.tight_layout()
    _savefig(fig, out_dir / "correlation_heatmap.png")


# ── Step 4.4: Lasso regression ────────────────────────────────────────────────

def run_lasso(
    X_scaled: np.ndarray,
    y: np.ndarray,
    desc_names: list[str],
    target_name: str,
    out_dir: Path,
    cv: int = 5,
):
    (LassoCV, RidgeCV, RandomForestRegressor,
     permutation_importance, cross_val_score, KFold, _) = _import_sklearn()

    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    lasso = LassoCV(cv=kf, max_iter=10000, random_state=42)
    lasso.fit(X_scaled, y)

    print(f"\n── Lasso (alpha={lasso.alpha_:.5f}) vs {target_name} ─────────────")
    coef_pairs = sorted(zip(desc_names, lasso.coef_),
                        key=lambda t: abs(t[1]), reverse=True)
    for name, coef in coef_pairs:
        print(f"  {name:30s}  coef={coef:+.5f}"
              + ("  ★" if abs(coef) > 1e-6 else "  (zeroed)"))

    # Plot
    names_sorted = [t[0] for t in coef_pairs]
    coefs_sorted = [t[1] for t in coef_pairs]
    colors = ["steelblue" if c >= 0 else "salmon" for c in coefs_sorted]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bars = ax.barh(names_sorted[::-1], coefs_sorted[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel(f"Lasso coefficient (standardised X, target={target_name})", fontsize=11)
    ax.set_title(f"Lasso Coefficients — {target_name}  (α={lasso.alpha_:.4f}, {cv}-fold CV)",
                 fontsize=12)
    fig.tight_layout()
    _savefig(fig, out_dir / f"lasso_coef_{target_name}.png")

    return lasso, coef_pairs


# ── Step 4.5: Random Forest permutation importance ────────────────────────────

def run_random_forest(
    X_scaled: np.ndarray,
    y: np.ndarray,
    desc_names: list[str],
    target_name: str,
    out_dir: Path,
    cv: int = 5,
):
    (LassoCV, RidgeCV, RandomForestRegressor,
     permutation_importance, cross_val_score, KFold, _) = _import_sklearn()

    rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y)

    result = permutation_importance(
        rf, X_scaled, y,
        n_repeats=30,
        random_state=42,
        n_jobs=-1,
    )
    importances = result.importances_mean
    stds        = result.importances_std

    imp_pairs = sorted(
        zip(desc_names, importances, stds),
        key=lambda t: t[1], reverse=True,
    )

    print(f"\n── RF Permutation Importance vs {target_name} ───────────────────")
    for name, imp, std in imp_pairs:
        print(f"  {name:30s}  {imp:+.5f} ± {std:.5f}")

    # Plot
    names_s = [t[0] for t in imp_pairs]
    imps_s  = [t[1] for t in imp_pairs]
    stds_s  = [t[2] for t in imp_pairs]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.barh(
        names_s[::-1], imps_s[::-1],
        xerr=stds_s[::-1],
        color=PALETTE[:len(names_s)],
        error_kw=dict(elinewidth=1.5, ecolor="black", capsize=3),
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(
        f"Permutation importance (mean drop in R²) — {target_name}", fontsize=11
    )
    ax.set_title(f"Random Forest Permutation Importance — {target_name}", fontsize=12)
    fig.tight_layout()
    _savefig(fig, out_dir / f"rf_importance_{target_name}.png")

    return rf, imp_pairs


# ── Step 4.6: Cross-validated R² table ───────────────────────────────────────

def run_cv_r2(
    X_scaled:    np.ndarray,
    y:           np.ndarray,
    desc_names:  list[str],
    target_name: str,
    out_dir:     Path,
    cv:          int = 5,
) -> dict:
    (LassoCV, RidgeCV, RandomForestRegressor,
     permutation_importance, cross_val_score, KFold, _) = _import_sklearn()
    from sklearn.linear_model import LinearRegression

    kf = KFold(n_splits=cv, shuffle=True, random_state=42)

    results = {}

    # Models to compare
    lasso = LassoCV(cv=kf, max_iter=10000, random_state=42)
    lasso.fit(X_scaled, y)

    models = {
        "OLS (all features)":    LinearRegression(),
        f"Lasso (α={lasso.alpha_:.4f})": LassoCV(cv=kf, max_iter=10000, random_state=42),
        "Ridge":                 RidgeCV(cv=kf),
        "Random Forest":         RandomForestRegressor(n_estimators=500,
                                                       random_state=42, n_jobs=-1),
    }

    # Also add univariate baselines (best single descriptor)
    from sklearn.linear_model import LinearRegression as LR

    print(f"\n── {cv}-fold CV R² vs {target_name} ───────────────────────────────")

    for name, model in models.items():
        scores = cross_val_score(
            model, X_scaled, y,
            cv=kf, scoring="r2", n_jobs=-1,
        )
        mean, std = scores.mean(), scores.std()
        results[name] = {"mean": float(mean), "std": float(std), "scores": scores.tolist()}
        print(f"  {name:35s}  R²={mean:+.4f} ± {std:.4f}")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    import csv
    csv_path = out_dir / f"cv_r2_{target_name}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "cv_r2_mean", "cv_r2_std"])
        for name, vals in results.items():
            writer.writerow([name, f"{vals['mean']:.4f}", f"{vals['std']:.4f}"])
    # print(f"  Saved CSV → {csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    model_names = list(results.keys())
    means       = [results[m]["mean"] for m in model_names]
    stds        = [results[m]["std"]  for m in model_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        model_names, means,
        yerr=stds,
        color=PALETTE[:len(model_names)],
        error_kw=dict(elinewidth=2, ecolor="black", capsize=5),
        edgecolor="white", linewidth=0.8,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel(f"{cv}-fold CV R² vs {target_name}", fontsize=11)
    ax.set_title(f"Cross-Validated R² — {target_name}", fontsize=13)
    ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=10)

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + s + 0.01,
                f"{m:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    _savefig(fig, out_dir / f"cv_r2_{target_name}.png")

    return results


# ── Helpers for main() ────────────────────────────────────────────────────────

def _load_fullset_y(
    results_dir: str | None,
    dataset: str | None,
    backbone: str | None,
    target_name: str,
) -> float | None:
    """
    Load the full-dataset performance from
    ``results/{dataset}/{backbone}/random/k1.0/metrics.json``.

    Returns the scalar value for *target_name*, or None if the file is
    missing or the key is absent.
    """
    if results_dir is None or dataset is None or backbone is None:
        return None
    path = Path(results_dir) / dataset / backbone / "random" / "k1.0" / "metrics.json"
    if not path.exists():
        print(f"  [scatter] Full-dataset metrics not found (no hline): {path}")
        return None
    with open(path) as fh:
        mj = json.load(fh)
    val = mj.get(target_name)
    if val is None or not np.isfinite(val):
        return None
    print(f"  [scatter] Full-dataset {target_name} = {val:.4f}  ({path})")
    return float(val)


def print_pruner_beat_counts(
    Y: np.ndarray,
    metric_names: list[str],
    pruner_records: dict | None,
    results_dir: Path | None,
    dataset: str | None,
    backbone: str | None,
    expected_descs: int | None = None,
    pruner_name_map: dict[str, str] | None = None,
) -> None:
    """
    For each pruner with metrics.json, print how many random subsets (rows of Y)
    it strictly outperforms on F1_change and mIoU.
    """
    if pruner_records is None:
        print("  [beat-count] Skipped (no pruner JSON).")
        return
    if results_dir is None or not dataset or not backbone:
        print("  [beat-count] Skipped (need --results-dir, --dataset, --backbone).")
        return

    f1_idx = metric_names.index("F1_change")
    miou_idx = metric_names.index("mIoU")
    random_f1 = Y[:, f1_idx]
    random_miou = Y[:, miou_idx]
    n_random = len(Y)

    rows: list[tuple[str, str, int, int, float, float]] = []
    for pname, rec in sorted(pruner_records.items()):
        if "casp" in pname or ("random" in pname and rec.get("keep_ratio", 0.01) != 1):
            continue
        descs = rec.get("descriptors")
        if descs is None:
            continue
        if expected_descs is not None and len(descs) != expected_descs:
            continue
        keep_ratio = rec.get("keep_ratio", 0.01)
        k_str = f"k{keep_ratio:g}" if keep_ratio != 1 else "k1.0"
        mp = (
            Path(results_dir) / dataset / backbone
            / (pname if pname != "full" else "random") / k_str / "metrics.json"
        )
        if not mp.exists():
            continue
        with open(mp) as fh:
            mj = json.load(fh)
        p_f1 = mj.get("F1_change")
        p_miou = mj.get("mIoU")
        if p_f1 is None or p_miou is None:
            continue
        if not (np.isfinite(p_f1) and np.isfinite(p_miou)):
            continue
        beats_f1 = int(np.sum(float(p_f1) > random_f1))
        beats_miou = int(np.sum(float(p_miou) > random_miou))
        display = (pruner_name_map or {}).get(pname, pname)
        rows.append((display, pname, beats_f1, beats_miou, float(p_f1), float(p_miou)))

    if not rows:
        print("  [beat-count] No pruner metrics found under results/.")
        return

    print(f"\n── Pruner vs random subsets (n={n_random}) ─────────────────────────")
    print(f"  {'Pruner':<32}  {'beats F1':>12}  {'beats mIoU':>14}  "
          f"{'F1':>8}  {'mIoU':>8}")
    print("  " + "-" * 82)
    for display, _pname, beats_f1, beats_miou, pf1, pmiou in rows:
        print(
            f"  {display:<32}  "
            f"{beats_f1:>5}/{n_random:<5}  "
            f"{beats_miou:>7}/{n_random:<5}  "
            f"{pf1:>8.4f}  {pmiou:>8.4f}"
        )


def _load_pruner_name_map(json_path: str | None) -> dict[str, str]:
    """
    Load an optional JSON mapping of pruner internal keys → pretty display names.
    Returns an empty dict if *json_path* is None or the file does not exist.

    Example file contents::

        {
            "fa-diff":  "FA (diff)",
            "el2n":     "EL2N",
            "random":   "Random"
        }

    Keys absent from the map are displayed unchanged.
    """
    default = {
        "fa-diff":  "FA",
        "fd-diff":  "FD",
        "el2n":     "EL2N",
        "random":   "Random",
        "la":       "LC",
        "d2":       "$\\mathbb{D}^2$",
        "kcenter-diff": "K-Center",
        "full":     "Full",
    }
    if json_path is None:
        return default
    p = Path(json_path)
    if not p.exists():
        print(f"  [scatter] Pruner name map not found (using raw names): {p}")
        return default
    with open(p) as fh:
        mapping = json.load(fh)
    print(f"  [scatter] Loaded {len(mapping)} pruner name mappings from {p}")
    return mapping


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Full regression analysis for the correlation study."
    )
    parser.add_argument("--analysis-dir", required=True,
                        help="Directory containing X.npy, Y.npy, *_names.json")
    parser.add_argument("--target", default="F1_change",
                        choices=["F1_change", "mIoU"],
                        help="Target metric to analyse (default: F1_change)")
    parser.add_argument("--out-dir", default=None,
                        help="Figure output directory (default: {analysis_dir}/figures)")
    parser.add_argument("--cv", type=int, default=5,
                        help="Cross-validation folds (default: 5)")
    parser.add_argument("--pruner-json", default=None,
                        help="Optional path to pruner_descriptors_*.json from "
                             "step2_pruner_descriptors.py. When supplied, each pruner "
                             "is drawn as a labelled dot (if metrics.json exists) or "
                             "a vertical dashed line on the scatter plots.")
    parser.add_argument("--results-dir", default=None,
                        help="Root results directory (e.g. 'results/') used to look up "
                             "metrics.json for each pruner at "
                             "results/{dataset}/{backbone}/{pruner}/k{ratio}/metrics.json. "
                             "Required to draw actual (X, Y) dots for pruners.")
    parser.add_argument("--dataset", default=None,
                        help="Dataset name (e.g. 'levir_cd') for pruner metrics lookup")
    parser.add_argument("--backbone", default="tinycd",
                        help="Backbone name for pruner metrics lookup (default: tinycd)")
    parser.add_argument("--pruner-names-json", default=None,
                        help="Optional JSON file mapping pruner keys to pretty display names. "
                             "Example: {\"cdi-s\": \"CDI-S\", \"fa-diff\": \"FA (diff)\"}. "
                             "Keys not in the map keep their original name.")
    parser.add_argument("--corr-threshold", type=float, default=0.6,
                        help="Drop one member of descriptor pairs with |r| above this "
                             "before regression (default: 0.6). Set to 1.0 to disable pruning.")
    parser.add_argument("--no-prune", action="store_true", default=True,
                        help="Skip redundancy pruning; run all regression on full descriptor set.")
    args = parser.parse_args()

    analysis_dir = Path(args.analysis_dir)
    out_dir = Path(args.out_dir) if args.out_dir else analysis_dir / "figures"

    # ── Load ──────────────────────────────────────────────────────────────────
    X = np.load(analysis_dir / "X.npy")                          # [n, 11]
    if X.shape[1] > 1:
        X[:, 1] /= 512 * 512
    Y = np.load(analysis_dir / "Y.npy")                          # [n, 2]

    with open(analysis_dir / "descriptor_names.json") as f:
        desc_names = json.load(f)
    with open(analysis_dir / "metric_names.json") as f:
        metric_names = json.load(f)

    sampling_tags: list[str] | None = None
    if '001' in args.pruner_json:
        r = '001'
    if '005' in args.pruner_json:
        r = '005'
    if '010' in args.pruner_json:
        r = '010'
    tags_path = analysis_dir / f"subsets_{args.dataset}-{r}.json"
    if tags_path.exists():
        with open(tags_path) as f:
            sampling_tags = json.load(f)
        if len(sampling_tags) != X.shape[0]:
            print(
                f"  [scatter] WARNING: sampling_tags length ({len(sampling_tags)}) "
                f"!= n rows ({X.shape[0]}); using single cloud color."
            )
            sampling_tags = None
        else:
            n_rand = sum(1 for t in sampling_tags if t == "random")
            n_strat = sum(1 for t in sampling_tags if t == "stratified")
            print(
                f"  [scatter] Loaded sampling tags: "
                f"random={n_rand}, stratified={n_strat}"
            )

    X, desc_names, exclude_keep_indices = _filter_descriptors(
        X, desc_names, _EXCLUDE_DESCRIPTORS
    )

    # Load pruner overlay records if a JSON was provided (or auto-discovered)
    pruner_records: dict | None = None
    pruner_json_path = args.pruner_json
    if pruner_json_path is None:
        # Auto-discover: look for a matching JSON in the analysis directory
        candidates = list(analysis_dir.glob("../pruner_descriptors_*.json"))
        if candidates:
            pruner_json_path = str(candidates[0])
            print(f"  [scatter] Auto-discovered pruner JSON: {pruner_json_path}")
    if pruner_json_path is not None and Path(pruner_json_path).exists():
        with open(pruner_json_path) as f:
            pruner_records = json.load(f)
            for k in pruner_records:
                descs = pruner_records[k].get("descriptors")
                if descs is not None and len(descs) > 1:
                    descs[1] /= 512 * 512
        _filter_pruner_records(pruner_records, exclude_keep_indices)
        print(f"  [scatter] Loaded {len(pruner_records)} pruner records for overlay.")
    elif pruner_json_path is not None:
        print(f"  [scatter] Pruner JSON not found (skipping overlay): {pruner_json_path}")

    _apply_full_baseline(X, desc_names, pruner_records)

    target_idx = metric_names.index(args.target)
    y = Y[:, target_idx]
    n, p = X.shape

    print(f"[step4_analysis] n={n} subsets, p={p} descriptors, target={args.target}")

    # ── 4.3: Pairwise correlation (full descriptor set) + prune redundancy ───
    print("\nStep 4.3: Pairwise correlation heatmap …")
    plot_correlation_heatmap(X, desc_names, out_dir, threshold=args.corr_threshold)

    dropped_log: list[dict] = []
    keep_indices = list(range(p))
    if args.no_prune or args.corr_threshold >= 1.0:
        print("\nRedundancy pruning skipped (--no-prune or --corr-threshold >= 1).")
        X_reg = X
        desc_reg = desc_names
    else:
        print(
            f"\nPruning redundant descriptors "
            f"(|r| > {args.corr_threshold}, keep higher univariate R²) …"
        )
        X_reg, desc_reg, keep_indices, dropped_log = prune_redundant_descriptors(
            X, desc_names, y, args.corr_threshold,
        )
        print(f"  Kept {len(desc_reg)}/{p}: {desc_reg}")
        prune_meta = {
            "corr_threshold": args.corr_threshold,
            "n_original": p,
            "n_kept": len(desc_reg),
            "kept": desc_reg,
            "kept_indices": keep_indices,
            "dropped": dropped_log,
        }
        dropped_path = out_dir / "dropped_descriptors.json"
        dropped_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dropped_path, "w") as f:
            json.dump(prune_meta, f, indent=2)
        # print(f"  → {dropped_path}")

    # ── Standardise X (post-pruning for multivariate models) ──────────────────
    (_, _, _, _, _, _, StandardScaler) = _import_sklearn()
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_reg)
    p_reg = X_reg.shape[1]

    # ── 4.1: Univariate R² (kept descriptors only) ────────────────────────────
    print("\nStep 4.1: Univariate R² …")
    r2_raw = []
    for j in range(p_reg):
        orig_col = keep_indices[j]
        slope, intercept, r, pval, _ = stats.linregress(X_reg[:, j], y)
        r2_raw.append((desc_reg[j], r**2, r, pval, j, orig_col))
    r2_sorted = sorted(r2_raw, key=lambda t: t[1], reverse=True)

    # Print ranking
    print(f"\n── Univariate R² ranking vs {args.target} ───────────────────────")
    for i, (name, r2, r_val, pval, _reg_col, _orig_col) in enumerate(r2_sorted):
        sig = " *" if pval < 0.05 else ("†" if pval < 0.1 else " ")
        print(f"  {i+1:2d}. {name:30s}  R²={r2:.4f}  r={r_val:+.3f}  p={pval:.3f} {sig}")

    # Bar chart
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    names_s  = [t[0] for t in r2_sorted]
    r2vals_s = [t[1] for t in r2_sorted]
    pvals_s  = [t[3] for t in r2_sorted]
    colors   = [PALETTE[t[5] % len(PALETTE)] for t in r2_sorted]
    edges    = ["black" if pv < 0.05 else "none" for pv in pvals_s]
    bars = ax.barh(names_s[::-1], r2vals_s[::-1],
                   color=colors[::-1], edgecolor=edges[::-1], linewidth=1.2)
    ax.set_xlabel(f"Univariate R² vs {args.target}", fontsize=12)
    ax.set_title(f"Univariate R² Ranking — {args.target}\n"
                 f"(black border = p<0.05, n={n})", fontsize=13)
    for bar, rv in zip(bars, r2vals_s[::-1]):
        ax.text(rv + 0.002, bar.get_y() + bar.get_height()/2,
                f"{rv:.3f}", va="center", ha="left", fontsize=9)
    fig.tight_layout()
    _savefig(fig, out_dir / f"univariate_r2_{args.target}.png")

    # Univariate stats for every descriptor (scatter uses full set, not pruned)
    r2_all_raw = []
    for j in range(p):
        _, _, r, pval, _ = stats.linregress(X[:, j], y)
        r2_all_raw.append((desc_names[j], r**2, r, pval, j, j))
    r2_all_sorted = sorted(r2_all_raw, key=lambda t: t[1], reverse=True)

    # ── 4.2: Scatter plots (one per descriptor, including pruned) ─────────────
    print(f"\nStep 4.2: Scatter plots (all {p} descriptors, n={n}) …")

    pruner_name_map = _load_pruner_name_map(args.pruner_names_json)
    print_pruner_beat_counts(
        Y,
        metric_names,
        pruner_records,
        Path(args.results_dir) if args.results_dir else None,
        args.dataset,
        args.backbone,
        expected_descs=X.shape[1],
        pruner_name_map=pruner_name_map,
    )

    plot_scatter_all(
        X, Y, r2_all_sorted, metric_names, out_dir, target_idx,
        pruner_records=pruner_records,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        dataset=args.dataset,
        backbone=args.backbone,
        pruner_name_map=pruner_name_map,
        sampling_tags=sampling_tags,
    )

    # ── 4.4: Lasso ────────────────────────────────────────────────────────────
    print("\nStep 4.4: Lasso regression …")
    lasso_model, lasso_coefs = run_lasso(
        X_scaled, y, desc_reg, args.target, out_dir, cv=args.cv
    )

    # ── 4.5: Random Forest permutation importance ─────────────────────────────
    print("\nStep 4.5: Random Forest …")
    run_random_forest(X_scaled, y, desc_reg, args.target, out_dir, cv=args.cv)

    # ── 4.6: Cross-validated R² ───────────────────────────────────────────────
    print("\nStep 4.6: Cross-validated R² …")
    run_cv_r2(X_scaled, y, desc_reg, args.target, out_dir, cv=args.cv)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n[step4_analysis] All figures saved to {out_dir}")

    top3_names = [t[0] for t in r2_sorted[:3]]
    lasso_top  = [name for name, c in lasso_coefs if abs(c) > 1e-6][:3]
    agree = set(top3_names) & set(lasso_top)

    print(f"\n── Consistency check ────────────────────────────────────────────")
    print(f"  Univariate top-3 : {top3_names}")
    print(f"  Lasso top-3      : {lasso_top}")
    print(f"  Agreement        : {sorted(agree)}")
    if len(agree) >= 2:
        print("  ✓ Lasso and univariate agree on ≥2 descriptors — strong finding.")
    else:
        print("  △ Limited agreement — check for multicollinearity or small n.")


if __name__ == "__main__":
    main()
