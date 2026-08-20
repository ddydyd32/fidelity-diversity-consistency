"""
Initialize Open-CD so mmengine can resolve opencd-scoped types (CDLocalVisualizer, etc.).

Call init_opencd() once before Config.fromfile / Runner.from_cfg — same effect as
running open-cd/tools/train.py, which imports opencd.registry at startup.
"""

from __future__ import annotations

import sys
from pathlib import Path


def check_mmcv_torch() -> None:
    """
    Verify mmcv's CUDA/C++ extensions match the installed PyTorch.

    Raises RuntimeError with reinstall instructions if mmcv._ext fails to load
    (common symptom: undefined symbol _ZN2at4_ops10zeros_like...).
    """
    try:
        import torch
        import mmcv
        from mmcv.ops import point_sample  # noqa: F401
    except ImportError as exc:
        torch_ver = "unknown"
        mmcv_ver = "unknown"
        cuda_ver = "unknown"
        try:
            import torch as _torch
            torch_ver = _torch.__version__
            cuda_ver = _torch.version.cuda or "cpu"
        except Exception:
            pass
        try:
            import mmcv as _mmcv
            mmcv_ver = _mmcv.__version__
        except Exception:
            pass

        raise RuntimeError(
            "mmcv failed to load its compiled extensions (mmcv._ext). "
            "This almost always means mmcv was built for a different PyTorch "
            "version than the one in your active environment.\n\n"
            f"  PyTorch : {torch_ver}  (CUDA {cuda_ver})\n"
            f"  mmcv    : {mmcv_ver}\n"
            f"  Error   : {exc}\n\n"
            "Fix — reinstall mmcv with OpenMMLab's installer (matches your torch):\n\n"
            "  pip uninstall mmcv mmcv-lite -y\n"
            "  pip install -U openmim\n"
            "  mim install mmengine\n"
            "  mim install \"mmcv>=2.0.0,<2.2.0\"\n"
            "  mim install \"mmsegmentation>=1.2.0,<1.3.0\"\n"
            "  pip install -e open-cd/\n\n"
            "Then verify:\n"
            "  python -c \"from mmcv.ops import point_sample; print('mmcv OK')\"\n"
        ) from exc


def init_opencd() -> None:
    """
    Import Open-CD and register custom modules with mmengine registries.

    Does not eagerly import visualization (which pulls mmseg → mmcv.ops);
    mmengine lazy-loads from registry ``locations`` when building the Runner.
    """
    check_mmcv_torch()

    project_root = Path(__file__).resolve().parent
    opencd_repo = project_root / "open-cd"

    if opencd_repo.is_dir():
        repo_str = str(opencd_repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    import opencd  # noqa: F401
    from opencd.registry import RUNNERS  # noqa: F401

    register_custom_opencd_datasets()

    _ = RUNNERS


def register_custom_opencd_datasets() -> None:
    """Register project-specific Open-CD datasets (REDDPlus, etc.)."""
    import datasets.opencd_reddplus  # noqa: F401  # registers REDDPlusCDDataset


def patch_config_runtime(cfg) -> None:
    """
    Training-safe runtime overrides (headless / single-GPU friendly).

    - Set log_level to WARNING (Open-CD default_runtime uses INFO).
    - Use mmengine Visualizer instead of CDLocalVisualizer (optional at train time).
    - Replace SyncBN with BN when only one GPU is visible (SyncBN needs mmcv.ops
      distributed support; on 1 GPU, BN is equivalent).
    """
    import torch

    cfg.log_level = "WARNING"
    cfg.log_level = "INFO"

    cfg.vis_backends = [dict(type="LocalVisBackend")]
    cfg.visualizer = dict(
        type="Visualizer",
        vis_backends=cfg.vis_backends,
        name="visualizer",
    )

    if torch.cuda.device_count() <= 1:
        _replace_syncbn_in_config(cfg)


def _replace_syncbn_in_config(obj) -> None:
    """Recursively replace SyncBN norm_cfg with BN for single-GPU runs."""
    if isinstance(obj, dict):
        if obj.get("type") == "SyncBN":
            obj["type"] = "BN"
        for v in obj.values():
            _replace_syncbn_in_config(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _replace_syncbn_in_config(item)


def patch_opencd_dataset_paths(
    cfg,
    dataset_name: str,
    data_root: str,
    csv_path: str | None = None,
) -> None:
    """
    Point train/val/test dataloaders at the correct on-disk dataset root.

    Open-CD LEVIR configs default to data_root='data/LEVIR-CD'; this must be
    overridden for every split or validation will fail with FileNotFoundError.
    """
    if dataset_name == "levir_cd":
        cfg.train_dataloader.dataset.data_root = data_root
        cfg.val_dataloader.dataset.data_root = data_root
        cfg.test_dataloader.dataset.data_root = data_root
    elif dataset_name == "reddplus":
        if not csv_path:
            raise ValueError(
                "--csv-path is required for reddplus (e.g. "
                "downloads/exports_reddplus_cloud0.10/forest_train.csv)"
            )
        from datasets.opencd_reddplus import patch_reddplus_cfg
        patch_reddplus_cfg(cfg, data_root, csv_path)
    elif dataset_name == "glad_s2_forest":
        raise NotImplementedError(
            "Open-CD training for glad_s2_forest is not wired yet."
        )
    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'.")


def patch_bit_decode_head_loss(cfg) -> None:
    """
    BIT binary head: 1 logit + BCE (sigmoid CE) + Dice.

    Applied automatically when loading any config whose decode head is BITHead.
    """
    model = cfg.get("model")
    if not model:
        return
    head = model.get("decode_head")
    if not head or head.get("type") != "BITHead":
        return
    head["num_classes"] = 2
    head["out_channels"] = 1
    head["threshold"] = 0.5
    head["loss_decode"] = [
        dict(
            type="mmseg.CrossEntropyLoss",
            use_sigmoid=True,
            loss_name="loss_ce",
            loss_weight=1.0,
        ),
        dict(
            type="mmseg.DiceLoss",
            use_sigmoid=True,
            loss_name="loss_dice",
            loss_weight=1.0,
        ),
    ]


def patch_config_for_headless(cfg) -> None:
    """
    Adjust Open-CD config for non-interactive / batch training on HPC.

    Removes CDVisualizationHook, which requires a live CDLocalVisualizer
    instance at hook construction time and is unnecessary for metric-only runs.
    """
    if cfg.get("default_hooks"):
        hooks = dict(cfg.default_hooks)
        hooks.pop("visualization", None)
        cfg.default_hooks = hooks


def prepare_opencd_inputs(imgs, model) -> "torch.Tensor":
    """
    Build Open-CD dual-input tensor from coreset-cd batch format.

    Open-CD DIEncoderDecoder / SiamEncoderDecoder expect a single tensor
    ``inputs`` with shape [B, 2*C, H, W] (pre and post stacked on the channel
    axis), optionally normalized via the model's data_preprocessor buffers.

    Args:
        imgs:  [B, 2, 3, H, W] float RGB in [0, 1] (our dataset format).
        model: Open-CD segmentor with ``data_preprocessor`` (from Runner).

    Returns:
        [B, 6, H, W] tensor ready for ``model._forward(inputs)``.
    """
    import torch

    device = next(model.parameters()).device
    imgs = imgs.to(device)
    # Open-CD pipelines use 0–255 pixel range before ImageNet-style normalization.
    pre = imgs[:, 0] * 255.0
    post = imgs[:, 1] * 255.0
    inputs = torch.cat([pre, post], dim=1)

    dp = getattr(model, "data_preprocessor", None)
    if dp is not None and getattr(dp, "_enable_normalize", False):
        mean = dp.mean.to(device)
        std = dp.std.to(device)
        inputs = (inputs - mean) / std

    return inputs


def opencd_forward_logits(model, imgs) -> "torch.Tensor":
    """
    Run an Open-CD change detector and return raw segmentation logits.

    Args:
        model: Open-CD segmentor (DIEncoderDecoder, SiamEncoderDecoder, etc.).
        imgs:  [B, 2, 3, H, W] float RGB in [0, 1].

    Returns:
        Tensor [B, C, H', W'] — C is 1 for TinyCD (sigmoid) or 2 for multi-class.
    """
    inputs = prepare_opencd_inputs(imgs, model)
    return model._forward(inputs, data_samples=None)


def load_opencd_config(config_path: str | Path):
    """
    Load an Open-CD config file after init_opencd().

    Returns:
        mmengine.config.Config with default_scope='opencd' from _base_ chain.
    """
    init_opencd()
    from mmengine.config import Config

    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Open-CD config not found: {path}\n"
            f"Clone Open-CD into {Path(__file__).parent / 'open-cd'} or "
            f"run: pip install -e open-cd/"
        )
    cfg = Config.fromfile(str(path))
    if not cfg.get("default_scope"):
        cfg.default_scope = "opencd"
    patch_config_runtime(cfg)
    patch_config_for_headless(cfg)
    patch_bit_decode_head_loss(cfg)
    return cfg
