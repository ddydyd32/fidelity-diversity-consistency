"""
Backbone registry for coreset-cd.

All three backbones are available in Open-CD out of the box.
This registry maps short names to their Open-CD config paths and metadata.

To add a new backbone:
  1. Find its Open-CD config under open-cd/configs/<model>/
  2. Add one entry to BACKBONE_CONFIGS below.
  3. Add the name to BACKBONES in run_experiment.py.
"""

from pathlib import Path

# Resolved at import time — assumes open-cd is cloned in the project root
_OPENCD_ROOT = Path(__file__).parent.parent / "open-cd" / "configs"


BACKBONE_CONFIGS: dict = {
    "ttp": {
        "config": str(_OPENCD_ROOT / "ttp" / "ttp_vit-sam-b_512x512_10k_levircd.py"),
        "weights": None,   # SAM encoder is frozen; only LoRA/gate params are trained
        "description": (
            "SAM-ViT-B backbone (frozen) + LoRA fine-tuning + time-travel activation "
            "gate for bi-temporal feature interaction. Pretrained on 1B+ masks. (IJCV 2024)"
        ),
        "paper":     "https://arxiv.org/abs/2305.14767",
        "repo":      "https://github.com/likyoo/open-cd",
        "peft_only": True,
        # peft_only=True signals EL2NPruner to use a shorter warm-up:
        # frozen encoder means EL2N scores reflect only LoRA/gate parameters,
        # so convergence happens faster and fewer warm-up steps suffice.
    },
    "snunet": {
        "config": str(_OPENCD_ROOT / "snunet" / "snunet_c16_512x512_10k_levircd.py"),
        "weights": None,
        "peft_only": False,
    },
    "changer": {
        "config": str(_OPENCD_ROOT / "changer" / "changer_ex_r18_512x512_40k_levircd.py"),
        "weights": None,
        "peft_only": False,
    },
    "bit": {
        "config": str(_OPENCD_ROOT / "bit" / "bit_r18_512x512_10k_levircd.py"),
        "weights": None,
        "description": "ResNet-18 backbone + Transformer token interaction module (TGRS 2021)",
        "paper":     "https://arxiv.org/abs/2103.00208",
        "repo":      "https://github.com/likyoo/open-cd",
        "peft_only": False,
    },
    "tinycd": {
        "config": str(_OPENCD_ROOT / "tinycd" / "tinycd_512x512_10k_levircd.py"),
        "weights": None,
        "description": "Siamese EfficientNet-B4 + mix-pooling, <1M params (INNS 2022)",
        "paper":     "https://arxiv.org/abs/2207.13159",
        "repo":      "https://github.com/likyoo/open-cd",
        "peft_only": False,
    },
    "ttp_l": {
        "config": str(_OPENCD_ROOT / "ttp" / "ttp_vit-sam-l_512x512_300e_levircd.py"),
        "weights": None,
        "description": (
            "SAM-ViT-L backbone (frozen) + LoRA + time-travel gate. "
            "Heavier than SAM-Base; official Open-CD TTP checkpoint recipe (300 epochs)."
        ),
        "paper":     "https://arxiv.org/abs/2305.14767",
        "repo":      "https://github.com/likyoo/open-cd",
        "peft_only": True,
    },
    # ── To add a new backbone ─────────────────────────────────────────────────
    # "changemamba": {
    #     "config":    str(_OPENCD_ROOT / "changemamba" / "changemamba_r18_512x512_10k_levircd.py"),
    #     "weights":   None,
    #     "description": "...",
    #     "paper":     "https://arxiv.org/abs/...",
    #     "repo":      "https://github.com/likyoo/open-cd",
    #     "peft_only": False,
    # },
}

# All registered backbone keys (includes optional variants like ttp_l).
BACKBONE_CHOICES = list(BACKBONE_CONFIGS.keys())


def get_backbone(name: str) -> dict:
    """
    Look up a backbone config by name.

    Args:
        name: Key in BACKBONE_CONFIGS (e.g. "ttp", "bit", "tinycd").

    Returns:
        Dict with keys: config, weights, description, paper, repo, peft_only.

    Raises:
        ValueError: if the name is not in the registry.
    """
    if name not in BACKBONE_CONFIGS:
        raise ValueError(
            f"Unknown backbone '{name}'. "
            f"Available: {list(BACKBONE_CONFIGS.keys())}"
        )
    return BACKBONE_CONFIGS[name]
