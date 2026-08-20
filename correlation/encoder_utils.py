"""
encoder_utils.py — Shared frozen encoder utilities for the correlation study.

Supports three encoders:

  resnet18      : torchvision ResNet-18, ImageNet-1K weights, avg-pool output.
                  Output dim: 512.  No access gating.

  dinov3-vitb   : Meta DINOv3 ViT-B/16, pretrained on LVD-1689M
                  (facebook/dinov3-vitb16-pretrain-lvd1689m).
                  Output dim: 768.  ⚠ Requires HuggingFace gated-model access.

  dinov3-vitl   : Meta DINOv3 ViT-L/16, pretrained on SAT-493M (satellite)
                  (facebook/dinov3-vitl16-pretrain-sat493m).
                  Output dim: 1024. ⚠ Requires HuggingFace gated-model access.
                  Recommended for remote sensing imagery.

DINOv3 models are loaded via HuggingFace `transformers` (DINOv3ViTModel).
Ensure you have accepted the license on HuggingFace and have `HF_TOKEN` set
(or are logged in via `huggingface-cli login`) before using any dinov3-* encoder.

All encoders are frozen (eval mode, no_grad expected at call site).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── DINOv3 HuggingFace model IDs ─────────────────────────────────────────────

_DINOV3_MODELS: dict[str, dict] = {
    "dinov3-vitb-lvd1689m": {
        "hf_id":      "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "output_dim": 768,
        "description": "DINOv3 ViT-B/16, LVD-1689M (general)",
    },
    "dinov3-vitl-lvd1689m": {
        "hf_id":      "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "output_dim": 1024,
        "description": "DINOv3 ViT-L/16, LVD-1689M (general)",
    },
    "dinov3-vitl-sat493m": {
        "hf_id":      "facebook/dinov3-vitl16-pretrain-sat493m",
        "output_dim": 1024,
        "description": "DINOv3 ViT-L/16, SAT-493M (satellite imagery — recommended)",
    },
}

ENCODER_CHOICES = ["resnet18"] + list(_DINOV3_MODELS.keys())


# ── Encoder builders ──────────────────────────────────────────────────────────

def build_encoder(name: str, device: str = "cuda") -> nn.Module:
    """
    Build and return a frozen, eval-mode encoder.

    Args:
        name:   One of ``"resnet18"``, ``"dinov3-vitb"``, ``"dinov3-vitl"``.
        device: Target device string.

    Returns:
        Frozen nn.Module with attributes:
            .output_dim   (int)  — feature vector dimensionality
            .encoder_name (str)  — canonical name string
    """
    if name == "resnet18":
        return _build_resnet18(device)
    elif name in _DINOV3_MODELS:
        return _build_dinov3(name, device)
    else:
        raise ValueError(
            f"Unknown encoder '{name}'. Choose from: {ENCODER_CHOICES}"
        )


def _build_resnet18(device: str) -> nn.Module:
    import torchvision.models as tvm

    backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    # Drop the FC classification head; output is [B, 512, 1, 1] after avg-pool
    encoder = nn.Sequential(*list(backbone.children())[:-1])
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    encoder.output_dim   = 512
    encoder.encoder_name = "resnet18"
    return encoder


def _build_dinov3(name: str, device: str) -> nn.Module:
    """
    Load a DINOv3 model from HuggingFace transformers.

    These are gated models — the user must have accepted the license on HF and
    either set HF_TOKEN or run ``huggingface-cli login`` beforehand.

    Architecture: ``DINOv3ViTModel`` (model_type='dinov3_vit').
    We extract the CLS token (position 0) from ``last_hidden_state`` as the
    image feature vector.  Input images are resized to 224×224 (patch size 16).
    """
    spec    = _DINOV3_MODELS[name]
    hf_id   = spec["hf_id"]
    out_dim = spec["output_dim"]

    print(f"[encoder_utils] Loading {name} from '{hf_id}' …")
    print(f"  ⚠ This model is gated on HuggingFace. Ensure you have been granted access.")

    try:
        from transformers import AutoModel
    except ImportError:
        raise ImportError(
            "transformers is required for DINOv3 encoders.\n"
            "  pip install transformers"
        )

    # trust_remote_code=True is required for DINOv3ViTModel
    model = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    class DINOv3Wrapper(nn.Module):
        """Wraps DINOv3ViTModel to expose a uniform [B,3,H,W] → [B,d] forward."""

        def __init__(self, inner: nn.Module, output_dim: int, enc_name: str):
            super().__init__()
            self.inner        = inner
            self.output_dim   = output_dim
            self.encoder_name = enc_name

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: [B, 3, H, W] float tensor in [0, 1].

            Returns:
                [B, output_dim] CLS-token feature vectors.
            """
            # DINOv3 patch size = 16; resize to 224 (= 14 × 16)
            if x.shape[-1] != 224 or x.shape[-2] != 224:
                x = F.interpolate(
                    x, size=(224, 224),
                    mode="bilinear", align_corners=False,
                )
            # DINOv3ViTModel expects the tensor under key ``pixel_values``
            outputs  = self.inner(pixel_values=x)
            # last_hidden_state: [B, seq_len, d]
            # Token 0 is the CLS token
            cls_token = outputs.last_hidden_state[:, 0, :]   # [B, d]
            return cls_token

    wrapper = DINOv3Wrapper(model, out_dim, name)
    print(f"[encoder_utils] {name} ready — output_dim={out_dim}")
    return wrapper


# ── Feature extraction ────────────────────────────────────────────────────────

@torch.no_grad()
def extract_features_batch(
    encoder: nn.Module,
    imgs: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """
    Run a batch of images through the encoder and return a flat feature matrix.

    Args:
        encoder: Frozen encoder (from ``build_encoder``).
        imgs:    [B, 3, H, W] float tensor in [0, 1].
        device:  Target device.

    Returns:
        [B, d] float tensor on CPU.
    """
    imgs  = imgs.to(device)
    feats = encoder(imgs)                     # [B, d] or [B, d, 1, 1]
    if feats.dim() == 4:
        feats = feats.squeeze(-1).squeeze(-1) # [B, d]
    return feats.cpu().float()


@torch.no_grad()
def extract_features_list(
    encoder: nn.Module,
    images: list[torch.Tensor],
    device: str,
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Extract features for a list of [3, H, W] tensors, processing in mini-batches.

    Returns:
        [N, d] float tensor.
    """
    all_feats = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack(images[i: i + batch_size]).to(device)
        feats = encoder(batch)
        if feats.dim() == 4:
            feats = feats.squeeze(-1).squeeze(-1)
        all_feats.append(feats.cpu().float())
    return torch.cat(all_feats, dim=0)


# ── Cosine distance helpers ───────────────────────────────────────────────────

def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Pairwise cosine distance (1 − cosine_similarity) between row vectors.

    Args:
        a, b: [N, d] tensors (must be on the same device).

    Returns:
        [N] tensor of cosine distances in [0, 2].
    """
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return 1.0 - (a * b).sum(dim=-1)


def mean_pairwise_cosine_distance(feats: torch.Tensor) -> float:
    """
    Mean pairwise cosine distance among N feature vectors.

    Complexity O(N²) — acceptable for N ≤ 20.

    Args:
        feats: [N, d] tensor.

    Returns:
        Scalar float.
    """
    n = feats.shape[0]
    if n < 2:
        return 0.0
    feats = F.normalize(feats, dim=-1)
    # Gram matrix of cosine similarities
    sim  = feats @ feats.t()                 # [N, N]
    dist = 1.0 - sim
    # Upper triangle (excluding diagonal)
    mask = torch.ones(n, n, dtype=torch.bool).triu(diagonal=1)
    return dist[mask].mean().item()

def mean_euclidean_distance(feats: torch.Tensor) -> float:
    """
    Mean Euclidean distance among N feature vectors.
    Args:
        feats: [N, d] tensor.

    Returns:
        Scalar float.
    """
    feats = F.normalize(feats, dim=-1)

    i, j = torch.triu_indices(feats.size(0), feats.size(0), offset=1)

    return torch.norm(feats[i] - feats[j], dim=-1).mean().item()