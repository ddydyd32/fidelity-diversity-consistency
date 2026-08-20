"""
Backbones module for coreset-cd.

Usage:
    from backbones import get_backbone, BACKBONE_CONFIGS
    cfg_info = get_backbone("bit")
"""

from .backbone_registry import BACKBONE_CHOICES, BACKBONE_CONFIGS, get_backbone

__all__ = ["BACKBONE_CHOICES", "BACKBONE_CONFIGS", "get_backbone"]
