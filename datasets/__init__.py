"""
Datasets module for coreset-cd.

Usage:
    from datasets import get_dataset, DATASET_REGISTRY
    ds = get_dataset("levir_cd", root="downloads/LEVIR-CD", split="train")
"""

from .base_cd_dataset import BaseCDDataset, CANONICAL_SIZE, resize_to_canonical
from .levir_cd import LEVIRCDDataset
from .glad_s2_forest import GLADS2ForestDataset
from .reddplus_dataset import REDDPlusDataset, DATASET_REGISTRY, get_dataset

__all__ = [
    "BaseCDDataset",
    "CANONICAL_SIZE",
    "resize_to_canonical",
    "LEVIRCDDataset",
    "GLADS2ForestDataset",
    "REDDPlusDataset",
    "DATASET_REGISTRY",
    "get_dataset",
]
