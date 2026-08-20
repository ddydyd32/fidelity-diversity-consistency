"""
Open-CD dataset adapter for REDDPlus (CSV-driven semantic change detection).

Registers REDDPlusCDDataset with opencd.registry.DATASETS so mmengine Runner
can train with the standard MultiImg pipeline. Change masks are derived from
before/after semantic labels and cached as PNGs under
  <data_root>/.opencd_change_masks/<csv_stem>/

Pruning / evaluation still use datasets.reddplus_dataset.REDDPlusDataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from PIL import Image

from opencd.datasets.basecddataset import _BaseCDDataset
from opencd.registry import DATASETS


def reddplus_split_csvs(train_csv: str) -> dict[str, str]:
    """Map train/val/test CSV paths from the train CSV filename."""
    p = Path(train_csv)
    name = p.name
    return {
        "train": str(p.resolve()),
        "val": str(p.with_name(name.replace("train", "val")).resolve()),
        "test": str(p.with_name(name.replace("train", "test")).resolve()),
    }


def _make_change_mask(label_before: np.ndarray, label_after: np.ndarray) -> np.ndarray:
    if label_before.ndim == 3:
        diff = np.any(label_before != label_after, axis=2)
    else:
        diff = label_before != label_after
    return diff.astype(np.uint8)


@DATASETS.register_module()
class REDDPlusCDDataset(_BaseCDDataset):
    """
    REDDPlus loader for Open-CD training / validation / test.

    Args:
        data_root:  Root directory; paths in the CSV are relative to this.
        ann_file:   Tab-separated CSV (forest_train.csv, etc.).
        cache_masks: If True, write derived change masks to disk once.
        mask_cache_dir: Override cache directory (default:
            <data_root>/.opencd_change_masks/<csv_stem>/).
        indices:    Optional subset indices (for coreset training).
        pipeline:   Open-CD augmentation pipeline from config.
    """

    METAINFO = dict(
        classes=("unchanged", "changed"),
        palette=[[0, 0, 0], [255, 255, 255]],
    )

    def __init__(
        self,
        data_root: str,
        ann_file: str,
        cache_masks: bool = True,
        mask_cache_dir: Optional[str] = None,
        img_suffix: str = ".png",
        seg_map_suffix: str = ".png",
        format_seg_map: str = "to_binary",
        **kwargs,
    ) -> None:
        self._csv_path = str(Path(ann_file).resolve())
        self._cache_masks = cache_masks
        self._mask_cache_dir = mask_cache_dir
        # Inherited LEVIR configs pass data_prefix; we build absolute paths in
        # load_data_list instead.
        kwargs.pop("data_prefix", None)
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            data_prefix=dict(
                img_path_from="",
                img_path_to="",
                seg_map_path="",
            ),
            img_suffix=kwargs.pop("img_suffix", img_suffix),
            seg_map_suffix=kwargs.pop("seg_map_suffix", seg_map_suffix),
            format_seg_map=kwargs.pop("format_seg_map", format_seg_map),
            **kwargs,
        )

    def load_data_list(self) -> List[dict]:
        root = Path(self.data_root)
        df = pd.read_csv(self._csv_path, sep="\t")

        required = {"before_img", "after_img", "before_label", "after_label"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"REDDPlus CSV '{self._csv_path}' missing columns: {missing}"
            )

        if self._mask_cache_dir:
            cache_dir = Path(self._mask_cache_dir)
        else:
            cache_dir = root / ".opencd_change_masks" / Path(self._csv_path).stem
        if self._cache_masks:
            cache_dir.mkdir(parents=True, exist_ok=True)

        data_list = []
        for idx, row in df.iterrows():
            before = (root / row["before_img"]).resolve()
            after = (root / row["after_img"]).resolve()
            lbl_before = root / row["before_label"]
            lbl_after = root / row["after_label"]

            mask_path = cache_dir / f"{idx:06d}.png"
            if self._cache_masks:
                if not mask_path.is_file():
                    mask = _make_change_mask(
                        np.array(Image.open(lbl_before)),
                        np.array(Image.open(lbl_after)),
                    )
                    # 0 / 255 for Open-CD format_seg_map='to_binary' (>=128 → change)
                    Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
                seg_map = str(mask_path)
            else:
                # Rare: build mask in memory path not supported by pipeline — cache required
                raise NotImplementedError("REDDPlusCDDataset requires cache_masks=True")

            data_list.append(
                dict(
                    img_path=[str(before), str(after)],
                    seg_map_path=seg_map,
                    format_seg_map=self.format_seg_map,
                    label_map=self.label_map,
                    reduce_zero_label=self.reduce_zero_label,
                    seg_fields=[],
                )
            )

        return data_list


def patch_reddplus_cfg(cfg, data_root: str, train_csv: str) -> None:
    """
    Point train/val/test dataloaders at REDDPlusCDDataset (not LEVIR_CD_Dataset).
    """
    splits = reddplus_split_csvs(train_csv)
    for split_name, loader_key in (
        ("train", "train_dataloader"),
        ("val", "val_dataloader"),
        ("test", "test_dataloader"),
    ):
        ds = cfg[loader_key].dataset
        ds.type = "REDDPlusCDDataset"
        ds.data_root = data_root
        ds.ann_file = splits[split_name]
        ds.format_seg_map = "to_binary"
        # Strip LEVIR-CD fields from the inherited TinyCD / LEVIR config
        ds.data_prefix = dict(
            img_path_from="",
            img_path_to="",
            seg_map_path="",
        )
        for key in ("csv_path", "split", "dataset_type"):
            if key in ds:
                del ds[key]
