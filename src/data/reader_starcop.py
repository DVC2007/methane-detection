"""Verified GeoTIFF reader and PyTorch Dataset for STARCOP AVIRIS-NG scenes.

Schema verified from real STARCOP GeoTIFF files (STARCOP_mini / Zenodo 7863343):
Each scene directory contains separate single-band GeoTIFF files:
- Spectral TOA bands: TOA_AVIRIS_{460,550,640,2004,2109,2310,2350,2360}nm.tif
- Matched-filter enhancement map: mag1c.tif (ppm*m)
- Binary segmentation mask: labelbinary.tif (uint8 in {0, 1})
- Optional RGB visualization: label_rgba.tif (visualization only, never model input)

No ERA5 wind files are bundled inside STARCOP scene folders, so ``wind`` is
explicitly ``None`` unless an external aligned wind source is verified.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.data.schema import CanonicalSample

PREPROCESS_VERSION = "starcop_v1"

TOA_BAND_FILES: dict[str, str] = {
    "TOA_460nm": "TOA_AVIRIS_460nm.tif",
    "TOA_550nm": "TOA_AVIRIS_550nm.tif",
    "TOA_640nm": "TOA_AVIRIS_640nm.tif",
    "TOA_2004nm": "TOA_AVIRIS_2004nm.tif",
    "TOA_2109nm": "TOA_AVIRIS_2109nm.tif",
    "TOA_2310nm": "TOA_AVIRIS_2310nm.tif",
    "TOA_2350nm": "TOA_AVIRIS_2350nm.tif",
    "TOA_2360nm": "TOA_AVIRIS_2360nm.tif",
}

CHANNEL_PRESETS: dict[str, tuple[str, ...]] = {
    "mag1c_only": ("mag1c",),
    "rgb_mag1c": ("TOA_640nm", "TOA_550nm", "TOA_460nm", "mag1c"),
    "toa8": (
        "TOA_460nm",
        "TOA_550nm",
        "TOA_640nm",
        "TOA_2004nm",
        "TOA_2109nm",
        "TOA_2310nm",
        "TOA_2350nm",
        "TOA_2360nm",
    ),
    "toa8_mag1c": (
        "TOA_460nm",
        "TOA_550nm",
        "TOA_640nm",
        "TOA_2004nm",
        "TOA_2109nm",
        "TOA_2310nm",
        "TOA_2350nm",
        "TOA_2360nm",
        "mag1c",
    ),
}

# Explicit, sensor-specific clipping & scaling ranges documented per channel type.
# mag1c is in ppm*m; clipping to [0, 2000] follows standard STARCOP preprocessing
# (Ruzicka et al., 2023) while avoiding negative matched-filter noise tails.
MAG1C_CLIP_MIN = 0.0
MAG1C_CLIP_MAX = 2000.0
TOA_CLIP_MIN = 0.0
TOA_CLIP_MAX = 1.0

_FLIGHT_RE = re.compile(r"^(ang\d{8}t\d{6})")


def parse_flight_id_and_time(scene_name: str) -> tuple[str, str | None]:
    """Extract AVIRIS-NG flight ID and ISO UTC acquisition time from scene name."""
    match = _FLIGHT_RE.match(scene_name)
    if not match:
        prefix = scene_name.split("_")[0]
        return prefix, None
    flight_id = match.group(1)
    # angYYYYMMDDtHHMMSS
    d = flight_id[3:11]
    t = flight_id[12:18]
    iso_time = f"{d[0:4]}-{d[4:6]}-{d[6:8]}T{t[0:2]}:{t[2:4]}:{t[4:6]}Z"
    return flight_id, iso_time


def _channel_to_filename(channel: str) -> str:
    if channel == "mag1c":
        return "mag1c.tif"
    if channel in TOA_BAND_FILES:
        return TOA_BAND_FILES[channel]
    raise ValueError(f"Unsupported STARCOP channel: {channel}")


def _read_single_band(tif_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
        geo = {
            "crs": str(src.crs) if src.crs is not None else None,
            "transform": tuple(src.transform)[:6] if src.transform is not None else None,
            "height": int(src.height),
            "width": int(src.width),
        }
    return arr, geo


def load_raw_mag1c(scene_dir: Path) -> np.ndarray:
    """Load the raw un-normalized mag1c.tif enhancement array (ppm*m) with NaNs zeroed."""
    arr, _ = _read_single_band(Path(scene_dir) / "mag1c.tif")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_rgb_preview(scene_dir: Path) -> np.ndarray:
    """Load an RGB float32 preview [H, W, 3] in [0, 1] from TOA 640/550/460nm bands."""
    scene_dir = Path(scene_dir)
    channels = []
    for band in ("TOA_AVIRIS_640nm.tif", "TOA_AVIRIS_550nm.tif", "TOA_AVIRIS_460nm.tif"):
        arr, _ = _read_single_band(scene_dir / band)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        p2, p98 = np.percentile(arr, [2, 98])
        denom = (p98 - p2) if (p98 - p2) > 1e-6 else 1.0
        channels.append(np.clip((arr - p2) / denom, 0.0, 1.0))
    return np.stack(channels, axis=-1).astype(np.float32)


def normalize_channel(arr: np.ndarray, channel: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply explicit, sensor-specific normalization to a single STARCOP band."""
    nan_count = int(np.isnan(arr).sum() + np.isinf(arr).sum())
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if channel == "mag1c":
        clipped = np.clip(clean, MAG1C_CLIP_MIN, MAG1C_CLIP_MAX)
        norm = (clipped - MAG1C_CLIP_MIN) / (MAG1C_CLIP_MAX - MAG1C_CLIP_MIN)
        record = {
            "channel": channel,
            "clip_min": MAG1C_CLIP_MIN,
            "clip_max": MAG1C_CLIP_MAX,
            "non_finite_replaced": nan_count,
        }
    else:
        # TOA reflectance values in AVIRIS-NG STARCOP are typically in [0, ~1]
        # (some bright pixels slightly exceed 1.0). Clip & keep explicit bounds.
        clipped = np.clip(clean, TOA_CLIP_MIN, TOA_CLIP_MAX)
        norm = (clipped - TOA_CLIP_MIN) / (TOA_CLIP_MAX - TOA_CLIP_MIN)
        record = {
            "channel": channel,
            "clip_min": TOA_CLIP_MIN,
            "clip_max": TOA_CLIP_MAX,
            "non_finite_replaced": nan_count,
        }
    return norm.astype(np.float32), record


def read_starcop_scene(
    scene_dir: Path,
    sample_id: str | None = None,
    split: str = "unassigned",
    channels: Sequence[str] | str = "rgb_mag1c",
    target_size: int | None = None,
    require_label: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> CanonicalSample:
    """Read a verified STARCOP scene folder into a validated CanonicalSample."""
    scene_path = Path(scene_dir)
    if not scene_path.is_dir():
        raise FileNotFoundError(f"STARCOP scene directory not found: {scene_path}")

    if isinstance(channels, str):
        if channels not in CHANNEL_PRESETS:
            raise ValueError(
                f"Unknown channel preset '{channels}'. Valid: {list(CHANNEL_PRESETS)}"
            )
        channel_list = list(CHANNEL_PRESETS[channels])
    else:
        channel_list = list(channels)

    band_arrays: list[np.ndarray] = []
    norm_records: list[dict[str, Any]] = []
    geo_ref: dict[str, Any] | None = None

    for ch in channel_list:
        tif_path = scene_path / _channel_to_filename(ch)
        if not tif_path.is_file():
            raise FileNotFoundError(f"Expected STARCOP band file missing: {tif_path}")
        raw_band, geo = _read_single_band(tif_path)
        if geo_ref is None:
            geo_ref = geo
        elif (geo["height"], geo["width"]) != (geo_ref["height"], geo_ref["width"]):
            raise ValueError(
                f"Spatial mismatch in {scene_path.name}: {ch} has shape "
                f"{(geo['height'], geo['width'])} vs {(geo_ref['height'], geo_ref['width'])}"
            )
        norm_band, rec = normalize_channel(raw_band, ch)
        band_arrays.append(norm_band)
        norm_records.append(rec)

    image = np.stack(band_arrays, axis=0).astype(np.float32)  # [C, H, W]

    mask: np.ndarray | None = None
    label_path = scene_path / "labelbinary.tif"
    if label_path.is_file():
        with rasterio.open(label_path) as src:
            raw_mask = src.read(1)
        if raw_mask.shape != image.shape[1:]:
            raise ValueError(
                f"Mask shape {raw_mask.shape} != image shape {image.shape[1:]} in {scene_path.name}"
            )
        mask = (raw_mask > 0).astype(np.uint8)[None, :, :]  # [1, H, W]
    elif require_label:
        raise FileNotFoundError(f"Required STARCOP mask missing: {label_path}")

    resize_info: dict[str, Any] | None = None
    if target_size is not None and (image.shape[1] != target_size or image.shape[2] != target_size):
        orig_h, orig_w = image.shape[1], image.shape[2]
        img_t = torch.from_numpy(image).unsqueeze(0)
        img_t = F.interpolate(
            img_t, size=(target_size, target_size), mode="bilinear", align_corners=False
        )
        image = img_t.squeeze(0).numpy().astype(np.float32)
        if mask is not None:
            m_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
            m_t = F.interpolate(m_t, size=(target_size, target_size), mode="nearest")
            mask = (m_t.squeeze(0).numpy() > 0.5).astype(np.uint8)
        resize_info = {
            "from": [int(orig_h), int(orig_w)],
            "to": [int(target_size), int(target_size)],
            "image_mode": "bilinear",
            "mask_mode": "nearest",
        }

    sid = sample_id or scene_path.name
    flight_id, acq_time = parse_flight_id_and_time(scene_path.name)

    metadata: dict[str, Any] = {
        "sample_id": sid,
        "dataset_name": "STARCOP",
        "sensor": "AVIRIS-NG",
        "split": split,
        "flight_id": flight_id,
        "scene_dir": str(scene_path),
        "crs": geo_ref["crs"] if geo_ref else None,
        "transform": geo_ref["transform"] if geo_ref else None,
        "acquisition_time": acq_time,
        "preprocess_version": PREPROCESS_VERSION,
        "channels": channel_list,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    transforms_record: dict[str, Any] = {
        "preprocess_version": PREPROCESS_VERSION,
        "channel_normalization": norm_records,
        "resize": resize_info,
    }

    return CanonicalSample(
        image=image,
        mask=mask,
        wind=None,
        metadata=metadata,
        transforms=transforms_record,
    ).validate()


class StarcopSegmentationDataset(Dataset):
    """Manifest-driven PyTorch Dataset for STARCOP segmentation.

    Reads only rows tracked in versioned ``manifest.csv`` and ``splits.csv``.
    """

    def __init__(
        self,
        manifest_path: Path | str,
        split_file: Path | str,
        split: str,
        repo_root: Path | str = ".",
        channels: Sequence[str] | str = "rgb_mag1c",
        target_size: int | None = 256,
        augment: bool = False,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.channels = channels
        self.target_size = target_size
        self.augment = augment
        self.split = split

        manifest_df = pd.read_csv(manifest_path)
        splits_df = pd.read_csv(split_file)
        merged = manifest_df.merge(
            splits_df[["sample_id", "split"]],
            on="sample_id",
            how="inner",
            suffixes=("_manifest", ""),
        )
        split_df = merged[merged["split"] == split].reset_index(drop=True)
        if split_df.empty:
            raise ValueError(f"No samples found for split='{split}' in {split_file}")

        if indices is not None:
            split_df = split_df.iloc[list(indices)].reset_index(drop=True)

        self.df = split_df

    def __len__(self) -> int:
        return len(self.df)

    def get_row(self, index: int) -> dict[str, Any]:
        return self.df.iloc[index].to_dict()

    def _resolve_scene_path(self, file_ref: str) -> Path:
        p = Path(file_ref)
        if p.is_absolute():
            return p
        return self.repo_root / p

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index].to_dict()
        scene_path = self._resolve_scene_path(str(row["file_reference"]))
        extra_meta = {
            "plume_strength": row.get("plume_strength"),
            "qplume": None if pd.isna(row.get("qplume")) else float(row["qplume"]),
            "difficulty_score": (
                None
                if pd.isna(row.get("difficulty_score"))
                else float(row["difficulty_score"])
            ),
        }
        sample = read_starcop_scene(
            scene_dir=scene_path,
            sample_id=str(row["sample_id"]),
            split=self.split,
            channels=self.channels,
            target_size=self.target_size,
            require_label=True,
            extra_metadata=extra_meta,
        )

        image = torch.from_numpy(sample.image)
        mask = torch.from_numpy(sample.mask.astype(np.float32))

        if self.augment:
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])
                mask = torch.flip(mask, dims=[2])
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[1])
                mask = torch.flip(mask, dims=[1])
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                image = torch.rot90(image, k=k, dims=[1, 2])
                mask = torch.rot90(mask, k=k, dims=[1, 2])

        return {
            "sample_id": sample.metadata["sample_id"],
            "image": image,
            "mask": mask,
            "plume_strength": str(row.get("plume_strength", "unknown")),
            "difficulty_score": float(row.get("difficulty_score", 0.5))
            if not pd.isna(row.get("difficulty_score"))
            else 0.5,
        }
