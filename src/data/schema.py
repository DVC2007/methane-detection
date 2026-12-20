"""Canonical sample schema and validation contract for methane detection datasets.

Provisional internal contract (verified against STARCOP GeoTIFF files):
- image: float32 numpy array of shape [C, H, W]
- mask: uint8 numpy array of shape [1, H, W] with values in {0, 1}, or None
- wind: float32 numpy array of shape [2] ([u, v]) or [2, H, W], or None
- metadata: dict containing provenance, sensor, split, CRS/transform, and preprocessing version
- transforms: dict documenting every deterministic transform applied to raw arrays
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

REQUIRED_METADATA_KEYS = (
    "sample_id",
    "dataset_name",
    "sensor",
    "split",
    "scene_dir",
    "preprocess_version",
    "channels",
)


@dataclass
class CanonicalSample:
    """Validated in-memory representation of a single remote-sensing sample."""

    image: np.ndarray
    mask: np.ndarray | None
    metadata: dict[str, Any]
    transforms: dict[str, Any] = field(default_factory=dict)
    wind: np.ndarray | None = None

    def validate(self) -> "CanonicalSample":
        """Validate tensor dtypes, shapes, finite values, and required metadata."""
        if not isinstance(self.image, np.ndarray):
            raise TypeError(f"image must be np.ndarray, got {type(self.image)}")
        if self.image.ndim != 3:
            raise ValueError(f"image must have shape [C, H, W], got {self.image.shape}")
        if self.image.dtype != np.float32:
            raise TypeError(f"image must be float32, got {self.image.dtype}")
        if not np.isfinite(self.image).all():
            raise ValueError("image contains NaN or Inf values after preprocessing")

        _, h, w = self.image.shape

        if self.mask is not None:
            if not isinstance(self.mask, np.ndarray):
                raise TypeError(f"mask must be np.ndarray or None, got {type(self.mask)}")
            if self.mask.shape != (1, h, w):
                raise ValueError(
                    f"mask must have shape (1, {h}, {w}), got {self.mask.shape}"
                )
            if self.mask.dtype not in (np.uint8, np.bool_):
                raise TypeError(f"mask must be uint8 or bool, got {self.mask.dtype}")
            unique_vals = set(np.unique(self.mask).tolist())
            if not unique_vals.issubset({0, 1, False, True}):
                raise ValueError(f"mask must be binary {{0, 1}}, got values {unique_vals}")

        if self.wind is not None:
            if not isinstance(self.wind, np.ndarray):
                raise TypeError(f"wind must be np.ndarray or None, got {type(self.wind)}")
            if self.wind.dtype != np.float32:
                raise TypeError(f"wind must be float32, got {self.wind.dtype}")
            if self.wind.shape not in ((2,), (2, h, w)):
                raise ValueError(
                    f"wind must have shape (2,) or (2, {h}, {w}), got {self.wind.shape}"
                )
            if not np.isfinite(self.wind).all():
                raise ValueError("wind contains NaN or Inf values")

        missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in self.metadata]
        if missing_keys:
            raise ValueError(f"metadata missing required keys: {missing_keys}")
        if len(self.metadata["channels"]) != self.image.shape[0]:
            raise ValueError(
                f"metadata['channels'] length ({len(self.metadata['channels'])}) "
                f"does not match image channels ({self.image.shape[0]})"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical sample dictionary representation."""
        return {
            "image": self.image,
            "mask": self.mask,
            "wind": self.wind,
            "metadata": self.metadata,
            "transforms": self.transforms,
        }
