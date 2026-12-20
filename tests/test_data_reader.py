"""Unit tests for canonical schema, STARCOP GeoTIFF reader, and leak-free flight splits."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.data.build_manifest import build_starcop_manifest_and_splits
from src.data.reader_starcop import (
    TOA_BAND_FILES,
    StarcopSegmentationDataset,
    parse_flight_id_and_time,
    read_starcop_scene,
)


def _create_fake_starcop_scene(
    scene_dir: Path,
    size: int = 32,
    plume_pixels: int = 0,
    peak_mag1c: float = 0.0,
) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    transform = from_origin(613820.0, 3553557.0, 5.0, 5.0)
    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:32613",
        "transform": transform,
    }
    rng = np.random.default_rng(abs(hash(scene_dir.name)) % (2**32))
    for fname in TOA_BAND_FILES.values():
        arr = rng.uniform(0.05, 0.4, size=(size, size)).astype(np.float32)
        with rasterio.open(scene_dir / fname, "w", **profile) as dst:
            dst.write(arr, 1)

    mag = rng.uniform(0.0, 100.0, size=(size, size)).astype(np.float32)
    mask = np.zeros((size, size), dtype=np.uint8)
    if plume_pixels > 0:
        side = max(2, int(np.sqrt(plume_pixels)))
        mask[4 : 4 + side, 4 : 4 + side] = 1
        mag[4 : 4 + side, 4 : 4 + side] = peak_mag1c
    # Inject one NaN to verify NaN sanitization
    mag[0, 0] = np.nan

    with rasterio.open(scene_dir / "mag1c.tif", "w", **profile) as dst:
        dst.write(mag, 1)

    mask_profile = {**profile, "dtype": "uint8"}
    with rasterio.open(scene_dir / "labelbinary.tif", "w", **mask_profile) as dst:
        dst.write(mask, 1)


def test_parse_flight_id_and_time() -> None:
    fid, ts = parse_flight_id_and_time("ang20190923t174142_r5826_c168_w151_h151")
    assert fid == "ang20190923t174142"
    assert ts == "2019-09-23T17:41:42Z"


def test_read_starcop_scene_and_manifest_zero_flight_leakage(tmp_path: Path) -> None:
    raw_root = tmp_path / "data" / "raw" / "STARCOP"
    scene_specs = [
        ("ang20190920t100000_r0_c0", 100, 1200.0),
        ("ang20190920t100000_r1_c1", 0, 0.0),
        ("ang20190921t110000_r0_c0", 25, 450.0),
        ("ang20190922t120000_r0_c0", 120, 1500.0),
        ("ang20190923t130000_r0_c0", 36, 500.0),
        ("ang20190924t140000_r0_c0", 0, 0.0),
        ("ang20190925t150000_r0_c0", 64, 900.0),
    ]
    for name, px, peak in scene_specs:
        _create_fake_starcop_scene(raw_root / name, size=32, plume_pixels=px, peak_mag1c=peak)

    # Read a single scene into CanonicalSample
    sample = read_starcop_scene(
        raw_root / scene_specs[0][0],
        channels="rgb_mag1c",
        target_size=32,
    )
    assert sample.image.shape == (4, 32, 32)
    assert sample.image.dtype == np.float32
    assert sample.mask is not None and sample.mask.shape == (1, 32, 32)
    assert sample.wind is None
    assert sample.metadata["crs"] == "EPSG:32613"
    assert np.isfinite(sample.image).all()

    # Build manifest, flight-grouped splits, QC report, and overlays
    manifest_path = tmp_path / "manifests" / "manifest.csv"
    splits_path = tmp_path / "manifests" / "splits.csv"
    qc_report = tmp_path / "reports" / "data_quality_report.md"
    overlays_dir = tmp_path / "reports" / "figures" / "qc_overlays"

    manifest_df, splits_df = build_starcop_manifest_and_splits(
        data_root=raw_root,
        repo_root=tmp_path,
        manifest_out=manifest_path,
        splits_out=splits_path,
        qc_report_out=qc_report,
        overlays_dir=overlays_dir,
        seed=42,
    )
    assert len(manifest_df) == len(scene_specs)
    assert qc_report.is_file()
    assert len(list(overlays_dir.glob("*.png"))) >= 3

    # Verify zero flight_id overlap between splits
    split_flights = {
        s: set(splits_df.loc[splits_df["split"] == s, "flight_id"])
        for s in ("train", "val", "test")
    }
    assert split_flights["train"].isdisjoint(split_flights["val"])
    assert split_flights["train"].isdisjoint(split_flights["test"])
    assert split_flights["val"].isdisjoint(split_flights["test"])

    # Verify PyTorch Dataset loads at least 3 samples across splits
    loaded = 0
    for split_name in ("train", "val", "test"):
        if (splits_df["split"] == split_name).any():
            ds = StarcopSegmentationDataset(
                manifest_path=manifest_path,
                split_file=splits_path,
                split=split_name,
                repo_root=tmp_path,
                channels="rgb_mag1c",
                target_size=32,
            )
            item = ds[0]
            assert item["image"].shape == (4, 32, 32)
            assert item["mask"].shape == (1, 32, 32)
            loaded += len(ds)
    assert loaded == len(scene_specs)
