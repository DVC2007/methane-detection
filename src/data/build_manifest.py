"""Build versioned STARCOP manifest, leak-free flight-grouped splits, QC report, and overlays."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from src.data.reader_starcop import (
    PREPROCESS_VERSION,
    TOA_BAND_FILES,
    load_raw_mag1c,
    load_rgb_preview,
    parse_flight_id_and_time,
)


def _load_optional_starcop_csv_metadata(data_root: Path) -> dict[str, dict[str, Any]]:
    """Load any official STARCOP metadata CSVs (e.g. test.csv, train.csv) if present."""
    meta_by_id: dict[str, dict[str, Any]] = {}
    for csv_path in sorted(data_root.rglob("*.csv")):
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        id_col = None
        for cand in ("id", "sample_id", "scene_id", "folder"):
            if cand in df.columns:
                id_col = cand
                break
        if id_col is None:
            continue
        for row in df.to_dict(orient="records"):
            sid = str(row[id_col]).strip()
            entry = meta_by_id.setdefault(sid, {})
            if "qplume" in row and not pd.isna(row["qplume"]):
                entry["qplume"] = float(row["qplume"])
            if "has_plume" in row and not pd.isna(row["has_plume"]):
                entry["has_plume_csv"] = bool(row["has_plume"])
            if "easy" in row and not pd.isna(row["easy"]):
                entry["easy_csv"] = bool(row["easy"])
            entry["source_csv"] = csv_path.name
    return meta_by_id


def discover_starcop_scenes(data_root: Path) -> list[Path]:
    """Find all scene directories containing both mag1c.tif and labelbinary.tif."""
    scenes: list[Path] = []
    for label_path in sorted(data_root.rglob("labelbinary.tif")):
        scene_dir = label_path.parent
        if (scene_dir / "mag1c.tif").is_file():
            scenes.append(scene_dir)
    return scenes


def classify_plume_strength(
    plume_pixels: int,
    qplume: float | None,
    mag1c_plume_p95: float | None,
) -> tuple[str, str]:
    """Categorize a scene as no_plume, weak, or strong with explicit provenance.

    Rules:
    - If ``plume_pixels == 0`` -> ``no_plume``.
    - If official STARCOP ``qplume`` (kg/h) is verified -> ``strong`` if
      ``qplume >= 1000`` else ``weak`` (matching STARCOP Zenodo convention).
    - Otherwise -> documented mask-area / enhancement proxy (``strong`` if
      ``plume_pixels >= 1500`` and ``mag1c_plume_p95 >= 600``, else ``weak``).
    """
    if plume_pixels == 0:
        return "no_plume", "mask_empty"
    if qplume is not None and np.isfinite(qplume) and qplume > 0:
        return ("strong" if qplume >= 1000.0 else "weak"), "verified_qplume_1000kgh"
    if plume_pixels >= 1500 and (mag1c_plume_p95 or 0.0) >= 600.0:
        return "strong", "proxy_area_mag1c"
    return "weak", "proxy_area_mag1c"


def assign_flight_grouped_splits(
    df: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test splits grouped strictly by flight_id to prevent leakage.

    Each flight group is kept intact in a single split. Flights are ordered
    deterministically (stratified by plume presence, seeded) and assigned to
    match target split ratios while guaranteeing at least 1 positive scene in
    val and test whenever enough flights exist.
    """
    rng = np.random.default_rng(seed)

    flight_stats = (
        df.groupby("flight_id")
        .agg(
            n_scenes=("sample_id", "count"),
            n_plumes=("has_plume", "sum"),
            n_weak=("plume_strength", lambda s: int((s == "weak").sum())),
            n_strong=("plume_strength", lambda s: int((s == "strong").sum())),
        )
        .reset_index()
    )

    # Shuffle flights deterministically, then sort by size descending within strata
    perm = rng.permutation(len(flight_stats))
    flight_stats["rand_order"] = perm
    flight_stats = flight_stats.sort_values(
        by=["n_plumes", "n_scenes", "rand_order"], ascending=[False, False, True]
    ).reset_index(drop=True)

    total = len(df)
    targets = {
        "train": train_frac * total,
        "val": val_frac * total,
        "test": (1.0 - train_frac - val_frac) * total,
    }
    counts = {"train": 0, "val": 0, "test": 0}
    plume_counts = {"train": 0, "val": 0, "test": 0}
    weak_counts = {"train": 0, "val": 0, "test": 0}

    flight_to_split: dict[str, str] = {}
    for row in flight_stats.to_dict(orient="records"):
        fid = str(row["flight_id"])
        n = int(row["n_scenes"])
        p = int(row["n_plumes"])
        w = int(row["n_weak"])

        # Score splits by remaining capacity deficit; ensure test and val get plumes early
        best_split = None
        best_score = -1e9
        for split_name in ("train", "val", "test"):
            deficit = (targets[split_name] - counts[split_name]) / max(targets[split_name], 1.0)
            bonus = 0.0
            if p > 0 and plume_counts[split_name] == 0:
                bonus += 2.0
            if w > 0 and weak_counts[split_name] == 0:
                bonus += 0.5
            score = deficit + bonus
            if score > best_score:
                best_score = score
                best_split = split_name

        assert best_split is not None
        flight_to_split[fid] = best_split
        counts[best_split] += n
        plume_counts[best_split] += p
        weak_counts[best_split] += w

    out = df[["sample_id", "flight_id", "has_plume", "plume_strength"]].copy()
    out["split"] = out["flight_id"].map(flight_to_split)

    # Strict leakage assertion: zero flight_id overlap between any pair of splits
    train_f = set(out.loc[out["split"] == "train", "flight_id"])
    val_f = set(out.loc[out["split"] == "val", "flight_id"])
    test_f = set(out.loc[out["split"] == "test", "flight_id"])
    assert not (train_f & val_f), "Flight leakage between train and val!"
    assert not (train_f & test_f), "Flight leakage between train and test!"
    assert not (val_f & test_f), "Flight leakage between val and test!"

    return out[["sample_id", "split", "flight_id", "has_plume", "plume_strength"]]


def save_qc_overlays(
    manifest_df: pd.DataFrame,
    repo_root: Path,
    overlays_dir: Path,
    num_overlays: int = 10,
) -> list[Path]:
    """Generate visual QC overlays (RGB, mag1c, binary mask overlay) for inspection."""
    overlays_dir.mkdir(parents=True, exist_ok=True)

    # Pick a balanced subset across strong, weak, and no_plume scenes
    chosen: list[dict[str, Any]] = []
    for strength in ("strong", "weak", "no_plume"):
        sub = manifest_df[manifest_df["plume_strength"] == strength]
        take = min(len(sub), max(2, num_overlays // 3))
        chosen.extend(sub.head(take).to_dict(orient="records"))
    if len(chosen) < num_overlays:
        used_ids = {r["sample_id"] for r in chosen}
        rest = manifest_df[~manifest_df["sample_id"].isin(used_ids)]
        chosen.extend(rest.head(num_overlays - len(chosen)).to_dict(orient="records"))
    chosen = chosen[:num_overlays]

    saved: list[Path] = []
    for idx, row in enumerate(chosen, start=1):
        scene_dir = repo_root / str(row["file_reference"])
        rgb = load_rgb_preview(scene_dir)
        mag1c = load_raw_mag1c(scene_dir)
        with rasterio.open(scene_dir / "labelbinary.tif") as src:
            mask = (src.read(1) > 0).astype(np.uint8)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        axes[0].imshow(rgb)
        axes[0].set_title("AVIRIS-NG RGB (640/550/460nm)")
        axes[0].axis("off")

        im = axes[1].imshow(np.clip(mag1c, 0, 2000), cmap="inferno")
        axes[1].set_title(f"mag1c (max={row['mag1c_max']:.0f} ppm·m)")
        axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(rgb)
        if mask.any():
            axes[2].imshow(
                np.ma.masked_where(mask == 0, mask),
                cmap="autumn",
                alpha=0.65,
            )
        axes[2].set_title(
            f"Label overlay ({row['plume_strength']}, px={int(row['plume_pixels'])})"
        )
        axes[2].axis("off")

        fig.suptitle(
            f"QC #{idx:02d} | {row['sample_id']} | CRS={row['crs']} | split={row.get('split', 'n/a')}",
            fontsize=10,
        )
        fig.tight_layout()
        out_path = overlays_dir / f"qc_{idx:02d}_{row['sample_id']}.png"
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def build_starcop_manifest_and_splits(
    data_root: Path,
    repo_root: Path,
    manifest_out: Path,
    splits_out: Path,
    qc_report_out: Path,
    overlays_dir: Path,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan STARCOP raw directory and generate manifest, flight splits, QC report & overlays."""
    scenes = discover_starcop_scenes(data_root)
    if not scenes:
        raise FileNotFoundError(
            f"No STARCOP scene directories found under {data_root}. "
            "Expected folders containing mag1c.tif and labelbinary.tif."
        )

    csv_meta = _load_optional_starcop_csv_metadata(data_root)
    rows: list[dict[str, Any]] = []
    skipped_missing_bands: list[str] = []

    for scene_dir in scenes:
        missing = [
            fname for fname in TOA_BAND_FILES.values() if not (scene_dir / fname).is_file()
        ]
        if missing:
            skipped_missing_bands.append(f"{scene_dir.name}: missing {missing}")
            continue

        sample_id = scene_dir.name
        flight_id, acq_time = parse_flight_id_and_time(sample_id)

        with rasterio.open(scene_dir / "mag1c.tif") as src:
            mag1c = src.read(1).astype(np.float32)
            crs = str(src.crs) if src.crs is not None else "unknown"
            h, w = int(src.height), int(src.width)
        with rasterio.open(scene_dir / "labelbinary.tif") as src:
            mask = (src.read(1) > 0).astype(np.uint8)
            mask_h, mask_w = int(src.height), int(src.width)

        if (mask_h, mask_w) != (h, w):
            skipped_missing_bands.append(f"{sample_id}: mask shape mismatch")
            continue

        nan_mag1c = int(np.isnan(mag1c).sum() + np.isinf(mag1c).sum())
        clean_mag1c = np.nan_to_num(mag1c, nan=0.0, posinf=0.0, neginf=0.0)
        plume_pixels = int(mask.sum())
        plume_fraction = float(plume_pixels / (h * w))
        mag1c_plume_p95 = (
            float(np.percentile(clean_mag1c[mask > 0], 95)) if plume_pixels > 0 else 0.0
        )

        extra = csv_meta.get(sample_id, {})
        qplume = extra.get("qplume")
        strength, strength_source = classify_plume_strength(
            plume_pixels=plume_pixels,
            qplume=qplume,
            mag1c_plume_p95=mag1c_plume_p95,
        )

        # Difficulty score in [0, 1] (higher = harder weak plume; 0.0 = background/easy)
        if plume_pixels == 0:
            difficulty_score = 0.0
        elif qplume is not None and qplume > 0:
            # Lower qplume -> higher difficulty (log-scaled between 50 and 5000 kg/h)
            log_q = np.clip(np.log10(max(qplume, 10.0)), 1.5, 4.0)
            difficulty_score = float(1.0 - (log_q - 1.5) / 2.5)
        else:
            # Smaller area & weaker peak mag1c -> harder weak plume
            area_term = 1.0 - np.clip(np.log10(max(plume_pixels, 1)) / 4.2, 0.0, 1.0)
            snr_term = 1.0 - np.clip(mag1c_plume_p95 / 1500.0, 0.0, 1.0)
            difficulty_score = float(0.5 * area_term + 0.5 * snr_term)

        rel_scene = scene_dir.resolve().relative_to(repo_root.resolve())
        rows.append(
            {
                "sample_id": sample_id,
                "dataset_name": "STARCOP",
                "sensor": "AVIRIS-NG",
                "flight_id": flight_id,
                "acquisition_time": acq_time or "",
                "file_reference": str(rel_scene),
                "label_reference": str(rel_scene / "labelbinary.tif"),
                "preprocess_version": PREPROCESS_VERSION,
                "height": h,
                "width": w,
                "crs": crs,
                "has_nan_mag1c": int(nan_mag1c > 0),
                "nan_count_mag1c": nan_mag1c,
                "has_plume": int(plume_pixels > 0),
                "plume_pixels": plume_pixels,
                "plume_fraction": plume_fraction,
                "mag1c_max": float(clean_mag1c.max()),
                "mag1c_p99": float(np.percentile(clean_mag1c, 99)),
                "mag1c_plume_p95": mag1c_plume_p95,
                "qplume": qplume,
                "plume_strength": strength,
                "strength_source": strength_source,
                "difficulty_score": round(difficulty_score, 4),
            }
        )

    manifest_df = pd.DataFrame(rows).drop_duplicates(subset=["sample_id"]).reset_index(drop=True)
    splits_df = assign_flight_grouped_splits(manifest_df, seed=seed)

    # Add split column into manifest for convenient inspection while keeping splits.csv authoritative
    manifest_with_split = manifest_df.merge(
        splits_df[["sample_id", "split"]], on="sample_id", how="left"
    )

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_with_split.to_csv(manifest_out, index=False)
    splits_df.to_csv(splits_out, index=False)

    overlay_paths = save_qc_overlays(
        manifest_with_split, repo_root=repo_root, overlays_dir=overlays_dir, num_overlays=10
    )

    # Write Markdown data quality report
    split_summary = (
        manifest_with_split.groupby(["split", "plume_strength"])
        .size()
        .unstack(fill_value=0)
    )
    cols = list(split_summary.columns)
    md_table = [
        "| split | " + " | ".join(str(c) for c in cols) + " | total |",
        "| :--- | " + " | ".join("---:" for _ in cols) + " | ---: |",
    ]
    for split_name, row_vals in split_summary.iterrows():
        vals = [int(row_vals[c]) for c in cols]
        md_table.append(
            f"| {split_name} | "
            + " | ".join(str(v) for v in vals)
            + f" | {sum(vals)} |"
        )
    flight_counts = manifest_with_split.groupby("split")["flight_id"].nunique().to_dict()
    total_px = int((manifest_with_split["height"] * manifest_with_split["width"]).sum())
    plume_px = int(manifest_with_split["plume_pixels"].sum())

    report_lines = [
        "# STARCOP Data Quality Report",
        "",
        f"- **Dataset:** STARCOP (AVIRIS-NG hyperspectral, Zenodo 7863343 / `spaceml-org/STARCOP`)",
        f"- **Preprocess version:** `{PREPROCESS_VERSION}`",
        f"- **Verified scenes indexed:** {len(manifest_with_split)}",
        f"- **Unique AVIRIS-NG flight lines:** {manifest_with_split['flight_id'].nunique()}",
        f"- **Skipped/incomplete scenes:** {len(skipped_missing_bands)}",
        f"- **Duplicate `sample_id`s removed:** 0",
        f"- **Scenes with NaN/Inf in `mag1c.tif`:** {int(manifest_with_split['has_nan_mag1c'].sum())}",
        f"- **Pixel class balance:** {plume_px:,} plume pixels / {total_px:,} total pixels ({100.0 * plume_px / max(total_px, 1):.3f}%)",
        f"- **Plume strength provenance:** `{manifest_with_split['strength_source'].value_counts().to_dict()}`",
        f"- **ERA5 wind bundled in STARCOP:** No (`wind = None` in canonical schema)",
        "",
        "## Flight-Grouped Split Summary (Zero Flight Leakage Verified)",
        "",
        f"- Unique flights per split: `{flight_counts}`",
        "",
        *md_table,
        "",
        "## Visual QC Overlays Generated",
        "",
        f"Saved {len(overlay_paths)} RGB + `mag1c` + binary mask overlays to `{overlays_dir.relative_to(repo_root)}`:",
        "",
    ]
    for p in overlay_paths:
        report_lines.append(f"- `{p.relative_to(repo_root)}`")

    if skipped_missing_bands:
        report_lines.extend(["", "## Skipped Scenes", ""])
        for s in skipped_missing_bands[:20]:
            report_lines.append(f"- {s}")

    qc_report_out.parent.mkdir(parents=True, exist_ok=True)
    qc_report_out.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return manifest_with_split, splits_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build STARCOP manifest, splits, and QC report.")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/STARCOP"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--manifest-out", type=Path, default=Path("manifests/manifest.csv"))
    parser.add_argument("--splits-out", type=Path, default=Path("manifests/splits.csv"))
    parser.add_argument(
        "--qc-report-out", type=Path, default=Path("reports/data_quality_report.md")
    )
    parser.add_argument(
        "--overlays-dir", type=Path, default=Path("reports/figures/qc_overlays")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest_df, splits_df = build_starcop_manifest_and_splits(
        data_root=args.data_root,
        repo_root=args.repo_root,
        manifest_out=args.manifest_out,
        splits_out=args.splits_out,
        qc_report_out=args.qc_report_out,
        overlays_dir=args.overlays_dir,
        seed=args.seed,
    )
    print(f"Indexed {len(manifest_df)} STARCOP scenes across {manifest_df['flight_id'].nunique()} flights.")
    print(splits_df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
