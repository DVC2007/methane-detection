# Data Policy & Verified Dataset Access

Keep raw and processed data outside Git (`data/raw/` and `data/processed/` are gitignored). The `.gitkeep` files only preserve directory structure.

## Primary Verified Dataset: STARCOP (AVIRIS-NG)

- **Official Name:** STARCOP (*Semantic Segmentation of Methane Plumes with Hyperspectral Machine Learning Models*, Růžička et al., *Scientific Reports* 2023)
- **Official Source URLs:**
  - Full Zenodo Archive (DOI): https://doi.org/10.5281/zenodo.7863343
  - Code & Mini-Subset Repo: https://github.com/spaceml-org/STARCOP
- **Dataset Licence:** `CC-BY-NC-4.0` (Zenodo dataset files; non-commercial research use). *(Note: the companion GitHub code repository uses GPL-3.0 / Apache-2.0 — dataset files follow Zenodo's `CC-BY-NC-4.0`.)*
- **Sensor & Spatial Resolution:** AVIRIS-NG airborne imaging spectrometer (~5 m ground sampling distance; 512×512 GeoTIFF tiles, e.g., `EPSG:32613`).
- **Verified File Schema (per scene directory):**
  - 8 single-band TOA spectral GeoTIFFs: `TOA_AVIRIS_{460,550,640,2004,2109,2310,2350,2360}nm.tif`
  - Matched-filter enhancement map: `mag1c.tif` (methane column enhancement in ppm·m)
  - Binary segmentation ground truth: `labelbinary.tif` (`uint8`, values `{0, 1}`)
  - Visualization-only RGBA map: `label_rgba.tif` (never used as model input)
- **Wind Metadata:** Not bundled inside STARCOP scene directories (`wind = None` in canonical sample schema).
- **Scoped Download Used Locally:** `STARCOP_test.zip` (~5.37 GB, Zenodo 7863343) unpacked into `data/raw/STARCOP/`.
- **Preprocessing Version (`starcop_v1`):**
  - NaN/Inf values sanitized to `0.0` (count logged in `transforms`).
  - TOA bands clipped to `[0.0, 1.0]`; `mag1c` clipped to `[0.0, 2000.0]` ppm·m and scaled to `[0.0, 1.0]`.
  - Default input preset: `rgb_mag1c` (4 channels: `TOA_640nm`, `TOA_550nm`, `TOA_460nm`, `mag1c`) resized deterministically to `256x256` (`bilinear` for image, `nearest` for binary mask).
- **Split Policy:** Strictly **flight-grouped** (`flight_id` parsed from `angYYYYMMDDtHHMMSS` prefix) into `train` / `val` / `test` in `manifests/splits.csv` with programmatic assertion verifying **zero flight overlap** across splits.

## Reproducing Local Data Preparation

```bash
mkdir -p data/raw/STARCOP
curl -fL -C - https://zenodo.org/records/7863343/files/STARCOP_test.zip -o data/raw/STARCOP/STARCOP_test.zip
unzip -q data/raw/STARCOP/STARCOP_test.zip -d data/raw/STARCOP/
python -m src.data.build_manifest --data-root data/raw/STARCOP
```

## Data Hygiene Checklist

Before using STARCOP scenes for training or evaluation, verify:

- **Raw data protection:** Keep original dataset files under `data/raw/`; confirm Git ignores raw data and do not commit downloaded datasets.
- **NaN/Inf sanitization:** Check image channels and `mag1c` for non-finite values. Replace NaN and positive/negative infinity with `0.0` during preprocessing and retain the sanitization counts.
- **CRS verification:** Check that each scene has a valid CRS and that spatial metadata is consistent before combining or comparing scenes. The reader records CRS but does not currently enforce this check.
- **Binary mask verification:** Inspect the original `labelbinary.tif` values and confirm they contain only `{0, 1}` before preprocessing. The reader converts values greater than zero to `1`; this conversion alone does not validate the original mask.
- **Flight split leakage:** Keep every scene from the same `flight_id` in exactly one of train, validation, or test. Verify that all pairwise flight-ID intersections are empty; the manifest builder includes assertions for this.

