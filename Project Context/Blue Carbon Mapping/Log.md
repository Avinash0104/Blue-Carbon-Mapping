---
date: 2026-11-23
tags: [log, blue-carbon, data-preparation]
---

# Log

Chronological record of what was done and how. Current state and reasons are in [[Context]].

## 2026-11-22 to 2026-11-23: data-preparation decisions, code changes and test exports

### Inputs and slope
- Added the remaining Sentinel-2 bands (B5, B6, B7, B8A, B11, B12) and the radar bands to the satellite stack. Assessed the slope channel: cheap to compute but not useful on flat mangrove, so it was dropped (21 channels). `Project.md` 2.4 updated.

### Study area, mask encoding and margin
- Clarified that the satellite data covers the mangrove zone only, while the mask and GEDI labels share the full-Sabah grid. Kept one common grid, with nodata outside the zone.
- Mask changed to binary 1/0 with no nodata (was 1/0/255).
- Measured the zone area for different margins by dilating the mangrove mask on a 100 m grid: **200 m = 4,493 km2, 500 m = 5,982 km2**, against 2,389 km2 of mangrove. Margin set to **200 m** (500 m was too wide and defeated the purpose of the inner mask).
- Removed `finalize_tifs.py`. Nodata is masked when loading instead.

### Resampling and filtering decisions
- Resampling: bicubic for the six Sentinel-2 20 m bands and for PALSAR 25 m (both clamped, because bicubic overshoots at sharp edges), bilinear for the 30 m DEM.
- First attempt at per-scene bicubic S2 resampling ran out of Earth Engine memory ("User memory limit exceeded") on a 9 km window. Replaced by: median at 20 m, `.reproject("EPSG:32650", None, 20)`, then `.resample("bicubic").max(0)`. Verified alone and inside the combined S2 composite.
- Sentinel-1 descending only (only direction over Sabah); no focal-mean filters on S1 or PALSAR (median already averages speckle).
- Spec 2.2, 2.3 and 2.4 updated to match; GEDI filter wording changed to `0.98 <= sensitivity <= 1`.

### Sabah outline: geoBoundaries to GAUL 2025
- Compared the two outlines at four coastal sites (plot `outline_compare.png`, in the vault). geoBoundaries cut off real mangrove; GAUL 2025 keeps about 290 km2 more (stable mangrove 2,675 vs 2,382 km2 in a 30 m test).
- Switched every script to `FAO/GAUL/2025/level1` (GAUL0_NAME "Malaysia", GAUL1_NAME "Sabah"): `composites.py`, `export_gedi.py`, `labels.py`, `mask/boundary.py`, `inspect_sat.py`, `export_mask.py`.
- Enlarged the grid to cover the GAUL 2025 bounding box: 43,995 x 36,200 at 10 m, top-left (312050, 816500); GEDI 17,598 x 14,480 at 25 m. Spec and docs updated; no export was started at this stage.

### Storage format and derived channels
- Static file changed to **int16** (DEM x10, dB x100, nodata -32768). Precision loss is far below the accuracy of the sources.
- Wrote `code/processing/satellite/derive_channels.py`: computes NDVI, NDRE, NDMI, EVI, VV-VH locally from the yearly files and HV-HH (and optional slope) from the static file. Tested on synthetic data and real previews.

### GEDI labels
- Filters tightened: sensitivity 0.98-1, power beams 5, 6, 8, 11, night shots (`solar_elevation < 0`). Beam IDs are consistent with the data but not listed in the catalogue.
- Fixed a bug where `label_image` returned an Element (`copyProperties`), by wrapping it in `ee.Image(...)`.
- Decided to keep the monthly raster (rather than footprint points) and rasterise labels at the 10 m pixel at the cell centre in a later local step.
- Counted labels per filter step over a 1 degree Sandakan window: 1,561,431 -> 628,966 -> 466,662 -> 97,562 -> 75,499 -> 37,955 -> **4,702** on mangrove (earlier check of the same window: 4,704).

### Test exports (small batch tasks, Drive folder `BlueCarbon_test`)
- Started four tasks: `t2_mask`, `t2_static`, `t2_2020` (9 km preview window) and `t2_gedi` (13 km Sandakan Bay window). They stayed in READY for about an hour (restricted mode), then completed without errors.
- Downloaded to `Data Preparation/test_data/` and checked: grids, dtypes, band order, value ranges, valid fractions (35% = mangrove + 200 m zone). All passed.
- `t2_gedi` came back with no labels: only about 61 shots passed all filters in that window and none fell on mangrove. The GEDI stack was then checked at a densest-label 3 km window by interactive download: 203 values in 202 cells, matching an independent count, values 10.0-29.5 m. Note: Earth Engine `.sample()` on these images returned nothing even where labels exist, so `reduceRegion` was used instead.
- Ran `derive_channels.py` on the real test files: NDVI median 0.74, NDRE 0.53, NDMI 0.32, EVI 0.51, VV-VH 6.5 dB, HV-HH -6.2 dB, slope median 2.8 degrees.

### Full exports started
- `export_mask.py`: added `.toUint8()` so the output matches the verified test file; started task `SULB73HEF2ZIXOODMCXCFMP2` -> `sabah_mangrove_mask_v5.tif` (Drive `BlueCarbon`).
- `export_gedi.py`: started task `5RSIV2OBBSZ5ZOFQ6E53XLTB` -> `sabah_gedi_rh98_monthly_v2.tif` (Drive `BlueCarbon`).
- Static and yearly satellite exports are not started. An earlier GEDI export was started without approval and cancelled at the user's request; exports are only started on an explicit go-ahead.

### Height-to-biomass equation
- Searched for the Simard et al. (2019) equations. The ORNL DAAC page failed on a certificate error and the Nature, CORE and MDPI copies were blocked for the fetch agent, so the paper was read through the user's connected Chrome session (Methods text) and the user pasted Supplementary Table 8.
- Findings: the paper's biomass equations are `AGB = a * Hx^b` on Hba (or Hmax); regional models were fitted for the Americas, East Africa and South Asia only; for Southeast Asia it used the published Aslan et al. (2016) model `exp(3.9042 + 0.0858 * H_CHM)` (R² 0.55, RMSE 148 Mg/ha). Earlier quoted fit statistics (R² 0.77, RMSE 57.2) came from a search summary and did not match the paper; the exponential was also misjudged as a different 2018 equation. Both were corrected.
- Decision (user approved): **main** = Southeast Asia exponential on rh98; **sensitivity** = global Hmax power model `2.572 * Hmax^1.5191`. Hba models rejected (they would need an unverified ~0.63 Hba/Hmax conversion).
- Cap: the exponential reaches the paper's maximum AGB (910.5 Mg/ha) at 33.9 m; labels above 33.9 m or below 0 are dropped for both. A first cap of 34 m was set, found to give 917 Mg/ha, and changed to 33.9 m.
- Wrote `code/processing/gedi/biomass.py` (`agb_main`, `agb_sensitivity`, `carbon`, `H_CAP = 33.9`) and `check_biomass.py` (hand-computed values at 5-30 m, cap and range, carbon factor); all tests pass.
- Updated `Project.md` 2.3 (replaced the TODO) and `Plan.md`; added section 4 to [[Context]].

### Satellite inputs: single 2019-2023 composite instead of yearly files
- Spotted a mismatch: the spec said "2019-2023 median composites" but the code and `Plan.md` produced five yearly files. Compared the two options (cost, cloud gaps, label timing, flexibility) and the user chose the single composite.
- `composites.py`: added `PERIOD = (2019, 2023)` and `date_range()`; `s2_collection`, `s2_composite` and `s1_composite` now take a year or a (first, last) range. `export_satellite.py`: `year_image(geom, zone, years=PERIOD)`, new modes `testc` (small-window Drive test) and `full composite` (writes `sabah_composite_2019_2023`); single-year modes kept as a fallback. `derive_channels.py` needs no logic change (same 12 bands); its docs now point at the composite.
- Checked without exporting: the image builds with the same 12 bands in the same order; the 9 km test window holds 727 Sentinel-2 scenes for 2019-2023 against 147 for 2020, so each pixel's median uses about 5x more scenes. Whether the full-size composite fits Earth Engine memory is untested.
- Updated `Project.md` 2.4 (new "Temporal composite" bullet), `Plan.md` (status, composite section, workflow, sizes) and [[Context]]. Nothing was exported.

### Mask v5 and GEDI v2 exports: results
- Both tasks finished (COMPLETED, no errors) and the files were downloaded to `data/` by the user; the old v3/v4 masks, old inner mask and old GEDI pieces are no longer there.
- Started the composite test export `test_composite` (task `2J3VPPQG3JSEQPS35HS7U75H`, 44 km window). First attempt failed with `ModuleNotFoundError` because `python -I` does not put the script folder on the path; reran without `-I`. Still queued (READY) at the last check.
- **Mask v5:** grid, dtype and values correct; 26,795,143 mangrove pixels = 2,679.5 km2 (267,951 ha).
- **Inner mask:** `inner_mask.py 30` on v5: 1,916 km2, 71.5% kept (27 s).
- **GEDI v2:** `build_gedi_vrt.py` stitched 12 pieces, 48 bands. Wrote `code/processing/gedi/count_labels.py` (4 min for the full state) to count labels after each local step: 18,336 valid shots -> 17,843 on the full mask -> 12,907 on the inner mask -> **12,800** with rh98 <= 33.9 m (12,638 cells). Go/no-go: go. Biomass with the main equation gives mean carbon 101 Mg C/ha, close to the Sabah field mean of 95 ± 52.
- Updated `Plan.md` (status, mask, inner mask and GEDI sections) and [[Context]].

### Label tables and how labels attach to pixels
- User asked whether placing a label on every pixel of the footprint is acceptable and challenged the centre-pixel option as equally inaccurate. Explained: the centre pixel (A) and copying onto all pixels (D) share the unknown footprint position, but D also counts one measurement about 6 times; the monthly raster has already snapped each shot to a 25 m cell, so the exact position is unknown anyway. Explained B (average the 21 channels over the cell's pixels, for RF/XGBoost) and C (U-Net loss on the weighted mean of its predictions over the cell, for the U-Nets). User chose B and C.
- The proposed A/B/C experiment could not run: the 9 km preview window holds 0 labels and the 44 km composite-test window 8 cells (4 on the inner mask), and a fair comparison needs the spatial split. Decision taken on the reasoning instead; the comparison can still be run later because the table stores the centre pixel too.
- Wrote `code/processing/gedi/cells.py` (a 25 m cell always overlaps a 3 x 3 window of 10 m pixels; weights from the overlap area; `cell_mean` skips NaNs) and `check_cells.py` (weights sum to 1, hand-computed patterns 0.4/0.4/0.2 and 0.2/0.4/0.4, window inside the grid at the last cell, centre pixel inside the window, NaN handling); all pass.
- Wrote `code/processing/gedi/make_labels.py` (3 min): `data/processed/labels/gedi_shots.csv` (12,800 rows) and `gedi_cells.csv` (12,638 rows; biomass averaged over the cell's shots after conversion; 162 cells have two shots). Counts match `count_labels.py`. Spot check: 25 random shots against the raw VRT, 0 mismatches. `mangrove_frac` is 1.0 for every cell (the inner mask puts selected cells at least 30 m from non-mangrove).
- Updated `Project.md` 2.3 (rasterise line replaced by the cell-label rule), section 4 (RF and XGBoost table rows, loss), section 5 (cell-level evaluation); `Plan.md` and [[Context]].

### Spatial split: design decision and label coverage
- Explained why a whole region is held out (stricter test than blocks; coasts differ; district totals depend on regional bias) and compared a single fixed split with a held-out region plus 5-fold block cross-validation. User chose the simple fixed split and kept block cross-validation as an optional extra (likely not used). Added this to `Project.md` section 3.
- Label coverage: wrote `code/processing/gedi/label_coverage.py`. It fetched the 25 Sabah districts from `FAO/GAUL/2025/level2` (property `GAUL2_NAME`, simplified to 100 m, saved as GeoJSON), assigned each label cell to a district (one point on a shared border matched twice and was de-duplicated; 2 points outside every polygon were snapped to the nearest), estimated mangrove area per district from the mask, and drew `label_coverage.png` (in the vault: map of cells coloured by biomass plus bars per district; the first version had the colour-bar label colliding with the district names and stray axis labels, fixed and re-checked by eye). Outputs: `data/processed/labels/label_coverage.csv` and the figure.
- Result: 91% of labels are on the east coast (Kinabatangan 35%, Tawau 25%, Beluran 17%), 5% in the north, 3% in the west. 9 of 25 districts have no labels. Details in [[Context]] section 6. Nothing was saved as a split.

### Composite test export: result
- Task `2J3VPPQG3JSEQPS35HS7U75H` finished COMPLETED (queued 15:57-16:41, ran 16:41-17:59). The user moved `test_composite.tif` (149 MB) into `test_data/`.
- Verified: grid, int16, 12 bands, same valid pixels in every band (21.2% of the window), 0 mangrove pixels without data, plausible values at mangrove pixels, `derive_channels.py` runs on it (NDVI median 0.79, VV-VH 6.3 dB).
- Compared with the single-year 2020 test on the 9 km overlap. My first comparison gave correlations near 0.05, which was a bug in my own check (the row offset had the wrong sign); with the offset fixed the correlation is 0.97-0.99 and the mean absolute difference 0.006-0.012 reflectance and about 0.45 dB.
- Runtime for the full state is the open question: zone 10.8x and grid 81x the test, so about half a day to several days. See [[Context]].

### Full satellite exports started
- On the user's go-ahead (one composite task, no regional pieces): `export_satellite.py full static` -> task `V2VB3T7GMKT6NEP2T3PNXB4N` (`sabah_static`) and `export_satellite.py full composite` -> task `CH6EQ4J7IFQOD5IIMMCTCB53` (`sabah_composite_2019_2023`), both to Drive folder `BlueCarbon`. A Drive search found no existing `sabah_static` file, so no stale copy.

### Removed the local test data
- Deleted the `test_data/` folder (243 MB: the four small test exports, the composite test and their derived-channel files). Nothing reads it, and the results are recorded here and in [[Context]]. Kept the biomass and cell checks and the `test`/`testc` modes of `export_satellite.py`.

### Data folder split into raw and processed
- `data/` now has `raw/` (as downloaded from Earth Engine or fetched once, never edited: `mask/` with the full and inner masks, `gedi/`, `satellite/`, `boundaries/`) and `processed/` (built locally from raw: `labels/` and `satellite/` for derived channels). The GEDI `.vrt` stays with its pieces in `raw/gedi/`.
- Updated the paths in `count_labels.py`, `make_labels.py`, `inner_mask.py`, `label_coverage.py`, `build_gedi_vrt.py`, `export_gedi.py` and `derive_channels.py`. Two behaviour changes: `inner_mask.py` creates its output folder, and `derive_channels.py` now writes to `data/processed/satellite/` and no longer next to its input.
- Checked after the move: unit tests pass; `inner_mask.py` gives the same 1,916 km2 (71.5%); `label_coverage.py` and `make_labels.py` give the same 12,638 cells and 12,800 shots; `derive_channels.py` tested on a small synthetic file (output landed in `processed/satellite/`).

### Cleanup
- Deleted scratch files in `test_data/`, the `__pycache__` folders, and the vault's `Welcome.md` (user request); removed the "Never edit `Welcome.md`" line from `Project.md`.
- Old data in `data/` (v3/v4 masks, inner mask, 12 GEDI pieces) kept until the new exports are downloaded and verified.

### Spatial split: variogram, literature check and change to a random split
- Wrote `code/processing/split/region.py` (district of each label cell) and `variogram.py`. Variogram range 3.4 km (biomass) and 4.5 km (height), nugget about 60% of the variance; figure `variogram.png`. A code review found nothing critical; added a check that every cell has a district.
- Measured the leakage of a random split: 71% of test cells had a training cell within 100 m (99% within 1 km). With 10 km blocks: 1% within 100 m, 24% within 1 km.
- Checked how the closest papers split their data: Dong et al. random 7:2:1 on patches (with 5-fold cross-validation); Lang et al. 20% of 100 km tiles held out plus independent LiDAR; H. Zhou et al. leave-one-out on 46 plots. Two papers (Abu Bakar, Ploton) were unreadable.
- User chose a **random 70/15/15 split of the cells** for now and dropped the held-out region and spatial block design. Wrote `make_split.py` and `data/processed/labels/gedi_split.csv` (seed 42; 8,846 / 1,896 / 1,896 cells; similar biomass in each). Updated `Project.md` sections 1 (novelty wording), 3, 5, 8 and 9 (the ban on random splits), [[Context]] section 6 and the layout in `Plan.md`. Deleted the region map. The limitation is recorded in `Project.md` section 3.


## 2026-11-24: static data verified, cell feature table built

### Static satellite data
- Earth Engine: `sabah_static` COMPLETED (4 pieces in Drive); the composite task is still READY (never started; restricted mode). Static pieces downloaded to `data/raw/satellite/`.
- Verified: the 4 pieces tile the 43,995 x 36,200 grid exactly (EPSG:32650, 10 m, int16, bands DEM_x10 / HH_x100 / HV_x100). DEM covers 100% of mangrove (median 9.8 m, a surface model so it includes canopy); HH and HV cover **98.92%** (the docs said 99.4%); 89 of the 12,638 label cells have no PALSAR pixel in their window (61 train, 15 val, 13 test).
- `derive_channels.py` is deliberately not run until the composite is done.

### Dong et al. (2023) comparison
- The fetch agent failed on the 17 MB PDF (10 MB limit); downloaded it locally and read the full text. Not a mangrove study (Guangdong forest). Details of the comparison are in [[Context]] section 7. No XGBoost in the paper; their RF uses all 29 channels incl. lat/lon, our RF/XGBoost use 21 without coordinates.

### build_cell_features.py
- `planner` agent scoped it; defaults chosen for its open questions (partial vs final outputs, ddof 0, raw values stored, no coordinates in the table, stitching across pieces, shared `channels.py`, write-once final statistics).
- Wrote `code/processing/features/channels.py`, `build_cell_features.py`, `check_features.py`. `code-reviewer` found no correctness bugs; fixed its three warnings: a missing or incomplete piece now stops the run (it could have locked in write-once statistics from incomplete data), lower memory (raw dtype strips, converted per cell only), more tests (float32 derived files with band names, grid edge, missing piece, main logic in partial and final mode). Also: split/cells row count assert, statistics file written before the table.
- Real run on the 3 static channels: 12,638 rows (8,846 / 1,896 / 1,896), `cell_features_partial.csv`, `norm_stats_partial.json`; HH and HV NaN for exactly 89 cells; 40 random cells re-read directly from the files agree to 4e-15.
- Docs: static status corrected in [[Context]]; section 7 added.

### Missing PALSAR values: decision
- The 89 label cells without a PALSAR pixel (and ~1% of mangrove pixels when mapping) get the training mean for the missing channels, the same for all four models (user decision). Added `code/processing/features/normalise.py` (z-score with the stored train-only statistics, NaN to 0) with tests in `check_features.py`; `Project.md` 2.4 updated. No separate accuracy check for these cells (user declined).

### Evaluation module (Model Analysis/evaluation)
- `planner` scoped it; conventional definitions chosen (see [[Context]] section 8). Wrote `metrics.py`, `blocks.py`, `predictions.py`, `null_model.py`, `evaluate.py`, `diagnose.py`, `check_evaluation.py`. First placed under `Data Preparation/code/processing/evaluation/` by mistake (I had not noticed the empty `Model Evaluation` folder); on the user's request moved to `Model Evaluation/code/`, then renamed to `Model Analysis/evaluation/` with an empty `models/` folder added.
- `diagnose.py` on the 1,896 test cells: 4 km blocks give 284 blocks (median 3 cells), used as the default. Aggregated accuracy: too few test cells per 50-100 m square (20 squares with 2+ at 50 m), so it cannot be done from test cells.
- Null model on the real split: test RMSE 132.6 Mg/ha [121.3, 143.9], R2 about 0, bias +0.4.
- `code-reviewer` (report took a reminder to arrive): no critical issues; fixed its four warnings and most suggestions, with new tests. All check scripts pass (biomass, cells, features, evaluation).

- 2026-11-24: Aggregated accuracy decision: keep both the test-cell version and the independent-data version. Added `evaluation/aggregate.py`, `results_aggregated.csv` and the printed table; Project.md 5.1 reworded. Null model: 50 m 20 squares (RMSE 95.8, no CI, 14 blocks), 100 m 93 squares (RMSE 117.9, CI 90.5-145.7). All checks pass.

## 2026-11-25 Composite arrived; final cell features
- Composite checked: 12 GeoTIFF pieces (3 rows x 4 columns, 13,568 px tiles) in `data/raw/satellite/composite/`, EPSG:32650, 10 m, origins and sizes tile exactly onto the 43,995 x 36,200 grid, 12 int16 bands with the names in `channels.py`, nodata -32768; value ranges plausible (B8 about 0.30, VV about -8.6 dB, VH about -15 dB).
- Files had been moved into `static/` and `composite/` subfolders: patterns in `channels.py` and the examples in `derive_channels.py` updated.
- `derive_channels.py` run for the composite (7 min) and static (2.5 min): 16 derived files in `data/processed/satellite/`.
- `build_cell_features.py`: all 12,638 cells have all 21 channels (no window pixel uncovered). Missing: only HH, HV, HVHH_db for the same 89 cells (filled with the training mean at normalisation). Wrote `cell_features.csv` and the write-once `norm_stats.json`; partial files deleted. Cross-checks: NDVI mean 0.81 matches (B8-B4)/(B8+B4); VVVH_db 6.42 = VV - VH; HVHH_db -6.24 = HV - HH.

## 2026-11-25 Robustness evaluations
- Built in `Model Analysis/evaluation/`: `noise_floor.py` (floor RMSE about 81 Mg/ha, R2 ceiling about 0.62 from 162 repeat-shot pairs), `bias_pct` and `calib_slope` in `metrics.py`, `spatial.py` (5-fold 10 km block hold-out with 5 km buffer; `make`, `null`, `evaluate`), `seed_variance.py`. Tests in `check_robustness.py` (all pass, as does `check_evaluation.py`).
- Spatial folds written once to `Model Analysis/data/spatial/spatial_folds.csv`. Null model spatial RMSE 132.2 (by fold 114-152); null model on the random split 132.6.

## 2026-11-25 RF and XGBoost scripts written (not yet run)
- `Model Analysis/models/train.py` (modes `main`, `seeds`, `spatial`) and `models/config.yaml` (tuning grids, seeds, fixed settings; the only file to edit for tuning). Decisions: squared-error loss for both; RF writes `pred_std` from the spread of its trees, XGBoost none; final models are refitted on train cells only (validation stays independent); spatial runs reuse the saved best settings with per-fold train-only z-score statistics.
- Written without running anything (user request): untested until the first run. Needs scikit-learn, xgboost and pyyaml installed.
- Revised 2026-11-25 (still not run): RF and XGBoost are now ensembles of one model per seed (5), prediction = member mean, `pred_std` = member spread (same definition as the U-Nets); `main` also writes the members as `<model>_s<seed>.csv`, so the separate `seeds` mode was removed. Loss: XGBoost pseudo-Huber (`huber_slope` 100 Mg/ha, base score set to the train mean), RF squared error because scikit-learn's forest has no Huber loss. Config comments updated.
- 2026-11-25: loss set to squared error for both RF and XGBoost (clean comparison; a pseudo-Huber XGBoost variant can be run later as a labelled extra). `xgboost` could not be installed: pip failed on an SSL certificate error, and with `--trusted-host` the download was refused (HTTP 403 from files.pythonhosted.org), so the network blocks it. RF can run without it.
- 2026-11-25: restructured the tree-model scripts (still not run): `models/rf.py` + `models/rf.yaml`, `models/xgb.py` + `models/xgb.yaml`, shared code in `models/train.py` (renamed from common.py) (data, tuning loop, ensemble, `main` and `spatial` modes). Replaces `train.py` and `config.yaml`. Run: `python models/rf.py main`, `python models/xgb.py main`, then `... spatial`.
- 2026-11-25: code review of `models/` (read-only, nothing run): no leakage, no API mismatches. Fixed: final models and the spatial runs now use the settings saved in `data/tuning/<model>_best.json`, not the current yaml. To mention in the write-up: the XGBoost tuning `val_rmse` is the minimum over boosting rounds on the validation cells (slightly optimistic, not a comparison number); the tree count tuned on the full train set is reused when spatial folds train on fewer cells.
- 2026-11-25: `models/common.py` renamed to `models/train.py` (rf.py and xgb.py import from it).

## 2026-11-25 - Fold ensemble for RF and XGBoost (all four models to follow)
- Decision: the 5 ensemble members differ by **train fold** as well as seed. The 8,846 train cells are cut once into 5 random folds (seed 42, `Model Analysis/data/cv/cv_folds.csv`, write-once). Member k is fitted without fold k (80% of train). Validation cells (tuning, early stopping) and test cells are not in the folds, so train and validation are not pooled. `gedi_split.csv` is unchanged.
- Code: `models/train.py` (`cut_folds`, `cv_folds`, `cv_size`, `ensemble(..., fold)` returning members and out-of-fold predictions, `final_params(..., k)`); `xgb.final` scales the tuned tree count by 1/0.8; `cv_folds: 5` in `rf.yaml` / `xgb.yaml` (must equal the number of seeds); `models/check_models.py` (synthetic checks, pass). Evaluation checks still pass.
- New output per model: `data/predictions/<model>_oof.csv` (each train cell predicted by the one member that did not see it). The mean prediction of train cells is not out-of-fold, so score models on val/test or the oof file.
- Spatial mode: each spatial fold's train-role cells are cut into 5 sub-folds (seed 42 + fold).
- Consequence: seed variance now = seed + training-subset variation. U-Nets must use the same fold file. `Project.md` section 4 updated.
- Nothing trained yet. Planner and code-reviewer used; review pending at time of writing.

### Update (same day): fold ensemble now pools train + validation
- Changed after the user's design: tuning still runs once (train cells -> validation cells, no CV inside tuning). Afterwards the pooled train + validation cells (85%) are cut into 5 random folds (`data/cv/cv_folds.csv`, write-once, test never included); member k is fitted once without fold k (68% of all cells) and scored on fold k. `<model>_oof.csv` = cross-validation predictions. XGBoost tree count scaled by member size / tuning size. `Project.md` section 4 updated; the test set is unchanged. Checks pass; nothing trained on real data yet; review of this revision pending.

### Update 2 (same day): tuning uses the fold split too
- Tuning now fits every grid combination on 4 of the 5 pooled folds (68%) and scores on the tuning fold (fold 0, 17%): the same split each member uses, so no tree-count scaling is needed (removed). `tuning_fold: 0` in both yaml files. The cross-validation score is reported on the 4 folds other than the tuning fold; the test cells stay the clean headline. The train/validation labels of `gedi_split.csv` now only define the pool (test is unchanged). Checks pass; nothing trained on real data yet.

### Update 3 (same day): two cuts, two phases
- Phase 1 (tuning, once, no ensemble): pool (train + validation, 85%) cut into 5 folds (`data/cv/tuning_folds.csv`, seed 42); fit on 4 folds, score on fold 0. Phase 2 (performance): the pool is shuffled again and cut into 5 NEW folds (`data/cv/cv_folds.csv`, seed 43); member k fitted once on 4 folds, scored on fold k; cross-validation score averaged over all pooled cells (no skipping of the tuning cells, user decision; slightly optimistic, stated). Test cells untouched. Checks pass; nothing trained on real data yet.

## 2026-11-26 - First real run: Random Forest and XGBoost
- Run order: fold files written first (`data/cv/tuning_folds.csv` seed 42, `cv_folds.csv` seed 43), then `rf.py main` and `xgb.py main` in parallel, then both `spatial` runs; scored with `evaluate.py`, `seed_variance.py`, `spatial.py evaluate`. A sandbox smoke test with tiny grids ran first and found no bugs (only a stale "validation RMSE" label, fixed).
- Tuning (fold 0 of the tuning cut): RF best 300 trees, min leaf 10, max_features 0.5 (95.61); XGBoost best depth 5, lr 0.03, min child weight 5 (95.96). All combinations within 0.6 (XGBoost) / 2.2 (RF) Mg/ha.
- Test cells (1,896): RF RMSE 94.5 [83.9, 106.1], R2 0.493, bias +1.5, slope 1.05; XGBoost 94.2 [83.3, 106.1], R2 0.496, bias +0.7, slope 1.03; null 132.6. Noise floor about 81 Mg/ha (R2 ceiling about 0.62). Paired XGBoost - RF RMSE -0.3 [-1.0, +0.4]; seed sd 0.1-0.2: no winner. Cross-validation RMSE 95.3 for both (consistent with test).
- Dense stands underestimated (400+ bin bias -165 vs -308 for the null model). Uncertainty: Spearman rho +0.27 (RF), +0.21 (XGBoost).
- Spatial hold-out (5 folds, 10 km blocks, 5 km buffer): RF and XGBoost RMSE 98.6, R2 0.438, null 132.2; same test cells random vs spatial model: +3% RMSE (upper bound on the random-split optimism). Both models beat the null in every fold (fold RMSE 87-119).
- Nothing committed to git this session (user instruction).

- 2026-11-26: compared the baseline evaluations with Dong et al. (2023, arXiv 2311.03067; forest-wide, scores not comparable) and noted ideas for better and more trustworthy predictions in [[Improvements]]. Nothing decided or built.

## 2026-11-27 - Review session: results, processing explained, git ignore rules
- **Results chart:** `Model Analysis/evaluation/plot_results.py` draws `baseline_results.png` from the saved results (run `python evaluation/plot_results.py` from `Model Analysis`). Reviewed once, then rewritten to fix the review findings; the rewrite has not had a second review. The five panels were explained: overall error, bias by biomass level, predicted vs observed (RF, XGBoost), member spread vs error.

![[baseline_results.png]]

- **Status:** RF and XGBoost baselines done (tied; weak on dense stands; uncertainty far too narrow). Next: U-Nets (open question: training hardware), then model comparison, uncertainty fix, map, carbon totals, independent checks, web app.
- **`.gitignore`:** data folders stay ignored except the small files needed to rerun models and evaluation (GEDI shot, cell and split tables; feature table and normalisation statistics; tuning, performance and spatial folds; tuning and results files). Raw and derived rasters and prediction files stay ignored. Checked with `git status` (24 new files, about 4 MB); nothing added or committed. `.gitignore` still lists itself.
- **Processing explained and written down** in [[Processing]]: each step from raw data to model inputs, in simple terms, with the responsible code.
- **Key clarifications** (also at the top of [[Context]]): GEDI height is not a model input; biomass labels are estimated from height with the equation; RF and XGBoost inputs are area-weighted averages of the 3 x 3 pixels; PALSAR resizing (bicubic) adds no real detail.
- **Context.md:** added "How the model works (read this first)" and corrected the outdated line that put labels on a single 10 m pixel.
- **Open:** back up or commit the fold files before moving to another machine; some older `Context.md` sections still describe the data-preparation stage; the code relies on Sentinel-1 having only descending passes over Sabah (no orbit filter).
- Up to this point no model, evaluation or data-processing code was changed and nothing was retrained.
- **Run times (added later the same day):** `models/train.py` now writes `data/results/timing_<model>_<mode>.json` (tuning, per-member fit and prediction seconds, machine details). Checks and a tiny-grid run on a throwaway copy pass; code-reviewed and findings fixed. The existing baselines have **no timing files yet**: they appear when the models are rerun.
- **Rerun to record times (2026-11-27):** `rf.py` and `xgb.py` (main, then spatial) run one at a time, then `evaluate.py` (null rf xgb; pairs rf:null, xgb:rf), `seed_variance.py` and `spatial.py evaluate`, as before. All folds, tuning logs, predictions and results match the 2026-11-26 outputs to within rounding (largest difference below 3e-13). 16-core CPU, `n_jobs` -1; one run each.

| Time (s) | Random Forest | XGBoost |
|---|---|---|
| Tuning (RF 30 settings, XGBoost 18) | 108.4 | 5.8 |
| Main: fit 5 members | 12.2 | 1.8 |
| Main: predict 12,638 cells, 5 members | 0.97 | 0.05 |
| Spatial: fit 25 members (5 folds) | 32.5 | 7.4 |
| Spatial: predict, all folds | 2.47 | 0.09 |
- **Sentinel-1 orbit check (2026-11-27):** catalogue query with the composite filters over Sabah 2019-2023: 1,031 scenes, all descending (Sentinel-1A; relative orbits 3: 281, 32: 300, 105: 450). Resolves the open item; no re-export needed.
- **U-Net stage started (2026-11-27):** decisions in [[UNet_decisions]]. Step 1: `Project.md` updated (plain encoder after Dong et al. instead of ResNet-34, custom UNet++ with deep supervision, training/tuning/tile settings, spatial design). Step 2: `rf` and `xgb` moved to `Model Analysis/models/rf/` and `models/xgb/` (run `python models/rf/rf.py main`); all checks pass and a tiny-grid run on a throwaway copy works. Real outputs not rerun.
- **Step 3, tiles (2026-11-27):** `Data Preparation/code/processing/tiles/` (`geometry.py`, `pack.py`, `check_tiles.py`). Package `Model Analysis/data/unet/package/`: 7,751 blocks (float32, 2.67 GB), 5,129 training and 5,429 prediction tiles; all 12,638 x 21 cell averages equal `cell_features.csv` (relative difference up to 4e-8); all blocks match a second read of the rasters; tables match their sources. New write-once `data/spatial/stop_folds.csv` (allowed in `.gitignore`). Code review: no errors in geometry, cutting or leakage; fixed weak `verify` (now checks every table and source hash, rejects 8 kinds of tampering) and made rebuilding safe (temporary folder first). Open: tile blending rule (N).
- **Steps 4-6, U-Net training code (2026-11-27):** `Model Analysis/models/`: `unet.yaml`, `unet_blocks/data/loss/train/run/collect/bundle.py`, `attunet/attunet.py`, `unetpp/unetpp.py`, `unet_kaggle.ipynb`, `check_unet.py`. Blending: weighted (sin^2). Checks pass (synthetic and real-package job setup). Code review: no leakage, indexing, loss or fold error; fixed package pollution by `__pycache__`, acceptance of stale results on resume, notebook silent restart and failure handling, unequal partial ensembles, and code-version mixing.
- **Laptop rehearsal (RTX 4050; trial settings, results not used):** 10 main jobs with 160 tiles, collection into a scratch folder (files valid), pause and resume across folders. Full epochs: attention U-Net 79 s (15 s of it stop-cell prediction), UNet++ 106 s (20 s); peak GPU memory 2.2 / 3.4 GB. At an assumed 100 epochs: about 140 GPU hours for all 68 runs at laptop speed (epochs unknown; Kaggle speed unmeasured).

## 2026-12-02 - Separate pictures per diagram
- Each diagram of `baseline_results.png` and `label_coverage.png` is now also its own picture in `figures/` (`results_*.png`, `label_map.png`, `label_cells_per_district.png`), made by `evaluation/plot_results.py` and `processing/gedi/label_coverage.py`.
- **Map fix:** the earlier label map was missing the outlines of 7 districts (including Tawau and Beluran): their simplified GAUL shapes are geometry collections without a boundary. Outlines are now drawn; the district table is unchanged.

## 2026-12-05 - Kaggle speed test; spatial check reduced to one network per fold
- **Speed test (Kaggle, 2 x Tesla T4, attention U-Net only, 2 trial epochs):** both jobs done, 40-42 s per epoch with two jobs side by side (laptop 79 s). Trial results are not used. UNet++ is on hold for now; the notebook has a `MODELS` setting.
- **Decision:** U-Net spatial check = one network per held-out fold (fold k from member k, seed k), 5 trainings per model instead of 25 (`Project.md` 5.2, [[UNet_decisions]] A).
- **Code:** new `models/spatial_check.py` (passes only those 5 jobs to the runner); notebook setting `ONE_PER_FOLD`; `unet_collect.py` reads this design by default and writes no `pred_std` (`--all-members` for 5 x 5); `unet_bundle.py` includes the new script. Training code unchanged (same fingerprint), so tuning and main runs can be continued from.
- **Checks:** `check_unet.py` passes; laptop trial (64 tiles, 1 epoch, results not used) ran the 5 jobs and wrote a valid file for all 12,638 cells.

## 2026-12-05 - Attention U-Net tuning and main run

**Done:** tuning (4 settings) and main run (5 members) on Kaggle (2 x T4); collected with `models/unet_collect.py` (tune, main); scored with `evaluation/evaluate.py` and `evaluation/seed_variance.py`.

- **Tuning:** best lr 0.001, lambda 0.5 (tuning-fold RMSE 92.62; lambda 0.2 gave 92.66). A separate earlier tuning run on the same code, data and seed ranked lambda 0.2 first (92.86 vs 93.06): GPU runs are not exactly repeatable and the two lambdas cannot be told apart. lr 0.001 was better both times.
- **Main:** all 5 members finished, 31-42 epochs.

| Test cells (1,896) | RMSE [95% CI] | R2 | bias | MAE |
|---|---|---|---|---|
| Null | 132.6 [121.3, 143.9] | 0.000 | +0.4 | 98.9 |
| Random Forest | 94.5 [83.9, 106.1] | 0.493 | +1.5 | 62.9 |
| XGBoost | 94.2 [83.3, 106.1] | 0.496 | +0.7 | 62.4 |
| Attention U-Net | 90.0 [79.3, 101.6] | 0.539 | -2.0 | 57.8 |

- Paired difference: U-Net vs RF -4.4 [-6.1, -2.8], vs XGB -4.2 [-5.6, -2.8] Mg/ha RMSE.
- Single members: 92.3 +/- 0.6 (RF and XGB 94.7); lower than both in every seed combination.
- Out-of-fold RMSE 92.9 (RF, XGB 95.3); optimistic for the U-Net because each member stopped on its fold.
- Uncertainty: Spearman rho 0.19 (RF 0.27, XGB 0.21); error does not rise in every bin.
- 400+ Mg/ha: bias -147, RMSE 208 (RF -165, 218): dense stands are still underestimated.
- Caveat: random split (72% of test cells within 100 m of a training cell). Whether the U-Net's lead holds in unseen areas is not yet known (spatial check).

## 2026-12-05 - Spatial check back to the full 5 x 5 design

Chosen after the main run and before any U-Net spatial result: all 5 members on all 5 spatial folds (25 runs per U-Net), as decided on 2026-11-27. This **replaces the one-network-per-fold change** noted earlier today; `spatial_check.py` and the related code changes were removed. Reasons: same ensemble size as RF and XGBoost, less seed noise, member spread in unseen areas, and the runs are cheaper than first estimated. The notebook keeps the `MODELS` setting.

## 2026-12-05 - U-Net names changed

`attunet` is now `attention_unet` and `unetpp` is now `nested_unet` (folders, files, model names, result files); the class `UNetPlusPlus` is now `NestedUNet`. The network code is otherwise unchanged and the re-collected attention U-Net results are identical. The run folders already downloaded from Kaggle were converted to the new names (the downloaded `runs.zip` files stay as they were); a spatial run made with the old names needs the same one-off conversion before it is collected. `--allow-partial` in `unet_collect.py` now ignores a U-Net that has no spatial runs. The training-code fingerprint changed, so runs made with the old code can only be resumed with the old code on Kaggle. Older log entries use the old names.

## 2026-12-05 - `models/` folder regrouped

`rf/` and `xgb/` are now in `models/baseline/`. The U-Net training code (`unet_*.py`, `unet.yaml`, `attention_unet/`, `nested_unet/`) is in `models/unets/`. Helpers stay in `models/`, renamed: `unet_kaggle.ipynb` -> `kaggle_run.ipynb`, `unet_bundle.py` -> `bundle_code.py`, `unet_collect.py` -> `collect_runs.py`, `check_unet.py` -> `check_unets.py`. The Kaggle bundle keeps the same layout as before (apart from the notebook name). No model, setting or result changed; the training-code fingerprint did. Older entries use the old paths.

## 2026-12-05 - Attention U-Net spatial check

All 25 runs (5 folds x 5 members) finished on Kaggle with the old code and names. Downloaded as a zip without weight files (the full zip could not be downloaded, so the spatial weights were not kept; the main-run weights are in `kaggle_main`). A copy of the run folders was converted to the new names (`data/unet/kaggle_spatial/runs`), collected with `collect_runs.py` and scored with `evaluation/spatial.py`.

| All 12,638 cells, spatial hold-out | RMSE [95% CI] | R2 | bias | MAE |
|---|---|---|---|---|
| Null | 132.2 [119.0, 146.2] | -0.010 | -0.7 | 99.1 |
| Random Forest | 98.6 [88.3, 110.9] | 0.438 | +0.8 | 66.8 |
| XGBoost | 98.6 [88.3, 110.7] | 0.438 | -0.0 | 66.6 |
| Attention U-Net | 96.3 [85.9, 108.1] | 0.464 | -5.7 | 62.8 |

- Paired difference: U-Net vs RF -2.3 [-3.4, -1.1], vs XGB -2.3 [-3.3, -1.4]. Lowest RMSE in all 5 folds; ranking unchanged.
- Same 1,896 test cells, random split -> spatial: U-Net 90.0 -> 95.0 (+5%), RF 94.5 -> 97.6 (+3%), XGB 94.2 -> 96.8 (+3%). The U-Net's lead shrinks in unseen areas (upper bound on optimism: spatial models also had fewer training cells).
- Single members (all cells): 98.1 +/- 0.5 [97.2, 98.7], only slightly below the RF/XGB 5-member ensembles (98.6); much of the spatial lead comes from averaging.
- Uncertainty in unseen areas: Spearman rho between pred_std and |error| 0.15 (RF 0.20, XGB 0.22).

## 2026-12-05 to 2026-12-06 - UNet++ (nested_unet) on Kaggle; PNG pictures and baseline biomass maps

### UNet++ on Kaggle
- **Speed test passed** (2026-12-05): 2 jobs x 2 epochs, about 67-69 s per epoch (attention U-Net about 41 s, so about 1.65 times), prediction 11.7 s, exit 0. Estimates: tuning 1-1.5 h, main about 2 h, spatial about 3.5 h.
- **Tuning done** (code `af9d00130175`, data package `5dd1d058`, 4 jobs, none failed, all matched the current code). Stop RMSE on the tuning fold: lr 0.0003 / lambda 0.2 **93.36**, lr 0.001 / lambda 0.5 93.37, lr 0.001 / lambda 0.2 93.57, lr 0.0003 / lambda 0.5 93.71. The rule picks **lr 0.0003, lambda 0.2**; it is practically a tie (spread 0.35), so state in the dissertation that UNet++ was not sensitive to these two settings. The attention U-Net chose lr 0.001, lambda 0.5 (allowed: each U-Net takes its own best setting). Each run stopped 20 epochs after its best epoch (best epoch 8-9 of 28-29). Output in `Model Analysis/data/unet/kaggle_tune/` (the four `nested_unet_tune_*` folders; the attention ones are in `kaggle_tune/runs/`). Upload zip for the main stage made at `data/unet/kaggle_nested_tune/runs.zip` (only the 4 UNet++ folders).
- **Main run finished on Kaggle** (5 members, exit 0, 24-32 epochs each, about 66-72 s per epoch). Stop RMSE per member 94.24, 96.82, 88.74, 95.37, 90.99 (each member has its own stopping fold, so this is not a ranking). **The output was not obtained:** the download in `data/unet/kaggle_nested_main/` holds only the 4 tuning folders copied in at the start, not `nested_unet_main_m0..m4`. The run was probably started by hand, so the files exist only inside the live session, if it is still open. Not collected, not evaluated. Open: check `/kaggle/working/runs` in the session; if the files are gone, rerun main (about 1.5 h) with Save Version > Save & Run All.
- Spatial stage (5 x 5) not started; it needs the main output as its earlier output.

### Pictures and baseline biomass maps (new folder `Model Analysis/mapping/`)
- User asked for PNGs of the satellite imagery and the mangrove mask, and for a prediction map from the baseline models. Plan checked by the planner agent; code checked by the code-reviewer agent (no blocking bugs; its warnings on picture sharpness, colour limits and memory were fixed).
- `mapping/predict_baselines.py`: the fitted RF and XGBoost models were not saved, so the 5 members of each are refitted with the saved settings (`data/tuning/*_best.json`) and the saved folds (`data/cv/cv_folds.csv`). Gate before mapping: every member reproduces its saved cell predictions (largest difference 2e-13 Mg/ha for RF, 3e-5 for XGBoost), and the pixel reader reproduces `cell_features.csv` on all 10,742 pool cells. Each mangrove pixel (full mask, 26,795,143 pixels) gets its own 21 channels (not the 3 x 3 weighted mean used in training), normalised with the train-only statistics, missing = training mean. 10.8 minutes in total (RF predicted in 362 s, XGBoost 73 s).
- Output `Model Analysis/data/maps/` (git-ignored): `rf_agb.tif`, `rf_std.tif`, `xgb_agb.tif`, `xgb_std.tif` (float32, nodata -9999, the mask grid, mean and standard deviation over the 5 members) and `baseline_maps.json`. Every raster has valid values on exactly the 26,795,143 mask pixels and nowhere else.
- Values (Mg/ha): RF mean 222.5, range 91-638, mean spread 6.3; XGBoost mean 222.0, range 61-798, mean spread 9.3; no negative values (so nothing was clipped). Mean absolute difference RF vs XGBoost per pixel 9.5. 288,396 pixels (1.1%) have no PALSAR (HH, HV, HVHH_db) and were filled with the training mean; no other channel has missing pixels.
- Pixel versus cell check (pool cells, each predicted by the member that did not see it): RMSE 95.31 -> 94.58 (XGBoost) and 95.31 -> 95.05 (RF) when single pixels are predicted and averaged with the cell weights; mean absolute change 7.6 and 5.8 Mg/ha. Predicting single pixels with models trained on 3 x 3 averages therefore shifts predictions a little but does not worsen the error. These maps are not an accuracy check (many pixels were seen in training) and not the final map; uncertainty only shows how much the 5 members agree.
- `mapping/plot_maps.py inputs | predictions` writes 24 PNGs to `figures/maps/`: mask (Sabah overview and close-ups A, B, C), Sentinel-2 true colour 2019-2023 (with the 200 m buffer), and RF and XGBoost biomass and uncertainty. Overviews use 200 m blocks (narrow fringes look wider); close-ups are 20 x 20 km at 10 m (the three squares with the most mangrove, at least 60 km apart). Biomass uses one shared colour scale for both models (2nd-98th percentile of the 10 m values, about 125-465 Mg/ha), uncertainty another. Title only, no subtitles. The district outlines needed the GeometryCollection districts (Tawau, Beluran, Pitas, Papar, Putatan, Kota Kinabalu, Kuala Penyu) to be drawn too; fixed in `plot_maps.py`.
- A first attempt to draw all pictures was stopped by the system because the laptop ran low on memory; it was rerun with smaller strips (500 rows) and finished.

## 2026-12-07 - UNet++ main run collected and evaluated; GEDI label pictures

### UNet++ main run (output obtained)
- The earlier "no output" was the by-hand session. The run was repeated with Save Version > Save & Run All (exit 0, 5 of 5 done, 24-32 epochs, about 64 s per epoch, 85 min in total) and its output downloaded to `Model Analysis/data/unet/kaggle_nested_main/` (`runs/` and `runs.zip`, 165 MB): the 5 main members (`best.pt`, `pred.csv`, `history.csv`, `done.json`) plus the 4 tuning folders. All runs have code `af9d00130175`, data package `5dd1d058`, lr 0.0003, lambda 0.2.
- Collected on the laptop (`collect_runs.py --stage tune`, then `--stage main`, `--models nested_unet`): `data/tuning/nested_unet_best.json` and `_tuning.csv`; `data/predictions/nested_unet.csv`, `_oof.csv`, `_s0..s4.csv`; `data/results/timing_nested_unet_main.json`. Cross-validation RMSE 93.3 (optimistic, as stated in Project.md).
- Evaluated with `evaluate.py` on all five models and the pairs stated in advance (each U-Net against RF, XGBoost, null and the other U-Net), then `seed_variance.py`. The files in `data/results/` were overwritten and now include UNet++.

### Test results (1,896 test cells, 284 blocks, 5-member ensembles)
| Model | R2 | RMSE [95% CI] | rel. RMSE | bias | MAE |
|---|---|---|---|---|---|
| Null | 0.000 | 132.6 [121.3, 143.9] | 59.5% | +0.4 | 98.9 |
| Random Forest | 0.493 | 94.5 [83.9, 106.1] | 42.4% | +1.5 | 62.9 |
| XGBoost | 0.496 | 94.2 [83.3, 106.1] | 42.3% | +0.7 | 62.4 |
| Attention U-Net | 0.539 | 90.0 [79.3, 101.6] | 40.4% | -2.0 | 57.8 |
| UNet++ | 0.524 | 91.5 [80.4, 103.5] | 41.1% | -4.5 | 58.1 |

- Paired differences (same blocks, RMSE, negative favours A): UNet++ vs null -41.1 [-50.6, -32.6]; vs RF -2.9 [-4.6, -1.5]; vs XGBoost -2.7 [-4.1, -1.4]; vs attention U-Net **+1.5 [+0.6, +2.3]** (attention lower in 100% of resamples). Attention U-Net vs RF -4.4 [-6.1, -2.8], vs XGBoost -4.2 [-5.6, -2.8].
- Seed variance (single members, test RMSE, mean +/- sd over 5 seeds): RF 94.7 +/- 0.2, XGBoost 94.7 +/- 0.1, attention U-Net 92.3 +/- 0.6 [91.5, 93.2], UNet++ 93.6 +/- 1.7 [92.3, 96.5]. Attention U-Net beats RF and XGBoost by about 5 seed sd, same order in every seed combination: a real difference. UNet++ vs RF/XGBoost is about 0.9 sd and UNet++ vs attention U-Net about 1.0 sd with the order changing: **no winner can be named among UNet++, RF and XGBoost, or between the two U-Nets**, although the ensemble comparison above favours the attention U-Net. UNet++ is the noisiest model; averaging helps it most (single member 93.6, ensemble 91.5).
- By observed range: both U-Nets underpredict dense stands (>400 Mg/ha: bias about -150 against -308 for the null model); errors of the four models are similar in every range. UNet++ bias -2.0% of the mean (largest of the four); calibration slope 1.00.
- Uncertainty (Spearman rho of ensemble spread vs |error|): RF +0.27, UNet++ +0.22, XGBoost +0.21, attention U-Net +0.19; error rises in every spread bin for RF and UNet++.
- Averaged over 100 m (1 ha) squares (93 squares, small sample): RMSE UNet++ 72.9, attention 72.5, RF 78.8, XGBoost 78.1.
- Label-noise floor: best achievable RMSE about 81 (R2 ceiling about 0.62). Random-split caveat unchanged: 72% of test cells have a training cell within 100 m.

### Spatial stage for UNet++ (next, on Kaggle)
- Attach only `mangrove-data`, `mangrove-code` and a new dataset from `kaggle_nested_main/runs.zip` (e.g. `mangrove-nested-main`). Settings: `STAGE="spatial"`, `SPEED_TEST=False`, `MODELS=["nested_unet"]`, `RESUME=True`, `HOURS=11.0`; Save Version > Save & Run All. Expect "brought 9 job folders" and "25 jobs", about 3-3.5 h; keep about 5 h of quota. Do not change `unet.yaml` or the code dataset.
- Kaggle note: a by-hand session keeps its files only while it is alive and cannot be downloaded while running; Save & Run All runs on the server regardless of the browser and keeps its output at the end. The status and log of a running version are under Save Version > Versions, not in the editor.

### GEDI label pictures
- `mapping/plot_maps.py labels` draws the 12,638 GEDI label cells (from `gedi_cells.csv`, mean biomass of each cell) over Sabah and the close-ups A, B and C (2,224, 1,575 and 261 cells), on the grey mask with the same colour scale as the biomass maps: `figures/maps/labels_sabah.png`, `labels_area_A/B/C.png`. Markers are larger than the 25 m cells so that they can be seen.
- Why the labels look sparse: GEDI measures along widely spaced tracks of about 25 m spots; strict filters (quality, degrade, sensitivity 0.98-1, power beams, night, inner mask 30 m, height cap); funnel 18,336 valid shots -> 12,800 shots / 12,638 cells. The cells cover roughly 0.3% of the mangrove area (hand estimate, 12,638 x 625 m2 against about 268,000 ha). The satellite inputs fill the gaps.

## 2026-12-07 (later) - UNet++ spatial check (5 folds x 5 members)

- Kaggle run (Save & Run All, exit 0): 25 jobs, 25 done, 0 failed, "brought 9 job folders", code `af9d00130175`, data package `5dd1d058`; about 33 s per epoch (half the main run: fewer training cells per fold), 21-29 epochs per member. Early stopping on whole-block sub-folds, so the stop RMSEs (72-132) differ a lot between members and are not scores.
- The spatial `runs.zip` was too large to download (the weights are 35 MB each). A cell in the live session copied the 25 folders without the `*.pt` files into a small zip (done.json and pred.csv are all `collect_runs.py` reads). Weights for the maps come from the main run. Folders in `Model Analysis/data/unet/kaggle_nested_spatial/`.
- Collected: `collect_runs.py --stage spatial --models nested_unet` -> `data/predictions_spatial/nested_unet.csv` (5 members in each of the 5 folds); timing in `data/results/timing_nested_unet_spatial.json`. Evaluated with `spatial.py evaluate` on all five models and the pairs stated in advance (files `data/results/results_spatial_*.csv` and `spatial_settings.json` overwritten).

### Results (12,638 cells, each predicted by models trained at least 5 km away; 146 blocks)
| Model | R2 | RMSE [95% CI] | bias | MAE |
|---|---|---|---|---|
| Null | -0.010 | 132.2 [119.0, 146.2] | -0.7 | 99.1 |
| Random Forest | 0.438 | 98.6 [88.3, 110.9] | +0.8 | 66.8 |
| XGBoost | 0.438 | 98.6 [88.3, 110.7] | -0.0 | 66.6 |
| Attention U-Net | 0.464 | 96.3 [85.9, 108.1] | -5.7 | 62.8 |
| UNet++ | 0.459 | 96.7 [86.2, 109.0] | -7.7 | 62.6 |

- Paired differences (RMSE): UNet++ vs null -35.4 [-42.6, -28.7]; vs RF -1.8 [-2.9, -0.8]; vs XGBoost -1.9 [-2.9, -0.9]; vs attention U-Net +0.5 [-0.2, +1.0] (no difference). Attention U-Net vs RF -2.3 [-3.4, -1.1], vs XGBoost -2.3 [-3.3, -1.4].
- RMSE by fold (UNet++ / attention): 117/116, 94/95, 86/86, 98/97, 85/85. Neither wins every fold.
- Same 1,896 test cells, random split -> spatial: UNet++ 91.5 -> 95.3 (+4%), attention U-Net 90.0 -> 95.0 (+5%), RF +3%, XGBoost +3%. Ranking identical under spatial hold-out. Upper bound on the optimism of the random split (spatial models also had fewer training cells).
- UNet++ underestimates more in unseen areas: bias -7.7 Mg/ha (-3.4% of the mean) against -5.7 for the attention U-Net.

### Seed spread in the spatial check (single members over all cells; own calculation, not a script)
- Attention U-Net members 98.7, 97.2, 98.2, 98.3, 98.3: 98.1 +/- 0.5 (reproduces the earlier figure). UNet++ members 97.8, 98.2, 100.0, 98.6, 99.4: **98.8 +/- 0.9**. Ensembles: 96.3 and 96.7.
- UNet++ minus attention per member: -0.8, +1.0, +1.9, +0.4, +1.1 (mean +0.7): the order changes with the seed, the gap is within one member sd. **The two U-Nets cannot be separated in the spatial check**; both beat RF/XGBoost as ensembles by about 2, but a single UNet++ member (98.8) is no better than the RF/XGBoost ensembles (98.6).
- Conclusion for RQ1 so far: both U-Nets are better than RF and XGBoost, in the random split (attention U-Net by about 5 seed sd, UNet++ within seed noise) and in the spatial check (about 2 RMSE). Neither U-Net can be named the winner; the attention U-Net has the slightly lower ensemble RMSE in both checks. The gain from the U-Nets over RF/XGBoost is small (about 2-4% RMSE) against the label noise floor (about 81).

## 2026-12-07 (evening) - U-Net analysis figures

- Redrew the results figures with all five models: `python evaluation/plot_results.py` -> `baseline_results.png` and `figures/results_*.png` (overall error random and spatial, error by biomass, predicted vs observed for each model including `_attention_unet` and `_nested_unet`, member spread vs error).
- New script `Model Analysis/evaluation/plot_unets.py` (reads existing result, prediction, tuning and run files; refits nothing; code-reviewer checked it, no critical problems, three warnings fixed: histogram and hexbin ranges, a note that the bar axes start at 88/89). Writes `unets_overview.png` and 8 single pictures to `figures/unets/`:
  - `unets_training_curves.png`: stop RMSE per epoch of the 5 main members of each U-Net (UNet++ best epochs 4-12 of 24-32).
  - `unets_tuning.png`: the 4 tuning settings of each U-Net (attention 92.62-93.46, UNet++ 93.36-93.71; chosen settings outlined).
  - `unets_seed_spread.png`: single members, member mean and ensemble RMSE (random split: RF, XGBoost, both U-Nets; spatial hold-out: both U-Nets; the spatial single-member values are computed in the script from the 25 spatial pred.csv files each).
  - `unets_paired_differences.png`: paired RMSE differences with 95% block-bootstrap intervals for UNet++ vs attention U-Net, RF and XGBoost, and attention U-Net vs RF and XGBoost, random split and spatial hold-out.
  - `unets_spatial_by_fold.png`, `unets_random_to_spatial.png`, `unets_calibration.png` (10 equal-count bins of predicted biomass; all four models close to the 1:1 line, 116-434 Mg/ha), `unets_agreement.png`.
- Agreement of the two U-Nets on the 1,896 test cells: correlation of predictions 0.990, UNet++ lower by 2.5 Mg/ha on average (its bias is -4.5 vs -2.0); UNet++ is closer to the label in 49% of cells, so the two models make almost the same predictions. Why UNet++ has the slightly higher RMSE (+1.5) was not investigated.
- Existing checks rerun: `check_evaluation.py` and `check_robustness.py` pass. Evaluation results (random split and spatial) are in the entries above.

## 2026-12-07 (night) - U-Net wall-to-wall maps

- New `Model Analysis/mapping/predict_unets.py` (planner checked the design, code-reviewer found no logic error; its robustness points were added: gate must have passed with the same weights before `--run`, resume only with the same weights, code and package, channel-order assert, final pixel-count check). The existing U-Net predictor only works on the tiles packaged around labelled cells, so the new script reads the 21 channels from the source rasters (same reader as the baselines), cuts the grid into 1024 x 1024 core blocks, predicts every 128 x 128 tile (stride 64, from the grid corner, as in training) that overlaps mangrove, blends overlaps with the sin^2 weights of `geometry.blend_weights()`, and takes the mean and standard deviation (ddof 0) over the 5 main-run members of each U-Net. Inputs normalised with the train-only `norm_stats.json`, missing = 0, output x `bins['main']` std + mean, fp16 as in training. Negative predictions are not clipped.
- **Gate** (`--gate`, limits fixed before the first run: largest difference < 1 Mg/ha, mean < 0.1): 9 blocks (grid start, grid end, cells whose windows cross a core border, the densest), 11,480 cell-member pairs per U-Net, train and validation cells only. Rebuilding each member's cell prediction from the pixel map reproduced its saved `pred.csv` (made on Kaggle): attention U-Net largest difference 0.097, mean 0.005; UNet++ 0.131 and 0.009 Mg/ha; fp32 differs from fp16 by up to 0.3. Tiles chosen by the mask versus all tiles (the path of the real run) differ by at most 0.44 Mg/ha at mangrove pixels, the size of the fp16 noise.
- **Run** (2026-12-07): 237 blocks with mangrove, 20,597 tiles, 20 min on the laptop GPU (RTX 4050, 0.03 s per tile for both U-Nets with 5 members each). Output in `data/maps/` (git-ignored): `attention_unet_agb.tif`, `attention_unet_std.tif`, `nested_unet_agb.tif`, `nested_unet_std.tif` (float32, nodata -9999, mask grid) and `unet_maps.json` (counts, summary, weight hashes), `unet_gate.json`. Valid pixels in every raster: 26,795,143, exactly the full mask.
- **Values (Mg/ha):** mean biomass attention U-Net 216.1, UNet++ 215.0 (RF 222.5, XGBoost 222.0); median 190 and 188; 99th percentile 538 and 532; mean spread 20.7 and 25.0 (baselines 6.3 and 9.3: the U-Net members disagree more).
- **Outliers (open, for the final-map step):** a few pixels have wild values because their inputs are far outside the training range (for example Sentinel-1 VH of -7.1 dB, z-scores -8.9 on VV/VH, or HV/HH -10.4 dB) and the networks extrapolate. Attention U-Net: 36 pixels above 910 (the label cap), 15 above 1,200, maximum 1,738. UNet++: 71 above 910, 48 above 1,200, 215 below 0 (130 below -100), range -5,819 to 11,131. All lie in about two 1 km spots (rows about 16,823-16,830 / cols 30,728-30,743, and rows about 5,400 / cols 17,000-17,023). They are less than 0.001% of the pixels and do not move the mean, but a state-wide total and the std maps (maximum 19,035) need them handled (clip to the label range, or mask extreme inputs); to be decided when the final map is chosen, with a proposal first. RF and XGBoost cannot extrapolate and show none.
- **Pictures:** `python mapping/plot_maps.py predictions` and `labels` redrawn: 16 new PNGs in `figures/maps/` (`attention_unet_` and `nested_unet_` x agb and std x sabah, area_A, area_B, area_C). All four models now share one colour scale per quantity (2nd-98th percentile of the 10 m values of all four maps), so the RF and XGBoost pictures and the label pictures were redrawn with the new limits. No tile or block seams are visible in the close-ups.
- **Outlier effect measured (no model re-run):** pixels outside the label range 49.6-909.5 Mg/ha: attention U-Net 106, UNet++ 427 (RF, XGBoost 0). Clipping them would change the state-wide mean biomass by 0.0002% and 0.0004%, so totals are not affected. Uncertainty (std over the 5 members, Mg/ha): attention U-Net mean 20.7, median 17.0, 99.9th percentile 112; UNet++ 25.0, 20.9 and 144 (RF 6.3 / 5.6 / 25.5; XGBoost 9.3 / 7.5 / 49). Pixels with std above 200: 1,700 (attention, 0.006%) and 7,749 (UNet++, 0.03%); above 500: 90 and 511. These few pixels do not move the mean spread noticeably, and the colour scales of the pictures use percentiles, so the pictures are unaffected. No fix is applied to these maps; options in [[Improvements]] (section C).
