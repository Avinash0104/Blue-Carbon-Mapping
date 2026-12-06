"""Wall-to-wall biomass maps of the two baseline models (Random Forest, XGBoost) on the 10 m grid, inside the full mangrove mask.

    python mapping/predict_baselines.py            (from the Model Analysis folder; about an hour or less, mostly Random Forest)

The fitted models are not saved, so each of the 5 members is refitted with the saved settings (data/tuning/<model>_best.json)
and the saved folds (data/cv/cv_folds.csv). Before anything is mapped, every member must reproduce its saved cell
predictions (data/predictions/<model>_s<seed>.csv). Nothing under data/predictions or data/tuning is written.

Each 10 m pixel gets its own 21 channels (the models were trained on the weighted mean of a cell's 3 x 3 pixels), normalised
with the train-only statistics; missing values = training mean (normalise.py). Negative predictions are not clipped.

Writes to data/maps/:
    <model>_agb.tif     mean of the 5 members (Mg/ha)          float32, nodata -9999, same grid as the mask
    <model>_std.tif     standard deviation over the members    (= uncertainty)
    baseline_maps.json  counts, value summary and the pixel-versus-cell comparison
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                              # "Model Analysis"
sys.path[:0] = [str(ROOT / "models"), str(ROOT / "models" / "baseline" / "rf"), str(ROOT / "models" / "baseline" / "xgb")]
import train as T                                                # noqa: E402
from rf import SPEC as RF                                        # noqa: E402
from xgb import SPEC as XGB                                      # noqa: E402

sys.path.insert(0, str(T.DATA_PREP / "code" / "processing" / "gedi"))
import build_cell_features as F                                  # noqa: E402  (Data Preparation)
import cells                                                     # noqa: E402
from channels import CHANNELS, SOURCES                           # noqa: E402
from normalise import normalise                                  # noqa: E402

MASK = T.DATA_PREP / "data" / "raw" / "mask" / "sabah_mangrove_mask.tif"
OUT = ROOT / "data" / "maps"
TILE = 2048                  # processing window (a multiple of the 512 output block)
BATCH = 500_000              # pixels per predict call
NODATA = -9999.0
SPECS = [XGB, RF]
YAMLS = {s.name: s.config for s in SPECS}


def source_files(src):
    files = sorted(T.DATA_PREP.glob(src["pattern"]))
    assert files, f"no files for source '{src['name']}' ({src['pattern']})"
    return files


def read_pixels(r0, c0, rows, cols, grid):
    """(n, 21) channel values in physical units (NaN = missing) of the pixels (r0 + rows, c0 + cols) of the mask grid."""
    out = np.full((len(rows), len(CHANNELS)), np.nan)
    rr, cc = r0 + rows, c0 + cols
    for src in SOURCES:
        covered = np.zeros(len(rows), bool)
        use = [(i + 1, *src["use"][b]) for i, b in enumerate(src["file_bands"]) if b in src["use"]]
        for f in source_files(src):
            with rasterio.open(f) as ds:
                assert ds.res == grid.res and ds.crs == grid.crs, f"{f.name}: not on the mask grid"
                ro = (grid.transform.f - ds.transform.f) / grid.res[1]
                co = (ds.transform.c - grid.transform.c) / grid.res[0]
                assert ro == round(ro) and co == round(co), f"{f.name}: not aligned with the mask grid"
                assert ds.count == len(src["file_bands"]), f"{f.name}: unexpected number of bands"
                ro, co = int(ro), int(co)
                hit = np.flatnonzero((rr >= ro) & (rr < ro + ds.height) & (cc >= co) & (cc < co + ds.width))
                if not len(hit):
                    continue
                assert not covered[hit].any(), f"pieces of '{src['name']}' overlap"
                covered[hit] = True
                lr, lc = rr[hit] - ro, cc[hit] - co
                a, b = lr.min(), lc.min()
                win = Window(b, a, lc.max() - b + 1, lr.max() - a + 1)
                for band, name, divisor in use:                  # one band at a time keeps the memory small
                    v = ds.read(band, window=win)[lr - a, lc - b].astype("float64")
                    v[v == src["nodata"]] = np.nan
                    out[hit, CHANNELS.index(name)] = v / divisor
        assert covered.all(), f"source '{src['name']}': some pixels are not covered by any file"
    return out


def fit_members(spec, df, Xn, y, folds):
    """The 5 members, refitted as in train.run_main, each checked against its saved predictions."""
    import yaml
    cfg = yaml.safe_load(YAMLS[spec.name].read_text())
    seeds = [int(s) for s in cfg["seeds"]]
    params = T.final_params(spec, T.load_best(spec))
    members = []
    for k, s in enumerate(seeds):
        keep = (folds >= 0) & (folds != k)
        m = spec.build(params, s, y[keep])
        m.fit(Xn[keep], y[keep])
        saved = pd.read_csv(ROOT / "data" / "predictions" / f"{spec.name}_s{s}.csv")
        saved = df[["cell_row", "cell_col"]].merge(saved, on=["cell_row", "cell_col"], how="left", validate="1:1")
        diff = np.abs(m.predict(Xn) - saved["pred"].to_numpy()).max()
        assert diff < 0.01, f"{spec.name} member {k} does not reproduce its saved predictions (largest difference {diff})"
        print(f"{spec.name}: member {k} refitted, matches the saved predictions (largest difference {diff:.2g} Mg/ha)", flush=True)
        members.append(m)
    return members


def predict(members, X):
    """(mean, standard deviation) over the members, in batches."""
    mean, std = np.empty(len(X), "float32"), np.empty(len(X), "float32")
    for a in range(0, len(X), BATCH):
        p = np.vstack([m.predict(X[a:a + BATCH]) for m in members])
        mean[a:a + BATCH], std[a:a + BATCH] = p.mean(axis=0), p.std(axis=0)
    return mean, std


def pixel_versus_cell(models, df, folds, grid):
    """How much does predicting single pixels differ from predicting a cell's averaged features? On the pooled train +
    validation cells, each by the member that did not see it. Also checks read_pixels against the cell feature reader."""
    pool = np.flatnonzero(folds >= 0)
    cell_idx = df.loc[pool, ["cell_row", "cell_col"]].reset_index(drop=True)
    win = [cells.window(i, j) for i, j in zip(cell_idx.cell_row, cell_idx.cell_col)]
    r = np.concatenate([w[0] + np.repeat(np.arange(3), 3) for w in win])
    c = np.concatenate([w[1] + np.tile(np.arange(3), 3) for w in win])
    weights = np.vstack([w[2].ravel() for w in win])
    values = np.full((len(r), len(CHANNELS)), np.nan)
    order = np.argsort(r // TILE * 100_000 + c // TILE, kind="stable")
    key = (r // TILE * 100_000 + c // TILE)[order]
    for part in np.split(order, np.flatnonzero(np.diff(key)) + 1):
        values[part] = read_pixels(0, 0, r[part], c[part], grid)
    blocks = values.reshape(len(pool), 3, 3, len(CHANNELS)).transpose(0, 3, 1, 2)
    again = np.array([F.window_mean(blocks[i], win[i][2]) for i in range(len(pool))])
    table = df.loc[pool, CHANNELS].to_numpy(float)
    assert np.allclose(again, table, rtol=1e-6, atol=1e-6, equal_nan=True), "the pixel reader disagrees with cell_features.csv"
    print(f"pixel reader reproduces cell_features.csv on {len(pool):,} cells", flush=True)

    Xp = normalise(pd.DataFrame(values, columns=CHANNELS), T.STATS).to_numpy()
    Xc = normalise(df, T.STATS).to_numpy()[pool]
    y = df[T.TARGET].to_numpy(float)[pool]
    out = {}
    for name, members in models.items():
        from_cell, from_pixels = np.empty(len(pool)), np.empty(len(pool))
        for k, m in enumerate(members):
            s = folds[pool] == k
            from_cell[s] = m.predict(Xc[s])
            from_pixels[s] = (m.predict(Xp[np.repeat(s, 9)]).reshape(-1, 9) * weights[s]).sum(axis=1)
        rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
        out[name] = {"cells": len(pool), "rmse_from_cell_features": rmse(from_cell), "rmse_from_pixel_predictions": rmse(from_pixels),
                     "mean_from_cell_features": float(from_cell.mean()), "mean_from_pixel_predictions": float(from_pixels.mean()),
                     "mean_absolute_difference": float(np.abs(from_cell - from_pixels).mean()), "mean_label": float(y.mean())}
        print(f"{name}: pixel-versus-cell {json.dumps(out[name])}", flush=True)
    return out


def main():
    assert T.CV_FILE.exists(), f"{T.CV_FILE} not found: run the baselines first"
    df, X = T.load_table()
    Xn, y = X.to_numpy(), df[T.TARGET].to_numpy(float)
    folds = T.cv_folds(df, 5)
    models = {s.name: fit_members(s, df, Xn, y, folds) for s in SPECS}

    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(MASK) as mask:
        record = {"pixel_versus_cell": pixel_versus_cell(models, df, folds, mask)}
        profile = dict(driver="GTiff", width=mask.width, height=mask.height, count=1, dtype="float32", crs=mask.crs,
                       transform=mask.transform, nodata=NODATA, tiled=True, blockxsize=512, blockysize=512,
                       compress="deflate", predictor=3)
        names = [f"{m}_{kind}" for m in models for kind in ("agb", "std")]
        files = {n: rasterio.open(OUT / f"{n}.part.tif", "w", **profile) for n in names}
        todo = [Window(c, r, min(TILE, mask.width - c), min(TILE, mask.height - r))
                for r in range(0, mask.height, TILE) for c in range(0, mask.width, TILE)]
        n_done, missing = 0, np.zeros(len(CHANNELS), np.int64)
        summary = {n: {"sum": 0.0, "min": np.inf, "max": -np.inf, "negative": 0} for n in names}
        seconds = {m: 0.0 for m in models}
        t0 = time.perf_counter()
        for i, w in enumerate(todo, 1):
            inside = mask.read(1, window=w) == 1
            if not inside.any():
                continue
            rows, cols = np.nonzero(inside)
            values = read_pixels(w.row_off, w.col_off, rows, cols, mask)
            missing += np.isnan(values).sum(axis=0)
            Xp = normalise(pd.DataFrame(values, columns=CHANNELS, copy=False), T.STATS).to_numpy("float32")
            del values
            for name, members in models.items():
                t = time.perf_counter()
                mean, std = predict(members, Xp)
                seconds[name] += time.perf_counter() - t
                for kind, v in (("agb", mean), ("std", std)):
                    n = f"{name}_{kind}"
                    assert np.isfinite(v).all(), f"{n}: non-finite predictions"
                    block = np.full(inside.shape, NODATA, "float32")
                    block[rows, cols] = v
                    files[n].write(block, 1, window=w)
                    s = summary[n]
                    s["sum"] += float(v.sum(dtype="float64"))
                    s["min"], s["max"] = min(s["min"], float(v.min())), max(s["max"], float(v.max()))
                    s["negative"] += int((v < 0).sum())
            n_done += len(rows)
            print(f"window {i}/{len(todo)}: {n_done:,} mangrove pixels done, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        for f in files.values():
            f.close()
    for n in names:
        (OUT / f"{n}.part.tif").replace(OUT / f"{n}.tif")
        summary[n]["mean"] = summary[n].pop("sum") / n_done
    record.update({"mangrove_pixels": n_done, "missing_pixels_per_channel": dict(zip(CHANNELS, map(int, missing))),
                   "summary": summary, "predict_s": seconds, "total_min": (time.perf_counter() - t0) / 60, "versions": T.versions(),
                   "params": {s.name: T.final_params(s, T.load_best(s)) for s in SPECS}})
    (OUT / "baseline_maps.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({k: record[k] for k in ("mangrove_pixels", "summary", "total_min")}, indent=1))


if __name__ == "__main__":
    main()
