"""Cut the U-Net tiles and build the upload package (Project.md 3, 4). Runs on the laptop; training runs on Kaggle.

    python code/processing/tiles/pack.py            (from the Data Preparation folder)  cut, package, verify
    python code/processing/tiles/pack.py verify     check an existing package again
    python code/processing/tiles/pack.py verify --full     the same, comparing EVERY block with the rasters (before upload)

Writes Model Analysis/data/unet/package/:
    blocks.npy      (n, 21, 64, 64) float32, physical units, NaN = missing; channel order = channels.CHANNELS
    blocks.csv      block_row, block_col of each entry of blocks.npy (bookkeeping, never a model input)
    cells.csv       main and tuning runs: cell keys, split set, window position, cv_fold, tuning_fold (-1 = test),
                    agb_main EMPTY for test cells (their labels are not in this file)
    spatial.csv     spatial runs only: all labels, spatial fold, role_f, stop_f (early-stopping sub-fold of the train cells)
    norm_stats.json, norm_stats_fold0..4.json     input statistics (train cells only; per spatial fold its own)
    bins.json       biomass mean, standard deviation and 6 inner class edges (train cells only; per spatial fold its own)
    code/           copies of cells.py, channels.py, normalise.py, geometry.py
    manifest.json   sha256 of every packaged file and of the source files

It only READS the split and the fold files. The one file it creates outside the package is
Model Analysis/data/spatial/stop_folds.csv (write-once): in each spatial fold the train cells are dealt into 5
early-stopping sub-folds of whole 10 km blocks.

Pixels are not normalised here: each spatial fold needs its own statistics, so the loader normalises
(normalise.py rule: z-score, missing = 0).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

HERE = Path(__file__).resolve().parent
DATA_PREP = HERE.parents[2]
ANALYSIS = DATA_PREP.parent / "Model Analysis"
CODE = DATA_PREP / "code" / "processing"
sys.path[:0] = [str(HERE), str(CODE / "features"), str(CODE / "gedi"), str(ANALYSIS / "evaluation"), str(ANALYSIS / "models")]
import build_cell_features as F                                    # noqa: E402
import cells                                                       # noqa: E402
import geometry as G                                               # noqa: E402
import spatial as S                                                # noqa: E402  (evaluation/)
from channels import CHANNELS, SOURCES                             # noqa: E402
from train import cut_folds                                        # noqa: E402  (models/)

LABELS = DATA_PREP / "data" / "processed" / "labels"
FEATURES = DATA_PREP / "data" / "processed" / "features"
CV = ANALYSIS / "data" / "cv"
SPATIAL = ANALYSIS / "data" / "spatial"
STOP_FILE = SPATIAL / "stop_folds.csv"
PACKAGE = ANALYSIS / "data" / "unet" / "package"

KEY = ["cell_row", "cell_col"]
K = 5                                     # folds / members
SEED = 42                                 # tuning cut; performance cut = SEED + 1; stop folds of spatial fold f = SEED + f
SPATIAL_BLOCK_M = 10000
QUANTILES = [0.9 * i / 6 for i in range(1, 7)]      # 6 equal-count classes below the 90th percentile + 1 dense class


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ pixels
def cut_blocks(block_list, sources, root, out):
    """Fill out[(block, channel, row, col)] from the raster pieces: nodata -> NaN, then the scale factor."""
    br = np.array([b[0] for b in block_list])
    bc = np.array([b[1] for b in block_list])
    r0, c0 = br * G.BLOCK, bc * G.BLOCK
    assert (r0 >= 0).all() and (c0 >= 0).all() and (r0 + G.BLOCK <= cells.PIX_SHAPE[0]).all() \
        and (c0 + G.BLOCK <= cells.PIX_SHAPE[1]).all(), "a block lies outside the raster grid"
    out[:] = np.nan
    done = []
    for src in sources:
        files = sorted(root.glob(src["pattern"]))
        if not files:
            raise SystemExit(f"source '{src['name']}': no files for {src['pattern']}")
        use = [b for b in src["file_bands"] if b in src["use"]]
        slots = [CHANNELS.index(src["use"][b][0]) for b in use]
        idx = [src["file_bands"].index(b) + 1 for b in use]
        scale = np.array([src["use"][b][1] for b in use], "float32")[:, None, None]
        covered = np.zeros(len(block_list), np.int64)
        for f in files:
            with rasterio.open(f) as ds:
                assert ds.res == (cells.PIX, cells.PIX) and "32650" in str(ds.crs), f"{f.name}: not the 10 m UTM 50N grid"
                ro, co = (cells.Y0 - ds.transform.f) / cells.PIX, (ds.transform.c - cells.X0) / cells.PIX
                assert ro == round(ro) and co == round(co), f"{f.name}: not on the 10 m grid"
                ro, co = int(ro), int(co)
                assert ds.count == len(src["file_bands"]), f"{f.name}: {ds.count} bands, expected {len(src['file_bands'])}"
                if any(ds.descriptions):
                    assert list(ds.descriptions) == src["file_bands"], f"{f.name}: band names {ds.descriptions}"
                hit = np.nonzero((r0 + G.BLOCK > ro) & (r0 < ro + ds.height) & (c0 + G.BLOCK > co) & (c0 < co + ds.width))[0]
                for row in np.unique(r0[hit]):                       # one strip per row of blocks
                    ks = hit[r0[hit] == row]
                    ra, rb = max(row, ro), min(row + G.BLOCK, ro + ds.height)
                    ca, cb = max(c0[ks].min(), co), min(c0[ks].max() + G.BLOCK, co + ds.width)
                    data = ds.read(idx, window=((ra - ro, rb - ro), (ca - co, cb - co)))
                    for k in ks:
                        a, b = max(c0[k], co), min(c0[k] + G.BLOCK, co + ds.width)
                        raw = data[:, :, a - ca:b - ca]
                        val = raw.astype("float32")
                        val[raw == src["nodata"]] = np.nan                       # nodata first ...
                        out[k, slots, ra - row:rb - row, a - c0[k]:b - c0[k]] = val / scale        # ... then the scale
                        covered[k] += (rb - ra) * (b - a)
        n_bad = int((covered != G.BLOCK ** 2).sum())
        if n_bad:
            raise SystemExit(f"source '{src['name']}': {n_bad} blocks not covered exactly once (missing or overlapping piece?)")
        done += slots
        print(f"  source '{src['name']}': {len(slots)} channels cut", flush=True)
    assert sorted(done) == list(range(len(CHANNELS))), "not every channel was cut exactly once"


# ------------------------------------------------------------------ tables
def read_folds(table, path, seed):
    """Fold of every cell (-1 = test) from an existing write-once file, checked against the cut it must be."""
    if not path.exists():
        raise SystemExit(f"{path} not found: the baselines create it; it is never cut here")
    pool = (table["set"] != "test").to_numpy()
    m = table[KEY].merge(pd.read_csv(path), on=KEY, how="left", validate="1:1")
    fold = m["cv_fold"].fillna(-1).astype(int).to_numpy()
    assert (fold[~pool] == -1).all(), f"{path.name} holds test cells"
    assert (fold[pool] == cut_folds(int(pool.sum()), K, seed)).all(), f"{path.name} is not the seed {seed} cut of the pool"
    return fold


def make_stop_folds(spatial_cells):
    """In each spatial fold, the train cells dealt into K sub-folds of whole 10 km blocks (-1 = not a train cell)."""
    out = spatial_cells[KEY].copy()
    for f in range(K):
        train = (spatial_cells[f"role_{f}"] == "train").to_numpy()
        sub = np.full(len(spatial_cells), -1)
        sub[train] = S.assign_folds(spatial_cells.x_utm.to_numpy()[train], spatial_cells.y_utm.to_numpy()[train],
                                    K, SPATIAL_BLOCK_M, SEED + f)[0]
        assert len(set(sub[train])) == K, f"spatial fold {f}: fewer than {K} stop folds"
        out[f"stop_{f}"] = sub
    return out


def label_stats(y):
    """Biomass mean, standard deviation and inner class edges of a set of TRAIN labels."""
    y = np.asarray(y, float)
    edges = np.quantile(y, QUANTILES)
    assert (np.diff(edges) > 0).all(), "class edges are not distinct"
    return {"n": int(len(y)), "mean": float(y.mean()), "std": float(y.std()), "edges": [float(e) for e in edges]}


def check_sources():
    """The fixed files agree with the hashes recorded when they were made."""
    stats = json.loads((FEATURES / "norm_stats.json").read_text())
    assert stats["split_sha256"] == sha(LABELS / "gedi_split.csv"), "gedi_split.csv differs from the one of norm_stats.json"
    meta = json.loads((SPATIAL / "spatial_folds.json").read_text())
    assert meta["sha256"] == sha(SPATIAL / "spatial_folds.csv"), "spatial_folds.csv differs from spatial_folds.json"
    assert stats["channels"] == CHANNELS


# ------------------------------------------------------------------ build and verify
def source_files():
    return [LABELS / "gedi_split.csv", LABELS / "gedi_cells.csv", FEATURES / "cell_features.csv", FEATURES / "norm_stats.json",
            CV / "cv_folds.csv", CV / "tuning_folds.csv", SPATIAL / "spatial_folds.csv", STOP_FILE]


def raster_files():
    return [f for s in SOURCES for f in sorted(DATA_PREP.glob(s["pattern"]))]


def code_files():
    return [CODE / "gedi" / "cells.py", CODE / "features" / "channels.py", CODE / "features" / "normalise.py", HERE / "geometry.py"]


def build(package=PACKAGE):
    check_sources()
    m = F.load_cells(LABELS)
    table = pd.read_csv(FEATURES / "cell_features.csv")
    assert (table[KEY + ["set"]].to_numpy() == m[KEY + ["set"]].to_numpy()).all(), "cell_features.csv is not in label order"
    assert np.allclose(table.agb_main, m.agb_main, rtol=0, atol=1e-9), "the baselines' labels differ from gedi_cells.csv"
    cv, tuning = read_folds(table, CV / "cv_folds.csv", SEED + 1), read_folds(table, CV / "tuning_folds.csv", SEED)

    spatial = pd.read_csv(SPATIAL / "spatial_folds.csv")
    sp = m[KEY + ["agb_main", "x_utm", "y_utm", "win_row0", "win_col0"]].merge(spatial, on=KEY, how="left", validate="1:1")
    assert sp["fold"].notna().all() and len(sp) == len(m)
    stop = make_stop_folds(sp)
    if STOP_FILE.exists():
        old = sp[KEY].merge(pd.read_csv(STOP_FILE), on=KEY, how="left", validate="1:1")
        assert old.equals(stop), f"{STOP_FILE} differs from the cut made now: it is fixed once; find out why before deleting it"
    else:
        stop.to_csv(STOP_FILE, index=False)
        print(f"wrote {STOP_FILE} (fixed once)")

    # everything is built and verified in a temporary folder; an existing package is replaced only after that
    if package.exists() and any(package.iterdir()) and not (package / "manifest.json").exists():
        raise SystemExit(f"{package} exists and is not a package (no manifest.json): not touching it")
    final, package = package, package.with_name(package.name + "_tmp")
    if package.exists():
        shutil.rmtree(package)                            # left over from an interrupted build
    (package / "code").mkdir(parents=True)

    blocks = G.blocks_needed(m.win_row0, m.win_col0)
    print(f"{len(m):,} cells -> {len(blocks):,} blocks of {G.BLOCK} x {G.BLOCK} pixels", flush=True)
    arr = np.lib.format.open_memmap(package / "blocks.npy", mode="w+", dtype="float32",
                                    shape=(len(blocks), len(CHANNELS), G.BLOCK, G.BLOCK))
    cut_blocks(blocks, SOURCES, DATA_PREP, arr)
    arr.flush()
    del arr
    pd.DataFrame(blocks, columns=["block_row", "block_col"]).to_csv(package / "blocks.csv", index=False)

    main = m[KEY + ["set", "win_row0", "win_col0"]].assign(
        cv_fold=cv, tuning_fold=tuning, agb_main=m.agb_main.where(m["set"] != "test"))
    main.to_csv(package / "cells.csv", index=False)
    sp_out = sp[KEY + ["win_row0", "win_col0", "agb_main", "fold"] + [f"role_{f}" for f in range(K)]]
    sp_out.merge(stop, on=KEY, validate="1:1").to_csv(package / "spatial.csv", index=False)

    bins = {"quantiles": QUANTILES, "main": label_stats(m.agb_main[m["set"] == "train"]),
            "spatial": {str(f): label_stats(sp.agb_main[sp[f"role_{f}"] == "train"]) for f in range(K)}}
    (package / "bins.json").write_text(json.dumps(bins, indent=1))

    shutil.copy2(FEATURES / "norm_stats.json", package / "norm_stats.json")
    for f in range(K):
        stats = json.loads((SPATIAL / f"norm_stats_fold{f}.json").read_text())
        train = table.loc[(sp[f"role_{f}"] == "train").to_numpy(), CHANNELS]
        for c in CHANNELS:                      # the stored fold statistics must be those of this fold's train cells
            assert np.isclose(stats["stats"][c]["mean"], train[c].mean()) and np.isclose(stats["stats"][c]["std"], train[c].std(ddof=0)), \
                f"norm_stats_fold{f}.json does not match the train cells of fold {f} ({c}): rerun a baseline spatial run"
        shutil.copy2(SPATIAL / f"norm_stats_fold{f}.json", package / f"norm_stats_fold{f}.json")
    for src in code_files():
        shutil.copy2(src, package / "code" / src.name)
    print("hashing ...", flush=True)
    manifest = {"channels": CHANNELS, "block": G.BLOCK, "tile": G.TILE, "n_blocks": len(blocks), "n_cells": len(m),
                "seed": SEED, "folds": K,
                "files": {p.relative_to(package).as_posix(): sha(p) for p in sorted(package.rglob("*")) if p.is_file()},
                "sources": {p.name: sha(p) for p in source_files()},
                "rasters": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in raster_files()}}
    (package / "manifest.json").write_text(json.dumps(manifest, indent=1))
    verify(package)
    if final.exists():
        shutil.rmtree(final)
    package.rename(final)
    print(f"package moved to {final}")


def check_tables(c, sp, bins, norms):
    """Every packaged table against its source files (c = cells.csv, sp = spatial.csv, bins = bins.json,
    norms = {fold: norm_stats_fold<f>.json}). Raises on the first difference."""
    src = pd.read_csv(LABELS / "gedi_cells.csv")
    split = src[KEY].merge(pd.read_csv(LABELS / "gedi_split.csv"), on=KEY, how="left", validate="1:1")
    table = pd.read_csv(FEATURES / "cell_features.csv")
    keys = src[KEY].to_numpy()
    for name, d in (("cells.csv", c), ("spatial.csv", sp), ("cell_features.csv", table)):
        assert len(d) == len(src) and (d[KEY].to_numpy() == keys).all(), f"{name}: cells or their order differ from gedi_cells.csv"
    y = src.agb_main.to_numpy(float)
    assert np.allclose(table.agb_main, y, rtol=0, atol=1e-9), "the baselines' labels differ from gedi_cells.csv"
    assert (c["set"].to_numpy() == split["set"].to_numpy()).all(), "cells.csv: 'set' differs from gedi_split.csv"
    test = (split["set"] == "test").to_numpy()
    assert c.agb_main[test].isna().all(), "cells.csv holds test labels"
    assert np.allclose(c.agb_main[~test], y[~test], rtol=0, atol=1e-9), "cells.csv: labels differ from gedi_cells.csv"
    assert np.allclose(sp.agb_main, y, rtol=0, atol=1e-9), "spatial.csv: labels differ from gedi_cells.csv"
    for name, d in (("cells.csv", c), ("spatial.csv", sp)):
        assert (d[["win_row0", "win_col0"]].to_numpy() == src[["win_row0", "win_col0"]].to_numpy()).all(), f"{name}: windows differ"
    for col, path, seed in (("cv_fold", CV / "cv_folds.csv", SEED + 1), ("tuning_fold", CV / "tuning_folds.csv", SEED)):
        assert (c[col].to_numpy() == read_folds(split.assign(**{k: src[k] for k in KEY}), path, seed)).all(), f"cells.csv: {col} differs"
    folds = src[KEY].merge(pd.read_csv(SPATIAL / "spatial_folds.csv"), on=KEY, how="left", validate="1:1")
    stop = src[KEY].merge(pd.read_csv(STOP_FILE), on=KEY, how="left", validate="1:1")
    block = pd.Series(list(zip(src.x_utm // SPATIAL_BLOCK_M, src.y_utm // SPATIAL_BLOCK_M)))
    for col in ["fold"] + [f"role_{f}" for f in range(K)]:
        assert (sp[col].to_numpy() == folds[col].to_numpy()).all(), f"spatial.csv: {col} differs from spatial_folds.csv"
    for f in range(K):
        train = (folds[f"role_{f}"] == "train").to_numpy()
        s = sp[f"stop_{f}"].to_numpy()
        assert (s == stop[f"stop_{f}"].to_numpy()).all(), f"spatial.csv: stop_{f} differs from stop_folds.csv"
        assert (s[~train] == -1).all() and set(s[train]) == set(range(K)), f"stop_{f}: wrong cells"
        assert (pd.Series(s[train]).groupby(block[train].to_numpy()).nunique() == 1).all(), f"stop_{f}: a 10 km block is split"
        x = table.loc[train, CHANNELS]
        for ch in CHANNELS:
            st = norms[f]["stats"][ch]
            assert np.isclose(st["mean"], x[ch].mean()) and np.isclose(st["std"], x[ch].std(ddof=0)), \
                f"norm_stats_fold{f}.json does not match the train cells of fold {f} ({ch}): rerun a baseline spatial run"
    want = {"quantiles": QUANTILES, "main": label_stats(y[(split["set"] == "train").to_numpy()]),
            "spatial": {str(f): label_stats(y[(folds[f"role_{f}"] == "train").to_numpy()]) for f in range(K)}}
    flat = lambda b: np.array([v for s in [b["main"]] + [b["spatial"][str(f)] for f in range(K)]
                               for v in [s["n"], s["mean"], s["std"], *s["edges"]]] + list(b["quantiles"]))
    assert np.allclose(flat(bins), flat(want), rtol=0, atol=1e-9), "bins.json does not come from the train cells"


def load_tables(package):
    return (pd.read_csv(package / "cells.csv"), pd.read_csv(package / "spatial.csv"),
            json.loads((package / "bins.json").read_text()),
            {f: json.loads((package / f"norm_stats_fold{f}.json").read_text()) for f in range(K)})


def verify(package=PACKAGE, sample=40):
    """Independent checks of a finished package. Raises on the first failure. sample=None checks every block."""
    man = json.loads((package / "manifest.json").read_text())
    for name, want in man["files"].items():
        assert sha(package / name) == want, f"{name} changed since packaging"
    here = {p.relative_to(package).as_posix() for p in package.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts} - {"manifest.json"}
    assert here == set(man["files"]), f"files not in the manifest (or missing): {here ^ set(man['files'])}"
    sources = {p.name: p for p in source_files()}
    assert set(sources) == set(man["sources"]), "the list of source files changed"
    for name, want in man["sources"].items():
        assert sha(sources[name]) == want, f"source {name} changed since packaging: build the package again"
    rasters = {p.name: p for p in raster_files()}
    assert set(rasters) == set(man["rasters"]), "the raster pieces changed since packaging"
    for name, want in man["rasters"].items():
        assert rasters[name].stat().st_size == want["bytes"] and sha(rasters[name]) == want["sha256"], f"raster {name} changed"
    assert sha(package / "norm_stats.json") == sha(FEATURES / "norm_stats.json")
    for src in code_files():
        assert sha(package / "code" / src.name) == sha(src), f"code/{src.name} is out of date: build the package again"

    arr = np.load(package / "blocks.npy", mmap_mode="r")
    blk = pd.read_csv(package / "blocks.csv")
    assert arr.shape == (len(blk), len(CHANNELS), G.BLOCK, G.BLOCK) and not blk.duplicated().any()
    index = {(r, c): i for i, (r, c) in enumerate(zip(blk.block_row, blk.block_col))}
    c, sp, bins, norms = load_tables(package)
    check_tables(c, sp, bins, norms)

    # 1. every cell: the weighted mean cut from the blocks equals the feature table of the baselines
    c = pd.read_csv(package / "cells.csv")
    table = pd.read_csv(FEATURES / "cell_features.csv")
    assert (c[KEY + ["set"]].to_numpy() == table[KEY + ["set"]].to_numpy()).all()
    got = np.empty((len(c), len(CHANNELS)))
    for n, (i, j, r0, c0) in enumerate(zip(c.cell_row, c.cell_col, c.win_row0, c.win_col0)):
        wr, wc, w = cells.window(i, j)
        assert (wr, wc) == (r0, c0)
        got[n] = F.window_mean(G.window_from_blocks(arr, index, r0, c0).astype("float64"), w)
    want = table[CHANNELS].to_numpy(float)
    assert (np.isnan(got) == np.isnan(want)).all(), "missing values differ from the feature table"
    err = np.nan_to_num(np.abs(got - want) / np.maximum(np.abs(want), 1.0))
    assert err.max() < 1e-6, f"largest relative difference from the feature table: {err.max():.2e}"
    missing = int(np.isnan(want).any(1).sum())

    # 2. whole blocks (not only the cell windows) against a second way of reading the rasters
    rng = np.random.default_rng(0)
    n_check = len(blk) if sample is None else min(sample, len(blk))
    opened = {src["name"]: [rasterio.open(f) for f in sorted(DATA_PREP.glob(src["pattern"]))] for src in SOURCES}
    for n, k in enumerate(np.sort(rng.choice(len(blk), n_check, replace=False)), 1):
        if n % 1000 == 0:
            print(f"  compared {n:,} of {n_check:,} blocks", flush=True)
        r0, c0 = int(blk.block_row[k]) * G.BLOCK, int(blk.block_col[k]) * G.BLOCK
        x, y = cells.X0 + cells.PIX * c0, cells.Y0 - cells.PIX * r0
        for src in SOURCES:
            full = np.full((len(src["file_bands"]), G.BLOCK, G.BLOCK), np.nan)
            for ds in opened[src["name"]]:
                col, row = round((x - ds.transform.c) / cells.PIX), round((ds.transform.f - y) / cells.PIX)
                if row + G.BLOCK <= 0 or col + G.BLOCK <= 0 or row >= ds.height or col >= ds.width:
                    continue
                # the part of this piece under the block, placed at its offset inside the block
                top, left = max(row, 0), max(col, 0)
                part = ds.read(window=((top, min(row + G.BLOCK, ds.height)), (left, min(col + G.BLOCK, ds.width)))).astype("float64")
                into = full[:, top - row:top - row + part.shape[1], left - col:left - col + part.shape[2]]
                into[...] = np.where(part != src["nodata"], part, into)
            for b, (name, div) in src["use"].items():
                a = full[src["file_bands"].index(b)] / div
                z = arr[k, CHANNELS.index(name)]
                assert (np.isnan(a) == np.isnan(z)).all() and np.allclose(np.nan_to_num(a), np.nan_to_num(z), rtol=1e-6, atol=1e-6), \
                    f"block {k}, channel {name} differs from the raster"

    for handles in opened.values():
        for ds in handles:
            ds.close()

    # 3. tiles (labels, folds, bins and statistics were checked against their sources above)
    n_hold = np.array([len(G.tiles_containing(r, k)) for r, k in zip(c.win_row0, c.win_col0)])
    assert set(n_hold) <= {1, 2, 4}
    fit = sorted({t for r, k, s in zip(c.win_row0, c.win_col0, c["set"]) if s != "test" for t in G.tiles_containing(r, k)})
    every = sorted({t for r, k in zip(c.win_row0, c.win_col0) for t in G.tiles_overlapping(r, k)})
    assert all(b in index for t in every for b in G.blocks_of_tile(*t)), "a tile needs a block that is not in the package"
    size = sum(p.stat().st_size for p in package.rglob("*") if p.is_file())
    print(f"\npackage verified: {package}")
    print(f"  {len(c):,} cells x {len(CHANNELS)} channels match the feature table (largest relative difference {err.max():.1e}; "
          f"{missing} cells with a missing channel)")
    print(f"  {n_check:,} of {len(blk):,} whole blocks match a second read of the rasters")
    print("  labels, split, folds, spatial roles, stop folds, class bins and statistics match their source files")
    print(f"  blocks {len(blk):,}; training tiles (hold a whole train/validation cell) {len(fit):,}; prediction tiles {len(every):,}")
    print(f"  cells held whole by 1 / 2 / 4 tiles: {int((n_hold == 1).sum()):,} / {int((n_hold == 2).sum()):,} / {int((n_hold == 4).sum()):,}")
    print(f"  size {size / 1e9:.2f} GB; pixels with no data in the blocks: {100 * float(np.isnan(arr[:, 0]).mean()):.0f}% (outside the mangrove zone)")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        build()                                      # verifies before the new package replaces the old one
    elif args in (["verify"], ["verify", "--full"]):
        verify(sample=None if "--full" in args else 40)
    else:
        raise SystemExit("usage: pack.py [verify [--full]]")
