"""Checks for the tile geometry, the block cutting and the label tables, on small synthetic data.

    python code/processing/tiles/check_tiles.py      (from the Data Preparation folder)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G                                               # noqa: E402
import pack as P                                                   # noqa: E402
import cells                                                       # noqa: E402
from channels import CHANNELS                                      # noqa: E402


def raises(f, *a):
    try:
        f(*a)
    except (AssertionError, SystemExit):
        return True
    return False


def main():
    # geometry against brute force, for every window position over several blocks
    for r0 in range(0, 330, 1):
        c0 = (r0 * 7) % 300
        tiles = [(tr, tc) for tr in range(0, 8) for tc in range(0, 8)]
        inside = lambda t, p, a: t * 64 <= p + a < t * 64 + 128
        whole = [(tr, tc) for tr, tc in tiles if all(inside(tr, r0, a) and inside(tc, c0, a) for a in range(3))]
        some = [(tr, tc) for tr, tc in tiles if any(inside(tr, r0, a) for a in range(3)) and any(inside(tc, c0, b) for b in range(3))]
        assert G.tiles_containing(r0, c0) == whole and G.tiles_overlapping(r0, c0) == some, (r0, c0)
        if r0 >= 64 and c0 >= 64:
            assert len(whole) in (1, 2, 4), "away from the grid edge a cell is held whole by 1, 2 or 4 tiles"
        assert abs(sum(1 / len(whole) for _ in whole) - 1) < 1e-12
    need = set(G.blocks_needed([200], [200]))
    assert all(b in need for t in G.tiles_overlapping(200, 200) for b in G.blocks_of_tile(*t))

    w = G.blend_weights()
    assert w.shape == (128, 128) and w.min() > 0 and np.allclose(w, w[::-1, ::-1]) and np.allclose(w, w.T)
    assert w.argmax() // 128 in (63, 64) and w[0, 64] < w[32, 64] < w[63, 64]

    # block cutting: two raster pieces split in the middle of a block, nodata and scale factors
    rng = np.random.default_rng(0)
    h, w = 256, 320
    full = rng.integers(-3000, 3000, (len(CHANNELS), h, w)).astype("int16")
    full[:, 10:20, 30:200] = -32768
    full[3, 100, 100] = -32768
    names = [f"b{i}" for i in range(len(CHANNELS))]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for n, (a, b) in enumerate([(0, 100), (100, w)]):
            with rasterio.open(root / f"piece{n}.tif", "w", driver="GTiff", height=h, width=b - a, count=len(CHANNELS),
                               dtype="int16", crs="EPSG:32650",
                               transform=from_origin(cells.X0 + 10 * a, cells.Y0, 10, 10)) as ds:
                ds.write(full[:, :, a:b])
                ds.descriptions = tuple(names)
        source = [{"name": "s", "pattern": "piece*.tif", "nodata": -32768, "file_bands": names,
                   "use": {n: (CHANNELS[i], 10) for i, n in enumerate(names)}}]
        blocks = G.blocks_needed([62], [127])
        blocks = [b for b in blocks if b[0] * 64 + 64 <= h and b[1] * 64 + 64 <= w]
        out = np.empty((len(blocks), len(CHANNELS), 64, 64), "float32")
        P.cut_blocks(blocks, source, root, out)
        want = np.where(full == -32768, np.nan, full / np.float32(10))
        for k, (br, bc) in enumerate(blocks):
            assert np.allclose(out[k], want[:, br * 64:br * 64 + 64, bc * 64:bc * 64 + 64], equal_nan=True), (br, bc)
        # a window across four blocks equals cells.cell_mean on the whole image
        index = {b: k for k, b in enumerate(blocks)}
        i, j = 25, 51
        r0, c0, weights = cells.window(i, j)
        assert r0 // 64 != (r0 + 2) // 64 and c0 // 64 != (c0 + 2) // 64, "this test cell must straddle four blocks"
        got = P.F.window_mean(G.window_from_blocks(out, index, r0, c0).astype("float64"), weights)
        assert np.allclose(got, cells.cell_mean(want, i, j), equal_nan=True)
        # a missing piece must stop the run, not pass as "no data"
        (root / "piece1.tif").unlink()
        assert raises(P.cut_blocks, blocks, source, root, out)

    # label statistics: train labels only, 7 classes with the dense one above the 90th percentile
    y = rng.gamma(3, 70, 5000)
    s = P.label_stats(y)
    counts = np.histogram(y, [-np.inf] + s["edges"] + [np.inf])[0]
    assert len(s["edges"]) == 6 and np.allclose(counts / len(y), [0.15] * 6 + [0.10], atol=0.002)

    # stop folds: only train cells, whole 10 km blocks, 5 sub-folds, repeatable
    n = 3000
    sp = pd.DataFrame({"cell_row": np.arange(n), "cell_col": np.arange(n),
                       "x_utm": rng.uniform(4e5, 5e5, n), "y_utm": rng.uniform(6e5, 7e5, n)})
    for f in range(5):
        sp[f"role_{f}"] = rng.choice(["train", "test", "buffer"], n, p=[0.6, 0.2, 0.2])
    stop = P.make_stop_folds(sp)
    assert stop.equals(P.make_stop_folds(sp))
    block = list(zip(sp.x_utm // 10000, sp.y_utm // 10000))
    for f in range(5):
        train = sp[f"role_{f}"] == "train"
        assert (stop.loc[~train, f"stop_{f}"] == -1).all() and set(stop.loc[train, f"stop_{f}"]) == set(range(5))
        per = pd.DataFrame({"b": block, "s": stop[f"stop_{f}"]})[train.to_numpy()].groupby("b").s.nunique()
        assert (per == 1).all(), "a 10 km block is split between stop folds"
    # an existing fold file is accepted only if it is exactly the expected cut of the pool
    with tempfile.TemporaryDirectory() as d:
        t = pd.DataFrame({"cell_row": np.arange(60), "cell_col": np.arange(60), "set": ["train"] * 50 + ["test"] * 10})
        path = Path(d) / "cv_folds.csv"
        assert raises(P.read_folds, t, path, 43), "a missing fold file must stop the run, never be cut here"
        good = t.loc[:49, P.KEY].assign(cv_fold=P.cut_folds(50, 5, 43))
        good.to_csv(path, index=False)
        assert (P.read_folds(t, path, 43)[50:] == -1).all()
        good.assign(cv_fold=(good.cv_fold + (good.index == 3)) % 5).to_csv(path, index=False)
        assert raises(P.read_folds, t, path, 43), "a changed fold id must be rejected"

    # table checks of verify(): the real package passes, and every kind of tampering is rejected
    if (P.PACKAGE / "manifest.json").exists():
        c, sp, bins, norms = P.load_tables(P.PACKAGE)
        P.check_tables(c, sp, bins, norms)
        pool, test = np.nonzero(c["set"] != "test")[0], np.nonzero(c["set"] == "test")[0]
        train = np.nonzero(sp.stop_0 >= 0)[0]

        def changed(df, column, row, value):
            out = df.copy()
            out.loc[row, column] = value
            return out

        bad_bins = {**bins, "main": P.label_stats(pd.read_csv(P.LABELS / "gedi_cells.csv").agb_main)}      # from all cells
        bad_norms = {**norms, 0: norms[1]}
        cases = {"swapped labels": (changed(c, "agb_main", pool[0], c.agb_main[pool[0]] + 1), sp, bins, norms),
                 "test label added": (changed(c, "agb_main", test[0], 100.0), sp, bins, norms),
                 "cv fold changed": (changed(c, "cv_fold", pool[0], (c.cv_fold[pool[0]] + 1) % 5), sp, bins, norms),
                 "spatial label changed": (c, changed(sp, "agb_main", 0, 1.0), bins, norms),
                 "spatial role changed": (c, changed(sp, "role_0", train[0], "buffer"), bins, norms),
                 "stop fold changed": (c, changed(sp, "stop_0", train[0], (sp.stop_0[train[0]] + 1) % 5), bins, norms),
                 "bins from all cells": (c, sp, bad_bins, norms),
                 "wrong fold statistics": (c, sp, bins, bad_norms)}
        for name, args in cases.items():
            assert raises(P.check_tables, *args), f"verify accepts a wrong package: {name}"
        print(f"  the real package's tables pass and {len(cases)} kinds of tampering are rejected")
    else:
        print("  no package yet: table checks skipped")
    print("all tile checks passed")


if __name__ == "__main__":
    main()
