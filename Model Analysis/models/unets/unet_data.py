"""Data of the U-Nets: reads the package made by Data Preparation/code/processing/tiles/pack.py. No project paths and no
raster libraries, so it runs unchanged on the laptop and on Kaggle.

A job is one trained network:
    tune     fit: pool cells outside tuning fold 0;      stop: tuning fold 0;      predicts: the stop cells
    main     fit: pool cells outside fold k;             stop: fold k;             predicts: every cell
    spatial  fit: spatial-fold train cells outside stop fold k;  stop: stop fold k;  predicts: the cells of that fold
tune and main read cells.csv only (which holds NO test labels). spatial reads spatial.csv. The returned table keeps
labels for fit and stop cells only, so no other label can reach the training code.

Inputs are normalised as normalise.py does for the baselines: (value - train mean) / train std, then missing -> 0,
with the statistics of the split train cells (spatial: of that fold's train cells).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

KEY = ["cell_row", "cell_col"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Package:
    def __init__(self, path, verify=False):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.sha = sha(self.path / "manifest.json")
        if verify:
            for name, want in self.manifest["files"].items():
                assert sha(self.path / name) == want, f"package file {name} is damaged or changed (upload it again)"
        code = str(self.path / "code")
        if code not in sys.path:
            sys.path.insert(0, code)
        keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True       # never write __pycache__ into the package
        try:
            import cells
            import channels
            import geometry
        finally:
            sys.dont_write_bytecode = keep
        self.cells, self.G, self.channels = cells, geometry, list(channels.CHANNELS)
        assert self.manifest["channels"] == self.channels and len(self.channels) == 21, "channel list or order changed"
        blk = pd.read_csv(self.path / "blocks.csv")
        self.index = {(r, c): i for i, (r, c) in enumerate(zip(blk.block_row, blk.block_col))}
        self.bins = json.loads((self.path / "bins.json").read_text())
        self.blocks = None

    def load(self, device, where="auto", need_free_gb=5.0):
        """Put the block array on the GPU if it fits next to training, otherwise keep it in memory on the CPU."""
        arr = torch.from_numpy(np.load(self.path / "blocks.npy"))
        if where == "auto":
            where = "cpu"
            if device.type == "cuda":
                free = torch.cuda.mem_get_info(device)[0]
                if free > arr.numel() * 4 + need_free_gb * 1e9:
                    where = "gpu"
        self.blocks = arr.to(device) if where == "gpu" else arr
        return where

    def stats(self, fold, device):
        name = "norm_stats.json" if fold is None else f"norm_stats_fold{fold}.json"
        s = json.loads((self.path / name).read_text())["stats"]
        mean = torch.tensor([s[c]["mean"] for c in self.channels], dtype=torch.float32, device=device)
        std = torch.tensor([s[c]["std"] for c in self.channels], dtype=torch.float32, device=device)
        return mean[None, :, None, None], std[None, :, None, None]

    def tile_blocks(self, tiles):
        """(n, 4) block positions of a list of tiles."""
        return torch.tensor([[self.index[b] for b in self.G.blocks_of_tile(*t)] for t in tiles], dtype=torch.long)

    def batch_inputs(self, ids, mean, std, device):
        """ids: (n, 4) block positions -> normalised (n, 21, 128, 128) on the device; missing = 0."""
        b = self.blocks.index_select(0, ids.reshape(-1).to(self.blocks.device)).to(device)
        n, c, s = len(ids), b.shape[1], b.shape[2]
        x = b.view(n, 2, 2, c, s, s).permute(0, 3, 1, 4, 2, 5).reshape(n, c, 2 * s, 2 * s)
        return torch.nan_to_num((x - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------ jobs
def job_cells(pkg, job):
    """(table, bins, spatial fold for the statistics). table: keys, window, set, fit, stop, target, agb (fit and stop only)."""
    mode, k = job["mode"], job.get("member")
    if mode in ("tune", "main"):
        d = pd.read_csv(pkg.path / "cells.csv")
        test = d["set"] == "test"
        if mode == "tune":
            fit, stop = ~test & (d.tuning_fold != 0), d.tuning_fold == 0
            target = stop
        else:
            fit, stop = (d.cv_fold >= 0) & (d.cv_fold != k), d.cv_fold == k
            target = pd.Series(True, index=d.index)
        assert not (test & (fit | stop)).any(), "a test cell is used for fitting or stopping"
        bins, stats_fold = pkg.bins["main"], None
    elif mode == "spatial":
        f = job["fold"]
        d = pd.read_csv(pkg.path / "spatial.csv")
        s = d[f"stop_{f}"]
        fit, stop, target = (s >= 0) & (s != k), s == k, d.fold == f
        assert (d.loc[fit | stop, f"role_{f}"] == "train").all() and not (target & (fit | stop)).any(), \
            "a test or buffer cell of this spatial fold is used for fitting or stopping"
        bins, stats_fold = pkg.bins["spatial"][str(f)], f
    else:
        raise ValueError(f"unknown mode {mode}")
    assert fit.any() and stop.any() and target.any() and not (fit & stop).any()
    out = d[KEY + ["win_row0", "win_col0"]].copy()
    out["set"] = d["set"] if "set" in d.columns else ""
    out["fit"], out["stop"], out["target"] = fit.to_numpy(), stop.to_numpy(), target.to_numpy()
    out["agb"] = d.agb_main.where(fit | stop).to_numpy()
    assert np.isfinite(out.agb[out.fit | out.stop]).all(), "a fit or stop cell has no label"
    return out, bins, stats_fold


def window_weights(pkg, rows):
    """(n, 9) area weights of each cell's 3 x 3 window, row by row."""
    return np.array([pkg.cells.window(i, j)[2].ravel() for i, j in zip(rows.cell_row, rows.cell_col)], "float32").reshape(-1, 9)


class TrainTiles:
    """The training tiles of a job and, per tile, the fit cells held whole by it (weight 1 / number of such tiles)."""

    def __init__(self, pkg, table, bins, max_tiles=None):
        fit = table[table.fit].reset_index(drop=True)
        w9 = window_weights(pkg, fit)
        std_y = (fit.agb.to_numpy() - bins["mean"]) / bins["std"]
        cls = np.searchsorted(np.array(bins["edges"]), fit.agb.to_numpy(), side="right")
        per_tile = {}
        for n, (r0, c0) in enumerate(zip(fit.win_row0, fit.win_col0)):
            holders = pkg.G.tiles_containing(r0, c0)
            for tr, tc in holders:
                per_tile.setdefault((tr, tc), []).append(
                    (n, r0 - tr * pkg.G.STRIDE, c0 - tc * pkg.G.STRIDE, 1.0 / len(holders)))
        self.tiles = sorted(per_tile)
        if max_tiles:                                                   # trial runs only
            self.tiles = self.tiles[:: max(1, len(self.tiles) // max_tiles)][:max_tiles]
        self.block_ids = pkg.tile_blocks(self.tiles)
        entries = [per_tile[t] for t in self.tiles]
        self.start = np.concatenate([[0], np.cumsum([len(e) for e in entries])])
        flat = [x for e in entries for x in e]
        n = np.array([x[0] for x in flat])
        self.cell = n
        self.r = torch.tensor([x[1] for x in flat], dtype=torch.long)
        self.c = torch.tensor([x[2] for x in flat], dtype=torch.long)
        self.cell_weight = torch.tensor([x[3] for x in flat], dtype=torch.float32)
        self.w9 = torch.from_numpy(w9[n])
        self.y = torch.tensor(std_y[n], dtype=torch.float32)
        self.cls = torch.tensor(cls[n], dtype=torch.long)

    def __len__(self):
        return len(self.tiles)

    def batch(self, tile_ids, device):
        """(block ids, labelled cells of these tiles) for the loss. 'pos' = position of the tile within the batch."""
        idx = np.concatenate([np.arange(self.start[t], self.start[t + 1]) for t in tile_ids])
        pos = np.repeat(np.arange(len(tile_ids)), [self.start[t + 1] - self.start[t] for t in tile_ids])
        i = torch.from_numpy(idx)
        cells = {k: getattr(self, k)[i].to(device) for k in ("r", "c", "cell_weight", "w9", "y", "cls")}
        cells["pos"] = torch.from_numpy(pos).to(device)
        return self.block_ids[torch.as_tensor(tile_ids, dtype=torch.long)], cells


class Predictor:
    """Cell predictions: every tile overlapping a cell's window is predicted, each pixel is the blend-weighted mean over
    those tiles, and the cell is the area-weighted mean of its 9 pixels. The same code serves early stopping, test and
    spatial predictions."""

    def __init__(self, pkg, rows):
        rows = rows.reset_index(drop=True)
        self.n = len(rows)
        self.w9 = torch.from_numpy(window_weights(pkg, rows))
        weight = pkg.G.blend_weights()
        per_tile = {}
        for n, (r0, c0) in enumerate(zip(rows.win_row0, rows.win_col0)):
            for tr, tc in pkg.G.tiles_overlapping(r0, c0):
                for a in range(3):
                    for b in range(3):
                        r, c = r0 + a - tr * pkg.G.STRIDE, c0 + b - tc * pkg.G.STRIDE
                        if 0 <= r < pkg.G.TILE and 0 <= c < pkg.G.TILE:
                            per_tile.setdefault((tr, tc), []).append((n * 9 + 3 * a + b, r, c))
        self.tiles = sorted(per_tile)
        self.block_ids = pkg.tile_blocks(self.tiles)
        entries = [per_tile[t] for t in self.tiles]
        self.start = np.concatenate([[0], np.cumsum([len(e) for e in entries])])
        flat = np.array([x for e in entries for x in e], dtype=np.int64)
        self.slot, self.r, self.c = (torch.from_numpy(flat[:, k].copy()) for k in range(3))
        self.blend = torch.from_numpy(weight[flat[:, 1], flat[:, 2]].astype("float32"))

    @torch.no_grad()
    def __call__(self, pkg, forward, mean, std, device, batch):
        """forward: inputs -> (n, 128, 128) pixel predictions. Returns one value per cell (same units as forward)."""
        total = torch.zeros(self.n * 9, dtype=torch.float64, device=device)
        norm = torch.zeros_like(total)
        slot, r, c, blend = (t.to(device) for t in (self.slot, self.r, self.c, self.blend))
        for a in range(0, len(self.tiles), batch):
            b = min(a + batch, len(self.tiles))
            out = forward(pkg.batch_inputs(self.block_ids[a:b], mean, std, device))
            i, j = int(self.start[a]), int(self.start[b])
            pos = torch.from_numpy(np.repeat(np.arange(b - a), np.diff(self.start[a:b + 1]))).to(device)
            v = out[pos, r[i:j], c[i:j]].double() * blend[i:j]
            total.index_add_(0, slot[i:j], v)
            norm.index_add_(0, slot[i:j], blend[i:j].double())
        assert bool((norm > 0).all()), "a window pixel was never predicted"
        pixels = (total / norm).view(self.n, 9)
        w = self.w9.to(device).double()
        return ((pixels * w).sum(1) / w.sum(1)).cpu().numpy()
