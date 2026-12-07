"""Wall-to-wall biomass maps of the two U-Nets (attention U-Net, UNet++) on the 10 m grid, inside the full mangrove mask.

    python mapping/predict_unets.py --gate      check against the saved cell predictions (about a minute), nothing is written
    python mapping/predict_unets.py --timing    time two blocks and estimate the full run, nothing is written
    python mapping/predict_unets.py --run       the full maps (resumable: finished blocks are listed in data/maps/unet_blocks_done.txt)
    (from the Model Analysis folder; a CUDA GPU is needed)

What it does (Project.md 4, "Mapping"): the 5 main-run members of each U-Net (data/unet/*/runs/<model>_main_m<k>/best.pt, trained
on cv-fold k; the test cells were never used for fitting or stopping) predict every 128 x 128 tile that overlaps the mangrove,
tiles start every 64 pixels from the grid corner as in training, overlapping predictions are blended with the sin^2 weights of
geometry.blend_weights(). Inputs are read from the source rasters (same 21 channels, normalised with the train-only statistics
norm_stats.json, missing = 0), biomass = network output x bins['main'].std + bins['main'].mean. Per pixel: mean over the 5
members = biomass, standard deviation over the 5 member maps (ddof 0; the spread of the blended member maps, not a blend of
per-tile spreads) = uncertainty. Negative predictions are not clipped (as for the baselines).
The grid is cut into 1024 x 1024 core blocks; for each, a 1152 x 1152 region (64 pixels of margin) is read once and every tile that
overlaps a mangrove pixel of the core is predicted, so each core pixel gets exactly the blend it would get in one global pass.

Gate: for cells in blocks that include a grid corner, the grid's bottom-right end and cells whose window crosses a core border,
each member's cell prediction rebuilt from its pixel map (area-weighted 3 x 3 mean, as in training) must reproduce the member's
saved pred.csv. Tolerance fixed before the first run: largest difference < 1 Mg/ha, mean difference < 0.1 Mg/ha (fp16 on another
GPU gives small differences); the same blocks are also run in fp32 to separate rounding from logic errors. Only train and
validation cells enter the gate (no test-cell number is used for any decision).

Writes to data/maps/: <model>_agb.tif and <model>_std.tif (float32, nodata -9999, mask grid, tiled, deflate) and unet_maps.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                              # "Model Analysis"
sys.path.insert(0, str(HERE))
import predict_baselines as PB                                  # noqa: E402  (read_pixels, MASK, NODATA; sets sys.path)

sys.path.insert(0, str(ROOT / "models" / "unets"))
import unet_blocks                                              # noqa: E402
import unet_data as D                                           # noqa: E402
import unet_train as UT                                         # noqa: E402

PACKAGE = ROOT / "data" / "unet" / "package"
OUT = ROOT / "data" / "maps"
RUNS = {"attention_unet": ROOT / "data/unet/kaggle_main/runs", "nested_unet": ROOT / "data/unet/kaggle_nested_main/runs"}
CORE, MARGIN, TILE, STEP = 1024, 64, 128, 64
REGION = CORE + 2 * MARGIN
NODATA = PB.NODATA
BATCH = 32
GATE_MAX, GATE_MEAN = 1.0, 0.1                                  # Mg/ha, fixed in advance (see the docstring)
DONE = OUT / "unet_blocks_done.txt"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Net:
    """The 5 members of one U-Net, resident on the GPU."""

    def __init__(self, name, pkg, cfg, device):
        self.name, self.device = name, device
        self.bins = pkg.bins["main"]
        self.models, self.weight_sha, self.codes = [], [], set()
        for k in range(5):
            folder = RUNS[name] / f"{name}_main_m{k}"
            done = json.loads((folder / "done.json").read_text())
            assert done["manifest_sha256"] == pkg.sha, f"{folder.name}: trained from a different data package"
            self.codes.add(done["code_sha256"])
            m = unet_blocks.build(name, len(pkg.channels), cfg["channels"], cfg["n_classes"]).to(device)
            m.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True), strict=True)
            m.eval()
            self.models.append(m)
            self.weight_sha.append(sha(folder / "best.pt"))
        # the attention U-Net was trained before the 2026-12 file renaming (the fingerprint changed, the network code did not,
        # see Log.md); what must hold is one fingerprint per model and weights that load strictly into the current network
        assert len(self.codes) == 1, f"{name}: members were trained with different training code"

    @torch.inference_mode()
    def forward(self, x, amp=True):
        """(members, n, 128, 128) biomass in Mg/ha."""
        outs = []
        for m in self.models:
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=amp):
                o = m(x)[-1][:, 0]
            outs.append(o.float() * self.bins["std"] + self.bins["mean"])
        return torch.stack(outs)


def read_region(grid, mean, std, a, b, device):
    """Normalised (21, REGION, REGION) tensor of the region around core block (a, b); outside the grid = missing = 0."""
    H, W = grid.height, grid.width
    r0, r1 = max(a - MARGIN, 0), min(a + CORE + MARGIN, H)
    c0, c1 = max(b - MARGIN, 0), min(b + CORE + MARGIN, W)
    rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    v = PB.read_pixels(0, 0, rr.ravel(), cc.ravel(), grid).astype("float32")
    x = torch.full((v.shape[1], REGION, REGION), float("nan"), device=device)
    y0, x0 = r0 - (a - MARGIN), c0 - (b - MARGIN)
    x[:, y0:y0 + r1 - r0, x0:x0 + c1 - c0] = torch.from_numpy(v.reshape(r1 - r0, c1 - c0, -1)).to(device).permute(2, 0, 1)
    return torch.nan_to_num((x - mean[0]) / std[0], nan=0.0, posinf=0.0, neginf=0.0)


def tiles_of_block(a, b, needed):
    """Tile start positions (global pixels) overlapping the core; if `needed` (core-sized bool array) is given, only those
    that overlap a True pixel."""
    out = []
    if needed is not None:
        cum = np.zeros((CORE + 1, CORE + 1), np.int64)
        cum[1:, 1:] = np.cumsum(np.cumsum(needed, 0), 1)
    for ta in range(a - MARGIN, a + CORE, STEP):
        for tb in range(b - MARGIN, b + CORE, STEP):
            if ta < 0 or tb < 0:
                continue
            if needed is not None:
                i0, i1 = max(ta - a, 0), min(ta - a + TILE, CORE)
                j0, j1 = max(tb - b, 0), min(tb - b + TILE, CORE)
                if cum[i1, j1] - cum[i0, j1] - cum[i1, j0] + cum[i0, j0] == 0:
                    continue
            out.append((ta, tb))
    return out


def predict_block(nets, x, a, b, tiles, blend, amp=True):
    """{name: (members, CORE, CORE) blended pixel maps (float32, on the GPU)} for the core block."""
    sums = {n.name: torch.zeros((5, REGION, REGION), device=x.device) for n in nets}
    norm = torch.zeros((REGION, REGION), device=x.device)
    for s in range(0, len(tiles), BATCH):
        chunk = tiles[s:s + BATCH]
        pos = [(ta - a + MARGIN, tb - b + MARGIN) for ta, tb in chunk]
        xb = torch.stack([x[:, i:i + TILE, j:j + TILE] for i, j in pos])
        for n in nets:
            out = n.forward(xb, amp) * blend
            for t, (i, j) in enumerate(pos):
                sums[n.name][:, i:i + TILE, j:j + TILE] += out[:, t]
        for i, j in pos:
            norm[i:i + TILE, j:j + TILE] += blend
    sl = slice(MARGIN, MARGIN + CORE)
    return {k: v[:, sl, sl] / norm[sl, sl].clamp_min(1e-12) for k, v in sums.items()}


# ------------------------------------------------------------------ gate
def gate_blocks(cells):
    """Core blocks for the gate, chosen from non-test cells (see the docstring); returns (blocks, why)."""
    c = cells[cells["set"] != "test"].copy()
    c["ba"], c["bb"] = c.win_row0 // CORE * CORE, c.win_col0 // CORE * CORE
    chosen = {}
    top = c.assign(k=c.win_row0 + c.win_col0).nsmallest(1, "k").iloc[0]
    bot = c.assign(k=c.win_row0 + c.win_col0).nlargest(1, "k").iloc[0]
    chosen[(int(top.ba), int(top.bb))] = "grid start (smallest row + column)"
    chosen[(int(bot.ba), int(bot.bb))] = "grid end (largest row + column)"
    cross = c[(c.win_row0 % CORE >= CORE - 2) | (c.win_col0 % CORE >= CORE - 2)]
    for _, r in cross.sample(min(3, len(cross)), random_state=0).iterrows():
        for da in (0, CORE if r.win_row0 % CORE >= CORE - 2 else 0):
            for db in (0, CORE if r.win_col0 % CORE >= CORE - 2 else 0):
                chosen[(int(r.ba) + da, int(r.bb) + db)] = "window crosses a core border (both blocks)"
    dense = c.groupby(["ba", "bb"]).size().nlargest(2)
    for (ba, bb), _ in dense.items():
        chosen.setdefault((int(ba), int(bb)), "most labelled cells")
    return chosen


def gate(nets, pkg, grid, mean, std, device):
    cells = pd.read_csv(pkg.path / "cells.csv")
    chosen = gate_blocks(cells)
    print(f"gate: {len(chosen)} blocks: " + "; ".join(f"{k} {v}" for k, v in chosen.items()), flush=True)
    blend = torch.from_numpy(pkg.G.blend_weights().astype("float32")).to(device)
    maps = {16: {}, 32: {}}
    for (a, b) in chosen:
        x = read_region(grid, mean, std, a, b, device)
        tiles = tiles_of_block(a, b, None)
        for bits, amp in ((16, True), (32, False)):
            maps[bits][(a, b)] = {k: v.cpu().numpy() for k, v in predict_block(nets, x, a, b, tiles, blend, amp).items()}
    report = {}
    c = cells[cells["set"] != "test"]
    for n in nets:
        stats = {16: [], 32: []}
        between = []
        for k in range(5):
            saved = pd.read_csv(RUNS[n.name] / f"{n.name}_main_m{k}" / "pred.csv").merge(
                c[D.KEY + ["win_row0", "win_col0"]], on=D.KEY, validate="1:1")
            for _, r in saved.iterrows():
                r0, c0, w = pkg.cells.window(int(r.cell_row), int(r.cell_col))
                rr, cc = r0 + np.repeat(np.arange(3), 3), c0 + np.tile(np.arange(3), 3)
                blocks = {(int(i) // CORE * CORE, int(j) // CORE * CORE) for i, j in zip(rr, cc)}
                if not blocks <= set(chosen):
                    continue
                vals = {}
                for bits in (16, 32):
                    px = np.array([maps[bits][(int(i) // CORE * CORE, int(j) // CORE * CORE)][n.name][k, int(i) % CORE, int(j) % CORE]
                                   for i, j in zip(rr, cc)])
                    vals[bits] = float((px * w.ravel()).sum() / w.sum())
                stats[16].append(vals[16] - r.pred)
                stats[32].append(vals[32] - r.pred)
                between.append(vals[16] - vals[32])
        rec = {}
        for bits in (16, 32):
            d = np.abs(np.array(stats[bits]))
            rec[f"fp{bits}_vs_saved"] = {"cells_x_members": int(len(d)), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
                                         "mean_signed": float(np.mean(stats[bits]))}
        rec["fp16_vs_fp32_max_abs"] = float(np.abs(between).max())
        report[n.name] = rec
        ok = rec["fp16_vs_saved"]["max_abs"] < GATE_MAX and rec["fp16_vs_saved"]["mean_abs"] < GATE_MEAN
        print(f"gate {n.name}: {json.dumps(rec)}  ->  {'PASSED' if ok else 'FAILED'} (limits {GATE_MAX} / {GATE_MEAN} Mg/ha)", flush=True)
        rec["passed"] = bool(ok)
    return {"weights_sha256": {n.name: n.weight_sha for n in nets}, "blocks": {f"{a},{b}": why for (a, b), why in chosen.items()}, "limits": {"max_abs": GATE_MAX, "mean_abs": GATE_MEAN},
            "results": report}


# ------------------------------------------------------------------ run
def mangrove_blocks(mask):
    """All core blocks that hold a mangrove pixel, with the mangrove count of each."""
    out = []
    for a in range(0, mask.height, CORE):
        strip = mask.read(1, window=Window(0, a, mask.width, min(CORE, mask.height - a))) == 1
        for b in range(0, mask.width, CORE):
            k = int(strip[:, b:b + CORE].sum())
            if k:
                out.append((a, b, k))
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gate", action="store_true")
    g.add_argument("--timing", action="store_true")
    g.add_argument("--run", action="store_true")
    mode = ap.parse_args()
    assert torch.cuda.is_available(), "a CUDA GPU is needed"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    pkg = D.Package(PACKAGE)
    stats_file = json.loads((PACKAGE / "norm_stats.json").read_text())["stats"]
    assert list(PB.CHANNELS) == list(pkg.channels), "channel order differs between the raster reader and the package"
    mean, std = pkg.stats(None, device)
    assert np.allclose(mean.flatten().cpu().numpy(), [stats_file[c]["mean"] for c in pkg.channels], rtol=1e-6)
    cfg = UT.load_config()
    nets = [Net(n, pkg, cfg, device) for n in ("attention_unet", "nested_unet")]
    print("weights loaded and checked against the package and the training code", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    with rasterio.open(PB.MASK) as grid:
        if mode.gate:
            rec = gate(nets, pkg, grid, mean, std, device)
            (OUT / "unet_gate.json").write_text(json.dumps(rec, indent=1))
            return
        blend = torch.from_numpy(pkg.G.blend_weights().astype("float32")).to(device)
        blocks = mangrove_blocks(grid)
        print(f"{len(blocks)} core blocks hold mangrove ({sum(k for _, _, k in blocks):,} pixels)", flush=True)
        if mode.timing:
            pick = [max(blocks, key=lambda t: t[2]), min(blocks, key=lambda t: abs(t[2] - 50_000))]
            for a, b, k in pick:
                inside = grid.read(1, window=Window(b, a, min(CORE, grid.width - b), min(CORE, grid.height - a))) == 1
                need = np.zeros((CORE, CORE), bool)
                need[:inside.shape[0], :inside.shape[1]] = inside
                tiles = tiles_of_block(a, b, need)
                t0 = time.perf_counter()
                x = read_region(grid, mean, std, a, b, device)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                predict_block(nets, x, a, b, tiles, blend)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                print(f"block ({a},{b}) {k:,} mangrove px: {len(tiles)} tiles; read {t1 - t0:.1f} s, predict {t2 - t1:.1f} s "
                      f"({(t2 - t1) / len(tiles):.3f} s per tile for both models x 5 members); peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
                      flush=True)
            return
        gate_file = OUT / "unet_gate.json"
        assert gate_file.exists(), "run --gate first"
        gate_rec = json.loads(gate_file.read_text())
        assert all(r["passed"] for r in gate_rec["results"].values()), "the gate did not pass"
        assert gate_rec.get("weights_sha256") == {n.name: n.weight_sha for n in nets}, "the gate was made with other weights: run --gate again"
        run_all(nets, pkg, grid, mean, std, device, blend, blocks)


def run_all(nets, pkg, grid, mean, std, device, blend, blocks):
    profile = dict(driver="GTiff", width=grid.width, height=grid.height, count=1, dtype="float32", crs=grid.crs,
                   transform=grid.transform, nodata=NODATA, tiled=True, blockxsize=512, blockysize=512, compress="deflate",
                   predictor=3)
    names = [f"{n.name}_{kind}" for n in nets for kind in ("agb", "std")]
    header = "# " + json.dumps({"weights": {n.name: n.weight_sha for n in nets}, "package": pkg.sha, "code": UT.code_sha()}, sort_keys=True)
    lines = DONE.read_text().split("\n") if DONE.exists() else []
    done = {x for x in lines[1:] if x}
    resume = bool(done) and all((OUT / f"{n}.part.tif").exists() for n in names)
    if resume:
        assert lines[0] == header, "unet_blocks_done.txt comes from other weights, code or package: delete it and the .part.tif files to start again"
    else:
        done = set()
        DONE.write_text(header + "\n")
    files = {n: rasterio.open(OUT / f"{n}.part.tif", "r+" if resume else "w", **({} if resume else profile)) for n in names}
    summary = {n: {"sum": 0.0, "min": np.inf, "max": -np.inf, "negative": 0, "count": 0} for n in names}
    seconds, n_tiles, t0 = 0.0, 0, time.perf_counter()
    for i, (a, b, k) in enumerate(blocks, 1):
        w = Window(b, a, min(CORE, grid.width - b), min(CORE, grid.height - a))
        inside = grid.read(1, window=w) == 1
        if f"{a},{b}" in done:
            continue
        need = np.zeros((CORE, CORE), bool)
        need[:inside.shape[0], :inside.shape[1]] = inside
        tiles = tiles_of_block(a, b, need)
        t = time.perf_counter()
        x = read_region(grid, mean, std, a, b, device)
        maps = predict_block(nets, x, a, b, tiles, blend)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - t
        n_tiles += len(tiles)
        for n in nets:
            m = maps[n.name][:, :inside.shape[0], :inside.shape[1]]
            for kind, v in (("agb", m.mean(0)), ("std", m.std(0, unbiased=False))):
                arr = v.cpu().numpy()
                assert np.isfinite(arr[inside]).all(), f"{n.name}_{kind}: non-finite values in block ({a},{b})"
                block = np.where(inside, arr, NODATA).astype("float32")
                files[f"{n.name}_{kind}"].write(block, 1, window=w)
                vals = arr[inside].astype("float64")
                s = summary[f"{n.name}_{kind}"]
                s["sum"] += float(vals.sum())
                s["min"], s["max"] = min(s["min"], float(vals.min())), max(s["max"], float(vals.max()))
                s["negative"] += int((vals < 0).sum())
                s["count"] += int(inside.sum())
        with open(DONE, "a") as f:
            f.write(f"{a},{b}\n")
        print(f"block {i}/{len(blocks)} ({a},{b}): {len(tiles)} tiles, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    for f in files.values():
        f.close()
    for n in names:
        (OUT / f"{n}.part.tif").replace(OUT / f"{n}.tif")
    expected = sum(k for _, _, k in blocks)
    if not resume:
        assert all(s["count"] == expected for s in summary.values()), "the number of mapped pixels differs from the mask"
    # after a resumed run, count the valid pixels of the four files against the mask before using them (a crash can lose blocks)
    record = {"mangrove_pixels": expected, "tiles_predicted_this_session": n_tiles, "predict_s_this_session": seconds,
              "summary": {n: {**s, "mean": s["sum"] / s["count"] if s["count"] else None} for n, s in summary.items()},
              "weights_sha256": {n.name: n.weight_sha for n in nets}, "package_manifest_sha256": pkg.sha,
              "training_code_sha256": {n.name: sorted(n.codes) for n in nets}, "current_code_sha256": UT.code_sha(), "versions": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)},
              "note": "summary covers the blocks of this session only (resume: earlier blocks are not included)"}
    (OUT / "unet_maps.json").write_text(json.dumps(record, indent=1, default=float))
    print(json.dumps({k: record[k] for k in ("mangrove_pixels", "tiles_predicted_this_session")}), flush=True)


if __name__ == "__main__":
    main()
