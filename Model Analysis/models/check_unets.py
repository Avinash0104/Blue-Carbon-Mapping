"""Checks for the U-Net code on a small synthetic package (CPU, temporary folder; nothing written to data/).

    python models/check_unets.py            (from the Model Analysis folder)
"""
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREP = ROOT.parent / "Data Preparation" / "code" / "processing"
sys.path[:0] = [str(HERE), str(HERE / "unets"), str(ROOT / "evaluation")]
import unet_blocks                                                  # noqa: E402
import collect_runs as C                                            # noqa: E402
import unet_data as D                                               # noqa: E402
import unet_loss                                                    # noqa: E402
import unet_run as R                                                # noqa: E402
import unet_train as T                                              # noqa: E402

CPU = torch.device("cpu")


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except (AssertionError, SystemExit):
        return True
    return False


def make_package(root, seed=0):
    """A package like pack.py makes, over a 320 x 320 pixel area with 120 cells."""
    rng = np.random.default_rng(seed)
    pkg = root / "package"
    (pkg / "code").mkdir(parents=True)
    for src in (PREP / "gedi" / "cells.py", PREP / "features" / "channels.py", PREP / "features" / "normalise.py",
                PREP / "tiles" / "geometry.py"):
        shutil.copy2(src, pkg / "code" / src.name)
    sys.path.insert(0, str(pkg / "code"))
    import cells
    import geometry as G
    from channels import CHANNELS
    ij = rng.permutation(np.array([(i, j) for i in range(30, 100, 3) for j in range(30, 100, 3)]))[:120]
    win = np.array([cells.window(i, j)[:2] for i, j in ij])
    blocks = G.blocks_needed(win[:, 0], win[:, 1])
    arr = rng.normal(5, 2, (len(blocks), 21, 64, 64)).astype("float32")
    arr[:, 17:19][rng.random((len(blocks), 2, 64, 64)) < 0.05] = np.nan
    np.save(pkg / "blocks.npy", arr)
    pd.DataFrame(blocks, columns=["block_row", "block_col"]).to_csv(pkg / "blocks.csv", index=False)
    n = len(ij)
    split = np.array(["test"] * 20 + ["val"] * 20 + ["train"] * (n - 40))
    pool = split != "test"
    cv, tun = np.full(n, -1), np.full(n, -1)
    cv[pool], tun[pool] = np.arange(pool.sum()) % 5, rng.permutation(np.arange(pool.sum()) % 5)
    agb = rng.uniform(70, 600, n)
    base = pd.DataFrame({"cell_row": ij[:, 0], "cell_col": ij[:, 1]})
    main = base.assign(set=split, win_row0=win[:, 0], win_col0=win[:, 1], cv_fold=cv, tuning_fold=tun,
                       agb_main=np.where(pool, agb, np.nan))
    main.to_csv(pkg / "cells.csv", index=False)
    fold = np.arange(n) % 5
    sp = base.assign(win_row0=win[:, 0], win_col0=win[:, 1], agb_main=agb, fold=fold)
    for f in range(5):
        role = np.where(fold == f, "test", "train")
        role[np.nonzero(role == "train")[0][:5]] = "buffer"
        stop = np.full(n, -1)
        stop[role == "train"] = np.arange((role == "train").sum()) % 5
        sp[f"role_{f}"], sp[f"stop_{f}"] = role, stop
    sp.to_csv(pkg / "spatial.csv", index=False)
    stats = {"channels": CHANNELS, "stats": {c: {"mean": 5.0 + 0.1 * k, "std": 2.0} for k, c in enumerate(CHANNELS)}}
    for name in ["norm_stats.json"] + [f"norm_stats_fold{f}.json" for f in range(5)]:
        (pkg / name).write_text(json.dumps(stats))
    lab = {"mean": 300.0, "std": 150.0, "edges": [120.0, 180.0, 240.0, 320.0, 420.0, 520.0]}
    (pkg / "bins.json").write_text(json.dumps({"main": lab, "spatial": {str(f): lab for f in range(5)}}))
    files = {p.relative_to(pkg).as_posix(): D.sha(p) for p in pkg.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    (pkg / "manifest.json").write_text(json.dumps({"channels": CHANNELS, "files": files}))
    return pkg, main, sp


def small_config():
    cfg = T.load_config()
    return {**cfg, "channels": [8, 16, 24, 32], "batch": 4, "predict_batch": 8, "max_epochs": 3, "patience": 20}


def main():
    torch.set_num_threads(4)
    # ---- augmentation: all 8 transforms are different and are undone exactly
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    assert all(torch.equal(T.undo_dihedral(T.dihedral(x, t), t), x) for t in range(8))
    assert len({tuple(T.dihedral(x, t).flatten().tolist()) for t in range(8)}) == 8
    identity = lambda inp: [inp[:, :1] * 2]
    out = T.augmented_outputs(identity, x, torch.tensor([3, 6]))
    assert torch.equal(out[0], x[:, :1] * 2), "outputs must come back in the original orientation"
    plan = T.epoch_plan(33, 4, 1, 5)
    assert sorted(np.concatenate([p[0] for p in plan])) == list(range(33)) and min(len(p[0]) for p in plan) > 1
    again = T.epoch_plan(33, 4, 1, 5)
    assert all((a == c).all() and (b == d).all() for (a, b), (c, d) in zip(plan, again))
    assert (T.epoch_plan(33, 4, 1, 6)[0][0] != plan[0][0]).any()

    # ---- models: shapes, parameter counts of the real size, shared encoder, gate weights
    for name, n_out, millions in (("attention_unet", 1, 7.84), ("nested_unet", 3, 8.8)):
        m = unet_blocks.build(name, 21, [64, 128, 256, 512], 7)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        assert abs(n - millions) < 0.1, (name, n)
        with torch.no_grad():
            outs = m.eval()(torch.zeros(1, 21, 128, 128))
        assert len(outs) == n_out and all(o.shape == (1, 8, 128, 128) for o in outs)
    a, b = (unet_blocks.build(nm, 21, [8, 16, 24, 32], 7) for nm in ("attention_unet", "nested_unet"))
    assert [p.shape for p in a.encoder.parameters()] == [p.shape for p in b.encoder.parameters()]
    gate = a.gates[0]
    w = gate.weights(torch.randn(2, 8, 16, 16), torch.randn(2, 16, 8, 8))
    assert w.shape == (2, 1, 16, 16) and (w > 0).all() and (w < 1).all()
    assert len(a.gates) == 3 and gate.w_x.kernel_size == (1, 1) and gate.w_x.out_channels == 4
    torch.manual_seed(0)
    deep = b(torch.randn(2, 21, 32, 32))
    sum(o.pow(2).mean() for o in deep).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in b.parameters()), "every UNet++ node must get gradient"

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pkg_dir, main_df, sp = make_package(d)
        pkg = D.Package(pkg_dir, verify=True)
        pkg.load(CPU, "cpu")
        import cells
        from normalise import normalise

        # ---- inputs: a tile is its 4 blocks, normalised exactly as normalise.py does
        mean, std = pkg.stats(None, CPU)
        tile = next(iter(pkg.G.tiles_overlapping(main_df.win_row0[0], main_df.win_col0[0])))
        x = pkg.batch_inputs(pkg.tile_blocks([tile]), mean, std, CPU)[0].numpy()
        arr = np.load(pkg_dir / "blocks.npy")
        for (br, bc), (dr, dc) in zip(pkg.G.blocks_of_tile(*tile), [(0, 0), (0, 64), (64, 0), (64, 64)]):
            raw = arr[pkg.index[br, bc]].reshape(21, -1).T
            want = normalise(pd.DataFrame(raw, columns=pkg.channels), pkg_dir / "norm_stats.json").to_numpy().T.reshape(21, 64, 64)
            assert np.allclose(x[:, dr:dr + 64, dc:dc + 64], want, atol=1e-5)

        # ---- prediction: a "model" that returns one input channel must give cells.cell_mean of that channel (blend + indices)
        full = np.zeros((21, 384, 384), "float32")
        z = np.nan_to_num((arr - mean.numpy()) / std.numpy(), nan=0.0)
        for (br, bc), i in pkg.index.items():
            full[:, br * 64:br * 64 + 64, bc * 64:bc * 64 + 64] = z[i]
        pred = D.Predictor(pkg, main_df)(pkg, lambda v: v[:, 4], mean, std, CPU, 5)
        want = [cells.cell_mean(full[4:5], i, j)[0] for i, j in zip(main_df.cell_row, main_df.cell_col)]
        assert np.allclose(pred, want, atol=1e-5)
        assert np.allclose(D.Predictor(pkg, main_df)(pkg, lambda v: torch.full_like(v[:, 0], 7.0), mean, std, CPU, 3), 7.0)

        # ---- job cells: who is fitted, stopped and predicted
        job = {"id": "j", "model": "attention_unet", "mode": "main", "member": 2, "fold": None, "lr": 1e-3, "lam": 0.2, "seed": 2}
        table, bins, _ = D.job_cells(pkg, job)
        assert (table.fit == ((main_df.cv_fold >= 0) & (main_df.cv_fold != 2))).all() and (table.stop == (main_df.cv_fold == 2)).all()
        assert table.target.all() and table.agb[~(table.fit | table.stop)].isna().all()
        t2 = D.job_cells(pkg, {**job, "mode": "tune"})[0]
        assert (t2.stop == (main_df.tuning_fold == 0)).all() and (t2.target == t2["stop"]).all() \
            and not (t2.fit & (main_df["set"] == "test")).any()
        t3 = D.job_cells(pkg, {**job, "mode": "spatial", "fold": 1, "member": 4})[0]
        assert (t3.target == (sp.fold == 1)).all() and (t3["stop"] == (sp.stop_1 == 4)).all() \
            and (t3.fit == ((sp.stop_1 >= 0) & (sp.stop_1 != 4))).all() and t3.agb[sp.fold == 1].isna().all()

        # ---- training tiles: whole windows only, each fit cell weighs 1 in total, classes and scaling from the bins
        tt = D.TrainTiles(pkg, table, bins)
        assert np.allclose(np.bincount(tt.cell, tt.cell_weight.numpy()), 1) and len(np.unique(tt.cell)) == table.fit.sum()
        assert (tt.r >= 0).all() and (tt.r <= 125).all() and (tt.c >= 0).all() and (tt.c <= 125).all()
        fit = table[table.fit].reset_index(drop=True)
        assert np.allclose(tt.y.numpy() * 150 + 300, fit.agb.to_numpy()[tt.cell], atol=1e-3)
        assert (tt.cls.numpy() == np.digitize(fit.agb.to_numpy()[tt.cell], bins["edges"])).all()

        # ---- loss: equals a hand calculation for single cells; outputs are averaged
        torch.manual_seed(1)
        o = torch.randn(len(tt.tiles[:3]), 8, 128, 128)
        _, batch = tt.batch(np.array([0, 1, 2]), CPU)
        got = float(unet_loss.cell_loss(o, batch, 0.5, 1.0))
        num = den = 0.0
        for k in range(len(batch["y"])):
            p, r, c = int(batch["pos"][k]), int(batch["r"][k]), int(batch["c"][k])
            win = o[p, :, r:r + 3, c:c + 3].reshape(8, 9).double()
            wk = batch["w9"][k].double()
            e = float((win[0] * wk).sum() - batch["y"][k])
            huber = 0.5 * e * e if abs(e) <= 1 else abs(e) - 0.5
            prob = (torch.softmax(win[1:], 0) * wk).sum(1)
            ce = -float(torch.log(prob[batch["cls"][k]]))
            num += float(batch["cell_weight"][k]) * (huber + 0.5 * ce)
            den += float(batch["cell_weight"][k])
        assert abs(got - num / den) < 1e-5, (got, num / den)
        assert abs(float(unet_loss.total_loss([o, o, o], batch, 0.5, 1.0)) - got) < 1e-6

        # ---- leakage: changing every non-fit label (test, stop) changes neither the training targets nor the loss
        changed = pd.read_csv(pkg_dir / "cells.csv")
        other = ~((changed.cv_fold >= 0) & (changed.cv_fold != 2))
        changed.loc[other, "agb_main"] = changed.loc[other, "agb_main"] * 3 + 1
        pkg2_dir = d / "p2" / "package"
        shutil.copytree(pkg_dir, pkg2_dir)
        changed.to_csv(pkg2_dir / "cells.csv", index=False)
        tt2 = D.TrainTiles(pkg, D.job_cells(D.Package(pkg2_dir), job)[0], bins)
        assert torch.equal(tt.y, tt2.y) and torch.equal(tt.cls, tt2.cls) and tt.tiles == tt2.tiles
        assert raises(D.Package, pkg2_dir, verify=True), "a changed package file must be detected"

        # ---- training: resume equals an uninterrupted run
        cfg = small_config()
        base = {**job, "id": "full"}
        assert T.run_job(pkg, base, cfg, d / "runs", CPU, data_on="cpu", log=lambda s: None) == "done"
        part = {**job, "id": "part"}
        real_time, ticks = T.time, iter([0.0, 1e12])
        # a clock seen by unet_train only (patching the time module would affect other libraries too)
        T.time = types.SimpleNamespace(time=lambda: next(ticks), perf_counter=real_time.perf_counter)   # deadline passes before epoch 2
        try:
            assert T.run_job(pkg, part, cfg, d / "runs", CPU, deadline=1e11, data_on="cpu", log=lambda s: None) == "paused"
        finally:
            T.time = real_time
        assert (d / "runs" / "part" / "last.pt").exists() and len(pd.read_csv(d / "runs" / "part" / "history.csv")) == 1
        assert raises(T.run_job, pkg, {**part, "lr": 5e-4}, cfg, d / "runs", CPU), "resume with other settings must be refused"
        assert T.run_job(pkg, part, cfg, d / "runs", CPU, data_on="cpu", log=lambda s: None) == "done"
        h1, h2 = (pd.read_csv(d / "runs" / n / "history.csv") for n in ("full", "part"))
        assert np.allclose(h1.stop_rmse, h2.stop_rmse, rtol=1e-4) and np.allclose(h1.train_loss, h2.train_loss, rtol=1e-4)
        p1, p2 = (pd.read_csv(d / "runs" / n / "pred.csv") for n in ("full", "part"))
        assert len(p1) == len(main_df) and np.allclose(p1.pred, p2.pred, rtol=1e-4)
        done = json.loads((d / "runs" / "part" / "done.json").read_text())
        assert done["sessions"] == 2 and done["epochs"] == 3 and done["fit_s"] > 0 and not (d / "runs" / "part" / "last.pt").exists()

        # ---- the network learns: on a few cells the loss falls clearly
        for name in ("attention_unet", "nested_unet"):
            torch.manual_seed(0)
            net = unet_blocks.build(name, 21, cfg["channels"], 7)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
            ids, batch = tt.batch(np.arange(4), CPU)
            xb = pkg.batch_inputs(ids, mean, std, CPU)
            first = None
            for _ in range(40):
                opt.zero_grad()
                loss = unet_loss.total_loss(net(xb), batch, 0.2, 1.0)
                loss.backward()
                opt.step()
                first = first or float(loss)
            assert float(loss) < 0.6 * first, (name, first, float(loss))

        # ---- runner: job lists and the choice of settings
        jobs = R.tune_jobs(cfg, R.MODELS)
        assert len(jobs) == 8 and len({j["id"] for j in jobs}) == 8
        assert raises(R.stage_jobs, "main", cfg, R.MODELS, d / "none", {}), "main needs finished tuning"
        runs = d / "all"
        for n, j in enumerate(jobs):
            (runs / j["id"]).mkdir(parents=True)
            best = (j["model"] == "attention_unet" and j["lr"] == 0.0003 and j["lam"] == 0.5) or \
                   (j["model"] == "nested_unet" and j["lr"] == 0.001 and j["lam"] == 0.2)
            (runs / j["id"] / "done.json").write_text(json.dumps({"job": j, "best_rmse": 50 if best else 90 + n}))
        main_jobs = R.stage_jobs("main", cfg, R.MODELS, runs, {})
        assert len(main_jobs) == 10 and all((j["lr"], j["lam"]) == ((0.0003, 0.5) if j["model"] == "attention_unet" else (0.001, 0.2))
                                            for j in main_jobs)
        sj = R.stage_jobs("spatial", cfg, R.MODELS, runs, {})
        assert len(sj) == 50 and [j["member"] for j in sj] == sorted(j["member"] for j in sj) \
            and {j["fold"] for j in sj[:10]} == set(range(5))

        # ---- collect: valid evaluation files; missing members, trial runs and other packages are refused
        split = main_df[["cell_row", "cell_col", "set"]]
        folds = sp[["cell_row", "cell_col", "fold"]]
        folds_path = d / "folds.csv"
        folds.to_csv(folds_path, index=False)

        def fake(job, rows, trial=False, manifest=pkg.sha):
            f = runs / job["id"]
            f.mkdir(parents=True, exist_ok=True)
            rows[["cell_row", "cell_col"]].assign(pred=100.0 + 10 * job["member"] + rows.cell_row).to_csv(f / "pred.csv", index=False)
            (f / "done.json").write_text(json.dumps({"job": {**job, **({"trial": {"max_epochs": 1}} if trial else {})},
                "config": cfg, "manifest_sha256": manifest, "code_sha256": "x", "fit_cells": 80, "fit_s": 1.0, "val_s": 0.1,
                "predict_cells": len(rows), "predict_s": 0.1, "epochs": 1, "best_epoch": 1, "sessions": 1, "device": "cpu",
                "shared_gpu_jobs": 1, "versions": {}}))

        col = C.Collector(runs, pkg_dir, cfg, out=d / "collected", split=split, folds=folds, folds_path=folds_path)
        for j in jobs:                                     # complete the tuning records, as real runs write them
            old = json.loads((runs / j["id"] / "done.json").read_text())
            (runs / j["id"] / "pred.csv").write_text("cell_row,cell_col,pred\n1,1,1.0\n")
            (runs / j["id"] / "done.json").write_text(json.dumps({**old, "config": cfg, "manifest_sha256": pkg.sha,
                "code_sha256": "x", "best_epoch": 1, "epochs": 2, "fit_s": 3.0, "device": "cpu"}))
        col.tune("nested_unet")
        best = json.loads((d / "collected" / "tuning" / "nested_unet_best.json").read_text())
        assert best["params"] == {"lr": 0.001, "lam": 0.2} and len(pd.read_csv(d / "collected" / "tuning" / "nested_unet_tuning.csv")) == 4
        att = [j for j in main_jobs if j["model"] == "attention_unet"]
        for j in att[:4]:
            fake(j, main_df)
        assert raises(col.main_run, "attention_unet"), "a missing member must be refused"
        fake(att[4], main_df, manifest="other")
        assert raises(col.main_run, "attention_unet"), "another package must be refused"
        fake(att[4], main_df)
        col.main_run("attention_unet")
        ens = pd.read_csv(d / "collected" / "predictions" / "attention_unet.csv")
        oof = pd.read_csv(d / "collected" / "predictions" / "attention_unet_oof.csv")
        assert len(ens) == len(main_df) and np.allclose(ens.pred, 120 + ens.cell_row) and np.allclose(ens.pred_std, np.std(np.arange(5) * 10))
        m = oof.merge(main_df, on=["cell_row", "cell_col"])
        assert len(oof) == (main_df["set"] != "test").sum() and np.allclose(m.pred, 100 + 10 * m.cv_fold + m.cell_row)
        real = C.Collector(runs, pkg_dir, cfg, split=split, folds=folds, folds_path=folds_path)
        fake(att[0], main_df, trial=True)
        assert raises(real.job, att[0]["id"], {}), "trial runs must not reach the real folders"
        for j in [j for j in sj if j["model"] == "attention_unet" and j["member"] < 3]:
            fake(j, sp[sp.fold == j["fold"]])
        col.spatial("attention_unet", allow_partial=True)         # the other U-Net has no spatial runs: it cannot limit this one
        side = json.loads((d / "collected" / "predictions_spatial" / "attention_unet.json").read_text())
        assert side["n_members"] == 3, side
        for j in [j for j in sj if j["model"] == "nested_unet" and j["member"] < 2]:
            fake(j, sp[sp.fold == j["fold"]])
        assert raises(col.spatial, "attention_unet"), "partial members need --allow-partial"
        col.spatial("attention_unet", allow_partial=True)         # attention_unet has 3, nested_unet 2: both must use 2
        s = pd.read_csv(d / "collected" / "predictions_spatial" / "attention_unet.csv")
        side = json.loads((d / "collected" / "predictions_spatial" / "attention_unet.json").read_text())
        assert len(s) == len(sp) and side["n_members"] == 2 and side["complete_folds"] == [0, 1, 2, 3, 4] \
            and np.allclose(s.pred, 105 + s.cell_row)

    # ---- runner: two workers in parallel, resume from an earlier folder, refusal of unfitting results, failure
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pkg_dir, _, _ = make_package(d)
        pkg = D.Package(pkg_dir)
        cfg = {**small_config(), "max_epochs": 1}
        cfg_path = d / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        jobs = R.tune_jobs(cfg, R.MODELS)[:3]
        status = R.schedule(jobs, pkg_dir, d / "out", [0, 1], None, cfg_path, "cpu")
        assert list(status.values()) == ["done"] * 3, status
        R.check_existing(d / "out", cfg, pkg.sha, {})
        assert raises(R.check_existing, d / "out", {**cfg, "batch": 2}, pkg.sha, {}), "other settings must be refused"
        assert raises(R.check_existing, d / "out", cfg, "other", {}), "another package must be refused"
        assert raises(R.check_existing, d / "out", cfg, pkg.sha, {"max_epochs": 1}), "trial and real runs must not mix"
        assert list(R.schedule(jobs, pkg_dir, d / "out", [None], None, cfg_path, "cpu").values()) == ["done"] * 3
        bad = {**jobs[0], "id": "bad", "mode": "nonsense"}
        assert R.schedule([bad, jobs[1]], pkg_dir, d / "out", [None], None, cfg_path, "cpu")["bad"] == "failed"

    # ---- the real package, if it is there: every job type can be set up, and no spatial training tile holds a held-out cell
    real_dir = ROOT / "data" / "unet" / "package"
    if (real_dir / "manifest.json").exists():
        pkg = D.Package(real_dir)
        sp = pd.read_csv(real_dir / "spatial.csv")
        for f in range(5):
            t, bins, _ = D.job_cells(pkg, {"mode": "spatial", "fold": f, "member": 0})
            tiles = set(D.TrainTiles(pkg, t, bins).tiles)
            held = {tl for r, c, fo in zip(sp.win_row0, sp.win_col0, sp.fold) if fo == f for tl in pkg.G.tiles_containing(r, c)}
            assert not tiles & held, f"spatial fold {f}: a training tile holds a held-out cell"
        for k in range(5):
            t, bins, _ = D.job_cells(pkg, {"mode": "main", "member": k})
            tt = D.TrainTiles(pkg, t, bins)
            assert np.allclose(np.bincount(tt.cell, tt.cell_weight.numpy()), 1) and t.target.sum() == 12638
        print(f"  real package: all job types set up ({len(tt)} training tiles for main member 4); "
              f"no spatial training tile holds a held-out cell")
    print("all U-Net checks passed")


if __name__ == "__main__":
    main()
