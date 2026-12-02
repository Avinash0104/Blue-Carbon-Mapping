"""Train ONE U-Net (one job) with early stopping, save-and-resume and run times. Normally started by unet_run.py.

    python unet_train.py --package P --job job.json --out runs/ [--deadline unix_seconds]

Job folder runs/<job id>/:
    job.json      the job, settings and hashes (resume is refused if any of them changed)
    last.pt       everything needed to continue (written after every epoch, removed when done)
    best.pt       weights of the best epoch (lowest RMSE on the stop cells)
    history.csv   per epoch: training loss, stop RMSE (Mg/ha), learning rate, seconds
    pred.csv      predicted biomass (Mg/ha) of the job's target cells, from the best weights
    done.json     result and run times (exists only when the job is complete)
Exit code: 0 done, 3 paused at the deadline (run again to continue), anything else = error.

Training: AdamW, mixed precision, reduce-on-plateau, early stopping on the cell RMSE of the final output. Augmentation:
one of the 8 flips / 90-degree rotations per tile; the output is turned back before the loss, so label positions never
move. Shuffling and augmentation depend only on (seed, epoch), so a resumed run repeats an uninterrupted one.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import unet_blocks                                                  # noqa: E402
import unet_data as D                                               # noqa: E402
import unet_loss                                                    # noqa: E402

PAUSED = 3


def load_config(path=HERE / "unet.yaml"):
    return yaml.safe_load(Path(path).read_text())


def code_sha():
    """Hash of the training code (line endings ignored), recorded with every run."""
    h = hashlib.sha256()
    for f in sorted(list(HERE.glob("unet_*.py")) + list(HERE.glob("attunet/*.py")) + list(HERE.glob("unetpp/*.py"))):
        if f.name not in ("unet_collect.py", "unet_bundle.py"):
            h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


# ------------------------------------------------------------------ augmentation
def dihedral(x, t):
    """Transform t (0..7) of the last two axes: rotate by (t % 4) * 90 degrees, then flip if t >= 4."""
    x = torch.rot90(x, t % 4, (-2, -1))
    return torch.flip(x, (-1,)) if t >= 4 else x


def undo_dihedral(x, t):
    x = torch.flip(x, (-1,)) if t >= 4 else x
    return torch.rot90(x, -(t % 4), (-2, -1))


def augmented_outputs(model, x, transforms):
    """Run the model on transformed inputs and turn every output back to the original orientation."""
    xa = torch.empty_like(x)
    groups = [(t, torch.nonzero(transforms == t)[:, 0]) for t in range(8)]
    for t, idx in groups:
        if len(idx):
            xa[idx] = dihedral(x[idx], t)
    outputs = []
    for out in model(xa):
        back = torch.empty_like(out)
        for t, idx in groups:
            if len(idx):
                back[idx] = undo_dihedral(out[idx], t)
        outputs.append(back)
    return outputs


def epoch_plan(n_tiles, batch, seed, epoch):
    """Shuffled batches of tile ids and one transform per tile. A last batch of 1 joins the previous one (batch norm)."""
    rng = np.random.default_rng([seed, epoch])
    order, transforms = rng.permutation(n_tiles), rng.integers(0, 8, n_tiles)
    cuts = list(range(0, n_tiles, batch)) + [n_tiles]
    if len(cuts) > 2 and cuts[-1] - cuts[-2] == 1:
        del cuts[-2]
    return [(order[a:b], transforms[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


def save_atomic(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def device_name(device):
    return torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"


# ------------------------------------------------------------------ one job
def run_job(pkg, job, cfg, out_root, device=None, deadline=None, data_on="auto", log=print, allow_code_change=False):
    """Returns 'done' or 'paused'. job: id, model, mode, member, fold, lr, lam, seed [, trial: {max_epochs, max_tiles}]."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = Path(out_root) / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    trial = job.get("trial") or {}
    max_epochs = int(trial.get("max_epochs") or cfg["max_epochs"])
    record = {"job": job, "config": cfg, "manifest_sha256": pkg.sha}
    saved = folder / "job.json"
    if saved.exists():
        old = json.loads(saved.read_text())
        for k in record:
            if old[k] != record[k]:
                raise SystemExit(f"{job['id']}: the {k} differs from the one this folder was started with; "
                                 f"delete {folder} only if you mean to start it again")
        if old["code_sha256"] != code_sha() and not (folder / "done.json").exists():
            if not allow_code_change:
                raise SystemExit(f"{job['id']}: the training code changed since this job was started. Upload the old code, delete "
                                 f"{folder} to start it again, or pass --allow-code-change if the change cannot affect results")
            log(f"{job['id']}: WARNING: continuing with changed training code (--allow-code-change)")
    else:
        saved.write_text(json.dumps({**record, "code_sha256": code_sha()}, indent=1))
    if (folder / "done.json").exists():
        return "done"

    table, bins, stats_fold = D.job_cells(pkg, job)
    if pkg.blocks is None:
        pkg.load(device, data_on)
    mean, std = pkg.stats(stats_fold, device)
    tiles = D.TrainTiles(pkg, table, bins, trial.get("max_tiles"))
    stop_rows, target_rows = table[table["stop"]], table[table.target]
    stopper = D.Predictor(pkg, stop_rows)
    stop_obs = stop_rows.agb.to_numpy()

    torch.manual_seed(job["seed"])
    model = unet_blocks.build(job["model"], len(pkg.channels), cfg["channels"], cfg["n_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=cfg["lr_factor"], patience=cfg["lr_patience"])
    amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def autocast():
        return torch.autocast(device.type, dtype=torch.float16, enabled=amp)

    def pixels(x):                                       # final output, biomass channel, in Mg/ha
        with autocast():
            out = model(x)[-1][:, 0]
        return out.float() * bins["std"] + bins["mean"]

    state = {"epoch": 0, "best": math.inf, "best_epoch": 0, "bad": 0, "fit_s": 0.0, "val_s": 0.0, "sessions": 0, "history": []}
    last = folder / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimiser"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        log(f"{job['id']}: resuming after epoch {state['epoch']} (best {state['best']:.2f})")
    state["sessions"] += 1
    log(f"{job['id']}: {len(tiles)} training tiles, {int(table.fit.sum())} fit / {len(stop_rows)} stop / {len(target_rows)} target cells, "
        f"{device_name(device)}, data on {pkg.blocks.device}")

    last_epoch_s = 0.0
    while state["epoch"] < max_epochs and state["bad"] < cfg["patience"]:
        if deadline and time.time() + 1.15 * last_epoch_s >= deadline:
            log(f"{job['id']}: paused after epoch {state['epoch']} (time limit)")
            return "paused"
        t0 = time.perf_counter()
        epoch = state["epoch"] + 1
        model.train()
        losses = []
        for ids, transforms in epoch_plan(len(tiles), cfg["batch"], job["seed"], epoch):
            block_ids, cells = tiles.batch(ids, device)
            x = pkg.batch_inputs(block_ids, mean, std, device)
            opt.zero_grad(set_to_none=True)
            with autocast():
                outputs = augmented_outputs(model, x, torch.from_numpy(transforms).to(device))
            loss = unet_loss.total_loss(outputs, cells, job["lam"], cfg["huber_delta"])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach())
        train_loss = float(torch.stack(losses).mean())
        t1 = time.perf_counter()
        model.eval()
        pred = stopper(pkg, pixels, mean, std, device, cfg["predict_batch"])
        rmse = float(np.sqrt(np.mean((pred - stop_obs) ** 2)))
        if not (math.isfinite(train_loss) and math.isfinite(rmse)):
            raise SystemExit(f"{job['id']}: loss or RMSE is not finite at epoch {epoch}")
        sched.step(rmse)
        t2 = time.perf_counter()
        if rmse < state["best"]:
            state.update(best=rmse, best_epoch=epoch, bad=0)
            save_atomic(model.state_dict(), folder / "best.pt")
        else:
            state["bad"] += 1
        last_epoch_s = t2 - t0
        state["epoch"] = epoch
        state["fit_s"] += last_epoch_s
        state["val_s"] += t2 - t1
        state["history"].append({"epoch": epoch, "train_loss": train_loss, "stop_rmse": rmse,
                                 "lr": opt.param_groups[0]["lr"], "seconds": last_epoch_s})
        save_atomic({"model": model.state_dict(), "optimiser": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), "state": state}, last)
        pd.DataFrame(state["history"]).to_csv(folder / "history.csv", index=False)
        log(f"{job['id']}: epoch {epoch}/{max_epochs}  loss {train_loss:.4f}  stop RMSE {rmse:.2f}  "
            f"best {state['best']:.2f} (epoch {state['best_epoch']})  {last_epoch_s:.0f} s")

    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True))
    model.eval()
    predictor = D.Predictor(pkg, target_rows)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred = predictor(pkg, pixels, mean, std, device, cfg["predict_batch"])
    predict_s = time.perf_counter() - t0
    assert np.isfinite(pred).all()
    target_rows[D.KEY].assign(pred=pred).to_csv(folder / "pred.csv", index=False)
    done = {**record, "code_sha256": code_sha(), "best_rmse": state["best"], "best_epoch": state["best_epoch"],
            "epochs": state["epoch"], "sessions": state["sessions"], "fit_cells": int(table.fit.sum()),
            "stop_cells": len(stop_rows), "training_tiles": len(tiles),
            "fit_s": state["fit_s"], "val_s": state["val_s"], "predict_cells": len(target_rows), "predict_s": predict_s,
            "device": device_name(device), "data_on": str(pkg.blocks.device),
            "peak_gpu_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None, "shared_gpu_jobs": job.get("shared", 1),
            "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                         "python": platform.python_version()}}
    tmp = folder / "done.json.tmp"
    tmp.write_text(json.dumps(done, indent=1))
    os.replace(tmp, folder / "done.json")
    last.unlink(missing_ok=True)                                     # only needed to resume
    if job["mode"] == "tune":
        (folder / "best.pt").unlink(missing_ok=True)                 # tuning weights are never used again
    log(f"{job['id']}: done: best stop RMSE {state['best']:.2f} at epoch {state['best_epoch']}")
    return "done"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--job", required=True, help="json file with the job")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE / "unet.yaml"))
    ap.add_argument("--deadline", type=float, default=None, help="unix time: pause before this")
    ap.add_argument("--data-on", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--allow-code-change", action="store_true", help="resume a job although the training code changed")
    a = ap.parse_args()
    job = json.loads(Path(a.job).read_text())
    result = run_job(D.Package(a.package), job, load_config(a.config), a.out, deadline=a.deadline, data_on=a.data_on,
                     log=lambda s: print(s, flush=True), allow_code_change=a.allow_code_change)
    sys.exit(0 if result == "done" else PAUSED)


if __name__ == "__main__":
    main()
