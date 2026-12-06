"""Turn the finished U-Net runs (downloaded from Kaggle) into the files the evaluation scripts read. Laptop only.

    python models/collect_runs.py --runs <folder> --stage tune      data/tuning/<model>_tuning.csv and _best.json
    python models/collect_runs.py --runs <folder> --stage main      data/predictions/<model>.csv, _oof.csv, _s<seed>.csv
    python models/collect_runs.py --runs <folder> --stage spatial   data/predictions_spatial/<model>.csv
    options: --models attention_unet nested_unet;  --allow-partial (spatial: use the members finished in all 5 folds, and say so)
             --out <folder> write everything under this folder instead (required for trial runs)
Run from the Model Analysis folder. Every run must come from the package on this laptop (same manifest hash) and from
the current unet.yaml. Timing goes to data/results/timing_<model>_<main|spatial>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / "unets"), str(ROOT / "evaluation")]
import predictions as P                                             # noqa: E402
import spatial as S                                                 # noqa: E402
import unet_data as D                                               # noqa: E402
import unet_run as R                                                # noqa: E402
import unet_train as T                                              # noqa: E402

KEY = P.KEY
PACKAGE = ROOT / "data" / "unet" / "package"


class Collector:
    def __init__(self, runs, package=PACKAGE, cfg=None, out=None, split=None, folds=None, folds_path=S.FOLDS_FILE,
                 allow_code_change=False):
        self.allow_code_change, self.codes = allow_code_change, set()
        self.runs, self.cfg = Path(runs), cfg or T.load_config()
        self.pkg = D.Package(package)
        self.trial_ok = out is not None
        base = Path(out) if out else ROOT / "data"
        self.dirs = {k: base / k for k in ("predictions", "predictions_spatial", "results", "tuning")}
        self.split = P.load_split() if split is None else split
        self.folds = S.load_folds(folds_path) if folds is None else folds
        self.folds_path = folds_path

    def job(self, name, expect):
        """(done record, predictions) of a finished job, checked against what it should be."""
        folder = self.runs / name
        if not (folder / "done.json").exists():
            raise SystemExit(f"{name}: not finished (no done.json in {folder})")
        d = json.loads((folder / "done.json").read_text())
        j = d["job"]
        assert d["manifest_sha256"] == self.pkg.sha, f"{name}: made with a different data package"
        assert d["config"] == self.cfg, f"{name}: made with different settings than unet.yaml"
        for k, v in expect.items():
            assert j.get(k) == v, f"{name}: {k} is {j.get(k)}, expected {v}"
        if j.get("trial") and not self.trial_ok:
            raise SystemExit(f"{name}: is a trial run; give --out to keep it away from the real results")
        self.codes.add(d["code_sha256"])
        assert len(self.codes) == 1 or self.allow_code_change, \
            f"{name}: runs were made with different versions of the training code (--allow-code-change to accept)"
        pred = pd.read_csv(folder / "pred.csv")
        assert not pred.duplicated(KEY).any() and np.isfinite(pred.pred).all(), f"{name}: bad predictions"
        return d, pred

    def settings(self, model):
        path = self.runs / "best_settings.json"
        if not path.exists():
            raise SystemExit(f"{path} not found")
        used = json.loads(path.read_text())[model]
        finished = [j for j in R.tune_jobs(self.cfg, [model]) if (self.runs / j["id"] / "done.json").exists()]
        if len(finished) == len(R.tune_jobs(self.cfg, [model])):
            best = R.best_settings(self.cfg, model, self.runs, {})
            assert (used["lr"], used["lam"]) == (best["lr"], best["lam"]), \
                f"{model}: best_settings.json ({used}) is not the best of the tuning runs ({best})"
        elif not self.trial_ok:
            raise SystemExit(f"{model}: the tuning runs are not all in {self.runs}, so the setting cannot be checked")
        return used

    def timing(self, model, mode, record):
        self.dirs["results"].mkdir(parents=True, exist_ok=True)
        path = self.dirs["results"] / f"timing_{model}_{mode}.json"
        path.write_text(json.dumps({"model": model, "mode": mode, "unit": "seconds, wall clock", **record}, indent=1))

    @staticmethod
    def member_times(d):
        return {"member": d["job"]["member"], "seed": d["job"]["seed"], "fit_cells": d["fit_cells"], "fit_s": d["fit_s"],
                "val_s": d["val_s"], "predict_cells": d["predict_cells"], "predict_s": d["predict_s"], "epochs": d["epochs"],
                "best_epoch": d["best_epoch"], "sessions": d["sessions"], "device": d["device"],
                "shared_gpu_jobs": d["shared_gpu_jobs"], "versions": d["versions"]}

    # ---------------------------------------------------------------- stages
    def tune(self, model):
        rows = []
        for j in R.tune_jobs(self.cfg, [model]):
            d, _ = self.job(j["id"], {"model": model, "mode": "tune", "lr": j["lr"], "lam": j["lam"]})
            rows.append({"lr": j["lr"], "lam": j["lam"], "tuning_rmse": d["best_rmse"], "best_epoch": d["best_epoch"],
                         "epochs": d["epochs"], "fit_s": d["fit_s"], "device": d["device"]})
        log = pd.DataFrame(rows).sort_values("tuning_rmse", ignore_index=True)
        best = log.iloc[0]
        self.dirs["tuning"].mkdir(parents=True, exist_ok=True)
        log.to_csv(self.dirs["tuning"] / f"{model}_tuning.csv", index=False)
        (self.dirs["tuning"] / f"{model}_best.json").write_text(json.dumps(
            {"model": model, "params": {"lr": float(best.lr), "lam": float(best.lam)}, "tuning_rmse": float(best.tuning_rmse),
             "grid": self.cfg["grid"], "seed": self.cfg["tune_seed"], "tuning_fold": 0, "manifest_sha256": self.pkg.sha}, indent=1))
        print(f"{model}: best lr {best.lr}, lambda {best.lam} (tuning-fold RMSE {best.tuning_rmse:.2f})")

    def main_run(self, model):
        s, seeds = self.settings(model), [int(x) for x in self.cfg["seeds"]]
        cells = pd.read_csv(self.pkg.path / "cells.csv")
        base = cells[KEY + ["set"]]
        assert len(base) == len(self.split)
        members, done = [], []
        for k, seed in enumerate(seeds):
            d, pred = self.job(f"{model}_main_m{k}", {"model": model, "mode": "main", "member": k, "seed": seed,
                                                      "lr": s["lr"], "lam": s["lam"]})
            m = base.merge(pred, on=KEY, how="left", validate="1:1")
            assert len(pred) == len(base) and m.pred.notna().all(), f"{model} member {k}: not every cell is predicted"
            members.append(m.pred.to_numpy())
            done.append(d)
        members = np.vstack(members)
        pool = (base["set"] != "test").to_numpy()
        fold = cells.cv_fold.to_numpy()
        oof = np.full(len(base), np.nan)
        for k in range(len(seeds)):
            oof[fold == k] = members[k, fold == k]
        assert np.isfinite(oof[pool]).all()
        out = self.dirs["predictions"]
        meta = {"seeds": seeds, "params": {"lr": s["lr"], "lam": s["lam"]}, "package_manifest_sha256": self.pkg.sha,
                "code_sha256": sorted({d["code_sha256"] for d in done}), "inputs": self.pkg.channels,
                "trained_on": "train + validation cells; member k without fold k, which stops it (data/cv/cv_folds.csv)",
                "pred": "mean of the members", "pred_std": "sd over the members"}
        P.write(base.assign(pred=members.mean(0), pred_std=members.std(0)), model, meta, pred_dir=out, split=self.split)
        P.write(base[pool].assign(pred=oof[pool]), f"{model}_oof",
                {"base_model": model, "note": "out-of-fold; each member also STOPPED on its fold, so this is optimistic"},
                pred_dir=out, split=self.split, require_test=False)
        for seed, member in zip(seeds, members):
            P.write(base.assign(pred=member), f"{model}_s{seed}", {"seed": seed, "base_model": model}, pred_dir=out, split=self.split)
        tuning = self.dirs["tuning"] / f"{model}_tuning.csv"
        tuned = pd.read_csv(tuning) if tuning.exists() else None
        self.timing(model, "main", {"tuning_s": None if tuned is None else float(tuned.fit_s.sum()),
                                    "n_combinations": None if tuned is None else len(tuned),
                                    "fit_s": sum(d["fit_s"] for d in done), "predict_s": sum(d["predict_s"] for d in done),
                                    "members": [self.member_times(d) for d in done]})
        rmse = np.sqrt(np.mean((oof[pool] - pd.read_csv(self.pkg.path / "cells.csv").agb_main[pool]) ** 2))
        print(f"{model}: wrote {len(seeds)} members, the ensemble and out-of-fold predictions to {out} "
              f"(cross-validation RMSE {rmse:.1f}, optimistic)")

    def complete_members(self, model):
        """The first members (0, 1, ...) of a model that are finished in all 5 spatial folds."""
        use = []
        for k in range(len(self.cfg["seeds"])):
            if not all((self.runs / f"{model}_spatial_f{f}_m{k}" / "done.json").exists() for f in range(5)):
                break
            use.append(k)
        return use

    def spatial(self, model, allow_partial=False):
        s, seeds = self.settings(model), [int(x) for x in self.cfg["seeds"]]
        use = self.complete_members(model)
        if allow_partial:                                 # both U-Nets must use the same ensemble size (Project.md 4)
            started = [m for m in R.MODELS if m == model or any(self.runs.glob(f"{m}_spatial_*"))]
            n = min(len(self.complete_members(m)) for m in started)
            if n < len(use):
                print(f"{model}: using {n} member(s), as many as BOTH U-Nets have finished")
            use = use[:n]
            absent = [m for m in R.MODELS if m not in started]
            if absent and 0 < len(use) < len(seeds):
                print(f"{model}: NOTE {', '.join(absent)} has no spatial runs here; it must later use the same {len(use)} member(s)")
        if len(use) < len(seeds) and not allow_partial:
            raise SystemExit(f"{model}: only members {use} are finished in all 5 folds. Finish the rest, or use --allow-partial "
                             f"and report that the U-Net used fewer members than the baselines.")
        if not use:
            raise SystemExit(f"{model}: no member is finished in all 5 folds")
        parts, per_fold = [], []
        for f in range(5):
            want = self.folds.loc[self.folds.fold == f, KEY + ["fold"]].reset_index(drop=True)
            preds, done = [], []
            for k in use:
                d, pred = self.job(f"{model}_spatial_f{f}_m{k}", {"model": model, "mode": "spatial", "fold": f, "member": k,
                                                                  "seed": seeds[k], "lr": s["lr"], "lam": s["lam"]})
                m = want.merge(pred, on=KEY, how="left", validate="1:1")
                assert len(pred) == len(want) and m.pred.notna().all(), f"{model} fold {f} member {k}: wrong cells"
                preds.append(m.pred.to_numpy())
                done.append(d)
            preds = np.vstack(preds)
            parts.append(want.assign(pred=preds.mean(0), pred_std=preds.std(0)))
            times = [self.member_times(d) for d in done]
            per_fold.append({"fold": f, "fit_s": sum(t["fit_s"] for t in times), "predict_s": sum(t["predict_s"] for t in times),
                             "members": times})
        S.write(pd.concat(parts, ignore_index=True), model,
                {"seeds": [seeds[k] for k in use], "n_members": len(use), "params": {"lr": s["lr"], "lam": s["lam"]},
                 "folds": list(range(5)), "package_manifest_sha256": self.pkg.sha,
                 "note": "early stopping on whole-block sub-folds of each fold's train cells"},
                pred_dir=self.dirs["predictions_spatial"], folds=self.folds, folds_path=self.folds_path)
        self.timing(model, "spatial", {"folds_run": list(range(5)), "n_members": len(use),
                                       "fit_s": sum(p["fit_s"] for p in per_fold),
                                       "predict_s": sum(p["predict_s"] for p in per_fold), "folds": per_fold})
        print(f"{model}: wrote spatial predictions with {len(use)} member(s) per fold")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stage", required=True, choices=["tune", "main", "spatial"])
    ap.add_argument("--models", nargs="+", default=R.MODELS, choices=R.MODELS)
    ap.add_argument("--package", default=str(PACKAGE))
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--allow-code-change", action="store_true")
    a = ap.parse_args()
    col = Collector(a.runs, a.package, out=a.out, allow_code_change=a.allow_code_change)
    for model in a.models:
        if a.stage == "tune":
            col.tune(model)
        elif a.stage == "main":
            col.main_run(model)
        else:
            col.spatial(model, a.allow_partial)


if __name__ == "__main__":
    main()
