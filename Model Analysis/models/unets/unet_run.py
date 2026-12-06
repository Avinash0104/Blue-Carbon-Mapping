"""Run the U-Net jobs of a stage, one job per GPU, skipping finished ones and resuming paused ones.

    python unet_run.py --package P --out runs --stage tune      8 jobs: 4 settings x 2 architectures
    python unet_run.py --package P --out runs --stage main     10 jobs: 5 members x 2 (needs all tuning jobs done)
    python unet_run.py --package P --out runs --stage spatial  50 jobs: member 0 in all 5 folds first, then member 1, ...
    options: --hours 11.5        stop cleanly after this long (Kaggle sessions end at 12 h); run again to continue
             --models attention_unet    only some architectures
             --max-jobs N        only the first N unfinished jobs
             --resume-from DIR   copy job folders of an earlier session into --out first
             --trial-epochs / --trial-tiles   short trial runs (recorded; their results are refused by collect_runs.py)

Each architecture uses its own best tuning setting (lowest stop RMSE of its 4 tuning jobs), saved to
runs/best_settings.json. Jobs run as separate processes (one per GPU, CUDA_VISIBLE_DEVICES), no data parallelism.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import unet_data as D                                               # noqa: E402
import unet_train as T                                              # noqa: E402

MODELS = ["attention_unet", "nested_unet"]
MIN_MINUTES = 15                              # do not start a job with less time than this left


def tune_jobs(cfg, models):
    return [{"id": f"{m}_tune_lr{lr}_lam{lam}", "model": m, "mode": "tune", "member": None, "fold": None,
             "lr": float(lr), "lam": float(lam), "seed": int(cfg["tune_seed"])}
            for lr in cfg["grid"]["lr"] for lam in cfg["grid"]["lam"] for m in models]


def best_settings(cfg, model, out, trial):
    """The architecture's best (lr, lam) from its finished tuning jobs. All 4 must be finished and be real runs."""
    results = []
    for job in tune_jobs(cfg, [model]):
        done = Path(out) / job["id"] / "done.json"
        if done.exists():
            d = json.loads(done.read_text())
            if bool(d["job"].get("trial")) == bool(trial):
                results.append({"lr": job["lr"], "lam": job["lam"], "stop_rmse": d["best_rmse"]})
    if len(results) < len(tune_jobs(cfg, [model])):
        if trial:                                   # a trial run may skip tuning
            return {"lr": float(cfg["grid"]["lr"][0]), "lam": float(cfg["grid"]["lam"][0]), "stop_rmse": None}
        raise SystemExit(f"{model}: {len(results)} of {len(tune_jobs(cfg, [model]))} tuning jobs are done in {out}. "
                         f"Finish --stage tune first (use --resume-from to bring earlier results).")
    return min(results, key=lambda r: r["stop_rmse"])


def check_existing(out, cfg, manifest_sha, trial, allow_code_change=False):
    """Every finished job already in the output folder must come from this package, these settings and this code."""
    problems = []
    for done in sorted(Path(out).glob("*/done.json")):
        d = json.loads(done.read_text())
        if d["manifest_sha256"] != manifest_sha:
            problems.append(f"{done.parent.name}: another data package")
        if d["config"] != cfg:
            problems.append(f"{done.parent.name}: other settings than unet.yaml")
        if bool(d["job"].get("trial")) != bool(trial):
            problems.append(f"{done.parent.name}: {'a trial run' if d['job'].get('trial') else 'not a trial run'}")
        if d["code_sha256"] != T.code_sha() and not allow_code_change:
            problems.append(f"{done.parent.name}: other training code (--allow-code-change if the change cannot affect results)")
    if problems:
        raise SystemExit("earlier results do not fit this run; nothing was started:\n  " + "\n  ".join(problems))


def stage_jobs(stage, cfg, models, out, trial):
    if stage == "tune":
        return tune_jobs(cfg, models)
    best = {m: best_settings(cfg, m, out, trial) for m in models}
    path = Path(out) / "best_settings.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    for m in models:
        assert trial or m not in old or old[m] == best[m], f"{m}: the best setting changed since earlier runs ({old[m]} -> {best[m]})"
    path.write_text(json.dumps({**old, **best}, indent=1))

    def job(m, mode, k, f=None):
        name = f"{m}_main_m{k}" if mode == "main" else f"{m}_spatial_f{f}_m{k}"
        return {"id": name, "model": m, "mode": mode, "member": k, "fold": f, "lr": best[m]["lr"], "lam": best[m]["lam"],
                "seed": int(cfg["seeds"][k])}

    members = range(len(cfg["seeds"]))
    if stage == "main":
        return [job(m, "main", k) for k in members for m in models]
    return [job(m, "spatial", k, f) for k in members for f in range(5) for m in models]      # member by member


def schedule(jobs, package, out, gpus, deadline, config, data_on="auto", allow_code_change=False):
    """Run the jobs, one process per GPU. Returns {job id: 'done' | 'paused' | 'failed' | 'not started'}."""
    out = Path(out)
    status = {j["id"]: ("done" if (out / j["id"] / "done.json").exists() else "not started") for j in jobs}
    queue = [j for j in jobs if status[j["id"]] != "done"]
    print(f"{len(jobs)} jobs: {len(jobs) - len(queue)} already done, {len(queue)} to run on {len(gpus)} worker(s)", flush=True)
    running, failed = {}, False
    while queue or running:
        for g in [g for g in gpus if g not in running]:
            if not queue or failed or (deadline and deadline - time.time() < MIN_MINUTES * 60):
                break
            job = queue.pop(0)
            folder = out / job["id"]
            folder.mkdir(parents=True, exist_ok=True)
            spec = folder / "request.json"
            spec.write_text(json.dumps(job))
            cmd = [sys.executable, str(HERE / "unet_train.py"), "--package", str(package), "--job", str(spec), "--out", str(out),
                   "--config", str(config), "--data-on", data_on]
            if deadline:
                cmd += ["--deadline", str(deadline)]
            if allow_code_change:
                cmd += ["--allow-code-change"]
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            if g is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
            log = open(folder / "log.txt", "a", encoding="utf-8")
            running[g] = (job, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log, [0])
            print(f"[gpu {g}] start {job['id']}", flush=True)
        if not running:
            break
        time.sleep(2)
        for g, (job, proc, log, seen) in list(running.items()):
            lines = (out / job["id"] / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()
            code = proc.poll()
            if len(lines) > seen[0] and (code is not None or time.time() % 60 < 2):
                print(f"[gpu {g}] {lines[-1]}", flush=True)
                seen[0] = len(lines)
            if code is None:
                continue
            log.close()
            del running[g]
            status[job["id"]] = {0: "done", T.PAUSED: "paused"}.get(code, "failed")
            if status[job["id"]] == "failed":
                failed = True                                     # probably a bug or memory: start nothing new
                print(f"[gpu {g}] {job['id']} FAILED (exit code {code}). Last lines of its log:\n  " + "\n  ".join(lines[-25:]), flush=True)
    counts = {s: sum(v == s for v in status.values()) for s in ("done", "paused", "failed", "not started")}
    print("summary:", counts, flush=True)
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True, choices=["tune", "main", "spatial"])
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--config", default=str(HERE / "unet.yaml"))
    ap.add_argument("--data-on", choices=["auto", "gpu", "cpu"], default="auto")
    ap.add_argument("--trial-epochs", type=int, default=None)
    ap.add_argument("--trial-tiles", type=int, default=None)
    ap.add_argument("--allow-code-change", action="store_true")
    a = ap.parse_args(argv)
    deadline = time.time() + a.hours * 3600 if a.hours else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.resume_from:
        copied = 0
        for src in sorted(Path(a.resume_from).iterdir()):
            if src.is_dir() and not (out / src.name).exists():
                shutil.copytree(src, out / src.name)
                copied += 1
            elif src.name == "best_settings.json" and not (out / src.name).exists():
                shutil.copy2(src, out / src.name)
        print(f"brought {copied} job folders from {a.resume_from}")

    import torch
    pkg = D.Package(a.package, verify=True)
    print("package verified", flush=True)
    cfg = T.load_config(a.config)
    trial = {k: v for k, v in (("max_epochs", a.trial_epochs), ("max_tiles", a.trial_tiles)) if v}
    check_existing(out, cfg, pkg.sha, trial, a.allow_code_change)
    jobs = stage_jobs(a.stage, cfg, a.models, out, trial)
    gpus = list(range(torch.cuda.device_count())) or [None]
    for j in jobs:
        j["shared"] = len(gpus)
        if trial:
            j["trial"] = trial
    # a job keeps the 'shared' value it was started with, so resuming on a different machine is not refused for that alone
    for j in jobs:
        saved = out / j["id"] / "job.json"
        if saved.exists():
            j["shared"] = json.loads(saved.read_text())["job"].get("shared", j["shared"])
    if a.max_jobs:
        jobs = [j for j in jobs if not (out / j["id"] / "done.json").exists()][: a.max_jobs]
    status = schedule(jobs, a.package, out, gpus, deadline, a.config, a.data_on, a.allow_code_change)
    sys.exit(1 if "failed" in status.values() else 0)


if __name__ == "__main__":
    main()
