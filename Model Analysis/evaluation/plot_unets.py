"""Figures that compare the two U-Nets (attention U-Net and UNet++), with RF and XGBoost as reference. Everything is read from
files that already exist (data/results, data/predictions, data/predictions_spatial, data/tuning and the run folders from Kaggle);
no model is refitted. Run from the Model Analysis folder, after evaluate.py, seed_variance.py and spatial.py evaluate:

    python evaluation/plot_unets.py

Writes one picture per diagram to <vault>/figures/unets/ and an overview, unets_overview.png, to the vault folder.
The one number computed here is the spatial single-member RMSE (each member's predictions pooled over the 5 folds), which no
script saves; it is read from the pred.csv files of the 25 spatial runs.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictions as P

ROOT = P.EVAL_ROOT
RESULTS = ROOT / "data" / "results"
VAULT = ROOT.parent / "Project Context" / "Blue Carbon Mapping"
FIGS = VAULT / "figures" / "unets"
UNETS = {"attention_unet": "Attention U-Net", "nested_unet": "UNet++"}
STYLE = {"null": ("Null (training mean)", "#8a8a8a"), "rf": ("Random Forest", "#257de0"), "xgb": ("XGBoost", "#f47230"),
         "attention_unet": ("Attention U-Net", "#00b894"), "nested_unet": ("UNet++", "#6a4ce2")}
RUNS = {"attention_unet": ROOT / "data/unet/kaggle_main/runs", "nested_unet": ROOT / "data/unet/kaggle_nested_main/runs"}
SPATIAL_RUNS = {"attention_unet": ROOT / "data/unet/kaggle_spatial/runs", "nested_unet": ROOT / "data/unet/kaggle_nested_spatial"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = ["rf", "xgb", "attention_unet", "nested_unet"]
SHORT = {"rf": "RF", "xgb": "XGBoost", "attention_unet": "Attention", "nested_unet": "UNet++"}


def read(name):
    return pd.read_csv(RESULTS / f"results_{name}.csv", keep_default_na=False, na_values=[""])


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


# ---------------------------------------------------------------- panels
def training_curves(ax):
    """Stop RMSE per epoch of the 5 main members; the marker is the epoch whose weights were kept."""
    for m, label in UNETS.items():
        col = STYLE[m][1]
        for k in range(5):
            h = pd.read_csv(RUNS[m] / f"{m}_main_m{k}" / "history.csv")
            ax.plot(h.epoch, h.stop_rmse, color=col, alpha=0.55, lw=1.2, label=label if k == 0 else None)
            b = h.loc[h.stop_rmse.idxmin()]
            ax.plot(b.epoch, b.stop_rmse, "o", color=col, ms=5, mec="white", mew=0.8)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("RMSE on the member's stopping cells (Mg/ha)", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.text(0.99, 0.03, "dots: epoch kept (lowest stop RMSE)\neach member stops on its own cells", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=MUTED)
    style(ax, "Training: stop RMSE per epoch (main run, 5 members each)")


def tuning(ax):
    """Tuning-fold RMSE of the 4 settings; the winner has a black outline."""
    labels, x = [], 0
    ticks = []
    for m, label in UNETS.items():
        t = pd.read_csv(ROOT / "data/tuning" / f"{m}_tuning.csv").sort_values(["lr", "lam"], ascending=[False, True])
        best = t.tuning_rmse.min()
        for i, r in enumerate(t.itertuples()):
            ax.bar(x, r.tuning_rmse, color=STYLE[m][1], width=0.8, edgecolor=INK if r.tuning_rmse == best else "none", linewidth=1.6)
            ax.text(x, r.tuning_rmse + 0.1, f"{r.tuning_rmse:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
            ticks.append((x, f"lr {r.lr:g}\nλ {r.lam:g}"))
            x += 1
        ax.text(x - 2.5, 94.75, label, ha="center", fontsize=10, fontweight="bold", color=INK)
        x += 0.8
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
    ax.set_ylim(89, 95.2)
    ax.set_ylabel("RMSE on the tuning fold (Mg/ha; axis starts at 89)", color=MUTED)
    style(ax, "Tuning: 4 settings per U-Net (outline = chosen)")


def seeds(ax, spatial_members):
    """Single-member RMSE (dots) and 5-member ensemble (bar): random-split test cells and the spatial hold-out."""
    seeds = read("seeds")
    metrics, sp = read("metrics"), read("spatial_metrics")
    rng = np.random.default_rng(0)
    groups = [("Random split\n1,896 test cells", MODELS, 0), ("Spatial hold-out\nall 12,638 cells", list(UNETS), 6)]
    ticks = []
    for title, models, x0 in groups:
        for i, m in enumerate(models):
            x = x0 + i
            col = STYLE[m][1]
            if x0 == 0:
                ens = metrics[(metrics.model == m) & (metrics.metric == "rmse")].estimate.iloc[0]
                vals = seeds[seeds.model == m].rmse.to_numpy()
            else:
                ens = sp[(sp.model == m) & (sp.metric == "rmse")].estimate.iloc[0]
                vals = np.array(spatial_members[m])
            ax.bar(x, ens, color=col, alpha=0.28, width=0.7)
            ax.plot(x + rng.uniform(-0.18, 0.18, len(vals)), vals, "o", color=col, ms=5.5, mec="white", mew=0.7)
            ax.plot([x - 0.35, x + 0.35], [vals.mean()] * 2, color=INK, lw=1.4)
            ax.text(x, 88.25, f"{ens:.1f}", ha="center", fontsize=8.5, color=INK, fontweight="bold")
            ticks.append((x, STYLE[m][0].replace(" ", "\n", 1)))
        ax.annotate(title, (x0 + (len(models) - 1) / 2, 0), xycoords=("data", "axes fraction"), xytext=(0, -38),
                    textcoords="offset points", ha="center", va="top", fontsize=9.5, color=INK, fontweight="bold")
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8)
    ax.set_ylim(88, 102)
    ax.set_ylabel("RMSE (Mg/ha; axis starts at 88)", color=MUTED)
    ax.text(0.99, 0.98, "bar: 5-member ensemble (value at the base)\ndots: single members · line: member mean", transform=ax.transAxes, ha="right",
            va="top", fontsize=8, color=MUTED)
    style(ax, "Seed spread: single members vs ensemble")


def paired(ax):
    """Paired RMSE differences (A - B) with block-bootstrap 95% intervals; below 0 favours the first model."""
    pairs = [("nested_unet", "attention_unet"), ("nested_unet", "rf"), ("nested_unet", "xgb"), ("attention_unet", "rf"),
             ("attention_unet", "xgb")]
    sets = [("Random split (test cells)", read("paired"), -0.17, "#4d4d4d"), ("Spatial hold-out (all cells)", read("spatial_paired"), 0.17, "#b0b0b0")]
    for j, (a, b) in enumerate(pairs):
        for lab, df, off, col in sets:
            r = df[(df.metric == "rmse") & (df.model_a == a) & (df.model_b == b)].iloc[0]
            y = len(pairs) - 1 - j + off
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=2.2)
            ax.plot(r.diff_estimate, y, "o", color=col, ms=6.5, mec="white", mew=0.8, label=lab if j == 0 else None)
            ax.text(r.ci_hi + 0.15, y, f"{r.diff_estimate:+.1f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(pairs)), [f"{SHORT[a]} vs\n{SHORT[b]}" for a, b in reversed(pairs)], fontsize=8.5)
    ax.set_xlabel("RMSE difference, Mg/ha (left of 0: first model better)", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style(ax, "Paired differences with 95% intervals")
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)


def by_fold(ax):
    f = read("spatial_by_fold")
    models = [m for m in ["null"] + MODELS if m in set(f.model)]
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        d = f[f.model == m].sort_values("fold")
        ax.bar(d.fold + (i - (len(models) - 1) / 2) * w, d.rmse, width=w * 0.92, color=STYLE[m][1], label=STYLE[m][0])
    ax.set_xticks(range(5), [f"fold {i}\n{int(f[(f.model == 'rf') & (f.fold == i)].n.iloc[0]):,} cells" for i in range(5)], fontsize=8.5)
    ax.set_ylabel("RMSE (Mg/ha)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.set_ylim(0, 185)
    style(ax, "Spatial hold-out: RMSE in each fold")


def random_to_spatial(ax):
    """Same 1,896 test cells: model fitted with the random split vs fitted in the spatial folds."""
    d = read("spatial_vs_random")
    d = d[d.model != "null"]
    for r in d.itertuples():
        col = STYLE[r.model][1]
        ax.plot([0, 1], [r.rmse_random, r.rmse_spatial], "-o", color=col, lw=2.2, ms=7, mec="white", mew=0.8)
        ax.text(1.03, r.rmse_spatial, f"{STYLE[r.model][0]}  {r.rmse_spatial:.1f} ({r.rmse_change_pct:+.0f}%)", va="center",
                fontsize=8.5, color=INK)
        ax.text(-0.03, r.rmse_random, f"{r.rmse_random:.1f}", va="center", ha="right", fontsize=8.5, color=INK)
    ax.set_xticks([0, 1], ["Random-split model", "Spatial model"], fontsize=9)
    ax.set_xlim(-0.2, 1.85)
    ax.set_ylabel("RMSE on the same 1,896 test cells (Mg/ha)", color=MUTED)
    style(ax, "Random split to spatial hold-out")


def calibration(ax, tests):
    """Mean observed against mean predicted in 10 equal-count bins of the predicted value (test cells)."""
    for m in MODELS:
        t = tests[m]
        bins = pd.qcut(t.pred, 10, duplicates="drop")
        g = t.groupby(bins, observed=True).agg(pred=("pred", "mean"), obs=("y", "mean"))
        ax.plot(g.pred, g.obs, "-o", color=STYLE[m][1], lw=1.8, ms=5, mec="white", mew=0.6, label=STYLE[m][0])
    lim = [70, 520]
    ax.plot(lim, lim, "--", color=INK, lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Mean predicted (Mg/ha)", color=MUTED)
    ax.set_ylabel("Mean observed (Mg/ha)", color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax, "Calibration (10 bins of predicted biomass)")
    ax.grid(axis="x", color=GRID)


def agreement(axes, tests):
    """Attention U-Net against UNet++ on the test cells: do they make the same predictions, and who is closer to the label?"""
    a, n = tests["attention_unet"], tests["nested_unet"]
    both = a.merge(n, on=P.KEY, suffixes=("_a", "_n"))
    r = np.corrcoef(both.pred_a, both.pred_n)[0, 1]
    ax = axes[0]
    ax.hexbin(both.pred_a, both.pred_n, gridsize=40, cmap="Blues", mincnt=1, bins="log", extent=(50, 820, 50, 820))
    ax.plot([50, 820], [50, 820], "--", color=INK, lw=1)
    ax.set_xlabel("Attention U-Net prediction (Mg/ha)", color=MUTED)
    ax.set_ylabel("UNet++ prediction (Mg/ha)", color=MUTED)
    ax.text(0.04, 0.95, f"correlation {r:.3f}\nmean difference (UNet++ - attention) {np.mean(both.pred_n - both.pred_a):+.1f}",
            transform=ax.transAxes, va="top", fontsize=9, color=INK)
    style(ax, "Agreement of the two U-Nets (test cells)")
    ax.grid(visible=False)
    ax = axes[1]
    ea, en = (both.pred_a - both.y_a).abs(), (both.pred_n - both.y_a).abs()
    better = np.mean(en < ea)
    ax.hist(en - ea, bins=60, range=(-125, 125), color="#6a4ce2", alpha=0.85)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("|error| UNet++ minus |error| attention U-Net (Mg/ha)", color=MUTED)
    ax.set_ylabel("Test cells", color=MUTED)
    ax.text(0.97, 0.95, f"UNet++ closer to the label in {better:.0%} of cells\n(left of 0: UNet++ closer)", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color=INK)
    style(ax, "Who is closer to the label?")


# ---------------------------------------------------------------- data
def spatial_member_rmse(labels):
    """Single-member RMSE over all cells, each member's predictions pooled over the 5 folds."""
    out = {}
    for m in UNETS:
        out[m] = []
        for k in range(5):
            parts = [pd.read_csv(SPATIAL_RUNS[m] / f"{m}_spatial_f{f}_m{k}" / "pred.csv") for f in range(5)]
            p = pd.concat(parts).merge(labels, on=P.KEY, validate="1:1")
            assert len(p) == len(labels), f"{m} member {k}: {len(p)} cells instead of {len(labels)}"
            out[m].append(rmse(p.pred, p.y))
    return out


def save_alone(draw, name, size=(7.4, 5.2)):
    fig, ax = plt.subplots(figsize=size, facecolor="white")
    draw(ax)
    fig.savefig(FIGS / name, dpi=170, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"wrote {FIGS / name}")


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    cells, split = pd.read_csv(P.LABELS / "gedi_cells.csv"), P.load_split()
    labels = cells[P.KEY + ["agb_main"]].rename(columns={"agb_main": "y"})
    tests = {}
    for m in MODELS:
        t = P.read(m)
        t = t.merge(split, on=P.KEY, suffixes=("", "_s"))
        t = t[t["set_s" if "set_s" in t else "set"] == "test"].merge(labels, on=P.KEY, validate="1:1")
        assert len(t) == 1896, f"{m}: {len(t)} test cells"
        tests[m] = t[P.KEY + ["pred", "y"]]
    members = spatial_member_rmse(labels)
    print("spatial single-member RMSE:", {m: [round(v, 1) for v in vals] for m, vals in members.items()})

    panels = [("unets_training_curves.png", training_curves), ("unets_tuning.png", tuning),
              ("unets_seed_spread.png", lambda ax: seeds(ax, members)), ("unets_paired_differences.png", paired),
              ("unets_spatial_by_fold.png", by_fold), ("unets_random_to_spatial.png", random_to_spatial),
              ("unets_calibration.png", lambda ax: calibration(ax, tests))]
    for name, fn in panels:
        save_alone(fn, name, size=(8.4, 5.6) if name in ("unets_seed_spread.png", "unets_paired_differences.png") else (7.4, 5.2))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor="white")
    agreement(axes, tests)
    fig.savefig(FIGS / "unets_agreement.png", dpi=170, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"wrote {FIGS / 'unets_agreement.png'}")

    fig = plt.figure(figsize=(21, 17), facecolor="white")
    g = fig.add_gridspec(3, 3, left=0.05, right=0.985, top=0.93, bottom=0.05, hspace=0.42, wspace=0.28)
    training_curves(fig.add_subplot(g[0, 0]))
    tuning(fig.add_subplot(g[0, 1]))
    seeds(fig.add_subplot(g[0, 2]), members)
    paired(fig.add_subplot(g[1, 0]))
    by_fold(fig.add_subplot(g[1, 1]))
    random_to_spatial(fig.add_subplot(g[1, 2]))
    calibration(fig.add_subplot(g[2, 0]), tests)
    sub = g[2, 1:].subgridspec(1, 2, wspace=0.3)
    agreement([fig.add_subplot(sub[0]), fig.add_subplot(sub[1])], tests)
    fig.text(0.05, 0.965, "Attention U-Net and UNet++: training, tuning, accuracy and agreement", fontsize=18, fontweight="bold", color=INK)
    fig.savefig(VAULT / "unets_overview.png", dpi=130)
    plt.close(fig)
    print(f"wrote {VAULT / 'unets_overview.png'}")


if __name__ == "__main__":
    main()
