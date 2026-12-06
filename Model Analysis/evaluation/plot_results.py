"""Figures of the main model results, read from data/results/ and data/predictions/ (nothing is recomputed): one overview
with every diagram, and each diagram again as its own picture (vault folder figures/). The models shown are those in
results_metrics.csv; axis limits and counts come from the data. Run from the Model Analysis folder,
after evaluate.py and spatial.py evaluate (both for the same models):

    python evaluation/plot_results.py
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictions as P

RESULTS = P.EVAL_ROOT / "data" / "results"
OUT = P.EVAL_ROOT.parent / "Project Context" / "Blue Carbon Mapping" / "baseline_results.png"
FIGURES = OUT.parent / "figures"                      # one picture per diagram
# name in the results files -> (label, colour); the colour follows the model, whichever models are shown
STYLE = {"null": ("Null (training mean)", "#8a8a8a"), "rf": ("Random Forest", "#257de0"), "xgb": ("XGBoost", "#f47230"),
         "attention_unet": ("Attention U-Net", "#00b894"), "nested_unet": ("UNet++", "#6a4ce2")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read(name):
    return pd.read_csv(RESULTS / f"results_{name}.csv", keep_default_na=False, na_values=[""])    # keeps the name "null"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)


def offsets(n, width=0.72):
    """Positions of n marks side by side around 0, and the room each one has."""
    step = width / n
    return (np.arange(n) - (n - 1) / 2) * step, step


def overall(ax, models):
    test, spatial, floor = read("metrics"), read("spatial_metrics"), read("noise_floor").iloc[0]
    dx, _ = offsets(len(models), 0.66)
    values = []
    for x, table in enumerate([test, spatial]):
        for off, m in zip(dx, models):
            r = table[(table.model == m) & (table.metric == "rmse")].iloc[0]
            ax.errorbar(x + off, r.estimate, yerr=[[r.estimate - r.ci_lo], [r.ci_hi - r.estimate]], fmt="o", ms=8,
                        color=STYLE[m][1], capsize=3, lw=2, label=STYLE[m][0] if x == 0 else None)
            ax.annotate(f"{r.estimate:.1f}", (x + off, r.ci_hi), xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=9, color=INK)
            values += [r.ci_lo, r.ci_hi]
    # the noise floor was estimated for the TEST cells only, so it is drawn over the test group only
    ax.fill_between([-0.45, 0.45], floor.floor_ci_lo, floor.floor_ci_hi, color="#000000", alpha=0.05, lw=0)
    ax.hlines(floor.rmse_floor, -0.45, 0.45, color=MUTED, lw=1.2, ls="--")
    ax.text(0.45, floor.floor_ci_lo + 1.5, f"label-noise floor, test cells: about {floor.rmse_floor:.0f}\n"
            f"(approximate lower bound; shaded: 95% interval)", fontsize=8.3, color=MUTED, ha="right", va="bottom")
    n = [int(t[t.model == models[0]].n.iloc[0]) for t in (test, spatial)]
    ax.set_xticks([0, 1], [f"Random split\n{n[0]:,} test cells", f"Spatial hold-out\nall {n[1]:,} cells"])
    ax.set_xlim(-0.5, 1.5)
    low = np.floor((min(values + [floor.floor_ci_lo]) - 8) / 10) * 10
    ax.set_ylim(low, max(values) + 12)
    ax.set_ylabel("RMSE (Mg/ha)", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, -0.14))
    style(ax, "1. Overall error (lower is better)")


def by_range(ax, models):
    t = read("by_range")
    bins = list(t[t.model == models[0]].bin)
    dx, step = offsets(len(models), 0.82)
    lo, hi = t[t.model.isin(models)].bias.min(), t[t.model.isin(models)].bias.max()
    pad = 0.09 * (hi - lo)
    for off, m in zip(dx, models):
        d = t[t.model == m].set_index("bin").loc[bins]
        ax.bar(np.arange(len(bins)) + off, d.bias, step * 0.9, color=STYLE[m][1], label=STYLE[m][0])
        if m != "null":
            for i, v in enumerate(d.bias):
                ax.annotate(f"{v:+.0f}", (i + off, v), xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                            ha="center", va="bottom" if v >= 0 else "top", fontsize=8.3, color=INK)
    n = t[t.model == models[0]].set_index("bin").loc[bins].n
    ax.set_xticks(np.arange(len(bins)), [f"{b}\n{c} cells" for b, c in zip(bins, n)])
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Observed biomass (Mg/ha)", color=MUTED)
    ax.set_ylabel("Bias: predicted - observed (Mg/ha)", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax, "2. Error by biomass level (test cells)")


def scatter(axes, models, cells, split):
    data = {}
    for m in models:
        d = P.with_labels(P.read(m), cells, split)
        data[m] = d[d["set"] == "test"]
    top = 1.02 * max(max(d.obs.max(), d.pred.max()) for d in data.values())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#bcd7f6", "#257de0", "#0b3463"])
    marks = []
    for number, (ax, m) in enumerate(zip(axes, models), start=3):
        d = data[m]
        marks.append(ax.hexbin(d.obs, d.pred, gridsize=38, extent=(0, top, 0, top), mincnt=1, cmap=cmap))
        ax.plot([0, top], [0, top], color=INK, lw=1, ls="--")
        ax.text(0.77 * top, 0.80 * top, "perfect", rotation=45, fontsize=8.5, color=MUTED, ha="center", va="bottom",
                rotation_mode="anchor")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_xlabel("Observed (Mg/ha)", color=MUTED)
        ax.set_ylabel("Predicted (Mg/ha)", color=MUTED)
        style(ax, f"{number}. {STYLE[m][0]}")
    most = max(h.get_array().max() for h in marks)
    for h in marks:                                       # one colour scale for all panels
        h.set_norm(matplotlib.colors.LogNorm(vmin=1, vmax=most))
    return marks[-1]


def uncertainty(ax, models, number):
    t = read("uncertainty")
    shown = [m for m in models if m in set(t.model)]
    for m in shown:
        d = t[t.model == m].sort_values("bin")
        ax.plot(d.bin, d.mae, "-o", color=STYLE[m][1], lw=2, ms=7, label=f"{STYLE[m][0]}: mean error")
        ax.plot(d.bin, d.mean_sd, "--s", color=STYLE[m][1], lw=2, ms=6, label=f"{STYLE[m][0]}: member spread")
    bins = sorted(t.bin.unique())
    ax.set_xticks(bins, ["lowest"] + [str(b) for b in bins[1:-1]] + ["highest"])
    ax.set_ylim(0, 1.45 * t[t.model.isin(shown)].mae.max())
    ax.set_xlabel("Test cells grouped by member spread", color=MUTED)
    ax.set_ylabel("Mg/ha", color=MUTED)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    if len(shown) > 2:                                   # many entries would cover the lines: put them under the axes
        ax.legend(frameon=False, fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    else:
        ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    style(ax, f"{number}. Member spread vs error")


def save_alone(fig, ax, name, title=None):
    """Save a one-diagram figure; its title loses the panel number used in the overview."""
    title = title or re.sub(r"^\d+\. ", "", ax.get_title(loc="left"))
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=170, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"wrote {FIGURES / name}")


def singles(models, trained, cells, split):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    overall(ax, models)
    save_alone(fig, ax, "results_overall_error.png")

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    by_range(ax, models)
    save_alone(fig, ax, "results_error_by_biomass.png")

    # one scatter per model; every one uses the same axes and colour scale, so they can be compared side by side
    keep = []
    for m in trained:
        fig, ax = plt.subplots(figsize=(6.4, 7.2))
        keep.append((m, fig, ax))
    marks = scatter([ax for _, _, ax in keep], trained, cells, split)
    norm = marks.norm
    for m, fig, ax in keep:
        mark = ax.collections[0]
        mark.set_norm(norm)
        bar = fig.colorbar(mark, ax=ax, orientation="horizontal", fraction=0.045, pad=0.11, shrink=0.8)
        bar.set_label("Cells per hexagon (log scale)", fontsize=8.5, color=MUTED)
        bar.ax.tick_params(labelsize=8, colors=MUTED)
        save_alone(fig, ax, f"results_predicted_vs_observed_{m}.png", f"{STYLE[m][0]}: predicted vs observed")

    fig, ax = plt.subplots(figsize=(8, 5.6))
    uncertainty(ax, trained, 0)
    save_alone(fig, ax, "results_spread_vs_error.png", "Member spread vs error")


def main():
    metrics = read("metrics")
    present = set(metrics.model)
    unknown = present - set(STYLE)
    if unknown:
        raise SystemExit(f"add a label and colour to STYLE for: {sorted(unknown)}")
    models = [m for m in STYLE if m in present]
    trained = [m for m in models if m != "null"]
    missing = present - set(read("spatial_metrics").model)
    if missing:
        raise SystemExit(f"no spatial results for {sorted(missing)}: run evaluation/spatial.py evaluate with the same models")

    cells, split = pd.read_csv(P.LABELS / "gedi_cells.csv"), P.load_split()
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    width = max(16, 4.6 * (len(trained) + 1))
    fig = plt.figure(figsize=(width, 11.8), facecolor="white")
    top = fig.add_gridspec(1, 2, left=0.055, right=0.985, top=0.905, bottom=0.555, wspace=0.18, width_ratios=[1, 1.25])
    low = fig.add_gridspec(1, len(trained) + 1, left=0.055, right=0.985, top=0.39, bottom=0.12, wspace=0.28)
    overall(fig.add_subplot(top[0]), models)
    by_range(fig.add_subplot(top[1]), models)
    axes = [fig.add_subplot(low[i]) for i in range(len(trained))]
    marks = scatter(axes, trained, cells, split)
    left, right = axes[0].get_position().x0, axes[-1].get_position().x1
    bar = fig.colorbar(marks, cax=fig.add_axes([left + 0.25 * (right - left), 0.05, 0.5 * (right - left), 0.011]),
                       orientation="horizontal")
    bar.set_label("Cells per hexagon (log scale)", fontsize=8.5, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    uncertainty(fig.add_subplot(low[len(trained)]), trained, len(trained) + 3)

    fig.text(0.055, 0.965, "Model results: " + ", ".join(STYLE[m][0] for m in trained), fontsize=17, fontweight="bold", color=INK)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"wrote {OUT}")
    singles(models, trained, cells, split)


if __name__ == "__main__":
    main()
