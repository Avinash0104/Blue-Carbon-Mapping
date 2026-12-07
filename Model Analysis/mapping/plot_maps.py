"""PNG pictures of the mangrove mask, the Sentinel-2 composite and the biomass maps, one picture per file.

    python mapping/plot_maps.py inputs        mask and satellite pictures          (from the Model Analysis folder)
    python mapping/plot_maps.py predictions   biomass and uncertainty pictures     (after mapping/predict_baselines.py and mapping/predict_unets.py)
    python mapping/plot_maps.py labels        GEDI label cells on the same scale as the maps (needs the baseline maps for the scale)

Each layer gets a Sabah-wide overview (200 m blocks; narrow fringes look wider than they are) and 3 close-ups (20 x 20 km
at the full 10 m, the squares A, B, C with the most mangrove). Writes to the vault folder figures/maps/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from rasterio.warp import transform as warp
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_PREP = ROOT.parent / "Data Preparation"
MASK = DATA_PREP / "data" / "raw" / "mask" / "sabah_mangrove_mask.tif"
COMPOSITE = DATA_PREP / "data" / "raw" / "satellite" / "composite"
DISTRICTS = DATA_PREP / "data" / "raw" / "boundaries" / "sabah_districts_gaul2025.geojson"
MAPS = ROOT / "data" / "maps"
CELLS = DATA_PREP / "data" / "processed" / "labels" / "gedi_cells.csv"
OUT = ROOT.parent / "Project Context" / "Blue Carbon Mapping" / "figures" / "maps"

BLOCK = 20                    # overview: 20 x 20 pixels = 200 m
ZOOM = 2000                   # close-up: 2000 pixels = 20 km
APART = 6000                  # close-ups are at least 60 km apart
STRIP = 500                   # rows read at once (a multiple of BLOCK); small, to keep the memory low
RGB_MAX = 0.18                # reflectance shown as full brightness
DPI = 270                     # enough that every array cell gets at least one picture pixel
INK, MUTED, LINE, GREEN = "#191919", "#666666", "#9a9a9a", "#0f7b52"
MODELS = {"rf": "Random Forest", "xgb": "XGBoost", "attention_unet": "Attention U-Net", "nested_unet": "UNet++"}


def block_sum(a):
    """Sum over BLOCK x BLOCK squares of the last two axes (edges padded with zeros)."""
    h, w = a.shape[-2:]
    pad = [(0, 0)] * (a.ndim - 2) + [(0, -h % BLOCK), (0, -w % BLOCK)]
    a = np.pad(a, pad)
    s = a.shape[:-2] + (a.shape[-2] // BLOCK, BLOCK, a.shape[-1] // BLOCK, BLOCK)
    return a.reshape(s).sum(axis=(-3, -1))


def overview(path, bands=(1,), valid=lambda a: a != -9999):
    """Block mean (bands, h, w) of the valid pixels of one raster; NaN where a block has none."""
    with rasterio.open(path) as ds:
        total, count = [], []
        for r in range(0, ds.height, STRIP):
            a = ds.read(list(bands), window=Window(0, r, ds.width, min(STRIP, ds.height - r)))
            ok = valid(a)
            total.append(block_sum(np.where(ok, a, 0).astype("float64")))
            count.append(block_sum(ok.astype("int32")))
    total, count = np.concatenate(total, axis=1), np.concatenate(count, axis=1)
    with np.errstate(invalid="ignore"):
        return total / count


def mask_overview():
    """Share of each block that is mangrove (NaN where none)."""
    with rasterio.open(MASK) as ds:
        parts = [block_sum((ds.read(1, window=Window(0, r, ds.width, min(STRIP, ds.height - r))) == 1).astype("int32"))
                 for r in range(0, ds.height, STRIP)]
    share = np.concatenate(parts) / BLOCK ** 2
    return np.where(share > 0, share, np.nan)


def zoom_areas(share):
    """3 windows with the most mangrove, at least APART pixels from each other, as (row0, col0) on the 10 m grid."""
    k = ZOOM // BLOCK
    s = np.zeros((share.shape[0] + 1, share.shape[1] + 1))
    s[1:, 1:] = np.nan_to_num(share).cumsum(0).cumsum(1)
    score = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    with rasterio.open(MASK) as ds:
        h, w = ds.height, ds.width
    found = []
    for flat in np.argsort(score, axis=None)[::-1]:
        r, c = (int(v) * BLOCK for v in np.unravel_index(flat, score.shape))
        r, c = min(r, h - ZOOM), min(c, w - ZOOM)
        if all(max(abs(r - a), abs(c - b)) >= APART for a, b in found):
            found.append((r, c))
        if len(found) == 3:
            break
    return dict(zip("ABC", found))


def outlines():
    """District borders as lines in the 10 m grid's metres."""
    def rings(g):
        if g["type"] == "GeometryCollection":                  # several districts; their stray LineStrings are skipped
            return [r for part in g["geometries"] for r in rings(part)]
        if g["type"] == "Polygon":
            return g["coordinates"]
        if g["type"] == "MultiPolygon":
            return [r for polygon in g["coordinates"] for r in polygon]
        assert g["type"] == "LineString", f"unexpected geometry in {DISTRICTS.name}: {g['type']}"
        return []

    lines = []
    for feature in json.loads(DISTRICTS.read_text())["features"]:
        for ring in rings(feature["geometry"]):
            lon, lat = zip(*[p[:2] for p in ring])
            x, y = warp("EPSG:4326", "EPSG:32650", lon, lat)
            lines.append(np.column_stack([x, y]))
    return lines


def extent(r0, c0, h, w):
    with rasterio.open(MASK) as ds:
        t = ds.transform
    return [t.c + c0 * t.a, t.c + (c0 + w) * t.a, t.f + (r0 + h) * t.e, t.f + r0 * t.e]


def picture(name, title, image, box, lines, cmap=None, limits=None, label=None, areas=None, points=None):
    """One map: image (2-D values with NaN = blank, or an RGBA array); points = (x, y, values, marker size) drawn on top."""
    wide = (box[1] - box[0]) / (box[3] - box[2])
    fig, ax = plt.subplots(figsize=(10, 10 / max(wide, 1) + 0.5), layout="constrained")
    im = ax.imshow(image, extent=box, interpolation="nearest", cmap=cmap,
                   **({"vmin": limits[0], "vmax": limits[1]} if limits else {}))
    if points:
        x, y, v, size = points
        im = ax.scatter(x, y, c=v, s=size, cmap=cmap, vmin=limits[0], vmax=limits[1], marker="s", linewidths=0)
    if lines:
        ax.add_collection(LineCollection(lines, colors=LINE, linewidths=0.5))
    for letter, (r, c) in (areas or {}).items():
        x0, x1, y0, y1 = extent(r, c, ZOOM, ZOOM)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=1))
        ax.annotate(letter, (x0, y1), xytext=(0, 2), textcoords="offset points", fontsize=11, fontweight="bold", color=INK)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.set_xlabel("Easting (km, UTM 50N)", color=MUTED)
    ax.set_ylabel("Northing (km)", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=10)
    if label:
        bar = fig.colorbar(im, ax=ax, shrink=0.8, extend="both")
        bar.set_label(label, color=MUTED)
        bar.ax.tick_params(colors=MUTED, labelsize=9)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/maps/{name}.png", flush=True)


def to_rgba(rgb):
    """(3, h, w) reflectance with NaN -> picture; blank where there is no data."""
    ok = np.isfinite(rgb).all(axis=0)
    return np.dstack([*np.clip(np.nan_to_num(rgb) / RGB_MAX, 0, 1), ok.astype(float)])


def read_rgb(r0, c0):
    """True colour (B4, B3, B2 = file bands 3, 2, 1) of one close-up, NaN = no data."""
    out = np.full((3, ZOOM, ZOOM), np.nan, "float32")
    with rasterio.open(MASK) as grid:
        t = grid.transform
    for f in sorted(COMPOSITE.glob("sabah_composite_2019_2023*.tif")):
        with rasterio.open(f) as ds:
            ro, co = round((t.f - ds.transform.f) / 10), round((ds.transform.c - t.c) / 10)
            a, b = max(r0, ro), min(r0 + ZOOM, ro + ds.height)
            c, d = max(c0, co), min(c0 + ZOOM, co + ds.width)
            if a >= b or c >= d:
                continue
            v = ds.read([3, 2, 1], window=Window(c - co, a - ro, d - c, b - a)).astype("float32")
            out[:, a - r0:b - r0, c - c0:d - c0] = np.where(v == -32768, np.nan, v / 10000)
    return out


def rgb_overview():
    """True colour of the whole grid in 200 m blocks, pieced together from the composite files."""
    with rasterio.open(MASK) as grid:
        t, h, w = grid.transform, grid.height, grid.width
    total = np.zeros((3, -(-h // BLOCK), -(-w // BLOCK)))
    count = np.zeros_like(total)
    step = 500                                    # smaller strips than elsewhere: 3 wide bands need a lot of memory
    for r in range(0, h, step):
        a = np.full((3, min(step, h - r), w), -32768, "int16")
        for f in sorted(COMPOSITE.glob("sabah_composite_2019_2023*.tif")):
            with rasterio.open(f) as ds:
                ro, co = round((t.f - ds.transform.f) / 10), round((ds.transform.c - t.c) / 10)
                top, bottom = max(r, ro), min(r + a.shape[1], ro + ds.height)
                right = min(w, co + ds.width)
                if top >= bottom or co >= right:
                    continue
                a[:, top - r:bottom - r, co:right] = ds.read([3, 2, 1], window=Window(0, top - ro, right - co, bottom - top))
        ok = a != -32768
        i = r // BLOCK
        s = block_sum(np.where(ok, a, 0).astype("float64"))
        total[:, i:i + s.shape[1]] += s / 10000
        count[:, i:i + s.shape[1]] += block_sum(ok.astype("int32"))
    with np.errstate(invalid="ignore"):
        return total / count


def full_box(shape):
    return extent(0, 0, shape[0] * BLOCK, shape[1] * BLOCK)


def land_box(lines):
    """Extent of the districts, with a little room."""
    p = np.vstack(lines)
    return [p[:, 0].min() - 5000, p[:, 0].max() + 5000, p[:, 1].min() - 5000, p[:, 1].max() + 5000]


def sabah(name, title, image, shape, lines, areas, **kw):
    """A Sabah-wide picture, cropped to the districts."""
    wide, box = land_box(lines), full_box(shape)
    px = BLOCK * 10
    c0, c1 = max(int((wide[0] - box[0]) // px), 0), min(int((wide[1] - box[0]) // px) + 1, shape[1])
    r0, r1 = max(int((box[3] - wide[3]) // px), 0), min(int((box[3] - wide[2]) // px) + 1, shape[0])
    picture(name, title, image[r0:r1, c0:c1], extent(r0 * BLOCK, c0 * BLOCK, (r1 - r0) * BLOCK, (c1 - c0) * BLOCK),
            lines, areas=areas, **kw)


def inputs(share, areas, lines):
    green = matplotlib.colors.ListedColormap([GREEN])
    sabah("mask_sabah", "Mangrove mask, Sabah", np.where(np.isfinite(share), 1.0, np.nan), share.shape, lines, areas,
          cmap=green, limits=(0, 1))
    for letter, (r, c) in areas.items():
        with rasterio.open(MASK) as ds:
            m = ds.read(1, window=Window(c, r, ZOOM, ZOOM))
        picture(f"mask_area_{letter}", f"Mangrove mask, area {letter}", np.where(m == 1, 1.0, np.nan),
                extent(r, c, ZOOM, ZOOM), None, cmap=green, limits=(0, 1))
        picture(f"satellite_area_{letter}", f"Sentinel-2 true colour 2019-2023, area {letter}", to_rgba(read_rgb(r, c)),
                extent(r, c, ZOOM, ZOOM), None)
    rgb = rgb_overview()
    sabah("satellite_sabah", "Sentinel-2 true colour 2019-2023, mangroves and 200 m buffer", to_rgba(rgb),
          share.shape, lines, areas)


def colour_limits(kind):
    """2nd and 98th percentile of the 10 m values (every 50th valid pixel), all four models together: one shared scale."""
    sample = []
    for m in MODELS:
        with rasterio.open(MAPS / f"{m}_{kind}.tif") as ds:
            for r in range(0, ds.height, STRIP):
                a = ds.read(1, window=Window(0, r, ds.width, min(STRIP, ds.height - r)))
                sample.append(a[a != -9999][::50])
    low, high = np.percentile(np.concatenate(sample), [2, 98])
    return float(low), float(high)


def labels(share, areas, lines):
    """The GEDI label cells (all 12,638: train, validation and test), coloured by their biomass on the same scale as the maps."""
    import pandas as pd
    cells = pd.read_csv(CELLS)
    limits = colour_limits("agb")
    kw = dict(cmap="viridis", limits=limits, label="GEDI label, above-ground biomass (Mg/ha)")
    grey = lambda inside: np.dstack([np.full(inside.shape, 0.86)] * 3 + [inside.astype(float)])
    sabah("labels_sabah", f"GEDI label cells, Sabah ({len(cells):,} cells of 25 m)", grey(np.isfinite(share)), share.shape, lines, areas,
          points=(cells.x_utm, cells.y_utm, cells.agb_main, 5), **kw)
    for letter, (r, c) in areas.items():
        with rasterio.open(MASK) as ds:
            inside = ds.read(1, window=Window(c, r, ZOOM, ZOOM)) == 1
        x0, x1, y0, y1 = extent(r, c, ZOOM, ZOOM)
        here = cells[cells.x_utm.between(x0, x1) & cells.y_utm.between(y0, y1)]
        picture(f"labels_area_{letter}", f"GEDI label cells, area {letter} ({len(here):,} cells)", grey(inside),
                (x0, x1, y0, y1), None, points=(here.x_utm, here.y_utm, here.agb_main, 9), **kw)
        print(f"area {letter}: {len(here)} label cells", flush=True)


def predictions(share, areas, lines):
    for kind, cmap, title, label in (("agb", "viridis", "above-ground biomass", "Above-ground biomass (Mg/ha)"),
                                     ("std", "magma_r", "uncertainty", "Standard deviation of the 5 members (Mg/ha)")):
        big = {m: overview(MAPS / f"{m}_{kind}.tif")[0] for m in MODELS}
        limits = colour_limits(kind)
        for m, text in MODELS.items():
            kw = dict(cmap=cmap, limits=limits, label=label)
            sabah(f"{m}_{kind}_sabah", f"{text} {title}, Sabah", big[m], share.shape, lines, areas, **kw)
            for letter, (r, c) in areas.items():
                with rasterio.open(MAPS / f"{m}_{kind}.tif") as ds:
                    v = ds.read(1, window=Window(c, r, ZOOM, ZOOM))
                picture(f"{m}_{kind}_area_{letter}", f"{text} {title}, area {letter}", np.where(v == -9999, np.nan, v),
                        extent(r, c, ZOOM, ZOOM), None, **kw)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("inputs", "predictions", "labels"):
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    share = mask_overview()
    {"inputs": inputs, "predictions": predictions, "labels": labels}[what](share, zoom_areas(share), outlines())
