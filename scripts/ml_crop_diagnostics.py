#!/usr/bin/env python3
"""Illustrate how the ML (COFFEE) late-century cropland expansion carries
into the extension.

Usage:  python scripts/ml_crop_diagnostics.py [out_dir]   (default output/ML/figs)

Writes ml_cropland_extension.png:
  a  ML global cropland and pasture, input (2024-2100) + extension (2101-2148)
  b  annual change in global cropland, ML vs LN vs HL, input + extension
  c  map: ML cropland change 2080-2100 (input)
  d  map: ML cropland change 2100-2148 (extension)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from src import config as cfg
from src.data import load_states
from src.pipeline import _cell_area

# ── Style (matches hl_diagnostics.py) ──
SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"   # blue, orange, aqua
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 9, "text.color": INK,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
})

EXT_FILES = {  # extension file holding cropland / pastr for each scenario
    "ML": {"cropland": "cropland_ML_COFFEE", "pastr": "grazing_ML_COFFEE"},
    "LN": {"cropland": "croptypes_LN_AIM_v3", "pastr": "croptypes_LN_AIM_v3"},
    "HL": {"cropland": "cropland_HL_WITCH_pltns_Sept28", "pastr": "grazing_HL_WITCH_Sept28"},
}


def ext_path(sc, stem):
    return next(sc.output_dir.glob(f"{stem}_extension_transient_*.nc"))


def global_series(key, var):
    """Global area (Mkm²) of `var`: input years + extension years."""
    sc = cfg.get_scenario(key)
    ds_in = load_states(scen=sc)
    ds_ext = xr.open_dataset(ext_path(sc, EXT_FILES[key][var]), decode_times=False)
    area = _cell_area(ds_in.lat.values, ds_in.lon.values) / 1e6
    tot = lambda da: np.array([np.nansum(da.isel(time=i).values * area) for i in range(da.sizes["time"])])
    return (ds_in.time.values.astype(int), tot(ds_in[var]),
            ds_ext.time.values.astype(int), tot(ds_ext[var]))


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12.5, 8.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 0.95, 0.05], hspace=0.42, wspace=0.28)

    # ── a: ML cropland & pasture ──
    ax = fig.add_subplot(gs[0, 0])
    for var, col, lab in [("cropland", S2, "Cropland"), ("pastr", S1, "Pasture")]:
        yi, si, ye, se = global_series("ML", var)
        ax.plot(yi, si, color=col)
        ax.plot(np.r_[yi[-1], ye], np.r_[si[-1], se], color=col, ls="--")
        ax.annotate(f"{lab} {se[-1]:.1f}", (ye[-1], se[-1]), xytext=(4, 6 if var == "cropland" else -6),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
        if var == "cropland":
            ax.annotate(f"+{se[-1] - si[-1]:.1f} Mkm² after 2100",
                        (2124, float(np.interp(2124, ye, se))), xytext=(-20, -38), textcoords="offset points",
                        fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.axvline(2100, color=BASE, lw=0.8, zorder=0)
    ax.text(2100, 1.0, " 2100", transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, color=MUTED)
    ax.set_xlim(2024, 2172)
    ax.set_ylabel("Global area (Mkm²)")
    ax.set_title("a  ML (COFFEE): cropland turns up after 2080")
    ax.plot([], [], color=MUTED, label="COFFEE input"); ax.plot([], [], color=MUTED, ls="--", label="Extension")
    ax.legend(loc="center left")

    # ── b: annual cropland change, ML vs LN vs HL ──
    ax = fig.add_subplot(gs[0, 1])
    for key, col in [("ML (COFFEE)", "#7a3fb0"), ("LN (AIM)", "#8a8a2a"), ("HL (WITCH)", "#3a3a3a")]:
        k = key.split()[0]
        yi, si, ye, se = global_series(k, "cropland")
        y = np.r_[yi, ye]; s = np.r_[si, se]
        d = np.diff(s) * 1000  # thousand km²/yr
        ax.plot(y[1:][y[1:] <= 2100], d[y[1:] <= 2100], color=col, label=key)
        ax.plot(y[1:][y[1:] >= 2100], d[y[1:] >= 2100], color=col, ls="--")
    ax.axhline(0, color=BASE, lw=0.8)
    ax.axvline(2100, color=BASE, lw=0.8, zorder=0)
    ax.set_xlim(2024, 2150)
    ax.legend(loc="lower left")
    ax.set_ylabel("Change in global cropland (10³ km²/yr)")
    ax.set_title("b  Extension carries the final-year rate (dashed), ramped to zero")

    # ── c, d: maps ──
    sc = cfg.get_scenario("ML")
    ds_in = load_states(scen=sc)
    ds_ext = xr.open_dataset(ext_path(sc, EXT_FILES["ML"]["cropland"]), decode_times=False)
    c = ds_in["cropland"]
    d_in = (c.sel(time=2100).values - c.sel(time=2080).values)
    d_ext = (ds_ext["cropland"].isel(time=-1).values - c.sel(time=2100).values)
    lim = 0.3
    ext = [-180, 180, -90, 90]
    for i, (dd, title) in enumerate([(d_in, "c  Cropland change 2080–2100 (COFFEE input)"),
                                     (d_ext, f"d  Cropland change 2100–{int(ds_ext.time[-1])} (extension)")]):
        ax = fig.add_subplot(gs[1, i])
        m = np.where(np.abs(dd) < 1e-4, np.nan, dd)
        im = ax.imshow(m, extent=ext, origin="upper" if ds_in.lat.values[0] > 0 else "lower",
                       cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest", aspect="auto")
        ax.set_ylim(-60, 85); ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_facecolor("#eeede8")
        ax.set_title(title)
    cax = fig.add_subplot(gs[2, :]); cax.remove()
    cax = fig.add_axes([0.35, cax.get_position().y0, 0.3, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Change in cropland fraction of grid cell", color=INK2)

    out = out_dir / "ml_cropland_extension.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.get_scenario("ML").output_dir / "figs")
