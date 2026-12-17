"""Build the composite grooming figure used in the report.

Usage: python make_report_figure.py [tracking.csv] [output.png]
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False})

import sys, os
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "grooming_src_tracking.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else "fig_grooming_main.png"
FPS, P_CUT, L_REF = 30.0, 0.60, None

df = pd.read_csv(CSV, header=[0, 1, 2], index_col=0)
df.columns = df.columns.droplevel(0)


def xy(part):
    x = df[(part, "x")].astype(float).copy()
    y = df[(part, "y")].astype(float).copy()
    bad = df[(part, "likelihood")].astype(float) < P_CUT
    x[bad], y[bad] = np.nan, np.nan
    return (x.interpolate(limit=5, limit_area="inside").to_numpy(),
            y.interpolate(limit=5, limit_area="inside").to_numpy())


hx, hy = xy("head"); tx, ty = xy("thorax"); ax_, ay = xy("abdomen_tip")
L = float(np.nanmedian(np.hypot(tx - ax_, ty - ay)))
ux, uy = hx - tx, hy - ty
nn = np.hypot(ux, uy); ux, uy = ux / nn, uy / nn
lx, ly = xy("foreleg_L")
dx, dy = lx - tx, ly - ty
a, c = dx * ux + dy * uy, -dx * uy + dy * ux
sm = lambda v: pd.Series(v).rolling(5, center=True, min_periods=1).median().to_numpy()
speed = sm(np.hypot(np.gradient(a), np.gradient(c)) * FPS / L)
loco = sm(np.hypot(np.gradient(tx), np.gradient(ty)) * FPS / L)

med = np.nanmedian(speed); mad = np.nanmedian(np.abs(speed - med))
v_th, loco_th = med + 1.5 * mad, float(np.nanquantile(loco, 0.80))
mask = np.nan_to_num((speed > v_th) & (loco < loco_th), nan=False)
t = np.arange(len(df)) / FPS
T = len(df) / FPS


def bouts(m, merge_s, min_s):
    mm = m.astype(np.int8)
    idx = np.flatnonzero(np.diff(np.r_[0, mm, 0]))
    runs = [[s, e] for s, e in zip(idx[::2], idx[1::2])]
    g = int(round(merge_s * FPS)); out = []
    for s, e in runs:
        if out and s - out[-1][1] <= g:
            out[-1][1] = e
        else:
            out.append([s, e])
    mn = int(round(min_s * FPS))
    return [(s, e) for s, e in out if (e - s) >= mn]


sweeps = bouts(mask, 0.15, 0.20)
episodes = bouts(mask, 2.0, 3.0)

GREEN, ORANGE, GREY = "#4f8a6d", "#c9794f", "#b8bfc6"

fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(4, 2, height_ratios=[0.5, 1.5, 1.0, 1.5],
                      hspace=0.62, wspace=0.42,
                      left=0.11, right=0.90, top=0.92, bottom=0.13)

# ---- A: ethogram strip --------------------------------------------------
axE = fig.add_subplot(gs[0, :])
axE.add_patch(Rectangle((0, 0), T, 1, color="#eef0f2", lw=0))
for s, e in episodes:
    axE.add_patch(Rectangle((s / FPS, 0), (e - s) / FPS, 1, color=GREEN, alpha=.30, lw=0))
for s, e in sweeps:
    axE.add_patch(Rectangle((s / FPS, 0), (e - s) / FPS, 1, color=GREEN, lw=0))
walk = np.nan_to_num(loco >= loco_th, nan=False)
for s, e in bouts(walk, 0.1, 0.3):
    axE.add_patch(Rectangle((s / FPS, 0), (e - s) / FPS, 1, color=ORANGE, lw=0))
axE.set_xlim(0, T); axE.set_ylim(0, 1); axE.set_yticks([])
axE.set_xticklabels([]); axE.spines[:].set_visible(False)
axE.set_title("A   Ethogram", loc="left", fontsize=9.5, pad=4)
axE.text(T * 1.004, 0.5, "", va="center")
axE.legend(handles=[Rectangle((0, 0), 1, 1, color=GREEN),
                    Rectangle((0, 0), 1, 1, color=GREEN, alpha=.30),
                    Rectangle((0, 0), 1, 1, color=ORANGE),
                    Rectangle((0, 0), 1, 1, color="#eef0f2")],
           labels=["grooming sweep", "grooming episode", "locomotion", "other"],
           ncol=4, fontsize=7, frameon=False,
           loc="lower left", bbox_to_anchor=(0, 1.15))

# ---- B: speed trace -----------------------------------------------------
axS = fig.add_subplot(gs[1, :])
for s, e in episodes:
    axS.axvspan(s / FPS, e / FPS, color=GREEN, alpha=.10, lw=0)
for s, e in sweeps:
    axS.axvspan(s / FPS, e / FPS, color=GREEN, alpha=.28, lw=0)
axS.plot(t, speed, color="#1b2a3a", lw=1.0)
axS.axhline(v_th, color="#2a7fbf", ls="--", lw=.9)
axS.text(T, v_th, f" {v_th:.2f}", color="#2a7fbf", fontsize=7, va="bottom", ha="right")
axS.set_ylabel("Foreleg speed\n(L s$^{-1}$)")
axS.set_xlim(0, T); axS.set_xticklabels([])
axS.set_title("B   Foreleg speed, body-centred", loc="left", fontsize=9.5, pad=3)

# ---- C: locomotion ------------------------------------------------------
axL = fig.add_subplot(gs[2, :])
axL.plot(t, loco, color="#777777", lw=1.0)
axL.axhline(loco_th, color=ORANGE, ls="--", lw=.9)
axL.set_ylabel("Locomotion\n(L s$^{-1}$)"); axL.set_xlabel("Time (s)", labelpad=2)
axL.set_xlim(0, T)
axL.set_title("C   Thorax speed, lab frame", loc="left", fontsize=9.5, pad=3)

# ---- D: sweep durations and intervals -----------------------------------
axD = fig.add_subplot(gs[3, 0])
d = np.array([(e - s) / FPS for s, e in sweeps])
on = np.array([s / FPS for s, e in sweeps])
iv = np.diff(on)
axD.hist(d, bins=np.arange(0.25, 0.80, 0.1), color="#9fc0dc", edgecolor="#2a4a66")
axD.set_xlabel("Sweep duration (s)", labelpad=2); axD.set_ylabel("Count")
axD.set_yticks([0, 1, 2, 3])
axD.set_title("D   Within-episode structure", loc="left", fontsize=9.5, pad=3)
axD.text(0.98, 0.95, f"n = {len(d)}\nmedian {np.median(d):.2f} s\nonset interval {iv.mean():.2f} s",
         transform=axD.transAxes, ha="right", va="top", fontsize=7, color="#33465a")

# ---- E: grain dependence -------------------------------------------------
axG = fig.add_subplot(gs[3, 1])
grains = [(0.15, 0.20), (0.5, 0.5), (1.0, 1.0), (2.0, 3.0)]
labels = ["0.15 / 0.20", "0.5 / 0.5", "1.0 / 1.0", "2.0 / 3.0"]
ns, meds = [], []
for mg, mn in grains:
    b = bouts(mask, mg, mn)
    dd = np.array([(e - s) / FPS for s, e in b])
    ns.append(len(b)); meds.append(np.median(dd) if len(dd) else 0)
x = np.arange(len(grains))
axG.bar(x - .2, ns, width=.4, color="#8fb4d6", edgecolor="#2a4a66", label="events")
axG.set_ylabel("Events", color="#2a4a66")
axG.set_xticks(x); axG.set_xticklabels(labels, fontsize=6.8)
axG.set_xlabel("merge gap / min duration (s)", fontsize=7.5, labelpad=2)
ax2 = axG.twinx()
ax2.bar(x + .2, meds, width=.4, color=ORANGE, edgecolor="#7a4428", label="median duration")
ax2.set_ylabel("Median duration (s)", color="#7a4428")
ax2.spines["top"].set_visible(False)
axG.legend(handles=[Rectangle((0,0),1,1,color="#8fb4d6"), Rectangle((0,0),1,1,color=ORANGE)],
           labels=["events", "median duration"], fontsize=6.5, frameon=False,
           loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)
axG.set_title("E   Dependence on bout definition", loc="left", fontsize=9.5, pad=3)

fig.savefig(OUT, dpi=230)
print("episodes:", [(round(s/FPS,2), round(e/FPS,2)) for s, e in episodes])
print("sweeps:", len(sweeps), "median", round(float(np.median(d)),2),
      "interval", round(float(iv.mean()),2))
print("ok")
