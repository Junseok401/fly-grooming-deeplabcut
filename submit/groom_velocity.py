"""
Grooming quantification from DeepLabCut output, velocity readout.

Rationale
---------
The head-to-foreleg distance readout did not separate grooming from
non-grooming in this recording (unimodal distribution; at the best possible
threshold the false-alarm rate was 75%).  The tarsi are occluded by the head
during grooming, so their absolute position is the least reliable quantity in
the skeleton.  Foreleg *movement*, expressed in a body-centred frame, does not
depend on recovering the contact point, and is used here instead.

Readout
    1. rotate every frame into a body-centred frame (origin = thorax,
       +x = thorax -> head), so that the fly's own translation and turning
       do not appear as foreleg movement;
    2. foreleg speed = |d(position)/dt| in that frame, in body lengths / s;
    3. grooming = foreleg speed above threshold AND locomotion below
       threshold, so that walking is not scored as grooming.

Grooming is hierarchical, so the result depends on the grain at which
events are merged and filtered. Two settings are reported:

    sweep grain    merge 0.15 s, minimum 0.20 s -- individual leg sweeps
    episode grain  merge 2.0 s,  minimum 3.0 s  -- sustained grooming
                   episodes, approximating the >3 s bout criterion of
                   Qiao et al. (2018), eLife 7:e34497

The two are different levels of the same behaviour, not competing
estimates of one quantity. --merge-gap and --min-bout set the grain; the
summary also reports a sweep over four settings.

The speed threshold is set from the data (median + k x MAD of the whole
recording), not from the manual score, so that the comparison against the
manual score remains an independent check.
"""

from __future__ import annotations
import argparse, json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BODYPARTS = ("head", "foreleg_L", "foreleg_R", "thorax", "abdomen_tip")

@dataclass
class Params:
    fps: float = 30.0
    p_cut: float = 0.60       # likelihood below this -> missing
    k_mad: float = 1.5        # speed threshold = median + k_mad * MAD
    loco_quantile: float = 0.80   # locomotion above this quantile -> walking
    min_bout_s: float = 0.20
    min_gap_s: float = 0.15
    interp_limit: int = 5
    smooth_window: int = 5

def load_dlc(path):
    path = Path(path)
    df = pd.read_hdf(path) if path.suffix == ".h5" else pd.read_csv(path, header=[0,1,2], index_col=0)
    if df.columns.nlevels == 3:
        df.columns = df.columns.droplevel(0)
    missing = [b for b in BODYPARTS if b not in df.columns.get_level_values(0)]
    if missing:
        raise SystemExit(f"missing body parts in tracking file: {missing}")
    return df

def _xy(df, part, par):
    x = df[(part,"x")].astype(float).copy()
    y = df[(part,"y")].astype(float).copy()
    p = df[(part,"likelihood")].astype(float)
    bad = p < par.p_cut
    x[bad] = np.nan; y[bad] = np.nan
    x = x.interpolate(limit=par.interp_limit, limit_area="inside")
    y = y.interpolate(limit=par.interp_limit, limit_area="inside")
    return x.to_numpy(), y.to_numpy(), bad.to_numpy()

def body_frame_speed(df, par):
    hx, hy, _      = _xy(df, "head", par)
    tx, ty, _      = _xy(df, "thorax", par)
    ax_, ay, _     = _xy(df, "abdomen_tip", par)
    body_len = float(np.nanmedian(np.hypot(tx-ax_, ty-ay)))

    ux, uy = hx-tx, hy-ty
    nrm = np.hypot(ux, uy); ux, uy = ux/nrm, uy/nrm   # unit vector thorax->head

    speeds, excluded = {}, {}
    for leg in ("foreleg_L", "foreleg_R"):
        lx, ly, bad = _xy(df, leg, par)
        dx, dy = lx-tx, ly-ty
        a =  dx*ux + dy*uy          # along body axis
        c = -dx*uy + dy*ux          # perpendicular
        v = np.hypot(np.gradient(a), np.gradient(c)) * par.fps / body_len
        speeds[leg] = pd.Series(v).rolling(par.smooth_window, center=True,
                                           min_periods=1).median().to_numpy()
        excluded[leg] = 100.0 * np.mean(bad)

    # locomotion: thorax displacement in the lab frame
    loco = np.hypot(np.gradient(tx), np.gradient(ty)) * par.fps / body_len
    loco = pd.Series(loco).rolling(par.smooth_window, center=True,
                                   min_periods=1).median().to_numpy()
    return speeds, loco, body_len, excluded

def detect_bouts(mask, par):
    """mask -> list of (start_frame, end_frame_inclusive) after gap/length filtering."""
    m = mask.astype(bool).copy()
    idx = np.flatnonzero(np.diff(np.r_[0, m.view(np.int8), 0]))
    runs = list(zip(idx[::2], idx[1::2]))            # [start, end) pairs
    min_gap = int(round(par.min_gap_s * par.fps))
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] <= min_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_len = int(round(par.min_bout_s * par.fps))
    return [(s, e-1) for s, e in merged if (e - s) >= min_len]

def run(tracking_file, outdir, par, manual=None):
    outdir = Path(outdir); (outdir/"figures").mkdir(parents=True, exist_ok=True)
    df = load_dlc(tracking_file)
    speeds, loco, body_len, excluded = body_frame_speed(df, par)

    # the left foreleg is the tracked leg with usable signal; see README
    v = speeds["foreleg_L"]
    med = np.nanmedian(v); mad = np.nanmedian(np.abs(v - med))
    v_th = med + par.k_mad * mad
    loco_th = float(np.nanquantile(loco, par.loco_quantile))

    mask_raw = np.nan_to_num((v > v_th) & (loco < loco_th), nan=False)
    bouts = detect_bouts(mask_raw, par)

    n = len(df); t = np.arange(n)/par.fps
    dur = np.array([(e-s+1)/par.fps for s, e in bouts])
    stats = {
        "n_frames": n,
        "duration_analysed_s": round(n/par.fps, 2),
        "body_length_px": round(body_len, 2),
        "frames_excluded_pct": {k: round(x, 2) for k, x in excluded.items()},
        "speed_threshold_BL_per_s": round(float(v_th), 2),
        "locomotion_threshold_BL_per_s": round(loco_th, 2),
        "n_bouts": len(bouts),
        "bout_duration_median_s": round(float(np.median(dur)), 3) if len(dur) else None,
        "bout_duration_iqr_s": [round(float(np.percentile(dur,25)),3),
                                round(float(np.percentile(dur,75)),3)] if len(dur) else None,
        "bout_duration_range_s": [round(float(dur.min()),3), round(float(dur.max()),3)] if len(dur) else None,
        "time_grooming_pct": round(100.0*dur.sum()/(n/par.fps), 2) if len(dur) else 0.0,
        "params": asdict(par),
    }

    if manual is not None:
        a, b = manual
        truth = (t >= a) & (t < b)
        pred = np.zeros(n, bool)
        for s, e in bouts: pred[s:e+1] = True
        tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
        fn = int(((~pred) & truth).sum()); tn = int(((~pred) & ~truth).sum())
        stats["agreement_with_manual_score"] = {
            "manual_window_s": [a, b],
            "sensitivity_pct": round(100*tp/max(tp+fn,1), 1),
            "false_alarm_pct": round(100*fp/max(fp+tn,1), 1),
            "frames_tp_fp_fn_tn": [tp, fp, fn, tn],
        }

    pd.DataFrame([{"bout": i+1, "start_s": round(s/par.fps,3),
                   "end_s": round(e/par.fps,3), "duration_s": round((e-s+1)/par.fps,3)}
                  for i,(s,e) in enumerate(bouts)]).to_csv(outdir/"bouts.csv", index=False)

    # sensitivity to the speed threshold, at the chosen grain
    rows = []
    for k in (1.0, 1.25, 1.5, 1.75, 2.0):
        th = med + k*mad
        bb = detect_bouts(np.nan_to_num((v > th) & (loco < loco_th), nan=False), par)
        dd = np.array([(e-s+1)/par.fps for s, e in bb])
        rows.append({"k_mad": k, "threshold_BL_per_s": round(float(th),2), "n_bouts": len(bb),
                     "median_duration_s": round(float(np.median(dd)),3) if len(dd) else np.nan,
                     "time_grooming_pct": round(100*dd.sum()/(n/par.fps),2) if len(dd) else 0.0})
    pd.DataFrame(rows).to_csv(outdir/"threshold_sensitivity.csv", index=False)
    stats["threshold_sensitivity"] = rows

    # dependence on the grain at which events are merged and filtered
    grain = []
    for mg, mn, tag in [(0.15, 0.20, "sweep"), (0.5, 0.5, ""),
                        (1.0, 1.0, ""), (2.0, 3.0, "episode, Qiao-like")]:
        gp = Params(**{**asdict(par), "min_gap_s": mg, "min_bout_s": mn})
        bb = detect_bouts(mask_raw, gp)
        dd = np.array([(e-s+1)/par.fps for s, e in bb])
        grain.append({"merge_gap_s": mg, "min_bout_s": mn, "level": tag,
                      "n_events": len(bb),
                      "median_duration_s": round(float(np.median(dd)),3) if len(dd) else None,
                      "mean_duration_s": round(float(dd.mean()),3) if len(dd) else None,
                      "time_grooming_pct": round(100*dd.sum()/(n/par.fps),2) if len(dd) else 0.0,
                      "events_s": [[round(s/par.fps,2), round((e+1)/par.fps,2)] for s, e in bb]})
    pd.DataFrame([{k: v for k, v in g.items() if k != "events_s"} for g in grain]).to_csv(
        outdir/"grain_dependence.csv", index=False)
    stats["grain_dependence"] = grain

    # ---- figures -------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True,
                           gridspec_kw={"height_ratios":[2,1]})
    for s, e in bouts:
        ax[0].axvspan(s/par.fps, (e+1)/par.fps, color="#c8dcf0", lw=0, zorder=0)
    ax[0].plot(t, v, color="#1b2a3a", lw=1.1)
    ax[0].axhline(v_th, color="#2a7fbf", ls="--", lw=1)
    ax[0].set_ylabel("Foreleg speed\n(body lengths s$^{-1}$)")
    ax[0].text(0.995, 0.93, f"threshold = median + {par.k_mad}×MAD = {v_th:.2f}",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=8, color="#2a7fbf")
    ax[1].plot(t, loco, color="#777777", lw=1.1)
    ax[1].axhline(loco_th, color="#bb5533", ls="--", lw=1)
    ax[1].set_ylabel("Locomotion\n(body lengths s$^{-1}$)"); ax[1].set_xlabel("Time (s)")
    for a_ in ax: a_.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(outdir/"figures/fig1_trace.png", dpi=150); plt.close()

    if len(dur):
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.hist(dur, bins=np.arange(0, dur.max()+0.25, 0.1), color="#8fb4d6", edgecolor="#2a4a66")
        ax.set_xlabel("Bout duration (s)"); ax.set_ylabel("Bouts")
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout(); plt.savefig(outdir/"figures/fig2_bout_durations.png", dpi=150); plt.close()

    (outdir/"summary.json").write_text(json.dumps(stats, indent=2))
    return stats

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tracking_file")
    ap.add_argument("--outdir", default="results_velocity")
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--k-mad", type=float, default=1.5)
    ap.add_argument("--merge-gap", type=float, default=0.15,
                    help="merge events separated by less than this (s)")
    ap.add_argument("--min-bout", type=float, default=0.20,
                    help="discard events shorter than this (s)")
    ap.add_argument("--manual", nargs=2, type=float, default=None,
                    metavar=("START_S","END_S"),
                    help="manually scored grooming window, for validation only")
    a = ap.parse_args()
    par = Params(fps=a.fps, k_mad=a.k_mad,
                 min_gap_s=a.merge_gap, min_bout_s=a.min_bout)
    st = run(a.tracking_file, a.outdir, par, manual=tuple(a.manual) if a.manual else None)
    print(json.dumps({k:v for k,v in st.items() if k != "params"}, indent=2))
