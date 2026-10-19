"""Event diagnostics for the G memory law: salinity return after spring freshening and flow pulses.

Writes
  memory_events_crossings.csv  per model, year and threshold: for each series (observed, model) the
                               first day after its own last spring (Feb-Jun) day below the threshold
                               on which daily-mean EC stays at or above it for --persist days;
                               lag = model - observed (days, negative = salinity returns too early)
  memory_events_pulses.csv     per model and daily-NDO pulse: minimum daily EC and its timing, and
                               the falling-limb residual (minimum to peak + 45 d)
Summaries are by window (calibration / withheld), with means and standard errors across years or
events rather than across 15-min samples.

Run from example/ with PYTHONPATH including ../src:
  python memory_event_diagnostics.py --models ssgam_b0.19_k7_mg1 ssgam_b0.19_k7_mg0
"""

import argparse

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from mrzecest.ec_boundary import ec_est_yaml
from dsg_evaluate import FIT, HELDOUT, PAD, SPINUP, SRC
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

MIN_COVERAGE = 0.75
PULSE_PRE = pd.Timedelta("10D")
PULSE_POST = pd.Timedelta("45D")


def daily_mean(s, min_coverage=MIN_COVERAGE):
    """Daily mean, NaN on days with less than ``min_coverage`` of the samples present."""
    per_day = s.resample("D").size()
    full = per_day.max()
    d = s.resample("D").mean()
    return d.where(s.resample("D").count() >= min_coverage * full)


def window_of(t):
    if FIT[0] <= t <= FIT[1]:
        return "calibration"
    if HELDOUT[0] <= t <= HELDOUT[1]:
        return "withheld"
    return None


def first_persistent_rise(s, start, threshold, persist):
    """First day >= ``start`` from which ``s`` stays >= ``threshold`` for ``persist`` days.

    NaN days are skipped; at least half of each ``persist``-day run must be present.
    """
    seg = s.loc[start:]
    vals = seg.to_numpy()
    for i in range(len(vals) - persist + 1):
        run = vals[i:i + persist]
        ok = np.isfinite(run)
        if np.isfinite(vals[i]) and ok.sum() * 2 >= persist and (run[ok] >= threshold).all():
            return seg.index[i]
    return pd.NaT


def salinity_return(s, year, threshold, persist):
    """Last Feb-Jun day of ``year`` below ``threshold`` and the persistent rise after it (NaT if none)."""
    spring = s.loc[f"{year}-02-01":f"{year}-06-30"]
    fresh = spring.index[spring < threshold]
    if fresh.empty:
        return pd.NaT, pd.NaT
    return fresh[-1], first_persistent_rise(s.loc[:f"{year}-12-31"], fresh[-1], threshold, persist)


def crossings(obs_d, pred_d, thresholds, persist):
    rows = []
    for year in sorted(set(obs_d.index.year)):
        for thr in thresholds:
            anchor, t_obs = salinity_return(obs_d, year, thr, persist)
            win = None if pd.isna(anchor) else window_of(anchor)
            if win is None:
                continue
            row = {"year": year, "window": win, "threshold": thr, "anchor": anchor.date(),
                   "obs_day": None if pd.isna(t_obs) else t_obs.date()}
            for k, p in pred_d.items():
                _, t_p = salinity_return(p, year, thr, persist)
                row[f"{k}_day"] = None if pd.isna(t_p) else t_p.date()
                row[f"{k}_lag"] = (t_p - t_obs).days if not (pd.isna(t_p) or pd.isna(t_obs)) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def pulses(ndo_d, obs_d, pred_d, min_peak, prominence):
    q = ndo_d.dropna()
    peaks, _ = find_peaks(np.log(q.clip(lower=1.0)).to_numpy(), prominence=np.log(prominence), distance=30)
    rows = []
    for i in peaks:
        t_peak = q.index[i]
        win = window_of(t_peak)
        if win is None or q.iloc[i] < min_peak:
            continue
        o = obs_d.loc[t_peak - PULSE_PRE:t_peak + PULSE_POST]
        if o.notna().mean() < 0.8:
            continue
        t_min = o.idxmin()
        row = {"peak": t_peak.date(), "window": win, "ndo_peak": float(q.iloc[i]),
               "obs_min": float(o.min()), "obs_min_lag": (t_min - t_peak).days}
        fall_o = o.loc[t_min:]
        for k, p in pred_d.items():
            pw = p.loc[o.index]
            fall_p = pw.loc[t_min:]
            ok = fall_o.notna() & fall_p.notna()
            row[f"{k}_min_log10_ratio"] = float(np.log10(pw.min() / o.min()))
            row[f"{k}_min_timing"] = (pw.idxmin() - t_min).days
            row[f"{k}_fall_bias"] = float((fall_p[ok] - fall_o[ok]).mean())
            row[f"{k}_fall_log10_bias"] = float(np.log10(fall_p[ok] / fall_o[ok]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, models, metrics, by):
    rows = []
    for keys, g in df.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for k in models:
            r = dict(zip(by, keys), model=k)
            for m in metrics:
                v = g[f"{k}_{m}"].dropna()
                r[f"{m} mean"] = v.mean()
                r[f"{m} se"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                r[f"{m} median"] = v.median()
            r["n"] = len(g)
            r["n missing"] = int(g[f"{k}_{metrics[0]}"].isna().sum())
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", required=True, help="model tags: model_<ndo source>_<tag>.yaml")
    p.add_argument("--thresholds", nargs="+", type=float, default=[2640.0, 5000.0, 10000.0],
                   help="daily-mean EC thresholds (uS/cm) for salinity return")
    p.add_argument("--persist", type=int, default=7, help="days EC must stay above a threshold")
    p.add_argument("--pulse-min", type=float, default=20000.0, help="minimum daily NDO at a pulse peak (cfs)")
    p.add_argument("--pulse-prominence", type=float, default=2.0,
                   help="minimum peak / surrounding-trough NDO ratio for a pulse")
    p.add_argument("--out", default="memory_events", help="prefix of the output CSVs")
    args = p.parse_args()

    ndo = get_ndo(SRC, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    s0 = max(ndo.first_valid_index(), HELDOUT[0] - SPINUP)
    e0 = min(ndo.last_valid_index(), elev.last_valid_index() - PAD, FIT[1])
    pred_d = {k: daily_mean(ec_est_yaml(ndo.loc[s0:e0], elev.loc[s0 - PAD:e0 + PAD],
                                        f"model_{SRC}_{k}.yaml").squeeze().loc[HELDOUT[0]:])
              for k in args.models}
    obs_d = daily_mean(obs15.squeeze().loc[HELDOUT[0]:e0])
    ndo_d = ndo.squeeze().loc[HELDOUT[0]:e0].resample("D").mean()

    pd.set_option("display.width", 220)
    fmt = lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.0f}"
    cx = crossings(obs_d, pred_d, args.thresholds, args.persist)
    cx.to_csv(f"{args.out}_crossings.csv", index=False, float_format="%.4g")
    print(f"wrote {args.out}_crossings.csv")
    print("\nSalinity return after spring freshening: lag (days), model - observed; negative = early")
    print(summarize(cx, args.models, ["lag"], ["threshold", "window"]).to_string(index=False, float_format=fmt))
    print("\nLag by year (days):")
    print(cx.pivot_table(index="year", columns="threshold",
                         values=[f"{k}_lag" for k in args.models]).to_string(float_format=fmt))

    pu = pulses(ndo_d, obs_d, pred_d, args.pulse_min, args.pulse_prominence)
    pu.to_csv(f"{args.out}_pulses.csv", index=False, float_format="%.4g")
    print(f"\nwrote {args.out}_pulses.csv ({len(pu)} pulses)")
    print("Flow pulses: min EC log10(model/obs), min timing (days, model - obs), falling-limb bias")
    print(summarize(pu, args.models, ["min_log10_ratio", "min_timing", "fall_bias", "fall_log10_bias"],
                    ["window"]).to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
