"""Which drivers explain the ~14-day summer EC residuals of a fixed model?

Daily residual r = observed - modeled daily-mean EC (positive: model too fresh) over the
optimization window (default May 1-Oct 31) of the chosen years, band-passed to roughly
7-31 days (difference of centered 7- and 31-day means). Candidate drivers, band-passed
the same way, each tried at lags 0..7 days (driver leading):

  energy  tidal energy, 40h low-pass of squared 40h-high-passed stage (ft^2); low = neap
  dzdt    rate of change of 40h-filtered stage (ft/day): filling (+) / draining (-)
  zbar    40h-filtered stage (ft): subtidal setup, partly wind- and pressure-driven
  wind    optional daily-mean wind speed from --wind CSV (first column)

Reports per-driver correlation and best lag (pooled and per year), the variance share
of the residual in the band, a joint regression of the band-passed residual on all
drivers at their best lags, and the correlation of the tidal-range residual with energy.

Writes <out>.csv and <out>.png.

Run from example/ with PYTHONPATH including ../src:
  python summer_residual_drivers.py
  python summer_residual_drivers.py --daily ndoi_exp_spline_daily.csv
  python summer_residual_drivers.py --wind data/wind_travis.csv
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vtools import cosine_lanczos

from mrzecest.ec_boundary import ec_est_yaml
from fitting_example import load_elev_ec
from infer_summer_ndoi import daily_tidal_range
from ndo_chooser import NDO_SOURCES, get_ndo

SRC = "ndoi_smcd"
PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("120D")
LAGS = range(0, 8)


def band(x, short=7, long=31):
    """Crude band-pass: centered short-window mean minus centered long-window mean."""
    s = x.rolling(short, center=True, min_periods=short // 2 + 1).mean()
    lo = x.rolling(long, center=True, min_periods=long // 2 + 1).mean()
    return s - lo


def corr(a, b):
    ok = a.notna() & b.notna()
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=f"model_{SRC}_ssgam_b0.19_k7_energy.yaml")
    p.add_argument("--ndo-source", default=SRC, choices=NDO_SOURCES)
    p.add_argument("--years", type=int, nargs="+", default=[2014, 2015, 2016, 2020, 2021, 2022])
    p.add_argument("--window", nargs=2, default=["05-01", "10-31"], metavar=("MM-DD", "MM-DD"))
    p.add_argument("--daily", default=None,
                   help="daily CSV from infer_ndoi_spline/infer_summer_ndoi: use its corrected EC and range")
    p.add_argument("--wind", default=None, help="CSV with datetime index and wind speed in the first column")
    p.add_argument("--out", default="summer_residual_drivers")
    args = p.parse_args()
    years = sorted(args.years)
    w0, w1 = args.window

    ndo = get_ndo(args.ndo_source, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    el = elev.squeeze()
    s0 = max(pd.Timestamp(years[0], 1, 1) - SPINUP, ndo.index[0], el.index[0] + PAD)
    e0 = min(pd.Timestamp(years[-1], 12, 31, 23, 45), ndo.index[-1], el.index[-1] - PAD)
    s0, e0 = ndo.loc[s0:].index[0], ndo.loc[:e0].index[-1]

    obs = obs15.squeeze().loc[s0:e0]
    if args.daily:
        d = pd.read_csv(args.daily, index_col=0, parse_dates=True)
        obs_d, mod_d = d["ec_obs"], d["ec_after"]
        rng_obs, rng_mod = d["range_obs"], d["range_after"]
        source = f"corrected ({args.daily})"
    else:
        ec = ec_est_yaml(ndo.loc[s0:e0], elev.loc[s0 - PAD:e0 + PAD], args.model).squeeze().loc[s0:e0]
        dt = ec.index[1] - ec.index[0]
        obs_d, mod_d = obs.resample("D").mean(), ec.resample("D").mean()
        rng_obs, rng_mod = daily_tidal_range(obs.reindex(ec.index), dt), daily_tidal_range(ec, dt)
        source = f"uncorrected {args.model}"

    elp = el.loc[s0 - PAD:e0 + PAD]
    el_f = cosine_lanczos(elp, "40h")
    tidal = elp - el_f
    drivers = {
        "energy": cosine_lanczos(tidal * tidal, "40h").resample("D").mean(),
        "dzdt": (el_f.diff() / ((el_f.index[1] - el_f.index[0]) / pd.Timedelta("1D"))).resample("D").mean(),
        "zbar": el_f.resample("D").mean(),
    }
    if args.wind:
        w = pd.read_csv(args.wind, index_col=0, parse_dates=True).iloc[:, 0]
        drivers["wind"] = w.resample("D").mean()

    idx = pd.date_range(s0.normalize(), e0.normalize(), freq="D")
    resid = (obs_d - mod_d).reindex(idx)
    rresid = (rng_obs - rng_mod).reindex(idx)
    drivers = {k: v.reindex(idx) for k, v in drivers.items()}
    doy_lo, doy_hi = (pd.Timestamp(f"2001-{w}").dayofyear for w in (w0, w1))
    season = idx.year.isin(years) & (idx.dayofyear >= doy_lo) & (idx.dayofyear <= doy_hi)
    season = pd.Series(season, index=idx)

    rb = band(resid)
    db = {k: band(v) for k, v in drivers.items()}

    print(f"residual source: {source}; window {w0}..{w1}; years {years}")
    print("\nResidual variance in the 7-31 day band (share of in-season variance):")
    for y in years:
        m = season & (idx.year == y)
        r = resid[m] - resid[m].mean()
        print(f"  {y}: band sd {rb[m].std():6.0f} uS/cm, total sd {r.std():6.0f}, "
              f"share {rb[m].var() / r.var():.2f}")

    rows, best = [], {}
    for k, d in db.items():
        cs = {lag: corr(rb[season], d.shift(lag)[season]) for lag in LAGS}
        lag = max(cs, key=lambda L: abs(cs[L]) if np.isfinite(cs[L]) else -1)
        best[k] = lag
        row = {"driver": k, "best_lag_d": lag, "r_pooled": cs[lag]}
        for y in years:
            m = season & (idx.year == y)
            row[f"r_{y}"] = corr(rb[m], d.shift(lag)[m])
        rows.append(row)
    tab = pd.DataFrame(rows).set_index("driver")
    pd.set_option("display.width", 200)
    print("\nBand-passed residual vs band-passed driver (r at the pooled best lag; driver leads):")
    print(tab.to_string(float_format=lambda v: f"{v:.2f}"))

    X = pd.concat({k: db[k].shift(best[k]) for k in db}, axis=1)[season]
    y_ = rb[season]
    ok = X.notna().all(axis=1) & y_.notna()
    Xs = (X[ok] - X[ok].mean()) / X[ok].std()
    A = np.column_stack([np.ones(ok.sum()), Xs.to_numpy()])
    coef, *_ = np.linalg.lstsq(A, y_[ok].to_numpy(), rcond=None)
    fitted = pd.Series(A @ coef, index=Xs.index).reindex(idx)
    r2 = 1.0 - np.var(y_[ok].to_numpy() - A @ coef) / np.var(y_[ok].to_numpy())
    print(f"\nJoint regression of band-passed residual (pooled, n={int(ok.sum())} days): R^2 = {r2:.2f}")
    print("  uS/cm per 1 sd of driver: " + ", ".join(f"{k} {c:+.0f}" for k, c in zip(X.columns, coef[1:])))

    print("\nTidal-range residual (obs - model) vs energy (unfiltered daily, same day):")
    for y in years + ["pooled"]:
        m = season if y == "pooled" else season & (idx.year == y)
        e, rr = drivers["energy"][m], rresid[m]
        okk = e.notna() & rr.notna()
        slope = np.polyfit(e[okk], rr[okk], 1)[0] if okk.sum() > 10 else np.nan
        print(f"  {y}: r = {corr(rr, e):+.2f}, mean residual {rr.mean():6.0f} uS/cm, "
              f"slope {slope:+.0f} uS/cm per ft^2")

    tab.assign(joint_r2=r2).to_csv(f"{args.out}.csv", float_format="%.4g")

    fig, axes = plt.subplots(len(years), 2, figsize=(16, 2.6 * len(years)), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 2]})
    for i, y in enumerate(years):
        s, e = pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}")
        ax, axr = axes[i]
        ax.plot(rb.loc[s:e], color="k", lw=1.2, label="band-passed residual (obs - model)")
        ax.plot(fitted.loc[s:e], color="C3", lw=1.0, label="joint regression fit")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_ylabel(f"{y} uS/cm")
        axe = ax.twinx()
        axe.plot(drivers["energy"].loc[s:e], color="C0", lw=0.8, alpha=0.6)
        axe.set_ylabel("tidal energy (ft^2)", color="C0", fontsize=8)
        axr.plot(rresid.loc[s:e], color="k", lw=1.0, label="tidal-range residual")
        axr.axhline(0, color="0.5", lw=0.6)
        axr2 = axr.twinx()
        axr2.plot(drivers["energy"].loc[s:e], color="C0", lw=0.8, alpha=0.6)
        for a in (ax, axr):
            a.grid(alpha=0.3)
            a.tick_params(axis="x", labelsize=7)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[0, 0].set_title("Band-passed daily EC residual, joint fit, and tidal energy (blue)")
    axes[0, 1].set_title("Tidal-range residual (obs - model) and tidal energy (blue)")
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=110)
    print(f"\nwrote {args.out}.csv, {args.out}.png")


if __name__ == "__main__":
    main()
