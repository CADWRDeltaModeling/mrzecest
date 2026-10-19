"""Infer an NDOI correction as a general monthly-knot spline in time, model held fixed.

Modes
  season      one independent spline per year; optimization period --opt-window
              (default May 1-Oct 31), adjustment period one month wider at each
              end (--stagger-months; default Apr 1-Dec 1), where the spline and its
              slope go to zero.
  continuous  one spline over --opt-start..--opt-end, every month optimized,
              no zeroed ends. With a long record use --init-from to start from
              the UKF correction (ukf ..._daily.csv): the years are weakly
              coupled and the UKF gives good starting values.

The fit targets daily-mean EC in uS/cm with equal weights; the only pull toward
no correction is a weak L2 prior on each coefficient (--prior-sd). The Jacobian
is banded (--memory-days): a coefficient is assumed to affect EC from the start
of its support to that many days after its end. Reports per year
(over --opt-window) the NDOI, the correction and its sd, and the change in
daily-mean EC and tidal-range error.

Writes <out>_years.csv, <out>_daily.csv, <out>_years.png;
<out> defaults to ndoi_spline_<mode>_<ndo source>_with_<model tag>.

Run from example/ with PYTHONPATH including ../src:
  python infer_ndoi_spline.py --years 2014 2015 2016 2020 2021 2022
  python infer_ndoi_spline.py --years 2014 2015 2016 2020 2021 2022 --ndo-source dayflow
  python infer_ndoi_spline.py --mode continuous --opt-start 2014-01-01 --opt-end 2022-12-31
  python infer_ndoi_spline.py --mode continuous --opt-start 2005-01-01 --opt-end 2024-12-31 --init-from ndoi_exp_ukf_daily.csv
"""

import argparse
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.fitting_util import read_model_yaml
from mrzecest.logging_config import configure_logging
from mrzecest.seasonal_inverse import TimeSplineProblem, fit_time_spline
from mrzecest.ssgam import is_ssgam_yaml, read_ssgam_yaml
from fitting_example import load_elev_ec
from infer_summer_ndoi import daily_tidal_range, stats
from ndo_chooser import NDO_SOURCES, get_ndo

SRC = "ndoi_smcd"
PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("120D")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=f"model_{SRC}_ssgam_b0.19_k7_energy.yaml")
    p.add_argument("--ndo-source", default=SRC, choices=NDO_SOURCES)
    p.add_argument("--mode", choices=("season", "continuous"), default="season")
    p.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2025)))
    p.add_argument("--opt-window", nargs=2, default=["05-01", "10-31"], metavar=("MM-DD", "MM-DD"),
                   help="season mode: optimization period each year; both modes: reporting window")
    p.add_argument("--stagger-months", type=int, default=1,
                   help="season mode: months the adjustment period extends beyond the optimization period")
    p.add_argument("--opt-start", default=None, help="continuous mode: first optimized day (month start)")
    p.add_argument("--opt-end", default=None, help="continuous mode: last optimized day (month end)")
    p.add_argument("--prior-sd", type=float, default=3000.0, help="prior std of each coefficient (cfs)")
    p.add_argument("--smooth-sd", type=float, default=None,
                   help="prior std of second differences of coefficients (cfs); default none")
    p.add_argument("--obs-sd", type=float, default=1000.0, help="nominal daily-mean EC error (uS/cm)")
    p.add_argument("--memory-days", type=float, default=240.0,
                   help="days after a coefficient's support that it still affects EC (banded Jacobian); "
                        "0 for the dense Jacobian")
    p.add_argument("--init-from", default=None,
                   help="daily CSV with a dq column (e.g. a UKF <prefix>_daily.csv) projected onto the "
                        "spline as starting values")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tag = Path(args.model).stem.replace("model_", "")
    args.out = args.out or f"ndoi_spline_{args.mode}_{args.ndo_source}_with_{tag}"
    configure_logging(package_name="mrzecest", level=logging.INFO, logdir=Path("logs"),
                      logfile_prefix=f"spline_{Path(args.out).name}")
    model = read_ssgam_yaml(args.model) if is_ssgam_yaml(args.model) else read_model_yaml(args.model)
    w0, w1 = args.opt_window

    if args.mode == "season":
        years = sorted(args.years)
        segments = [(pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}")) for y in years]
        stagger = args.stagger_months
    else:
        if args.opt_start is None or args.opt_end is None:
            raise ValueError("continuous mode needs --opt-start and --opt-end")
        segments = [(pd.Timestamp(args.opt_start), pd.Timestamp(args.opt_end))]
        stagger = 0
        years = list(range(segments[0][0].year, segments[0][1].year + 1))

    ndo = get_ndo(args.ndo_source, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    obs = obs15.squeeze()
    adj_start = segments[0][0] - pd.DateOffset(months=stagger)
    adj_end = segments[-1][1] + pd.Timedelta("1D") + pd.DateOffset(months=stagger)
    start = max(adj_start - SPINUP, ndo.index[0], elev.index[0] + PAD)
    end = min(adj_end + pd.Timedelta("30D"), ndo.index[-1], elev.index[-1] - PAD)
    start, end = ndo.loc[start:].index[0], ndo.loc[:end].index[-1]

    prob = TimeSplineProblem(model, ndo.loc[start - PAD:end], elev.loc[start - PAD:end + PAD], obs,
                             start=start, end=end, segments=segments, stagger_months=stagger)
    theta0 = None
    if args.init_from is not None:
        dq_init = pd.read_csv(args.init_from, index_col=0, parse_dates=True)["dq"].reindex(prob.days)
        ok = dq_init.notna().to_numpy()
        theta0 = np.linalg.lstsq(prob.B_daily[ok], dq_init.to_numpy()[ok], rcond=None)[0]
        print(f"starting values from {args.init_from}: {ok.sum()} days, "
              f"coefficients {theta0.min():.0f}..{theta0.max():.0f} cfs")
    fit = fit_time_spline(prob, prior_sd_cfs=args.prior_sd, smooth_sd_cfs=args.smooth_sd, obs_sd=args.obs_sd,
                          memory_days=args.memory_days or None, theta0=theta0)
    print(f"{prob.B.shape[1]} coefficients; daily-residual lag-1 autocorrelation {fit['rho']:.2f}; "
          f"success={fit['result'].success} nfev={fit['result'].nfev}")

    dt = prob.index[1] - prob.index[0]
    idx = prob.index
    ndo_d = ndo.squeeze().reindex(idx).resample("D").mean()
    dq_d = fit["dq"].resample("D").mean()
    sd_d = fit["dq_sd_daily"].reindex(dq_d.index)
    ec = {"obs": obs.reindex(idx), "before": fit["ec_before"], "after": fit["ec_after"]}
    ec_d = {k: v.resample("D").mean() for k, v in ec.items()}
    rng_d = {k: daily_tidal_range(v, dt) for k, v in ec.items()}

    rows = []
    for y in years:
        s, e = pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}")
        if e < idx[0] or s > idx[-1]:
            continue
        m_bef, b_bef = stats(ec_d["obs"].loc[s:e], ec_d["before"].loc[s:e])
        m_aft, b_aft = stats(ec_d["obs"].loc[s:e], ec_d["after"].loc[s:e])
        r_bef, rb_bef = stats(rng_d["obs"].loc[s:e], rng_d["before"].loc[s:e])
        r_aft, rb_aft = stats(rng_d["obs"].loc[s:e], rng_d["after"].loc[s:e])
        ndoi, dq = float(ndo_d.loc[s:e].mean()), float(dq_d.loc[s:e].mean())
        dq_win = dq_d.loc[s:e]
        rows.append({
            "year": y, "ndoi_mean": ndoi, "dq_mean": dq, "dq_sd_mean": float(sd_d.loc[s:e].mean()),
            "ndoi_corr_mean": ndoi + dq, "dq_pct": 100.0 * dq / ndoi,
            "dq_peak": float(dq_win.loc[dq_win.abs().idxmax()]),
            "ec_rmse_before": m_bef, "ec_rmse_after": m_aft, "ec_bias_before": b_bef, "ec_bias_after": b_aft,
            "range_rmse_before": r_bef, "range_rmse_after": r_aft,
            "range_bias_before": rb_bef, "range_bias_after": rb_aft,
        })
    tab = pd.DataFrame(rows).set_index("year")
    pd.set_option("display.width", 220)
    print(f"\nPer year, {w0}..{w1} (daily means; bias = model - obs; uS/cm unless noted)")
    print(tab.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"))
    tab.to_csv(f"{args.out}_years.csv", float_format="%.5g")

    daily = pd.DataFrame({"ndoi": ndo_d, "dq": dq_d, "dq_sd": sd_d, "ndoi_corrected": ndo_d + dq_d,
                          **{f"ec_{k}": v for k, v in ec_d.items()},
                          **{f"range_{k}": v for k, v in rng_d.items()}})
    daily.to_csv(f"{args.out}_daily.csv", float_format="%.5g")

    yrs = tab.index.tolist()
    fig, axes = plt.subplots(len(yrs), 3, figsize=(18, 2.6 * len(yrs)), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 2, 2]})
    for i, y in enumerate(yrs):
        s, e = pd.Timestamp(f"{y}-03-15"), pd.Timestamp(f"{y}-12-31")
        ax, axd, axr = axes[i]
        for k, c in (("obs", "k"), ("before", "C0"), ("after", "C3")):
            ax.plot(ec_d[k].loc[s:e], color=c, lw=0.9, label=k)
            axr.plot(rng_d[k].loc[s:e], color=c, lw=0.9, label=k)
        axq = ax.twinx()
        axq.plot(ndo_d.loc[s:e] / 1e3, color="0.6", lw=0.8, ls="--")
        axq.plot((ndo_d + dq_d).loc[s:e] / 1e3, color="C2", lw=0.8, ls="--")
        axq.set_ylabel("NDOI / corrected (kcfs)", fontsize=8)
        d, sd = dq_d.loc[s:e], sd_d.loc[s:e]
        axd.fill_between(d.index, d - 2 * sd, d + 2 * sd, color="C2", alpha=0.25, lw=0)
        axd.plot(d, color="C2", lw=1.0)
        axd.axhline(0, color="0.5", lw=0.6)
        ax.set_ylabel(f"{y} daily EC")
        axd.set_ylabel("dq (cfs)")
        axr.set_ylabel("tidal range")
        for a in (ax, axd, axr):
            a.axvspan(pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}"), color="0.95")
            a.grid(alpha=0.3)
            a.tick_params(axis="x", labelsize=7)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[0, 0].set_title("Daily-mean EC; NDOI grey / corrected green (right axis)")
    axes[0, 1].set_title("Correction dq (+-2 sd)")
    axes[0, 2].set_title("Daily tidal EC range")
    fig.tight_layout()
    fig.savefig(f"{args.out}_years.png", dpi=110)
    print(f"\nwrote {args.out}_years.csv, {args.out}_daily.csv, {args.out}_years.png")


if __name__ == "__main__":
    main()
