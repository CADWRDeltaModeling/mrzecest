"""Infer a seasonal NDOI correction from Martinez EC with a fitted EC model held fixed.

The model can be AFTERSYM (ssgam) or AFTER revised_pinned (gate).
dq(t) = A_y * S(day of year): S is a common seasonal spline (zero outside the
knot range), A_y a multiplier per calendar year. The fit targets daily-mean EC
in the fit window (default May 1-Oct 31; correction Apr 1-Dec 1) with equal
weights. With --periodic, S is a periodic spline over the year (monthly knots,
no forced zeros), A_y is interpolated between Jul 1 anchors, the years must be
consecutive, and every covered day is fitted unless --fit-window is given.
--type-groups (Sacramento year types from --wy-types, e.g. C+D+BN AN+W) and
--split-year (e.g. 2013) give each group of years its own periodic shape; the
shapes blend between Jul 1 anchors where neighbouring years differ in group.
Reports, per year over the reporting window (default May 1-Oct 31), the NDOI,
the correction, and the change in daily-mean EC and tidal-range error.

Writes <out>_years.csv, <out>_daily.csv, <out>_shape.png, <out>_years.png;
<out> defaults to summer_<ndo source>_with_<model tag>.

Run from example/ with PYTHONPATH including ../src:
  python infer_summer_ndoi.py
  python infer_summer_ndoi.py --model model_ndoi_smcd_pinned.yaml --ndo-source dayflow
  python infer_summer_ndoi.py --years 2014 2015 2016 2020 2021 2022 --out summer_dry
  python infer_summer_ndoi.py --periodic --years 2005 2006 2007 2008 2009 2010 --out periodic_test
  python infer_summer_ndoi.py --periodic --years 2005 2006 2007 2008 2009 2010 2011 2012 2013 2014 --type-groups C+D+BN AN+W --split-year 2013
"""

import argparse
import logging
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.fitting_util import read_model_yaml
from mrzecest.logging_config import configure_logging
from mrzecest.seasonal_inverse import SeasonalProblem, doy_of, fit_seasonal_correction
from mrzecest.ssgam import is_ssgam_yaml, read_ssgam_yaml
from fitting_example import load_elev_ec
from ndo_chooser import NDO_SOURCES, get_ndo

SRC = "ndoi_smcd"
PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("120D")
DAY_WINDOW = pd.Timedelta("25.25h")


def daily_tidal_range(s, dt):
    n = int(round(DAY_WINDOW / dt))
    roll = s.rolling(n, center=True, min_periods=int(0.9 * n))
    return (roll.max() - roll.min()).resample("D").median()


def stats(o, p):
    d = pd.concat([o.rename("o"), p.rename("p")], axis=1).dropna()
    e = d["p"] - d["o"]
    return float(np.sqrt((e**2).mean())), float(e.mean())


def year_groups(years, type_groups, split_year, wy_types):
    """Group label per year from Sacramento water-year types and an optional era split.

    Calendar year y takes the type of water year y (its May-Sep). Returns None
    when neither grouping is requested.
    """
    if type_groups is None and split_year is None:
        return None
    labels = [""] * len(years)
    if type_groups is not None:
        types = pd.read_csv(wy_types, comment="#", index_col="wy")["sac_type"]
        spec = {t: grp for grp in type_groups for t in re.split(r"[,+]", grp)}
        missing = [y for y in years if y not in types.index]
        if missing:
            raise ValueError(f"{wy_types} has no water-year type for {missing}")
        unknown = sorted(set(types.loc[years]) - set(spec))
        if unknown:
            raise ValueError(f"--type-groups does not place year types {unknown}")
        labels = [spec[types.loc[y]] for y in years]
    if split_year is not None:
        era = ["early" if y < split_year else "late" for y in years]
        labels = [f"{lab}|{e}" if lab else e for lab, e in zip(labels, era)]
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=f"model_{SRC}_ssgam_b0.19_k7_energy.yaml")
    p.add_argument("--ndo-source", default=SRC, choices=NDO_SOURCES,
                   help="NDOI variant driving the (fixed) model")
    p.add_argument("--years", type=int, nargs="+", default=list(range(2015, 2025)))
    p.add_argument("--periodic", action="store_true",
                   help="periodic shape over the year with monthly knots; consecutive years")
    p.add_argument("--knots", nargs="+", default=None,
                   help="MM-DD seasonal knots: first/last bound the support, the rest are interior "
                        "(default Apr 1..Dec 1 monthly); with --periodic the periodic knots "
                        "(default first of each month)")
    p.add_argument("--fit-window", nargs=2, default=None, metavar=("MM-DD", "MM-DD"),
                   help="days fitted each year; default May 1-Oct 31, or every covered day with --periodic")
    p.add_argument("--report-window", nargs=2, default=["05-01", "10-31"], metavar=("MM-DD", "MM-DD"),
                   help="per-year reporting window")
    p.add_argument("--prior-sd", type=float, default=3000.0, help="prior std of shape coefs (cfs)")
    p.add_argument("--obs-sd", type=float, default=1000.0, help="nominal daily-mean EC error (uS/cm)")
    p.add_argument("--amp-prior-sd", type=float, default=1.0, help="prior std of year multipliers about 1")
    p.add_argument("--type-groups", nargs="+", default=None,
                   help="with --periodic: one shape per group of Sacramento year types, e.g. C+D+BN AN+W "
                        "(',' also works except in PowerShell, which splits it)")
    p.add_argument("--split-year", type=int, default=None,
                   help="with --periodic: separate shapes before and from this year (crossed with --type-groups)")
    p.add_argument("--wy-types", default="data/wy_types.csv", help="water-year classification table")
    p.add_argument("--out", default=None, help="output prefix; default summer_<ndo source>_with_<model tag>")
    args = p.parse_args()
    args.out = args.out or f"summer_{args.ndo_source}_with_" + Path(args.model).stem.replace("model_", "")
    if args.knots is None:
        args.knots = ([f"{m:02d}-01" for m in range(1, 13)] if args.periodic
                      else [f"{m:02d}-01" for m in range(4, 13)])
    fit_window = (tuple(args.fit_window) if args.fit_window is not None
                  else None if args.periodic else ("05-01", "10-31"))
    groups = year_groups(args.years, args.type_groups, args.split_year, args.wy_types)
    if groups is not None:
        print("year groups: " + "  ".join(f"{y}:{g}" for y, g in zip(args.years, groups)))

    configure_logging(package_name="mrzecest", level=logging.INFO, logdir=Path("logs"),
                      logfile_prefix=f"seasonal_{args.out}")
    model = read_ssgam_yaml(args.model) if is_ssgam_yaml(args.model) else read_model_yaml(args.model)
    ndo = get_ndo(args.ndo_source, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    obs = obs15.squeeze()

    start = max(pd.Timestamp(min(args.years), 1, 1) - SPINUP, ndo.index[0], elev.index[0] + PAD)
    end = min(pd.Timestamp(max(args.years), 12, 31, 23, 45), ndo.index[-1], elev.index[-1] - PAD)
    start, end = ndo.loc[start:].index[0], ndo.loc[:end].index[-1]

    prob = SeasonalProblem(model, ndo.loc[start - PAD:end], elev.loc[start - PAD:end + PAD], obs,
                           start=start, end=end, years=args.years, knot_dates=args.knots,
                           fit_window=fit_window, periodic=args.periodic, groups=groups)
    fit = fit_seasonal_correction(prob, prior_sd_cfs=args.prior_sd, obs_sd=args.obs_sd,
                                  amp_prior_sd=args.amp_prior_sd)

    # seasonal shape S_g(doy) of each group
    months = [f"{m:02d}-01" for m in range(1, 13)] + ["12-31"]
    Bm = prob.shape_basis(np.array([doy_of(m) for m in months]))
    for g in prob.group_names:
        s_month = Bm @ prob.group_theta(fit["theta"], g)
        print(f"seasonal correction S[{g}] (cfs): "
              + "  ".join(f"{m}:{v:+.0f}" for m, v in zip(months, s_month)))
    print(f"shape coef sd (cfs): {np.round(fit['theta_sd'], 0).tolist()}  "
          f"daily-residual lag-1 autocorrelation {fit['rho']:.2f}")

    dt = prob.index[1] - prob.index[0]
    idx = prob.index
    ndo_d = ndo.squeeze().reindex(idx).resample("D").mean()
    dq_d = fit["dq"].resample("D").mean()
    ec = {"obs": obs.reindex(idx), "before": fit["ec_before"], "after": fit["ec_after"]}
    ec_d = {k: v.resample("D").mean() for k, v in ec.items()}
    rng_d = {k: daily_tidal_range(v, dt) for k, v in ec.items()}
    w0, w1 = args.report_window

    rows = []
    for i, y in enumerate(args.years):
        s, e = pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}")
        m_bef, b_bef = stats(ec_d["obs"].loc[s:e], ec_d["before"].loc[s:e])
        m_aft, b_aft = stats(ec_d["obs"].loc[s:e], ec_d["after"].loc[s:e])
        r_bef, rb_bef = stats(rng_d["obs"].loc[s:e], rng_d["before"].loc[s:e])
        r_aft, rb_aft = stats(rng_d["obs"].loc[s:e], rng_d["after"].loc[s:e])
        ndoi, dq = float(ndo_d.loc[s:e].mean()), float(dq_d.loc[s:e].mean())
        dq_win = dq_d.loc[s:e]
        rows.append({
            "year": y, "group": prob.group_names[prob.year_group[i]],
            "A": fit["amps"][i], "A_sd": fit["amps_sd"][i],
            "ndoi_mean": ndoi, "dq_mean": dq, "dq_pct": 100.0 * dq / ndoi,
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

    daily = pd.DataFrame({"ndoi": ndo_d, "dq": dq_d, "ndoi_corrected": ndo_d + dq_d,
                          **{f"ec_{k}": v for k, v in ec_d.items()},
                          **{f"range_{k}": v for k, v in rng_d.items()}})
    daily.to_csv(f"{args.out}_daily.csv", float_format="%.5g")

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 4))
    doy = np.arange(0, 365)
    Bd = prob.shape_basis(doy)
    nb = prob.n_basis
    for j, g in enumerate(prob.group_names):
        cov = fit["theta_cov"][j * nb:(j + 1) * nb, j * nb:(j + 1) * nb]
        s = Bd @ prob.group_theta(fit["theta"], g)
        sd = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", Bd, cov, Bd), 0.0, None))
        a0.fill_between(doy, s - 2 * sd, s + 2 * sd, color=f"C{j}", alpha=0.15, lw=0)
        a0.plot(doy, s, color=f"C{j}", label=g)
    for k in np.unique(prob.knots):
        a0.axvline(k, color="0.8", lw=0.6)
    a0.axhline(0, color="0.5", lw=0.6)
    a0.set_xlabel("day of year")
    a0.set_ylabel("S (cfs)")
    a0.set_title("Seasonal NDOI correction, +-2 sd (knots grey)")
    if len(prob.group_names) > 1:
        a0.legend(fontsize=8)
    colors = [f"C{g}" for g in prob.year_group]
    for x, a, sd, c in zip(args.years, fit["amps"], fit["amps_sd"], colors):
        a1.errorbar(x, a, yerr=2 * sd, fmt="o", capsize=3, color=c)
    a1.axhline(1, color="0.5", lw=0.6)
    a1.set_ylabel("A_y (x S)")
    a1.set_title("Year multiplier (+-2 sd)")
    fig.tight_layout()
    fig.savefig(f"{args.out}_shape.png", dpi=120)

    n = len(args.years)
    fig, axes = plt.subplots(n, 2, figsize=(15, 2.6 * n), squeeze=False)
    for i, y in enumerate(args.years):
        s, e = pd.Timestamp(f"{y}-03-15"), pd.Timestamp(f"{y}-12-31")
        ax, axr = axes[i, 0], axes[i, 1]
        for k, c in (("obs", "k"), ("before", "C0"), ("after", "C3")):
            ax.plot(ec_d[k].loc[s:e], color=c, lw=0.9, label=k)
            axr.plot(rng_d[k].loc[s:e], color=c, lw=0.9, label=k)
        axq = ax.twinx()
        axq.plot(ndo_d.loc[s:e] / 1e3, color="0.6", lw=0.8, ls="--")
        axq.plot((ndo_d + dq_d).loc[s:e] / 1e3, color="C2", lw=0.8, ls="--")
        axq.set_ylabel("NDOI / corrected (kcfs)", fontsize=8)
        ax.set_ylabel(f"{y} daily EC")
        axr.set_ylabel("tidal range")
        for a in (ax, axr):
            a.axvspan(pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}"), color="0.95")
            a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[0, 0].set_title("Daily-mean EC (left axis), NDOI grey / corrected green (right axis)")
    axes[0, 1].set_title("Daily tidal EC range")
    fig.tight_layout()
    fig.savefig(f"{args.out}_years.png", dpi=110)
    print(f"\nwrote {args.out}_years.csv, {args.out}_daily.csv, {args.out}_shape.png, {args.out}_years.png")


if __name__ == "__main__":
    main()
