"""Two-station AFTERSYM UKF: gap-fill backtest and flow-error (dq) comparison.

Uses a multi-station model from fit_ssgam_multi.py (Martinez plus a second station).

Backtest (default): synthetic gaps are punched into the target station and scored
under three information cases, all with the same model and filter settings:
  single         target station only (the one-station filter)
  both_missing   both stations, with the gaps punched into both
  other_present  both stations, gaps in the target only (the other keeps its own record,
                 which has real gaps of its own)
Output in --outdir: backtest_multi_<target>_<run>.csv, RMSE/bias by gap length plus
AFTERSYM (deterministic) and linear interpolation, with the 40h subtidal/tidal split.

--dq: no synthetic gaps; the filter is run on each station alone and on both, and the
smoothed flow errors are compared. Output: dq_multi_<run>.csv (daily dq and dq_sd per
run) and dq_multi_<run>.png.

Run from example/ with PYTHONPATH including ../src:
  python fill_ec_multi.py --start 2021-06-01 --end 2021-12-31
  python fill_ec_multi.py --start 2021-06-01 --end 2021-12-31 --targets carqb
  python fill_ec_multi.py --start 2016-01-01 --end 2024-12-31 --freq 1h --dq --error-abs 500 --error-rel 0.5
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from dms_datastore import read_ts_repo

from mrzecest.ec_filter import make_gap_mask
from mrzecest.ssgam_filter import SsgamFilterConfig, compute_ssgam_drivers, run_ssgam_filter
from fill_mrz_ec import backtest, parse_gaps
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

PAD = pd.Timedelta("9D")
NDO_SOURCE = "ndoi_smcd"
SCENARIOS = ("single", "both_missing", "other_present")


def station_view(res, s):
    """Single-station column names (as fill_mrz_ec.backtest expects) for station ``s``."""
    cols = [c for c in res.columns if c.endswith(f"_{s}")]
    return res[cols].rename(columns=lambda c: c[: -len(s) - 1])


def run_backtest(drivers, model, obs, target, other, cfg, gaps, args, start, end):
    window = drivers.index[(drivers.index >= start) & (drivers.index <= end)]
    held = make_gap_mask(window, gaps=gaps, seed=args.seed, min_spacing=args.min_spacing)
    held = held.reindex(drivers.index, fill_value=False)
    truth = obs[target]
    inputs = {
        "single": {target: truth.mask(held)},
        "both_missing": {target: truth.mask(held), other: obs[other].mask(held)},
        "other_present": {target: truth.mask(held), other: obs[other]},
    }
    tables = {}
    for name, ec_obs in inputs.items():
        t0 = time.perf_counter()
        res = run_ssgam_filter(drivers, model, ec_obs, cfg)
        print(f"  {target} {name}: {time.perf_counter() - t0:.0f} s")
        tables[name] = backtest(station_view(res, target), truth, held, gaps)
    covered = float((held & obs[other].notna()).sum() / max(int(held.sum()), 1))
    print(f"  {other} observed on {covered:.0%} of the held-out {target} samples")

    base = tables["single"]
    out = base[["n_gaps", "n"]].copy()
    for est in ("aftersym", "linear"):
        out[f"rmse_{est}"] = base[f"rmse_{est}"]
    for name, t in tables.items():
        for k in ("rmse", "bias", "sub", "tid"):
            if f"{k}_smooth" in t:
                out[f"{k}_{name}"] = t[f"{k}_smooth"]
    for k in ("sub", "tid"):
        if f"{k}_aftersym" in base:
            out[f"{k}_aftersym"] = base[f"{k}_aftersym"]
    return out


def run_dq(drivers, model, obs, cfg, names):
    runs = {f"{s} only": {s: obs[s]} for s in names}
    runs["both"] = {s: obs[s] for s in names}
    daily = {}
    for label, ec_obs in runs.items():
        t0 = time.perf_counter()
        res = run_ssgam_filter(drivers, model, ec_obs, cfg)
        print(f"  {label}: {time.perf_counter() - t0:.0f} s")
        daily[f"dq {label}"] = res["dq"].resample("D").mean()
        daily[f"dq_sd {label}"] = np.sqrt((res["dq_sd"] ** 2).resample("D").mean())
        for s in ec_obs:
            daily[f"dep_{s} {label}"] = res[f"dep_smooth_{s}"].resample("D").mean()
    daily["q"] = drivers["q"].resample("D").mean()
    daily["g_det"] = drivers["g_det"].resample("D").mean()
    return pd.DataFrame(daily)


def regime_regression(daily, label, break_date, hac_lags=60):
    """OLS of daily dq on flow-regime terms and an era step, with HAC (Newey-West) std errors.

    Regressors: ``diseq = (q - g)/g`` (positive on rising flow; defined when ``q <= 0``), its
    centered 31-day mean, ``ln g`` and ``late`` (1 after ``break_date``). Fitted with and
    without the regime terms on the same days, for all days and for Jun-Nov, so the change
    in the ``late`` coefficient is the part of the era difference the regime terms account for.
    """
    import statsmodels.api as sm

    g = daily["g_det"]
    diseq = (daily["q"] - g) / g
    X = pd.DataFrame({
        "const": 1.0,
        "late": (daily.index >= pd.Timestamp(break_date)).astype(float),
        "diseq": diseq,
        "diseq31": diseq.rolling(31, center=True, min_periods=20).mean(),
        "ln_g": np.log(g),
    }, index=daily.index)
    y = daily[f"dq {label}"]
    rows = []
    subsets = {"all": np.ones(len(daily), bool), "Jun-Nov": daily.index.month.isin(range(6, 12))}
    for sub, sel in subsets.items():
        # same rows for both specifications, so the late coefficients are comparable
        d = pd.concat([y.rename("dq"), X], axis=1)[sel].dropna()
        for spec, cols in {"era only": ["const", "late"], "era + regime": list(X.columns)}.items():
            fit = sm.OLS(d["dq"], d[cols]).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
            row = {"subset": sub, "model": spec, "n": int(fit.nobs), "R2": fit.rsquared}
            for c in cols[1:]:
                row[c] = fit.params[c]
                row[f"{c}_se"] = fit.bse[c]
            rows.append(row)
    return pd.DataFrame(rows).set_index(["subset", "model"])


def era_table(daily, cols, break_date):
    """Mean of daily ``cols`` by season and era (before/after ``break_date``)."""
    m = daily.index.month
    era = np.where(daily.index < pd.Timestamp(break_date), "early", "late")
    seasons = {"Aug-Oct": m.isin([8, 9, 10]), "Jun-Jul": m.isin([6, 7]), "Nov-May": ~m.isin(range(6, 11))}
    rows = {}
    for season, sel in seasons.items():
        g = daily[sel].groupby(era[sel])[cols].mean()
        g.loc["late-early"] = g.loc["late"] - g.loc["early"]
        for e, row in g.iterrows():
            rows[(season, e)] = row
    return pd.DataFrame(rows).T


def plot_dq(daily, labels, fn):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 5))
    for i, label in enumerate(labels):
        dq, sd = daily[f"dq {label}"], daily[f"dq_sd {label}"]
        ax.fill_between(daily.index, dq - 1.96 * sd, dq + 1.96 * sd, color=f"C{i}", alpha=0.15, lw=0)
        ax.plot(daily.index, dq, color=f"C{i}", lw=0.9, label=label)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_ylabel("flow error dq (cfs), 95% band")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fn, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="model_ndoi_smcd_ssgam2_carqb.yaml", help="multi-station model YAML")
    p.add_argument("--station", default="carqb@upper", help="repository id of the second station")
    p.add_argument("--repo", default="screened")
    p.add_argument("--start", required=True, help="first reported time")
    p.add_argument("--end", required=True, help="last reported time")
    p.add_argument("--spinup-days", type=float, default=60.0, help="filter spin-up before --start")
    p.add_argument("--freq", default="15min", choices=["15min", "1h"], help="filter step; 1h is ~4x faster")
    p.add_argument("--tau-q-days", type=float, default=80.0, help="memory of the flow error")
    p.add_argument("--sigma-q-cfs", type=float, default=500.0, help="prior std of the flow error")
    p.add_argument("--g-error-per-day", type=float, default=0.0,
                   help="shared G error: random walk on log G per day; 0 = off (flow error only)")
    p.add_argument("--tau-dep-days", type=float, default=5.0, help="memory of the per-station EC departures")
    p.add_argument("--sigma-dep", type=float, default=0.0,
                   help="prior std of the per-station EC departures (log units); 0 = off")
    p.add_argument("--dep-common-fraction", type=float, default=1.0,
                   help="share of the departure variance allowed in the common (all-station) mode; "
                        "1 = independent, 0 = differences between stations only")
    p.add_argument("--error-abs", type=float, default=150.0, help="absolute EC observation error (uS/cm)")
    p.add_argument("--error-rel", type=float, default=0.2, help="relative observation error on EC - sb")
    p.add_argument("--targets", nargs="+", default=None, help="stations to backtest; default all")
    p.add_argument("--dq", action="store_true", help="compare flow errors instead of backtesting")
    p.add_argument("--break-date", default="2013-01-01", help="--dq: era split for the seasonal summary")
    p.add_argument("--gaps", default="21D:1,7D:3,2D:5,6h:8", help="synthetic gaps, length:count,...")
    p.add_argument("--min-spacing", default="3D", help="minimum separation between synthetic gaps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", default="ec_fill")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    matplotlib.use("Agg")

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    t_first = start - pd.Timedelta(days=args.spinup_days)
    run_name = f"{start:%Y%m%d}_{end:%Y%m%d}" + (f"_{args.tag}" if args.tag else "")
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    ndo = get_ndo(NDO_SOURCE, args.freq).loc[t_first:end]
    elev, obs_mrz, _ = load_elev_ec()
    elev = elev.loc[t_first - PAD:end + PAD]
    if args.freq != "15min":
        elev = elev.asfreq(args.freq)
    cfg = SsgamFilterConfig(tau_q_days=args.tau_q_days, sigma_q_cfs=args.sigma_q_cfs,
                            tau_dep_days=args.tau_dep_days, sigma_dep=args.sigma_dep,
                            dep_common_fraction=args.dep_common_fraction,
                            g_error_per_day=args.g_error_per_day,
                            error_abs=args.error_abs, error_rel=args.error_rel)
    print(f"{run_name}: {args.model}, {NDO_SOURCE}, {args.freq}\n{cfg}")
    drivers, model = compute_ssgam_drivers(ndo, elev, args.model)
    name = args.station.split("@")[0]
    if name not in model.get("stations", {}):
        raise ValueError(f"{args.model} has no station {name!r}")
    ref = model["reference_station"]
    obs = {ref: obs_mrz.squeeze().reindex(drivers.index),
           name: read_ts_repo(args.station, "ec", repo=args.repo).squeeze().reindex(drivers.index)}
    for s, o in obs.items():
        print(f"{s}: observed on {o.loc[start:end].notna().mean():.0%} of the window")

    if args.dq:
        daily = run_dq(drivers, model, obs, cfg, list(obs)).loc[start:end]
        daily.to_csv(outdir / f"dq_multi_{run_name}.csv", float_format="%.5g")
        labels = [f"{s} only" for s in obs] + ["both"]
        print("\nDaily dq (cfs): mean, std, rms difference and correlation against 'both':")
        for label in labels:
            dq, both = daily[f"dq {label}"], daily["dq both"]
            print(f"  {label:>12}: mean {dq.mean():7.0f}  std {dq.std():6.0f}  "
                  f"rms diff {np.sqrt(((dq - both) ** 2).mean()):6.0f}  r {dq.corr(both):.2f}  "
                  f"median dq_sd {daily[f'dq_sd {label}'].median():.0f}")
        print(f"\nMean dq (cfs) by season, before/after {args.break_date}:")
        print(era_table(daily, [f"dq {label}" for label in labels], args.break_date).round(0).to_string())
        if args.sigma_dep > 0.0:
            dep_cols = [c for c in daily.columns if c.startswith("dep_")]
            print(f"\nMean EC departure (log units) by season, before/after {args.break_date}:")
            print(era_table(daily, dep_cols, args.break_date).round(3).to_string())
        print("\nRegression of daily dq ('both') on flow regime and an era step (HAC std errors, 60 d):")
        with pd.option_context("display.width", 220, "display.max_columns", None):
            print(regime_regression(daily, "both", args.break_date).round(2).to_string())
        plot_dq(daily, labels, outdir / f"dq_multi_{run_name}.png")
        return

    gaps = sorted(parse_gaps(args.gaps), key=lambda g: pd.Timedelta(g[0]), reverse=True)
    for target in args.targets or list(obs):
        other = next(s for s in obs if s != target)
        table = run_backtest(drivers, model, obs, target, other, cfg, gaps, args, start, end)
        table.to_csv(outdir / f"backtest_multi_{target}_{run_name}.csv", float_format="%.4g")
        with pd.option_context("display.width", 220, "display.max_columns", None):
            print(f"\n{target}: held-out error at {args.freq} (uS/cm); sub/tid = 40h low-pass split, "
                  "gaps >= 2 days")
            print(table.round(0))


if __name__ == "__main__":
    main()
