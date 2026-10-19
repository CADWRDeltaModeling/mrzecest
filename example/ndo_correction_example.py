"""Multi-year NDOI error estimated by a UKF/URTS smoother on Martinez EC.

With an AFTERSYM model (default) this runs ``ssgam_filter.run_ssgam_filter``
with the same configuration as gap filling (fill_mrz_ec.py): an OU flow error
``dq`` (cfs) on the area-adjusted NDO driving the g-model carries all of the
model error. The optional G error and EC departure states are off by default.
The split of the transport correction between flow error and G error is printed.

With a revised_pinned (gate) model it runs the older
``ec_filter.run_smoother(bias_mode="flow")``; tau 80 d and sigma 500 cfs are
the informal held-out RMSE tuning from notebooks/ec_smoother_prototype.ipynb
section 7, which used --g-error-per-day 0.01.

Fortnightly filling/draining is carried by the area-weighted subtidal
d(eta)/dt term already inside the modified NDO.

Outputs (in --outdir):
  ndoi_correction_<run>.csv   daily NDO, error dq, corrected NDO, 95% band, info
  ndoi_correction_<run>.png   NDO vs corrected, dq with band, daily EC obs/det/smoothed
and, in the current directory, for compare_summer_ndoi.py:
  ukf_<ndo source>_with_<model tag>[_<tag>]_years.csv, _daily.csv

Run from example/:
  python ndo_correction_example.py
  python ndo_correction_example.py --freq 1h --tau-days 50 --sigma-cfs 800 --tag t50
  python ndo_correction_example.py --model model_ndoi_smcd_pinned.yaml --tag pinned
"""

import argparse
import logging
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from vtools import cosine_lanczos

from mrzecest.ec_filter import FilterConfig, run_smoother
from mrzecest.logging_config import configure_logging
from mrzecest.ndo_correction import daily_correction
from mrzecest.ssgam import is_ssgam_yaml
from mrzecest.ssgam_filter import (
    SsgamFilterConfig, compute_ssgam_drivers, run_ssgam_filter, transport_partition,
)
from fitting_example import load_elev_ec
from infer_summer_ndoi import daily_tidal_range, stats
from ndo_chooser import NDO_SOURCES, get_ndo

PAD = pd.Timedelta("9d")


def write_comparison(res, ndo, prefix, window):
    """Write <prefix>_years.csv and <prefix>_daily.csv in the format of the seasonal-inverse runs.

    ``ec_after`` is the smoothed EC, which with the default configuration (flow error only)
    is AFTERSYM driven by the corrected NDO.
    """
    idx = res.index
    dt = idx[1] - idx[0]
    ndo_d = ndo.squeeze().reindex(idx).resample("D").mean()
    dq_d = res["dq"].resample("D").mean()
    sd_d = np.sqrt((res["dq_sd"] ** 2).resample("D").mean())
    ec = {"obs": res["ec_obs"], "before": res["ec_det"], "after": res["ec_smooth"]}
    ec_d = {k: v.resample("D").mean() for k, v in ec.items()}
    rng_d = {k: daily_tidal_range(v, dt) for k, v in ec.items()}
    daily = pd.DataFrame({"ndoi": ndo_d, "dq": dq_d, "dq_sd": sd_d, "ndoi_corrected": ndo_d + dq_d,
                          **{f"ec_{k}": v for k, v in ec_d.items()},
                          **{f"range_{k}": v for k, v in rng_d.items()}})
    daily.to_csv(f"{prefix}_daily.csv", float_format="%.5g")

    w0, w1 = window
    rows = []
    for y in sorted(set(idx.year)):
        s, e = pd.Timestamp(f"{y}-{w0}"), pd.Timestamp(f"{y}-{w1}")
        if s < idx[0] or e > idx[-1]:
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
    pd.DataFrame(rows).set_index("year").to_csv(f"{prefix}_years.csv", float_format="%.5g")


def plot_correction(daily, res, run_name, fn):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    ax = axes[0]
    ax.plot(daily.index, daily["ndo"], lw=0.6, color="0.5", label="NDO")
    ax.plot(daily.index, daily["ndo_corrected"], lw=0.8, color="C0", label="NDO + dq")
    ax.set_yscale("symlog", linthresh=10000.0)
    ax.set_ylabel("cfs")
    ax.legend(loc="upper right")
    ax.set_title(f"UKF/URTS NDOI error ({run_name})")

    ax = axes[1]
    ax.fill_between(daily.index, daily["dq"] - 1.96 * daily["dq_sd"],
                    daily["dq"] + 1.96 * daily["dq_sd"], color="C1", alpha=0.25, lw=0)
    ax.plot(daily.index, daily["dq"], color="C1", lw=0.9, label="dq (95%)")
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_ylabel("dq (cfs)")
    ax2 = ax.twinx()
    ax2.plot(daily.index, daily["info"], color="0.6", lw=0.5)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_ylabel("info (1 - post/prior var)", color="0.5")
    ax.legend(loc="upper left")

    ax = axes[2]
    ecd = res[["ec_obs", "ec_det", "ec_smooth"]].resample("D").mean()
    ax.plot(ecd.index, ecd["ec_obs"], lw=0.6, color="k", label="obs")
    ax.plot(ecd.index, ecd["ec_det"], lw=0.6, color="0.5", label="deterministic")
    ax.plot(ecd.index, ecd["ec_smooth"], lw=0.6, color="C0", label="with dq")
    ax.set_ylabel("Martinez EC daily (uS/cm)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fn, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml",
                        help="AFTERSYM (default) or revised_pinned model YAML")
    parser.add_argument("--ndo-source", default="ndoi_smcd", choices=NDO_SOURCES,
                        help="NDOI variant; default is DSM2 net of Suisun Marsh channel depletions")
    parser.add_argument("--start", default="2004-07-01")
    parser.add_argument("--end", default="2025-09-20")
    parser.add_argument("--freq", default="15min", choices=["15min", "1h"],
                        help="filter step; 1h is ~4x faster")
    parser.add_argument("--tau-days", type=float, default=80.0,
                        help="OU mean-reversion time of the flow error")
    parser.add_argument("--sigma-cfs", type=float, default=500.0,
                        help="OU stationary std of the flow error")
    parser.add_argument("--g-error-per-day", type=float, default=0.0,
                        help="G error: random walk on log G per day; 0 = off (flow error only)")
    parser.add_argument("--tau-dep-days", type=float, default=5.0,
                        help="AFTERSYM: memory of the EC departure state")
    parser.add_argument("--sigma-dep", type=float, default=0.0,
                        help="AFTERSYM: prior std of the EC departure (log units); 0 = off")
    parser.add_argument("--error-abs", type=float, default=500.0,
                        help="AFTERSYM: absolute EC observation error (uS/cm); gap filling uses 150")
    parser.add_argument("--error-rel", type=float, default=0.5,
                        help="AFTERSYM: relative observation error on EC - sb; gap filling uses 0.2")
    parser.add_argument("--r-std", type=float, default=0.05,
                        help="revised_pinned: observation noise std (log-ratio)")
    parser.add_argument("--outdir", default="ndo_correction")
    parser.add_argument("--tag", default="")
    parser.add_argument("--window", nargs=2, default=["05-01", "10-31"], metavar=("MM-DD", "MM-DD"),
                        help="per-year reporting window of the comparison output (as the spline runs)")
    parser.add_argument("--compare-out", default=None,
                        help="prefix of the comparison output; default ukf_ndoi_smcd_with_<model tag>[_<tag>]")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")

    run_name = f"{args.ndo_source}_{args.tag}" if args.tag else args.ndo_source
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)
    configure_logging(package_name="mrzecest", level=logging.INFO,
                      logdir=Path("logs"), logfile_prefix=f"ndo_correction_{run_name}")

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    ndo = get_ndo(args.ndo_source, args.freq).loc[start:end]
    elev, obs_ec, _ = load_elev_ec()
    elev = elev.loc[start - PAD:end + PAD]
    ec = obs_ec.squeeze()
    if args.freq != "15min":
        elev = elev.asfreq(args.freq)

    t0 = time.perf_counter()
    if is_ssgam_yaml(args.model):
        cfg = SsgamFilterConfig(tau_q_days=args.tau_days, sigma_q_cfs=args.sigma_cfs,
                                tau_dep_days=args.tau_dep_days, sigma_dep=args.sigma_dep,
                                g_error_per_day=args.g_error_per_day, error_abs=args.error_abs,
                                error_rel=args.error_rel)
        print(f"{run_name}: {args.model}, {start.date()}..{end.date()} at {args.freq}, {cfg}")
        drivers, model = compute_ssgam_drivers(ndo, elev, args.model)
        res = run_ssgam_filter(drivers, model, ec, cfg)
        print("\nTransport correction log(G/G_det) by source (std; periods < 30 d):")
        print(transport_partition(res).round(4))
    else:
        cfg = FilterConfig(bias_mode="flow", tau_b_days=args.tau_days, sigma_b=args.sigma_cfs,
                           init_b_std=args.sigma_cfs, q_logg_per_day=args.g_error_per_day,
                           r_std=args.r_std)
        print(f"{run_name}: {args.model}, {start.date()}..{end.date()} at {args.freq}, {cfg}")
        res = run_smoother(ndo, elev, args.model, ec, cfg=cfg)
        res = res.rename(columns={"b_smooth": "dq", "b_sd_smooth": "dq_sd"})
    print(f"smoother: {len(res)} steps in {time.perf_counter() - t0:.0f} s")

    daily = daily_correction(res, ndo.resample("D").mean(), args.sigma_cfs)
    daily.to_csv(outdir / f"ndoi_correction_{run_name}.csv", float_format="%.6g")
    prefix = args.compare_out or (f"ukf_{args.ndo_source}_with_{Path(args.model).stem.replace('model_', '')}"
                                  + (f"_{args.tag}" if args.tag else ""))
    write_comparison(res, ndo, prefix, args.window)
    print(f"wrote {prefix}_years.csv, {prefix}_daily.csv for compare_summer_ndoi.py")

    dq = daily["dq"].asfreq("D")
    hp = (dq - cosine_lanczos(dq, pd.Timedelta("30D"))).dropna()
    print(f"dq std {dq.std():.0f} cfs; periods < 30 d std {hp.std():.0f} cfs")

    wy = daily.index.year + (daily.index.month >= 10)
    summary = daily.groupby(wy).agg(ndo=("ndo", "mean"), dq=("dq", "mean"),
                                    dq_min=("dq", "min"), dq_max=("dq", "max"),
                                    info=("info", "mean"))
    summary.index.name = "wy"
    print("\nBy water year (cfs; info = mean 1 - post/prior variance):")
    print(summary.round({"ndo": 0, "dq": 0, "dq_min": 0, "dq_max": 0, "info": 2}))

    rms = lambda r: float(np.sqrt(np.nanmean(r**2)))
    print(f"\nEC RMSE vs obs: deterministic {rms(res['ec_det'] - res['ec_obs']):.0f}, "
          f"with dq {rms(res['ec_smooth'] - res['ec_obs']):.0f} uS/cm")

    plot_correction(daily, res, run_name, outdir / f"ndoi_correction_{run_name}.png")
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
