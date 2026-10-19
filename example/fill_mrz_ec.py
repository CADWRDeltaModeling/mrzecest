"""Fill gaps in Martinez EC with the AFTERSYM UKF/RTS smoother.

Observed EC is kept where present; gaps are filled with the smoothed estimate,
which follows the observations on either side of a gap and relaxes toward
AFTERSYM inside long ones. A spin-up period before --start lets the filter
settle the transport state; it is not reported.

Outputs (in --outdir):
  mrz_ec_filled_<run>.csv   15-min ec (obs or filled), source, smoothed EC with 95% band,
                            deterministic and real-time (forward-only) EC, NDO error dq
  mrz_ec_filled_<run>.png   daily overview with gaps shaded; 15-min zoom on the longest gap
With --backtest, synthetic gaps are punched into the observations instead and scored:
  backtest_<run>.csv        15-min RMSE/bias by gap length (smoother, AFTERSYM, linear
                            interpolation), split into subtidal/tidal for gaps >= 2 days

Run from example/ with PYTHONPATH including ../src:
  python fill_mrz_ec.py --start 2021-06-01 --end 2021-12-31
  python fill_mrz_ec.py --start 2021-06-01 --end 2021-12-31 --backtest
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from vtools import cosine_lanczos

from mrzecest.ec_filter import make_gap_mask
from mrzecest.ssgam_filter import (
    SsgamFilterConfig, compute_ssgam_drivers, run_ssgam_filter, transport_partition,
)
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

PAD = pd.Timedelta("9D")
AFTERSYM = "model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml"
NDO_SOURCE = "ndoi_smcd"  # DSM2 NDOI net of Suisun Marsh channel depletions
SPLIT_MIN = pd.Timedelta("2D")  # shorter gaps are inside the 40h filter's reach of observed data


def parse_gaps(text):
    """'6h:20,2D:10' -> [('6h', 20), ('2D', 10)]."""
    out = []
    for item in text.split(","):
        length, count = item.split(":")
        out.append((length.strip(), int(count)))
    return out


def gap_runs(mask):
    """Start, end and duration of each run of True in a boolean Series."""
    m = mask.to_numpy()
    edges = np.diff(np.concatenate(([0], m.astype(int), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    idx = mask.index
    dt = idx[1] - idx[0]
    return pd.DataFrame({"start": idx[starts], "end": idx[ends], "duration": idx[ends] - idx[starts] + dt})


def backtest(res, truth, held, gaps):
    """Score smoother, AFTERSYM and linear interpolation on held-out 15-min samples by gap length.

    ``rmse_*`` is the total error. For gaps of at least SPLIT_MIN, ``sub_*`` is the RMSE of
    LP40(estimate) - LP40(truth) and ``tid_*`` the RMSE of the remainder.
    """
    obs_masked = truth.mask(held)
    linear = obs_masked.interpolate(method="time", limit_area="inside")
    estimates = {"smooth": res["ec_smooth"], "aftersym": res["ec_det"], "linear": linear}
    lp_truth = cosine_lanczos(truth.interpolate(method="time").bfill().ffill(), "40h")
    runs = gap_runs(held)
    lengths = [pd.Timedelta(g) for g, _ in gaps]
    runs["class"] = [gaps[int(np.argmin([abs(L - d) for L in lengths]))][0] for d in runs["duration"]]
    label = pd.Series("", index=held.index)
    splittable = pd.Series(False, index=held.index)
    for s, e, cls, d in zip(runs["start"], runs["end"], runs["class"], runs["duration"]):
        label.loc[s:e] = cls
        splittable.loc[s:e] = d >= SPLIT_MIN

    rows = []
    for name, _ in gaps + [("all", 0)]:
        in_class = label != "" if name == "all" else label == name
        sel = held & truth.notna() & in_class
        if not sel.any():
            continue
        n_gaps = len(runs) if name == "all" else int((runs["class"] == name).sum())
        row = {"gap": name, "n_gaps": n_gaps, "n": int(sel.sum())}
        sel_split = sel & splittable
        for est, series in estimates.items():
            err = series - truth
            row[f"rmse_{est}"] = float(np.sqrt(np.nanmean(err[sel] ** 2)))
            row[f"bias_{est}"] = float(np.nanmean(err[sel]))
            if sel_split.any():
                sub = cosine_lanczos(series.interpolate(method="time").bfill().ffill(), "40h") - lp_truth
                row[f"sub_{est}"] = float(np.sqrt(np.nanmean(sub[sel_split] ** 2)))
                row[f"tid_{est}"] = float(np.sqrt(np.nanmean((err - sub)[sel_split] ** 2)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("gap")


def plot_fill(out, run_name, fn):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    ax = axes[0]
    daily = out[["ec", "ec_smooth", "ec_det"]].resample("D").mean()
    ax.plot(daily.index, daily["ec_det"], color="0.6", lw=0.7, label="AFTERSYM")
    ax.plot(daily.index, daily["ec"], color="C0", lw=0.9, label="filled record")
    for _, r in gap_runs(out["source"] == "filled").iterrows():
        if r["duration"] >= pd.Timedelta("6h"):
            ax.axvspan(r["start"], r["end"], color="C1", alpha=0.2, lw=0)
    ax.set_ylabel("daily EC (uS/cm)")
    ax.set_title(f"Martinez EC gap fill ({run_name}); shaded = filled")
    ax.legend(loc="upper right")

    ax = axes[1]
    runs = gap_runs(out["source"] == "filled")
    if len(runs):
        r = runs.loc[runs["duration"].idxmax()]
        zoom = out.loc[r["start"] - pd.Timedelta("3D"):r["end"] + pd.Timedelta("3D")]
        ax.fill_between(zoom.index, zoom["ec_lo"], zoom["ec_hi"], color="C0", alpha=0.2, lw=0, label="95%")
        ax.plot(zoom.index, zoom["ec_det"], color="0.6", lw=0.6, label="AFTERSYM")
        ax.plot(zoom.index, zoom["ec_smooth"], color="C0", lw=0.7, label="smoothed")
        ax.plot(zoom.index, zoom["ec_obs"], color="k", lw=0.7, label="observed")
        ax.axvspan(r["start"], r["end"], color="C1", alpha=0.15, lw=0)
        ax.set_title(f"Longest gap: {r['start']:%Y-%m-%d %H:%M}, {r['duration']}")
    ax.set_ylabel("EC (uS/cm)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fn, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=AFTERSYM, help="AFTERSYM model YAML")
    p.add_argument("--start", required=True, help="first reported time")
    p.add_argument("--end", required=True, help="last reported time")
    p.add_argument("--spinup-days", type=float, default=60.0, help="filter spin-up before --start")
    p.add_argument("--freq", default="15min", choices=["15min", "1h"], help="filter step; 1h is ~4x faster")
    p.add_argument("--tau-q-days", type=float, default=80.0, help="memory of the flow error")
    p.add_argument("--sigma-q-cfs", type=float, default=500.0, help="prior std of the flow error")
    p.add_argument("--tau-dep-days", type=float, default=5.0, help="memory of the EC departure state")
    p.add_argument("--sigma-dep", type=float, default=0.0,
                   help="prior std of the EC departure (log units); 0 = off")
    p.add_argument("--g-error-per-day", type=float, default=0.0,
                   help="G error: random walk on log G per day; 0 = off (flow error only)")
    p.add_argument("--error-abs", type=float, default=150.0, help="absolute EC observation error (uS/cm)")
    p.add_argument("--error-rel", type=float, default=0.2, help="relative observation error on EC - sb")
    p.add_argument("--backtest", action="store_true", help="punch synthetic gaps and score instead of filling")
    p.add_argument("--gaps", default="21D:1,7D:3,2D:5,6h:8",
                   help="synthetic gaps, length:count,...; placed longest first")
    p.add_argument("--min-spacing", default="3D",
                   help="minimum separation between synthetic gaps")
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
    elev, obs_ec, _ = load_elev_ec()
    elev = elev.loc[t_first - PAD:end + PAD]
    obs = obs_ec.squeeze()
    if args.freq != "15min":
        elev = elev.asfreq(args.freq)

    cfg = SsgamFilterConfig(tau_q_days=args.tau_q_days, sigma_q_cfs=args.sigma_q_cfs,
                            tau_dep_days=args.tau_dep_days, sigma_dep=args.sigma_dep,
                            g_error_per_day=args.g_error_per_day, error_abs=args.error_abs,
                            error_rel=args.error_rel)
    print(f"{run_name}: {args.model}, {NDO_SOURCE}, {args.freq}\n{cfg}")
    drivers, model = compute_ssgam_drivers(ndo, elev, args.model)
    truth = obs.reindex(drivers.index)

    if args.backtest:
        # longest first, so short gaps cannot crowd them out
        gaps = sorted(parse_gaps(args.gaps), key=lambda g: pd.Timedelta(g[0]), reverse=True)
        window = drivers.index[(drivers.index >= start) & (drivers.index <= end)]
        held = make_gap_mask(window, gaps=gaps, seed=args.seed, min_spacing=args.min_spacing)
        held = held.reindex(drivers.index, fill_value=False)
        t0 = time.perf_counter()
        res = run_ssgam_filter(drivers, model, truth.mask(held), cfg)
        print(f"smoother: {len(res)} steps in {time.perf_counter() - t0:.0f} s")
        table = backtest(res, truth, held, gaps)
        table.to_csv(outdir / f"backtest_{run_name}.csv", float_format="%.4g")
        cols = ["n_gaps", "n", "rmse_smooth", "rmse_aftersym", "rmse_linear", "bias_smooth", "bias_aftersym",
                "sub_smooth", "sub_aftersym", "tid_smooth", "tid_aftersym"]
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print("\nHeld-out 15-min error (uS/cm); sub/tid = 40h low-pass split, gaps >= 2 days only:")
            print(table[cols].round(0))
        print("\nTransport correction log(G/G_det) by source (std; periods < 30 d):")
        print(transport_partition(res.loc[start:end]).round(4))
        for length, count in gaps:
            placed = int(table["n_gaps"].get(length, 0))
            if placed < count:
                print(f"WARNING: placed {placed} of {count} {length} gaps; lengthen the window, "
                      f"reduce --min-spacing or request fewer gaps")
        return

    t0 = time.perf_counter()
    res = run_ssgam_filter(drivers, model, truth, cfg).loc[start:end]
    print(f"smoother: {len(drivers)} steps in {time.perf_counter() - t0:.0f} s")
    print("\nTransport correction log(G/G_det) by source (std; periods < 30 d):")
    print(transport_partition(res).round(4))
    has = res["ec_obs"].notna()
    out = pd.DataFrame({
        "ec": res["ec_obs"].where(has, res["ec_smooth"]),
        "source": np.where(has, "obs", "filled"),
        "ec_smooth": res["ec_smooth"], "ec_lo": res["ec_lo"], "ec_hi": res["ec_hi"],
        "ec_det": res["ec_det"], "ec_realtime": res["ec_filt"], "dq": res["dq"],
        "ec_obs": res["ec_obs"],
    })
    out.index.name = "datetime"
    out.drop(columns="ec_obs").to_csv(outdir / f"mrz_ec_filled_{run_name}.csv", float_format="%.6g")

    runs = gap_runs(~has)
    rms = lambda x: float(np.sqrt(np.nanmean(x**2)))
    print(f"filled {int((~has).sum())} of {len(out)} samples in {len(runs)} gaps; "
          f"longest {runs['duration'].max() if len(runs) else pd.Timedelta(0)}")
    print(f"where observed: RMSE smoothed {rms(res['ec_smooth'] - res['ec_obs']):.0f}, "
          f"real-time {rms(res['ec_filt'] - res['ec_obs']):.0f}, "
          f"AFTERSYM {rms(res['ec_det'] - res['ec_obs']):.0f} uS/cm")
    plot_fill(out, run_name, outdir / f"mrz_ec_filled_{run_name}.png")


if __name__ == "__main__":
    main()
