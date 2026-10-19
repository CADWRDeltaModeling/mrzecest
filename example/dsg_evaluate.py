"""Evaluate pinned vs DSG fits: fit statistics and high-EC / synoptic / fresh-end pictures.

Writes
  dsg_eval_stats.csv        RMSE/bias by window and subset (15-min unless noted)
  dsg_eval_calval.csv       calibration vs withheld RMSE/MAE/bias/NSE for --plot-models
  dsg_eval_drought.png      2015, 2021, 2022 dry seasons: NDO, daily mean EC
                            (synoptic) and a 3-week 15-min zoom (tidal, high EC)
  dsg_eval_wet.png          2017, 2019, 2023, 2025 wet seasons, same layout, log EC
  fresh_end_*.png           fresh-end views (via fresh_end_events.py functions)

Run from example/ with PYTHONPATH including ../src:
  python dsg_evaluate.py
  python dsg_evaluate.py --plot-models pinned dsg_a50_r0.1 dsg_a300_r0.2
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.ec_boundary import ec_est_yaml
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo
import fresh_end_events as fe

SRC = "ndoi_smcd"
PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("60D")
HELDOUT = (pd.Timestamp("2004-08-09"), pd.Timestamp("2015-05-04"))
FIT = (pd.Timestamp("2015-05-05"), pd.Timestamp("2025-09-01"))
HIGH_EC = 10000.0
FRESH_NDO = 60000.0
DROUGHT_WY = (2015, 2021, 2022)
DROUGHT_VIEWS = {
    "2015": (("2015-06-01", "2015-12-31"), ("2015-09-01", "2015-09-22")),
    "2021": (("2021-06-01", "2021-12-31"), ("2021-08-15", "2021-09-05")),
    "2022": (("2022-06-01", "2022-12-31"), ("2022-08-15", "2022-09-05")),
}
WET_VIEWS = {
    "2017": (("2017-01-01", "2017-05-31"), ("2017-02-20", "2017-03-13")),
    "2019": (("2019-01-01", "2019-05-31"), ("2019-02-25", "2019-03-18")),
    "2023": (("2023-01-01", "2023-05-31"), ("2023-03-10", "2023-03-31")),
    "2025": (("2025-01-01", "2025-05-15"), ("2025-02-05", "2025-02-26")),
}


def model_files():
    files = {"pinned": f"model_{SRC}_pinned.yaml", "dsg": f"model_{SRC}_dsg.yaml"}
    files.update({p.stem.replace(f"model_{SRC}_", ""): str(p)
                  for p in sorted(Path(".").glob(f"model_{SRC}_dsg_*.yaml"))})
    files.update({p.stem.replace(f"model_{SRC}_", ""): str(p)
                  for p in sorted(Path(".").glob(f"model_{SRC}_ssgam*.yaml"))})
    return files


def metrics(obs, pred):
    d = pd.concat([obs.rename("o"), pred.rename("p")], axis=1, join="inner").dropna()
    r = d.p - d.o
    return float(np.sqrt((r**2).mean())), float(r.mean()), len(d)


def calval_metrics(obs, pred):
    d = pd.concat([obs.rename("o"), pred.rename("p")], axis=1, join="inner").dropna()
    r = d.p - d.o
    nse = 1.0 - float((r**2).sum()) / float(((d.o - d.o.mean()) ** 2).sum())
    return {"n": len(d), "RMSE": float(np.sqrt((r**2).mean())), "MAE": float(r.abs().mean()),
            "bias": float(r.mean()), "NSE": nse}


def calval_table(obs, ndo, est, labels):
    """Calibration (fit) vs withheld statistics per model, resolution and subset."""
    fresh = ndo.reindex(obs.index) > FRESH_NDO
    rows = []
    for label in labels:
        p = est[label]
        for wname, (s, e) in {"calibration": FIT, "withheld": HELDOUT}.items():
            o15 = obs.loc[s:e]
            od, pd_ = o15.resample("D").mean(), p.resample("D").mean()
            cases = {
                ("15-min", "all"): (o15, p),
                ("daily", "all"): (od, pd_),
                ("15-min", f"EC>{HIGH_EC:g}"): (o15[o15 > HIGH_EC], p),
                ("daily", f"EC>{HIGH_EC:g}"): (od[od > HIGH_EC], pd_),
                ("15-min log10", f"NDO>{FRESH_NDO:g}"): (np.log10(o15[fresh.loc[s:e]].clip(lower=1.0)),
                                                       np.log10(p.clip(lower=1.0))),
            }
            for (res, sub), (o, pp) in cases.items():
                rows.append({"model": label, "window": wname, "res": res, "subset": sub,
                             **calval_metrics(o, pp)})
    return pd.DataFrame(rows)


def plot_synoptic(obs, est, labels, fname="dsg_eval_synoptic.png"):
    """Daily-mean EC per water year (log scale) and a per-WY daily RMSE table."""
    od = obs.resample("D").mean()
    wys = sorted(set(od.index.year + (od.index.month >= 10)))
    ncol = 4
    nrow = int(np.ceil(len(wys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 2.6 * nrow), squeeze=False)
    rows = {}
    for ax, wy in zip(axes.ravel(), wys):
        s, e = pd.Timestamp(f"{wy - 1}-10-01"), pd.Timestamp(f"{wy}-09-30")
        ax.plot(od.loc[s:e], color="k", lw=1.2, label="obs")
        rows[wy] = {}
        for i, k in enumerate(labels):
            pdm = est[k].resample("D").mean().loc[s:e]
            ax.plot(pdm, lw=0.8, color=f"C{i}", label=k)
            rows[wy][k] = metrics(od.loc[s:e], pdm)[0]
        ax.set_yscale("log")
        ax.set_ylim(150, 35000)
        ax.set_title(f"WY{wy}", fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(wys):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print(f"wrote {fname}")
    tab = pd.DataFrame(rows).T
    tab.index.name = "WY"
    print("\nDaily-mean RMSE by water year (uS/cm):")
    print(tab.round(0).to_string())
    return tab


def stats_table(obs, ndo, est):
    rows = {}
    wy = obs.index.year + (obs.index.month >= 10)
    for label, p in est.items():
        row = {}
        for wname, (s, e) in {"fit": FIT, "heldout": HELDOUT}.items():
            o = obs.loc[s:e]
            row[f"{wname} rmse"], row[f"{wname} bias"], _ = metrics(o, p)
            row[f"{wname} daily rmse"], _, _ = metrics(o.resample("D").mean(), p.resample("D").mean())
            row[f"{wname} high_ec rmse"], row[f"{wname} high_ec bias"], _ = metrics(o[o > HIGH_EC], p)
        for y in DROUGHT_WY:
            o = obs[wy == y]
            row[f"WY{y} rmse"], row[f"WY{y} bias"], _ = metrics(o, p)
        lp_all = np.log10(p.clip(lower=1.0))
        for name, ((s, e), _) in WET_VIEWS.items():
            lo_w = np.log10(obs.loc[s:e].clip(lower=1.0))
            row[f"wet {name} log10 rmse"], row[f"wet {name} log10 bias"], _ = metrics(lo_w, lp_all)
        fresh = ndo.reindex(obs.index) > FRESH_NDO
        lo, lp = np.log10(obs[fresh].clip(lower=1.0)), np.log10(p.clip(lower=1.0))
        row["NDO>60k log10 rmse"], row["NDO>60k log10 bias"], row["NDO>60k n"] = metrics(lo, lp)
        rows[label] = row
    return pd.DataFrame(rows)


def plot_views(ndo, obs, est, labels, views, title, fname, log=False):
    fig, axes = plt.subplots(3, len(views), figsize=(6 * len(views), 10),
                             gridspec_kw={"height_ratios": [1, 2, 2]})
    for col, (name, ((s, e), (zs, ze))) in enumerate(views.items()):
        ax_q, ax_d, ax_z = axes[:, col]
        ax_q.plot(ndo.loc[s:e].resample("D").mean() / 1e3, color="k", lw=0.8)
        ax_q.set_title(f"{name} {title}", fontsize=10)
        ax_q.set_ylabel("NDO (kcfs)")
        ax_d.plot(obs.loc[s:e].resample("D").mean(), color="k", lw=1.4, label="obs")
        ax_z.plot(obs.loc[zs:ze], color="k", lw=0.9, label="obs")
        for i, k in enumerate(labels):
            ax_d.plot(est[k].loc[s:e].resample("D").mean(), lw=0.9, color=f"C{i}", label=k)
            ax_z.plot(est[k].loc[zs:ze], lw=0.7, color=f"C{i}", label=k)
        ax_d.axvspan(pd.Timestamp(zs), pd.Timestamp(ze), color="0.9")
        ax_d.set_ylabel("daily mean EC (uS/cm)")
        ax_z.set_ylabel("15-min EC (uS/cm)")
        for ax in (ax_d, ax_z):
            if log:
                ax.set_yscale("log")
                ax.set_ylim(100, 30000)
                ax.axhline(200, color="0.6", ls="--", lw=0.6)
        for ax in axes[:, col]:
            ax.grid(alpha=0.3, which="both")
            ax.tick_params(axis="x", rotation=30)
    axes[1, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    print(f"wrote {fname}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plot-models", nargs="+", default=["pinned", "dsg_a50_r0.1", "dsg_a300_r0.2"])
    p.add_argument("--table-only", action="store_true", help="write the statistics tables only")
    args = p.parse_args()

    files = model_files()
    ndo = get_ndo(SRC, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    obs = obs15.squeeze()
    s0 = max(ndo.first_valid_index(), HELDOUT[0] - SPINUP)
    e0 = min(ndo.last_valid_index(), elev.last_valid_index() - PAD, FIT[1])
    est = {k: ec_est_yaml(ndo.loc[s0:e0], elev.loc[s0 - PAD:e0 + PAD], fn).squeeze().loc[HELDOUT[0]:]
           for k, fn in files.items()}
    obs = obs.loc[HELDOUT[0]:e0]

    tab = stats_table(obs, ndo, est)
    tab.to_csv("dsg_eval_stats.csv", float_format="%.4g")
    pd.set_option("display.width", 220)
    print(tab.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"))

    labels = [k for k in args.plot_models if k in est]
    cv = calval_table(obs, ndo, est, labels)
    cv.to_csv("dsg_eval_calval.csv", index=False, float_format="%.4g")
    for (res, sub), g in cv.groupby(["res", "subset"], sort=False):
        print(f"\n[{res}, {sub}]")
        t = g.pivot(index="model", columns="window", values=["RMSE", "MAE", "bias", "NSE"]).reindex(labels)
        print(t.swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
              .to_string(float_format=lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.0f}"))
    if args.table_only:
        return
    plot_synoptic(obs, est, labels).to_csv("dsg_eval_wy_daily_rmse.csv", float_format="%.0f")
    plot_views(ndo, obs, est, labels, DROUGHT_VIEWS, "dry season", "dsg_eval_drought.png")
    plot_views(ndo, obs, est, labels, WET_VIEWS, "wet season", "dsg_eval_wet.png", log=True)
    plot_files = {k: files[k] for k in labels}
    fe.plot_events(ndo, elev, obs15.squeeze(), plot_files)
    series = {"obs": obs.loc[fe.LONG_START:fe.LONG_END],
              **{k: est[k].loc[fe.LONG_START:fe.LONG_END] for k in labels}}
    fe.plot_tidal_range(ndo, series)
    fe.plot_minmax(ndo, series)


if __name__ == "__main__":
    main()
