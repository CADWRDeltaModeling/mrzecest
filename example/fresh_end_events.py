"""Graphical check of the fresh end for the fresh_end_sweep models.

Writes
  fresh_end_events.png   NDO (top) and observed vs modeled Martinez EC (bottom, log)
                         for each window in EVENTS
  fresh_end_scatter.png  daily observed EC vs daily NDO (ndoi_smcd) at high flow,
                         with each model's steady-flow EC_ss(q) curve

Run from example/ with PYTHONPATH including ../src.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.fitting_util import read_model_yaml
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo
from fresh_end_sweep import SRC, ec_ss

PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("60D")
EVENTS = {
    "Jan 2023 storms": ("2023-01-01", "2023-02-15"),
    "Mar 2023 (~200 floor)": ("2023-02-25", "2023-04-30"),
    "Feb 2024 (~135k)": ("2024-01-25", "2024-03-31"),
    "Feb 2025 (~155 floor)": ("2025-01-25", "2025-03-15"),
}
MODELS = {
    "pinned sb200 h0": "model_ndoi_smcd_pinned.yaml",
    "dsg": "model_ndoi_smcd_dsg.yaml",
    "dsg So(X2)": "model_ndoi_smcd_dsg_so.yaml",
}
SCATTER_MIN_NDO = 30000.0


def plot_events(ndo, elev, obs, models):
    fig, axes = plt.subplots(2, len(EVENTS), figsize=(5 * len(EVENTS), 8), sharex="col",
                             gridspec_kw={"height_ratios": [1, 2]})
    for col, (name, (s, e)) in enumerate(EVENTS.items()):
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        ax_q, ax_ec = axes[0, col], axes[1, col]
        ax_q.plot(ndo.loc[s:e].index, ndo.loc[s:e] / 1e3, color="k", lw=0.8)
        ax_q.set_title(name, fontsize=10)
        ax_q.set_ylabel("NDO ndoi_smcd (kcfs)")
        ax_q.grid(alpha=0.3)
        ax_ec.plot(obs.loc[s:e].index, obs.loc[s:e], color="k", lw=0.6, label="obs")
        for i, (label, fn) in enumerate(models.items()):
            est = ec_est_yaml(ndo.loc[s - SPINUP:e], elev.loc[s - SPINUP - PAD:e + PAD], fn)
            est = est.squeeze().loc[s:e]
            ax_ec.plot(est.index, est, lw=0.7, color=f"C{i}", label=label)
        ax_ec.set_yscale("log")
        ax_ec.set_ylim(100, 20000)
        ax_ec.axhline(200, color="0.6", ls="--", lw=0.6)
        ax_ec.set_ylabel("Martinez EC (uS/cm)")
        ax_ec.grid(alpha=0.3, which="both")
        ax_ec.tick_params(axis="x", rotation=30)
    axes[1, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig("fresh_end_events.png", dpi=130)
    print("wrote fresh_end_events.png")


def plot_scatter(ndo, obs, models):
    d = pd.concat([ndo.resample("D").mean().rename("ndo"),
                   obs.resample("D").mean().rename("ec")], axis=1).dropna()
    d = d[d.ndo > SCATTER_MIN_NDO]
    wy = d.index.year + (d.index.month >= 10)
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(d.ndo / 1e3, d.ec, c=wy, s=6, cmap="viridis", alpha=0.7)
    fig.colorbar(sc, ax=ax, label="water year")
    q = np.linspace(SCATTER_MIN_NDO, d.ndo.max(), 300)
    for i, (label, fn) in enumerate(models.items()):
        ax.plot(q / 1e3, ec_ss(read_model_yaml(fn), q), color=f"C{i}", lw=1.2, label=label)
    bins = np.arange(SCATTER_MIN_NDO, d.ndo.max() + 20000, 20000)
    med = d.groupby(pd.cut(d.ndo, bins), observed=True).ec.median()
    ax.plot([iv.mid / 1e3 for iv in med.index], med.values, "ko-", ms=4, lw=1, label="obs median (20k bins)")
    ax.set_yscale("log")
    ax.set_ylim(100, 20000)
    ax.set_xlabel("daily NDO ndoi_smcd (kcfs)")
    ax.set_ylabel("daily mean Martinez EC (uS/cm)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fresh_end_scatter.png", dpi=130)
    print("wrote fresh_end_scatter.png")


LONG_START, LONG_END = pd.Timestamp("2006-01-01"), pd.Timestamp("2025-05-20")
BINS = np.arange(0, 260000, 20000)


def long_series(ndo, elev, obs, models):
    """Observed and modeled 15-min EC over the long window, keyed by label."""
    s, e = LONG_START, LONG_END
    out = {"obs": obs.loc[s:e]}
    for k, fn in models.items():
        out[k] = ec_est_yaml(ndo.loc[s - SPINUP:e], elev.loc[s - SPINUP - PAD:e + PAD], fn).squeeze().loc[s:e]
    return out


def binned_daily(ndo, ser, stat):
    """Median over daily-NDO bins of a daily statistic (complete-ish days only)."""
    q = ndo.resample("D").mean().loc[LONG_START:LONG_END]
    d = pd.concat([q.rename("ndo"), stat(ser).rename("v")], axis=1, sort=True).dropna()
    med = d.groupby(pd.cut(d.ndo, BINS), observed=True).v.median()
    return [iv.mid / 1e3 for iv in med.index], med.values


def _daily_quantile(p):
    def f(x):
        r = x.resample("D")
        return r.quantile(p).where(r.count() >= 80)
    return f


def _daily_log_range(x):
    r = np.log10(x.clip(lower=1.0)).resample("D")
    return (r.quantile(0.95) - r.quantile(0.05)).where(r.count() >= 80)


def plot_tidal_range(ndo, series):
    """Daily 5-95% range of log10 EC vs daily NDO: observed vs model."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, (label, ser) in enumerate(series.items()):
        x, v = binned_daily(ndo, ser, _daily_log_range)
        obs = label == "obs"
        ax.plot(x, v, "o-", color="k" if obs else f"C{i - 1}", ms=4, lw=1.6 if obs else 0.9, label=label)
    ax.set_xlabel("daily NDO ndoi_smcd (kcfs)")
    ax.set_ylabel("median daily 5-95% range of log10 EC")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fresh_end_tidal_range.png", dpi=130)
    print("wrote fresh_end_tidal_range.png")


def plot_minmax(ndo, series):
    """Daily low-tide (5th pct), mean and high-tide (95th pct) EC vs daily NDO."""
    stats = {"low tide (p05)": (_daily_quantile(0.05), ":"),
             "daily mean": (lambda x: x.resample("D").mean().where(x.resample("D").count() >= 80), "-"),
             "high tide (p95)": (_daily_quantile(0.95), "--")}
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, (label, ser) in enumerate(series.items()):
        obs = label == "obs"
        for sname, (fn, ls) in stats.items():
            x, v = binned_daily(ndo, ser, fn)
            ax.plot(x, v, ls, marker="o", ms=3, color="k" if obs else f"C{i - 1}",
                    lw=1.6 if obs else 0.9, label=f"{label}: {sname}")
    ax.set_yscale("log")
    ax.set_ylim(100, 30000)
    ax.axhline(200, color="0.6", lw=0.6)
    ax.set_xlabel("daily NDO ndoi_smcd (kcfs)")
    ax.set_ylabel("median over NDO bin (uS/cm)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig("fresh_end_minmax.png", dpi=130)
    print("wrote fresh_end_minmax.png")


def main():
    models = {k: v for k, v in MODELS.items() if Path(v).exists()}
    ndo = get_ndo(SRC, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    obs = obs15.squeeze()
    plot_events(ndo, elev, obs, models)
    plot_scatter(ndo, obs, models)
    series = long_series(ndo, elev, obs, models)
    plot_tidal_range(ndo, series)
    plot_minmax(ndo, series)


if __name__ == "__main__":
    main()
