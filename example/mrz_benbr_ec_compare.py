"""Is there an instrument-like step in Martinez EC? Compare mrz@upper with benbr@upper.

The two stations are a short distance apart in Carquinez Strait, so their daily-mean EC
should keep a stable relationship unless one record changes (sensor, siting, processing).
A step in that relationship near the 2013 break would point to the instrument rather than
to outflow or the estuary.

Daily means use only days with at least --min-coverage of the expected samples at both
stations. The relationship is summarized, per calendar year and per benbr EC band, as the
median log10 ratio mrz/benbr and the median difference mrz - benbr (uS/cm). Bands condition
on salinity because the ratio depends on where the salt field sits.

Writes <out>_daily.csv, <out>_years.csv and <out>.png:
  1. daily EC at both stations
  2. monthly median log10(mrz/benbr) per band, with the break date marked
  3. daily mrz vs benbr, coloured by era

Run from example/ (reads the screened repository):
  python mrz_benbr_ec_compare.py
  python mrz_benbr_ec_compare.py --break-date 2013-01-01 --out mrz_benbr
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dms_datastore import read_ts_repo

BANDS = [(1000, 5000), (5000, 10000), (10000, 20000), (20000, 60000)]


def daily_mean(ts, min_coverage):
    """Daily mean of a regular series; NaN on days with too few valid samples."""
    per_day = pd.Timedelta("1D") / pd.Timedelta(ts.index.freq)
    g = ts.resample("D")
    return g.mean().where(g.count() >= min_coverage * per_day)


def band_label(lo, hi):
    return f"{lo // 1000}-{hi // 1000}k"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", default="mrz@upper", help="first station (numerator)")
    p.add_argument("--b", default="benbr@upper", help="second station (denominator)")
    p.add_argument("--repo", default="screened")
    p.add_argument("--break-date", default="2013-01-01")
    p.add_argument("--min-coverage", type=float, default=0.9)
    p.add_argument("--out", default="mrz_benbr")
    args = p.parse_args()

    ts_a = read_ts_repo(args.a, "ec", repo=args.repo).squeeze()
    ts_b = read_ts_repo(args.b, "ec", repo=args.repo).squeeze()
    for name, ts in ((args.a, ts_a), (args.b, ts_b)):
        print(f"{name}: {ts.first_valid_index()} .. {ts.last_valid_index()}, freq {ts.index.freq}")

    d = pd.DataFrame({"a": daily_mean(ts_a, args.min_coverage),
                      "b": daily_mean(ts_b, args.min_coverage)}).dropna()
    d["log_ratio"] = np.log10(d["a"] / d["b"])
    d["diff"] = d["a"] - d["b"]
    d["band"] = pd.cut(d["b"], [lo for lo, _ in BANDS] + [BANDS[-1][1]],
                       labels=[band_label(lo, hi) for lo, hi in BANDS])
    brk = pd.Timestamp(args.break_date)
    d["era"] = np.where(d.index < brk, "early", "late")
    d["year"] = d.index.year
    print(f"paired days: {len(d)} ({d.index[0].date()} .. {d.index[-1].date()})")
    d.to_csv(f"{args.out}_daily.csv", float_format="%.5g")

    yr = d.dropna(subset=["band"]).groupby(["year", "band"], observed=True).agg(
        n=("log_ratio", "size"), log_ratio=("log_ratio", "median"), diff=("diff", "median"))
    yr.to_csv(f"{args.out}_years.csv", float_format="%.4g")
    pd.set_option("display.width", 200)
    print("\nMedian log10(a/b) by year and b band (n days in brackets):")
    tab = yr["log_ratio"].unstack("band").round(3).astype(str) + " (" + \
        yr["n"].unstack("band").fillna(0).astype(int).astype(str) + ")"
    print(tab.to_string())
    print("\nMedian difference a - b (uS/cm) by year and b band:")
    print(yr["diff"].unstack("band").round(0).to_string())

    era = d.dropna(subset=["band"]).groupby(["band", "era"], observed=True).agg(
        n=("log_ratio", "size"), log_ratio=("log_ratio", "median"), diff=("diff", "median"))
    print(f"\nBy era (break {brk.date()}):")
    print(era.round({"log_ratio": 3, "diff": 0}).to_string())

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    ax = axes[0]
    ax.plot(d.index, d["a"], lw=0.5, label=args.a)
    ax.plot(d.index, d["b"], lw=0.5, label=args.b)
    ax.set_ylabel("daily EC (uS/cm)")
    ax.legend(loc="upper left")

    ax = axes[1]
    for j, (lo, hi) in enumerate(BANDS):
        sel = d[d["band"] == band_label(lo, hi)]["log_ratio"]
        m = sel.resample("MS").median()
        ax.plot(m.index, m, ".-", ms=3, lw=0.6, color=f"C{j}", label=f"{args.b} {band_label(lo, hi)}")
    ax.axhline(0, color="0.5", lw=0.6)
    for a in axes[:2]:
        a.axvline(brk, color="k", ls="--", lw=0.8)
        a.grid(alpha=0.3)
    ax.set_ylabel(f"monthly median log10({args.a}/{args.b})")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[2]
    for e, c in (("early", "C0"), ("late", "C3")):
        s = d[d["era"] == e]
        ax.scatter(s["b"], s["a"], s=3, alpha=0.4, color=c, label=f"{e} (n={len(s)})")
    lim = [0, float(d[["a", "b"]].max().max())]
    ax.plot(lim, lim, color="0.5", lw=0.6)
    ax.set_xlabel(f"{args.b} daily EC")
    ax.set_ylabel(f"{args.a} daily EC")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=130)
    print(f"\nwrote {args.out}_daily.csv, {args.out}_years.csv, {args.out}.png")


if __name__ == "__main__":
    main()
