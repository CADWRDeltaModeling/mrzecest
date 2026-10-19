"""Summarize the NDOI-error robustness runs: per-year corrections, the 2013 break, coherence.

Reads <run>_ukf_daily.csv / <run>_spline_daily.csv written by run_perturbations.py (base:
example/ndoi_exp_ukf_daily.csv and ndoi_exp_spline_all_daily.csv); missing runs are skipped.
For Jun-Jul and Aug-Oct of each calendar year it takes the mean correction dq and corrected
NDOI, then reports

  summary_by_year.csv   run, method, season, year: ndoi, dq, ndoi_corrected
  summary_break.csv     late-era minus early-era mean per season and year-type group, for dq
                        and corrected NDOI (the 2013 break), with the spread across runs
  summary_coherence.csv correlation of each run's per-year dq and corrected NDOI with the base
                        run of the same method (Pearson, i.e. after removing each run's mean),
                        and the rms difference of corrected NDOI
  summary_break.png, summary_ndoi_corrected.png

Run from anywhere; outputs go to example/robustness/.
  python robustness/summarize_perturbations.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EXAMPLE = Path(__file__).resolve().parent.parent
OUT = EXAMPLE / "robustness"
METHODS = ("ukf", "spline")
SEASONS = {"Jun-Jul": (6, 7), "Aug-Oct": (8, 10)}
GROUPS = {"C/D/BN": ("C", "D", "BN"), "W/AN": ("W", "AN")}
BASE = "base"
BASE_FILES = {"ukf": "ndoi_exp_ukf_daily.csv", "spline": "ndoi_exp_spline_all_daily.csv"}
MIN_COVERAGE = 0.5


def find_runs(example=EXAMPLE):
    """{(run, method): path} for every existing daily file, base included."""
    found = {(BASE, m): example / f for m, f in BASE_FILES.items() if (example / f).exists()}
    for m in METHODS:
        for fn in sorted((example / "robustness").glob(f"*_{m}_daily.csv")):
            found[(fn.name[:-len(f"_{m}_daily.csv")], m)] = fn
    return found


def season_means(daily, years, seasons=SEASONS, min_coverage=MIN_COVERAGE):
    """Mean ndoi, dq and ndoi_corrected per (season, year); NaN if under ``min_coverage`` of days valid."""
    rows = []
    for season, (m0, m1) in seasons.items():
        for y in years:
            sel = daily.loc[(daily.index.year == y) & (daily.index.month >= m0) & (daily.index.month <= m1)]
            ok = sel["dq"].notna() & sel["ndoi"].notna()
            good = len(sel) > 0 and ok.mean() >= min_coverage
            rows.append({"season": season, "year": y,
                         **{c: float(sel.loc[ok, c].mean()) if good else np.nan
                            for c in ("ndoi", "dq", "ndoi_corrected")}})
    return pd.DataFrame(rows)


def year_group(years, wy_types, groups=GROUPS):
    """Group label per calendar year, from the Sacramento type of the water year of the same number."""
    types = wy_types["sac_type"]
    lookup = {t: g for g, ts in groups.items() for t in ts}
    return pd.Series({y: lookup[types.loc[y]] for y in years})


def era_break(table, group_of, split_year=2013, columns=("dq", "ndoi_corrected")):
    """Late-era (>= split_year) minus early-era mean of ``columns`` per run, method, season, group."""
    t = table.assign(group=table["year"].map(group_of), late=table["year"] >= split_year)
    mean = t.groupby(["run", "method", "season", "group", "late"])[list(columns)].mean()
    early, late = mean.xs(False, level="late"), mean.xs(True, level="late")
    return (late - early).add_prefix("break_").reset_index()


def coherence(table, base=BASE):
    """Correlation of each run's per-year dq and corrected NDOI with the base, per method and season."""
    rows = []
    for (method, season), sub in table.groupby(["method", "season"]):
        piv = {c: sub.pivot(index="year", columns="run", values=c) for c in ("dq", "ndoi_corrected")}
        if base not in piv["dq"]:
            continue
        for run in piv["dq"].columns.drop(base):
            row = {"run": run, "method": method, "season": season}
            for c, name in (("dq", "r_dq"), ("ndoi_corrected", "r_ndoi_corrected")):
                pair = piv[c][[base, run]].dropna()
                row["n_years"] = len(pair)
                row[name] = float(pair.corr().iloc[0, 1]) if len(pair) > 2 else np.nan
            pair = piv["ndoi_corrected"][[base, run]].dropna()
            row["rmsd_ndoi_corrected"] = float(np.sqrt(((pair[run] - pair[base]) ** 2).mean())) if len(pair) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def plot_break(brk, fn):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(SEASONS), len(GROUPS), figsize=(11, 7), squeeze=False)
    runs = [BASE] + sorted(set(brk["run"]) - {BASE})
    for i, season in enumerate(SEASONS):
        for j, group in enumerate(GROUPS):
            ax = axes[i, j]
            for k, (method, c) in enumerate(zip(METHODS, ("C0", "C3"))):
                s = brk[(brk.season == season) & (brk.group == group) & (brk.method == method)].set_index("run")
                x = [runs.index(r) + 0.12 * (k - 0.5) for r in s.index]
                ax.plot(x, s["break_dq"], "o", color=c, label=method)
                if BASE in s.index:
                    ax.axhline(s.loc[BASE, "break_dq"], color=c, lw=0.7, ls="--")
            ax.axhline(0.0, color="k", lw=0.5)
            ax.set_xticks(range(len(runs)), runs, rotation=45, ha="right", fontsize=8)
            ax.set_title(f"{season}, {group}", fontsize=10)
            ax.set_ylabel("late - early mean dq (cfs)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(fn, dpi=150)


def plot_corrected(table, fn):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(SEASONS), len(METHODS), figsize=(14, 8), squeeze=False, sharex=True)
    for i, season in enumerate(SEASONS):
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            for run, sub in table[(table.season == season) & (table.method == method)].groupby("run"):
                sub = sub.sort_values("year")
                ax.plot(sub["year"], sub["ndoi_corrected"] / 1e3, lw=2.0 if run == BASE else 0.9,
                        color="k" if run == BASE else None, label=run)
            ax.set_title(f"{season}, {method}", fontsize=10)
            ax.set_ylabel("corrected NDOI (kcfs)")
            ax.set_yscale("symlog", linthresh=10.0)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fn, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--years", type=int, nargs=2, default=(2005, 2024), metavar=("FIRST", "LAST"))
    p.add_argument("--split-year", type=int, default=2013)
    p.add_argument("--wy-types", default=str(EXAMPLE / "data" / "wy_types.csv"))
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    runs = find_runs()
    if (BASE, "ukf") not in runs and (BASE, "spline") not in runs:
        raise ValueError(f"no base outputs found in {EXAMPLE}")
    years = list(range(args.years[0], args.years[1] + 1))
    tables = []
    for (run, method), fn in runs.items():
        daily = pd.read_csv(fn, index_col=0, parse_dates=True)
        tables.append(season_means(daily, years).assign(run=run, method=method))
    table = pd.concat(tables, ignore_index=True)[["run", "method", "season", "year", "ndoi", "dq", "ndoi_corrected"]]
    table.to_csv(OUT / "summary_by_year.csv", index=False, float_format="%.5g")

    wy_types = pd.read_csv(args.wy_types, comment="#", index_col="wy")
    brk = era_break(table.dropna(subset=["dq"]), year_group(years, wy_types), args.split_year)
    spread = brk.groupby(["method", "season", "group"])[["break_dq", "break_ndoi_corrected"]].agg(["std", "min", "max"])
    spread.columns = ["_".join(c) for c in spread.columns]
    brk = brk.merge(spread.reset_index(), on=["method", "season", "group"])
    brk.to_csv(OUT / "summary_break.csv", index=False, float_format="%.5g")
    coh = coherence(table)
    coh.to_csv(OUT / "summary_coherence.csv", index=False, float_format="%.4g")

    pd.set_option("display.width", 200)
    print("\n2013 break: late minus early mean (cfs)")
    print(brk.drop(columns=[c for c in brk if c.endswith(("_min", "_max"))]).round(0).to_string(index=False))
    print("\nCoherence with the base run")
    print(coh.round(2).to_string(index=False))
    if not args.no_plots:
        plot_break(brk, OUT / "summary_break.png")
        plot_corrected(table, OUT / "summary_ndoi_corrected.png")
    print(f"\nwrote summary_*.csv/.png in {OUT}")


if __name__ == "__main__":
    main()
