"""Annual overlay of the NDOI correction dq, one line per calendar year, by year-type group.

Rows C/D/BN and W/AN (Sacramento type of the water year with the same number, as in
robustness/summarize_perturbations.py); columns early (< --split-year) and late era. Each year
gets a shuffled qualitative color. Feb 29 is dropped so every year runs on a 365-day axis.

Run from example/:
  python plot_dq_annual.py
  python plot_dq_annual.py --daily ndoi_exp_spline_all_daily.csv --out dq_annual_spline
  python plot_dq_annual.py --start 04-01 --ylim -2500 5000 --out dq_annual_apr
  python plot_dq_annual.py --ylim-dry -2500 2500 --ylim-wet -2500 5000
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = {"C/D/BN": ("C", "D", "BN"), "W/AN": ("W", "AN")}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--daily", default="ndoi_exp_ukf_daily.csv")
    p.add_argument("--wy-types", default="data/wy_types.csv")
    p.add_argument("--years", type=int, nargs=2, default=(2005, 2024), metavar=("FIRST", "LAST"))
    p.add_argument("--split-year", type=int, default=2013)
    p.add_argument("--start", default="01-01", help="first calendar day shown, MM-DD")
    p.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="y limits for both rows unless overridden by --ylim-dry/--ylim-wet")
    p.add_argument("--ylim-dry", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="y limits for the C/D/BN row")
    p.add_argument("--ylim-wet", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="y limits for the W/AN row")
    p.add_argument("--seed", type=int, default=1, help="color shuffle seed")
    p.add_argument("--out", default="dq_annual")
    args = p.parse_args()

    dq = pd.read_csv(args.daily, index_col=0, parse_dates=True)["dq"]
    dq = dq[~((dq.index.month == 2) & (dq.index.day == 29))]
    sac_type = pd.read_csv(args.wy_types, comment="#", index_col="wy")["sac_type"]
    years = range(args.years[0], args.years[1] + 1)
    t0 = pd.Timestamp("2001-01-01")  # non-leap reference year for the x axis
    x_start = pd.Timestamp(f"2001-{args.start}")

    rng = np.random.default_rng(args.seed)
    ylims = {"C/D/BN": args.ylim_dry or args.ylim, "W/AN": args.ylim_wet or args.ylim}
    fig, axes = plt.subplots(len(GROUPS), 2, figsize=(16, 8), sharex=True, sharey="row")
    for row, (group, types) in zip(axes, GROUPS.items()):
        gy = [y for y in years if sac_type.loc[y] in types]
        eras = ((f"early < {args.split_year}", [y for y in gy if y < args.split_year]),
                (f"late >= {args.split_year}", [y for y in gy if y >= args.split_year]))
        for ax, (era, ys) in zip(row, eras):
            palette = plt.cm.tab10 if len(ys) <= 10 else plt.cm.tab20
            colors = [palette(i) for i in rng.permutation(palette.N)[:len(ys)]]
            for y, color in zip(ys, colors):
                s = dq[dq.index.year == y]
                doy = s.index.dayofyear - 1 - ((s.index.month > 2) & s.index.is_leap_year)
                x = t0 + pd.to_timedelta(np.asarray(doy), unit="D")
                keep = x >= x_start
                x, s = x[keep], s[keep]
                ax.plot(x, s.values, color=color, lw=1.2, label=f"{y} ({sac_type.loc[y]})")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{group}, {era}")
            ax.grid(alpha=0.3)
            if ylims[group]:
                ax.set_ylim(*ylims[group])
            ax.legend(loc="upper right", fontsize=7, ncol=2)
        row[0].set_ylabel("dq (cfs)")
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    fig.suptitle(f"NDOI correction dq by calendar day ({args.daily}); positive = more outflow needed")
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=130)
    print(f"wrote {args.out}.png")


if __name__ == "__main__":
    main()
