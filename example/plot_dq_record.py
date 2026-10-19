"""Two-decade plot of the AFTERSYM NDOI correction dq: UKF (with 95% band) and long spline.

Grey shading marks days where the UKF info (1 - posterior/prior variance) is below --info-min,
i.e. where dq is mostly prior. NDOI is shown underneath for context.

Run from example/ after run_ndoi_experiments.py:
  python plot_dq_record.py
  python plot_dq_record.py --ukf robustness/3_early_ukf_daily.csv --spline robustness/3_early_spline_daily.csv --out dq_record_early
"""

import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ukf", default="ndoi_exp_ukf_daily.csv")
    p.add_argument("--spline", default="ndoi_exp_spline_all_daily.csv")
    p.add_argument("--info", default="ndo_correction/ndoi_correction_ndoi_smcd_ndoi_exp.csv",
                   help="UKF output with the info column; '' to skip shading")
    p.add_argument("--info-min", type=float, default=0.3)
    p.add_argument("--break-date", default="2013-01-01")
    p.add_argument("--out", default="dq_record")
    args = p.parse_args()

    ukf = pd.read_csv(args.ukf, index_col=0, parse_dates=True)
    spl = pd.read_csv(args.spline, index_col=0, parse_dates=True)

    fig, (ax, axq) = plt.subplots(2, 1, figsize=(16, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    if args.info:
        info = pd.read_csv(args.info, index_col=0, parse_dates=True)["info"]
        low = (info < args.info_min).astype(float)
        ax.fill_between(low.index, 0, 1, where=low > 0, transform=ax.get_xaxis_transform(),
                        color="0.9", lw=0, label=f"UKF info < {args.info_min}")
    ax.fill_between(ukf.index, ukf["dq"] - 1.96 * ukf["dq_sd"], ukf["dq"] + 1.96 * ukf["dq_sd"],
                    color="C1", alpha=0.25, lw=0)
    ax.plot(ukf.index, ukf["dq"], color="C1", lw=0.7, label="UKF dq (95%)")
    ax.plot(spl.index, spl["dq"], color="C0", lw=0.9, label="long spline dq")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(pd.Timestamp(args.break_date), color="k", ls="--", lw=0.8)
    ax.set_ylim(-4000, 6000)
    ax.set_ylabel("dq (cfs)")
    ax.set_title("NDOI correction dq (AFTERSYM, DSM2+SMCD); positive = more outflow needed")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    axq.plot(ukf.index, ukf["ndoi"], color="0.4", lw=0.5)
    axq.set_yscale("log")
    axq.set_ylabel("NDOI (cfs)")
    axq.grid(alpha=0.3)
    axq.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    axq.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=130)
    print(f"wrote {args.out}.png")


if __name__ == "__main__":
    main()
