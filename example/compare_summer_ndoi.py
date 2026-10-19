"""Compare seasonal NDOI corrections from infer_summer_ndoi.py, infer_ndoi_spline.py
and ndo_correction_example.py (UKF) runs.

Typical uses: the same fixed model driven by different NDOI variants (if the
inferred corrections are consistent, the corrected NDOIs should agree even
where the raw variants differ), or different correction methods on one variant.

Reads <prefix>_years.csv and <prefix>_daily.csv for each prefix, prints the
per-year corrections and fit changes side by side, and plots per year the
corrections and each variant's raw (dashed) and corrected (solid) NDOI.

Run from example/ after infer_summer_ndoi.py has been run for each variant:
  python compare_summer_ndoi.py summer_ndoi_smcd_with_ndoi_smcd_pinned summer_dayflow_with_ndoi_smcd_pinned
"""

import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["A", "A_sd", "ndoi_mean", "dq_mean", "dq_sd_mean", "ndoi_corr_mean", "dq_pct", "dq_peak",
        "ec_rmse_before", "ec_rmse_after", "range_rmse_before", "range_rmse_after"]
SOURCE_LABELS = {"ndoi_smcd": "DSM2+SMCD", "dayflow": "Dayflow", "dsm2": "DSM2 (no SMCD)"}
METHOD_LABELS = {"summer_": "shared shape", "ndoi_spline_": "spline", "ukf_": "UKF"}


def short_label(prefix):
    """'<method>_<source>_with_<model>' -> '<method> | <source label> | <model>'."""
    if "_with_" not in prefix:
        return prefix
    left, model = prefix.split("_with_", 1)
    src = next((s for s in SOURCE_LABELS if left.endswith(s)), left)
    method = next((v for k, v in METHOD_LABELS.items() if left.startswith(k)), "")
    label = f"{SOURCE_LABELS.get(src, src)} | {model}"
    return f"{method} | {label}" if method else label


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("prefixes", nargs="+")
    p.add_argument("--out", default="summer_compare")
    p.add_argument("--shade", nargs=2, default=["05-01", "10-31"], metavar=("MM-DD", "MM-DD"),
                   help="optimization window to shade")
    args = p.parse_args()

    years = {k: pd.read_csv(f"{k}_years.csv", index_col="year") for k in args.prefixes}
    for v in years.values():
        v["ndoi_corr_mean"] = v["ndoi_mean"] + v["dq_mean"]
    cols = [c for c in COLS if all(c in v for v in years.values())]
    daily = {k: pd.read_csv(f"{k}_daily.csv", index_col=0, parse_dates=True) for k in args.prefixes}

    tab = pd.concat({k: v[cols] for k, v in years.items()}, axis=1).swaplevel(axis=1)
    tab = tab.reindex(columns=cols, level=0)
    pd.set_option("display.width", 250)
    print(tab.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"))
    tab.to_csv(f"{args.out}.csv", float_format="%.5g")

    yrs = sorted(set.intersection(*(set(v.index) for v in years.values())))
    fig, axes = plt.subplots(len(yrs), 2, figsize=(15, 2.6 * len(yrs)), squeeze=False)
    for i, y in enumerate(yrs):
        s, e = pd.Timestamp(f"{y}-03-15"), pd.Timestamp(f"{y}-12-15")
        ax, axn = axes[i, 0], axes[i, 1]
        for j, k in enumerate(args.prefixes):
            d = daily[k].loc[s:e]
            ax.plot(d["dq"], color=f"C{j}", lw=1.0, label=short_label(k))
            axn.plot(d["ndoi"] / 1e3, color=f"C{j}", lw=0.8, ls="--")
            axn.plot(d["ndoi_corrected"] / 1e3, color=f"C{j}", lw=1.0, label=short_label(k))
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_ylabel(f"{y} dq (cfs)")
        axn.set_ylabel("kcfs")
        for a in (ax, axn):
            a.axvspan(pd.Timestamp(f"{y}-{args.shade[0]}"), pd.Timestamp(f"{y}-{args.shade[1]}"), color="0.95")
            a.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7)
    axes[0, 0].set_title("Inferred correction dq")
    axes[0, 1].set_title("NDOI raw (dashed) and corrected (solid)")
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=110)

    fig, axes = plt.subplots(len(yrs), 1, figsize=(15, 2.8 * len(yrs)), squeeze=False)
    for i, y in enumerate(yrs):
        s, e = pd.Timestamp(f"{y}-03-15"), pd.Timestamp(f"{y}-12-15")
        ax = axes[i, 0]
        ax.plot(daily[args.prefixes[0]]["ec_obs"].loc[s:e], color="k", lw=1.2, label="observed")
        for j, k in enumerate(args.prefixes):
            d = daily[k].loc[s:e]
            ax.plot(d["ec_before"], color=f"C{j}", lw=0.8, ls="--")
            ax.plot(d["ec_after"], color=f"C{j}", lw=1.0, label=short_label(k))
        ax.axvspan(pd.Timestamp(f"{y}-{args.shade[0]}"), pd.Timestamp(f"{y}-{args.shade[1]}"), color="0.95")
        ax.set_ylabel(f"{y} daily EC (uS/cm)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[0, 0].set_title("Daily-mean Martinez EC: observed (black), uncorrected (dashed), corrected (solid); "
                         "fit window shaded")
    fig.tight_layout()
    fig.savefig(f"{args.out}_ec.png", dpi=110)
    print(f"wrote {args.out}.csv, {args.out}.png, {args.out}_ec.png")


if __name__ == "__main__":
    main()
