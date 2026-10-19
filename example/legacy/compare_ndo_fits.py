"""Compare fits produced by ``fitting_example.py --ndo-source <src>`` across NDO sources.

Outputs (written to ./ndo_compare/):
  ndo_diff_monthly.csv    mean NDO difference vs. Dayflow by calendar month
  ndo_diff.png            daily NDO difference vs. Dayflow
  params.csv              fitted parameters side by side
  freqresp.png            tidal-filter gain/phase with confidence bands
  skill.csv               RMSE/MAE/bias for every (model, NDO input, window, resolution, subset)
  skill_wy.csv            15-min RMSE by water year for the matched (model == input) runs
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.ec_boundary_fit import plot_tidal_filter_frequency_response
from mrzecest.fitting_util import parse_config, read_model_yaml
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo, NDO_SOURCES

PAD = pd.Timedelta("9d")
# Lets g forget the fixed g0 initial condition before scoring starts.
SPINUP = pd.Timedelta("60d")
HIGH_EC = 10000.0


def _metrics(obs, pred):
    df = pd.concat([obs.rename("obs"), pred.rename("pred")], axis=1, join="inner").dropna()
    r = df["pred"] - df["obs"]
    return {
        "n": len(df),
        "rmse": float(np.sqrt((r**2).mean())),
        "mae": float(r.abs().mean()),
        "bias": float(r.mean()),
    }


def compare_inputs(ndos, outdir):
    daily = pd.DataFrame({s: n.resample("D").mean() for s, n in ndos.items()}).dropna()
    diff = daily.drop(columns="dayflow").sub(daily["dayflow"], axis=0)
    monthly = diff.groupby(diff.index.month).mean()
    monthly.index.name = "month"
    monthly.to_csv(outdir / "ndo_diff_monthly.csv", float_format="%.1f")
    print("\nMean NDO difference vs. Dayflow (cfs) by calendar month:")
    print(monthly.round(0))

    fig, ax = plt.subplots(figsize=(10, 4))
    for c in diff.columns:
        ax.plot(diff.index, diff[c], lw=0.6, label=f"{c} - dayflow")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("NDO difference (cfs)")
    ax.legend()
    fig.savefig(outdir / "ndo_diff.png", dpi=150)


def compare_params(models, outdir):
    rows = {}
    for src, fn in models.items():
        m = read_model_yaml(fn)
        row = {k: m[k] for k in ("beta_log10", "npow", "area_coef", "energy_coef", "so",
                                 "g_thr_tide", "width_frac_tide", "b0", "b1")}
        # Outflow at which mean EC excess over sb falls to 1/e; comparable across fits only with so, npow fixed.
        row["g_efold"] = (-1.0 / m["b1"]) ** (1.0 / m["npow"])
        row["front_gthr"] = m["front"]["gthr"]
        row.update({f"a{k}": a for k, a in enumerate(m["afilt"])})
        rows[src] = row
    params = pd.DataFrame(rows)
    params.to_csv(outdir / "params.csv", float_format="%.6g")
    print("\nFitted parameters:")
    with pd.option_context("display.float_format", "{:.5g}".format):
        print(params)


def compare_freqresp(sources, outdir, tag=""):
    axes = None
    for src in sources:
        fn = Path(f"freqresp_{src}_{tag}.csv" if tag else f"freqresp_{src}.csv")
        if not fn.exists():
            print(f"(no {fn}; skipping in frequency-response plot)")
            continue
        df = pd.read_csv(fn, index_col=0)
        axes = plot_tidal_filter_frequency_response(df, axes=axes, label=src)
    if axes is not None:
        axes[0].figure.savefig(outdir / "freqresp.png", dpi=150)


def compare_skill(models, ndos, elev, obs, windows, outdir):
    records = []
    wy_records = []
    for msrc, fn in models.items():
        for nsrc, ndo in ndos.items():
            for wname, (s, e) in windows.items():
                s0 = s - SPINUP
                est = ec_est_yaml(ndo.loc[s0:e], elev.loc[s0 - PAD:e + PAD], fn)
                est = est.squeeze().loc[s:e]
                o = obs.loc[s:e]
                pairs = {
                    "15min": (o, est),
                    "daily": (o.resample("D").mean(), est.resample("D").mean()),
                }
                for res, (oo, pp) in pairs.items():
                    for sub, mask in {"all": oo.notna(), "high_ec": oo > HIGH_EC}.items():
                        records.append({"model": msrc, "ndo": nsrc, "window": wname,
                                        "res": res, "subset": sub, **_metrics(oo[mask], pp)})
                if msrc == nsrc:
                    wy = o.index.year + (o.index.month >= 10)
                    for y, oy in o.groupby(wy):
                        wy_records.append({"model": msrc, "window": wname, "wy": y, **_metrics(oy, est)})
                print(f"done model={msrc} ndo={nsrc} window={wname}")

    skill = pd.DataFrame(records)
    skill.to_csv(outdir / "skill.csv", index=False, float_format="%.1f")
    wy = pd.DataFrame(wy_records).pivot(index=["window", "wy"], columns="model", values="rmse")
    wy.to_csv(outdir / "skill_wy.csv", float_format="%.1f")

    print("\nRMSE (uS/cm), all data; rows = model, cols = NDO input:")
    for (wname, res), g in skill[skill.subset == "all"].groupby(["window", "res"]):
        print(f"\n[{wname}, {res}]")
        print(g.pivot(index="model", columns="ndo", values="rmse").round(0))
    print("\n15-min RMSE by water year (matched input):")
    print(wy.round(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", nargs="+", default=list(NDO_SOURCES), choices=NDO_SOURCES)
    parser.add_argument("--config", default="fitting_config.yaml")
    parser.add_argument("--outdir", default="ndo_compare")
    parser.add_argument("--tag", default="", help="model variant suffix, e.g. 'wide' -> model_<src>_wide.yaml")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    suffix = f"_{args.tag}" if args.tag else ""
    models = {s: f"model_{s}{suffix}.yaml" for s in args.sources if Path(f"model_{s}{suffix}.yaml").exists()}
    missing = set(args.sources) - set(models)
    if missing:
        print(f"No fitted model for {sorted(missing)}; those are compared as inputs only.")

    ndos = {s: get_ndo(s, "15min") for s in args.sources}
    common_start = max(n.first_valid_index() for n in ndos.values())

    fit_run = parse_config(args.config)["fit_run"]
    fit_start, fit_end = pd.Timestamp(fit_run["start"]), pd.Timestamp(fit_run["end"])
    windows = {
        "heldout": (max(pd.Timestamp("2004-01-01"), common_start + SPINUP), fit_start - pd.Timedelta("1d")),
        "fit": (fit_start, fit_end),
    }
    print("Windows:", {k: (str(s.date()), str(e.date())) for k, (s, e) in windows.items()})
    elev, _, obs_ec15 = load_elev_ec()
    obs = obs_ec15.squeeze()

    if "dayflow" in ndos and len(ndos) > 1:
        compare_inputs(ndos, outdir)
    if models:
        compare_params(models, outdir)
        compare_freqresp(models, outdir, args.tag)
        compare_skill(models, ndos, elev, obs, windows, outdir)


if __name__ == "__main__":
    main()
