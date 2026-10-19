"""Profile the outer-fit objective over so and area_coef, other outer parameters held at fitted values.

The inner GLM (b1, afilt) is refit at every grid point. Outputs go to ./ndo_compare/.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mrzecest.ec_boundary_fit as ebf
from mrzecest.ec_boundary import build_common_features
from mrzecest.fitting_util import parse_config, read_model_yaml
from vtools import hours
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo, NDO_SOURCES

SO_GRID = np.arange(45000.0, 70001.0, 2500.0)
AREA_GRID = np.array([-4.5e9, -4.0e9, -3.5e9, -3.0e9, -2.5e9, -2.0e9, -1.5e9])


def build_solu_df(config, ndo, elev, ec_obs):
    """Same design frame fit_mrz_ecest builds internally."""
    fit_run = config["fit_run"]
    ctx = build_common_features(
        ndo=ndo, elev=elev, filter_setup=config["filter_setup"], pad=pd.Timedelta("9d"),
        start=pd.Timestamp(fit_run["start"]), end=pd.Timestamp(fit_run["end"]),
    )
    idx = ctx["eval_index"]
    df = pd.concat((ec_obs.loc[idx], ctx["ndo"], ctx["elev_filt"], ctx["elev_tidal"],
                    ctx["d_elev_filt"], ctx["energy"], ctx["Z"]), axis=1)
    df.columns = ["ec_obs", "ndo", "elev_filt", "elev_tidal", "d_elev_filt", "energy"] + list(ctx["Z"].columns)
    inner = fit_run.get("inner") or {}
    b0 = inner.get("b0") or {}
    df.attrs["fit_spec"] = {
        "so": float(config["so"]),
        "sb": float(config["sb"]),
        "outer_params": fit_run["outer_params"],
        "fix_b0": bool(b0.get("fix", False)),
        "b0_value": float(b0.get("value", 0.0)),
        "width_frac_tide": float(config.get("width_frac_tide", 0.6)),
        "weight_power": float(inner.get("weight_power", 0.0)),
        "ec_abs_floor": float(inner.get("ec_abs_floor", 0.0)),
    }
    return df


def profile(df, model, key, values):
    outer_params = df.attrs["fit_spec"]["outer_params"]
    sb = df.attrs["fit_spec"]["sb"]
    keys = [p["key"] for p in outer_params]
    scales = np.array([float(p.get("scale", 1.0)) for p in outer_params])
    base = np.array([float(model[k]) for k in keys]) / scales
    i, iso = keys.index(key), keys.index("so")
    values = np.unique(np.append(values, model[key]))
    rows = []
    for v in values:
        x = base.copy()
        x[i] = v / scales[i]
        so = x[iso] * scales[iso]
        try:
            _, params, ypred, _, res = ebf.outer_fit(x, df, return_coefs=True)
        except Exception as e:
            rows.append({key: v, "error": f"{type(e).__name__}: {e}"})
            continue
        r = ypred["data"] - ypred["fit"]
        rows.append({
            key: v,
            "deviance": float(res.deviance),
            "rmse_ec": (so - sb) * float(np.sqrt((r**2).mean())),
            "bias_ec": (so - sb) * float(r.mean()),
            "max_fit_ec": sb + (so - sb) * float(ypred["fit"].max()),
            "b1": 0.001 * float(params["gnpow"]),
            "fitted": bool(np.isclose(v, model[key])),
        })
        print(f"  {key}={v:.6g} deviance={rows[-1]['deviance']:.6g} rmse={rows[-1]['rmse_ec']:.0f}")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", nargs="+", default=list(NDO_SOURCES), choices=NDO_SOURCES)
    parser.add_argument("--config", default="fitting_config.yaml")
    parser.add_argument("--outdir", default="ndo_compare")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    config = parse_config(args.config)
    elev_all, _, obs_all = load_elev_ec()
    valid_start, valid_end = pd.Timestamp(2004, 1, 1), pd.Timestamp(2025, 9, 20)
    elev = elev_all.loc[valid_start - hours(96): valid_end + hours(99)]
    obs = obs_all.loc[valid_start:valid_end]

    results = {"so": [], "area_coef": []}
    for src in args.sources:
        fn = Path(f"model_{src}.yaml")
        if not fn.exists():
            print(f"(no {fn}; skipping)")
            continue
        model = read_model_yaml(fn)
        df = build_solu_df(config, get_ndo(src, "15min").loc[valid_start:valid_end], elev, obs)
        for key, grid in (("so", SO_GRID), ("area_coef", AREA_GRID)):
            ebf._warm_start["base"] = None
            ebf._warm_start["final"] = None
            print(f"{src}: profiling {key}")
            prof = profile(df, model, key, grid)
            prof.insert(0, "source", src)
            results[key].append(prof)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row, key in enumerate(("so", "area_coef")):
        if not results[key]:
            continue
        tab = pd.concat(results[key], ignore_index=True)
        tab.to_csv(outdir / f"profile_{key}.csv", index=False, float_format="%.6g")
        print(f"\nProfile over {key}:")
        with pd.option_context("display.float_format", "{:.6g}".format, "display.width", 140):
            print(tab.drop(columns=[c for c in ("error",) if c in tab and tab[c].isna().all()]))
        for src, g in tab.dropna(subset=["deviance"]).groupby("source"):
            axes[row, 0].plot(g[key], g["deviance"] - g["deviance"].min(), marker="o", label=src)
            axes[row, 1].plot(g[key], g["rmse_ec"], marker="o", label=src)
            fit = g[g["fitted"]]
            axes[row, 0].plot(fit[key], fit["deviance"] - g["deviance"].min(), "k*", ms=10)
        axes[row, 0].set_xlabel(key)
        axes[row, 0].set_ylabel("deviance - min")
        axes[row, 1].set_xlabel(key)
        axes[row, 1].set_ylabel("RMSE of fit (uS/cm)")
        axes[row, 0].legend()
    fig.tight_layout()
    fig.savefig(outdir / "profile_so_area.png", dpi=150)


if __name__ == "__main__":
    main()
