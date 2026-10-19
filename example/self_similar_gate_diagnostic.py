"""Self-similarity gate diagnostic for the smooth-profile tidal model.

With a self-similar centered profile F(r), r = (X0 - xi)/L and L = c G**b, a
single station sees S = H(G * (1 - xi/X0)**(-1/b)), H(G) = F(X0/L(G)), so

    dS/dxi ~ -(1/(b X0)) dH/dlog G.

Hence R = (tidal EC range / displacement range) / |dH/dlog G| should be the
same constant 1/(|b| X0) in every flow regime. Days are binned by log G; H is
the binned daily-mean EC. R is reported for observations and for the DSG
model output, which satisfies the relation by construction
(R = m / (npow * X_M)) and so checks the method itself.

The displacement proxy xi is either the model's z_sum (--xi model: km for
DSG, log-ratio units for the gate model) or the 40h high-passed stage
(--xi stage, ft, model independent). Only the *shape* of R across bins is a
test; its level depends on the proxy's gain. G always comes from --model.
For a gate (AFTER-G) model the model rows are not a method check: they show
the tidal sensitivity its W(g) implies relative to its own rating curve.

Writes <out>.png, <out>_obs.csv, <out>_model.csv.

Run from example/ with PYTHONPATH including ../src:
  python self_similar_gate_diagnostic.py
  python self_similar_gate_diagnostic.py --model model_ndoi_smcd_pinned.yaml --xi stage --out ssg_pinned
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vtools import cosine_lanczos

from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.fitting_util import read_model_yaml
from mrzecest.ssgam import is_ssgam_yaml, read_ssgam_yaml
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

SRC = "ndoi_smcd"
PAD = pd.Timedelta("9D")
SPINUP = pd.Timedelta("60D")
START = pd.Timestamp("2004-08-09")
END = pd.Timestamp("2025-09-01")
ROLL_N = 101  # one lunar day at 15 min
MIN_PERIODS = 90
N_BINS = 20
MIN_DAYS = 40
MIN_DAYS_TERCILE = 15


def tidal_day_stats(s):
    roll = s.rolling(ROLL_N, center=True, min_periods=MIN_PERIODS)
    return roll.mean(), roll.max() - roll.min()


def bin_index(logg, edges):
    return np.clip(np.digitize(logg, edges[1:-1]), 0, len(edges) - 2)


def gate_table(daily, sub, rng, edges, x0_km):
    d = daily[["logg", "xi_rng", sub, rng]].dropna()
    d = d.assign(bin=bin_index(d["logg"].to_numpy(), edges), sens=d[rng] / d["xi_rng"])
    g = d.groupby("bin")
    t = pd.DataFrame({
        "n": g.size(),
        "logg": g["logg"].median(),
        "H": g[sub].median(),
        "rng": g[rng].median(),
        "xi_rng": g["xi_rng"].median(),
        "sens": g["sens"].median(),
    })
    t = t[t["n"] >= MIN_DAYS].copy()
    t["dH_dlogg"] = np.gradient(t["H"].to_numpy(), t["logg"].to_numpy())
    t["R"] = t["sens"] / t["dH_dlogg"].abs()
    t["b_implied"] = -1.0 / (t["R"] * x0_km)
    return t


def tercile_R(daily, sub, rng, edges, table):
    d = daily[["logg", "xi_rng", "energy", sub, rng]].dropna()
    d = d.assign(bin=bin_index(d["logg"].to_numpy(), edges), sens=d[rng] / d["xi_rng"],
                 tercile=pd.qcut(d["energy"], 3, labels=["neap", "mid", "spring"]))
    out = {}
    for name, dt in d.groupby("tercile", observed=True):
        g = dt.groupby("bin")
        sens = g["sens"].median()[g.size() >= MIN_DAYS_TERCILE]
        sens = sens.reindex(table.index)
        out[name] = sens / table["dH_dlogg"].abs()
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description="Test tidal gate = rating-curve slope (self-similarity).")
    p.add_argument("--model", default=f"model_{SRC}_dsg_a300_r0.1.yaml")
    p.add_argument("--xi", choices=("model", "stage"), default="model",
                   help="displacement proxy: model z_sum or 40h high-passed stage")
    p.add_argument("--x0-km", type=float, default=56.0,
                   help="station distance for b_implied (DSG models use their own)")
    p.add_argument("--out", default="self_similar_gate")
    args = p.parse_args()

    if is_ssgam_yaml(args.model):
        spec = read_ssgam_yaml(args.model)
    else:
        spec = read_model_yaml(args.model)
    tide = spec["tide_model"]
    in_km = tide in ("dsg", "ssgam")
    x0_km = spec["x_station_km"] if in_km else args.x0_km
    r_analytic = None
    if args.xi == "model" and tide == "dsg":
        r_analytic = spec["profile_exponent"] / (spec["npow"] * x0_km)
    elif args.xi == "model" and tide == "ssgam":
        r_analytic = 1.0 / (abs(spec["x2_exponent"]) * x0_km)
    if args.xi == "stage":
        xi_units = "ft stage"
    else:
        xi_units = "km" if in_km else "gate z_sum units"

    ndo = get_ndo(SRC, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, obs15 = load_elev_ec()
    s0 = max(ndo.first_valid_index(), START - SPINUP)
    e0 = min(ndo.last_valid_index(), elev.last_valid_index() - PAD, END)
    ec_mod, comp = ec_est_yaml(ndo.loc[s0:e0], elev.loc[s0 - PAD:e0 + PAD], args.model,
                               return_components=True)
    ec_mod = ec_mod.squeeze().loc[START:]
    comp = comp.loc[START:]
    idx = comp.index

    el = elev.squeeze().loc[s0 - PAD:e0 + PAD]
    el_tidal = el - cosine_lanczos(el, "40h")
    energy = cosine_lanczos(el_tidal * el_tidal, "40h").reindex(idx)

    obs = obs15.squeeze().reindex(idx)
    obs_sub, obs_rng = tidal_day_stats(obs)
    mod_sub, mod_rng = tidal_day_stats(ec_mod)
    xi = comp["z_sum"] if args.xi == "model" else el_tidal.reindex(idx)
    _, xi_rng = tidal_day_stats(xi)

    daily = pd.DataFrame({
        "obs_sub": obs_sub, "obs_rng": obs_rng,
        "mod_sub": mod_sub, "mod_rng": mod_rng,
        "xi_rng": xi_rng, "logg": np.log(comp["g"]), "energy": energy,
    }).resample("D").median()
    daily = daily.dropna(subset=["logg", "xi_rng", "energy"])

    edges = np.quantile(daily["logg"], np.linspace(0.0, 1.0, N_BINS + 1))
    t_obs = gate_table(daily, "obs_sub", "obs_rng", edges, x0_km)
    t_mod = gate_table(daily, "mod_sub", "mod_rng", edges, x0_km)
    terc = tercile_R(daily, "obs_sub", "obs_rng", edges, t_obs)

    fmt = lambda x: f"{x:10.4g}"
    print(f"model={args.model} ({tide})  xi={args.xi} [{xi_units}]  X0={x0_km:g} km")
    if r_analytic is not None:
        print(f"analytic {tide} R = {r_analytic:.4g} /km")
    print(f"\nOBSERVED (H = daily mean EC; sens = EC range / xi range, uS/cm per {xi_units};"
          f" R per {xi_units}; b_implied only meaningful for xi in km)")
    print(t_obs.to_string(float_format=fmt))
    print("\nOBSERVED R by tidal-energy tercile (same bins, all-days slope)")
    print(pd.concat([t_obs[["H"]], terc], axis=1).to_string(float_format=fmt))
    if r_analytic is not None:
        print(f"\n{tide.upper()} MODEL OUTPUT (method check: R should be ~flat near the analytic value)")
    else:
        print(f"\nMODEL OUTPUT ({tide}, xi={args.xi}): model R shape vs observed")
    print(t_mod.to_string(float_format=fmt))
    t_obs.to_csv(f"{args.out}_obs.csv")
    t_mod.to_csv(f"{args.out}_model.csv")

    r_med = float(t_obs["R"].median())
    slope_day = np.interp(daily["logg"], t_obs["logg"], t_obs["dH_dlogg"].abs())
    pred_rng = r_med * daily["xi_rng"] * slope_day

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a = ax[0, 0]
    a.semilogx(np.exp(t_obs["logg"]), t_obs["H"], "o-", color="0.2", label="observed")
    a.semilogx(np.exp(t_mod["logg"]), t_mod["H"], "s-", color="C1", label="model")
    a.set_xlabel("G (cfs)")
    a.set_ylabel("daily mean EC (uS/cm)")
    a.set_title("Rating curve H(G), binned medians")
    a.legend()

    a = ax[0, 1]
    a.plot(t_obs["H"], t_obs["dH_dlogg"].abs(), "o-", color="0.2", label="obs |dH/dlogG|")
    a.plot(t_obs["H"], t_obs["sens"] / r_med, "o--", color="0.6",
           label=f"obs (range/xi range) / {r_med:.3g}")
    a.plot(t_mod["H"], t_mod["dH_dlogg"].abs(), "s-", color="C1", label="model |dH/dlogG|")
    a.plot(t_mod["H"], t_mod["sens"] / r_med, "s--", color="C1", alpha=0.5,
           label="model (range/xi range), same scale")
    a.set_xlabel("daily mean EC (uS/cm)")
    a.set_ylabel("uS/cm per unit log G")
    a.set_title("Tidal sensitivity vs rating-curve slope (should overlay)")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(t_obs["H"], t_obs["R"], "o-", color="0.2", lw=2, label="observed, all days")
    for name, c in zip(terc.columns, ("C0", "C2", "C3")):
        a.plot(t_obs["H"], terc[name], ".-", color=c, alpha=0.7, label=f"observed, {name}")
    a.plot(t_mod["H"], t_mod["R"], "s-", color="C1", label=f"model ({tide})")
    if r_analytic is not None:
        a.axhline(r_analytic, color="C1", ls=":", label=f"analytic {tide}")
    a.set_xlabel("daily mean EC (uS/cm)")
    a.set_ylabel(f"R (per {xi_units})")
    a.set_title("R = sens / |dH/dlogG|: self-similarity predicts flat")
    a.legend(fontsize=8)

    a = ax[1, 1]
    ok = daily["obs_rng"].notna()
    sc = a.scatter(pred_rng[ok], daily.loc[ok, "obs_rng"], c=daily.loc[ok, "obs_sub"], s=5,
                   cmap="viridis")
    lim = float(np.nanmax([pred_rng[ok].max(), daily.loc[ok, "obs_rng"].max()]))
    a.plot([0, lim], [0, lim], "k--", lw=0.8)
    a.set_xlabel("self-similar predicted daily EC range (uS/cm)")
    a.set_ylabel("observed daily EC range (uS/cm)")
    a.set_title(f"Daily range, one gain R = {r_med:.3g} per {xi_units}")
    fig.colorbar(sc, ax=a, label="observed daily mean EC")

    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=110)
    print(f"\nsaved {args.out}.png, {args.out}_obs.csv, {args.out}_model.csv")


if __name__ == "__main__":
    main()
