"""Fit a two-station (or multi-station) AFTERSYM model: Martinez plus other stations.

Starts from a single-station AFTERSYM model at Martinez, shares its flow chain,
intrusion length and profile, and fits per-station distance and stage taps (all
driven by the Martinez stage). Prints calibration and withheld skill per station
and, for Martinez, the seed model's skill on the same samples.

Run from example/ with PYTHONPATH including ../src:
  python fit_ssgam_multi.py
  python fit_ssgam_multi.py --fix-x --tag ssgam2_carqb_x45
  python fit_ssgam_multi.py --fix-x --x2-exponent -0.18   # b grid point, positions held
  python fit_ssgam_multi.py --fix-x --station carqb@upper=45 --station mal=75
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dms_datastore import read_ts_repo

from mrzecest.fitting_util import parse_config
from mrzecest.logging_config import configure_logging
from mrzecest.ssgam import (ec_est_ssgam, read_ssgam_yaml, rescale_exponent, station_models,
                            write_ssgam_yaml)
from mrzecest.ssgam_fit import fit_ssgam_multi
from dsg_evaluate import FIT, HELDOUT, PAD, SPINUP, calval_metrics
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

VALID = (pd.Timestamp(2004, 1, 1), pd.Timestamp(2025, 9, 20))


def read_station_ec(station_id, repo):
    """15-min EC from the repository, prepared like the Martinez record in load_elev_ec."""
    ts = read_ts_repo(station_id, "ec", repo=repo).squeeze()
    return ts.interpolate(limit=4).clip(lower=201).asfreq("15min")


def parse_station(spec, default_km):
    """``'id[@subloc][=km]'`` -> (repository id, short name, distance from Golden Gate in km)."""
    station_id, _, km = spec.partition("=")
    return station_id, station_id.split("@")[0], float(km) if km else default_km


def station_scale(obs, how, quantile):
    if how == "none":
        return None
    if how == "std":
        return {s: float(o.std()) for s, o in obs.items()}
    return {s: float(o.quantile(quantile)) for s, o in obs.items()}


def skill(obs, pred):
    rows = []
    for wname, (s, e) in {"calibration": FIT, "withheld": HELDOUT}.items():
        o = obs.loc[s:e]
        for res, (oo, pp) in {"15-min": (o, pred), "daily": (o.resample("D").mean(), pred.resample("D").mean())}.items():
            rows.append({"window": wname, "res": res, **calval_metrics(oo, pp)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", default="model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml",
                   help="single-station AFTERSYM model at Martinez")
    p.add_argument("--config", default="fitting_config_pinned.yaml",
                   help="supplies fit_run start/end and beta_log10 bounds")
    p.add_argument("--ndo-source", default="ndoi_smcd")
    p.add_argument("--station", action="append", default=None,
                   help="repeatable: repository id of another station, optionally '=km' for its prior "
                        "distance (default --x-prior); default carqb@upper")
    p.add_argument("--repo", default="screened")
    p.add_argument("--x-prior", type=float, default=45.0,
                   help="prior mean distance from Golden Gate (km) for stations given without '=km'")
    p.add_argument("--x-sd", type=float, default=2.0, help="prior std of the distances (km)")
    p.add_argument("--fix-x", action="store_true", help="hold the distances at their prior means")
    p.add_argument("--x2-exponent", type=float, default=None,
                   help="intrusion exponent b (held fixed); the seed is rescaled to it. Default: the seed's b")
    p.add_argument("--ocean-ec", type=float, default=53000.0, help="saline ceiling (uS/cm); 0 disables")
    p.add_argument("--weighting", choices=("high", "std", "none"), default="high",
                   help="per-station residual scale: high quantile of EC, std of EC, or equal")
    p.add_argument("--high-quantile", type=float, default=0.999)
    p.add_argument("--energy", choices=("none", "g", "xi", "both"), default="both",
                   help="tidal-energy exponents to refit (others held at the seed's values)")
    p.add_argument("--n-basis", type=int, default=7)
    p.add_argument("--tag", default=None, help="output suffix; default ssgam2_<stations>")
    p.add_argument("--out", default=None, help="output model YAML; default model_<ndo source>_<tag>.yaml")
    args = p.parse_args()

    others = [parse_station(s, args.x_prior) for s in (args.station or ["carqb@upper"])]
    names = [n for _, n, _ in others]
    if "mrz" in names or len(set(names)) != len(names):
        raise ValueError(f"station names must be distinct and not 'mrz', got {names}")
    tag = args.tag or ("ssgam2_" + "_".join(names) + ("_xfix" if args.fix_x else "")
                       + (f"_b{abs(args.x2_exponent):g}" if args.x2_exponent is not None else ""))
    configure_logging(package_name="mrzecest", level=logging.INFO,
                      logdir=Path("logs"), logfile_prefix=f"fit_{args.ndo_source}_{tag}")
    fit_run = parse_config(args.config)["fit_run"]
    beta_bounds = next(tuple(float(b) for b in q["bounds"]) for q in fit_run["outer_params"]
                       if q["key"] == "beta_log10")
    base_seed = read_ssgam_yaml(args.seed)
    seed = base_seed if args.x2_exponent is None else rescale_exponent(base_seed, args.x2_exponent)

    ndo = get_ndo(args.ndo_source, "15min")
    if isinstance(ndo.index, pd.PeriodIndex):
        ndo = ndo.to_timestamp()
    elev, _, mrz15 = load_elev_ec()
    obs = {"mrz": mrz15.squeeze().loc[VALID[0]:VALID[1]]}
    for station_id, name, _ in others:
        obs[name] = read_station_ec(station_id, args.repo).loc[VALID[0]:VALID[1]]
    for s, o in obs.items():
        print(f"{s}: {o.first_valid_index()} .. {o.last_valid_index()}, valid {o.notna().mean():.2f}")
    scale = station_scale(obs, args.weighting, args.high_quantile)
    print(f"station scale ({args.weighting}): {scale}")

    t0 = time.perf_counter()
    model, result = fit_ssgam_multi(
        seed, ndo.loc[VALID[0]:VALID[1]], elev.loc[VALID[0] - PAD:VALID[1] + PAD], obs,
        start=fit_run["start"], end=fit_run["end"], x_prior={n: (km, args.x_sd) for _, n, km in others},
        station_scale=scale, ocean_ec=args.ocean_ec or None, n_basis=args.n_basis,
        beta_bounds=beta_bounds, fit_x=not args.fix_x,
        fit_energy_g=args.energy in ("g", "both"), fit_energy_xi=args.energy in ("xi", "both"),
    )
    print(f"fit: success={result.success} nfev={result.nfev} in {time.perf_counter() - t0:.0f} s")
    xs = {s: m["x_station_km"] for s, m in station_models(model).items()}
    print(f"beta_log10={model['beta_log10']:.4f} (seed {seed['beta_log10']:.4f})  "
          f"c={model['x2_scale_km']:.3f} km (seed {seed['x2_scale_km']:.3f})  b={model['x2_exponent']:g}")
    print(f"kappa={model['energy_g_exponent']:+.3f} gamma={model['energy_xi_exponent']:+.3f}  x (km): {xs}")
    ta = np.asarray(model["afilt"])
    for name in names:
        tb = np.asarray(model["stations"][name]["afilt"])
        print(f"{name}: ln(x_mrz/x)/b = {np.log(xs['mrz'] / xs[name]) / model['x2_exponent']:.3f}  "
              f"tap ratio lambda = {float(ta @ tb / (ta @ ta)):.3f}")
    out = args.out or f"model_{args.ndo_source}_{tag}.yaml"
    write_ssgam_yaml(model, out)
    print(f"wrote {out}")

    s0 = max(ndo.first_valid_index(), HELDOUT[0] - SPINUP)
    e0 = min(ndo.last_valid_index(), elev.last_valid_index() - PAD, FIT[1])
    run = lambda m: ec_est_ssgam(ndo.loc[s0:e0], elev.loc[s0 - PAD:e0 + PAD], m).loc[HELDOUT[0]:]
    tabs = {f"{s} multi": skill(obs[s], run(m)) for s, m in station_models(model).items()}
    tabs["mrz seed"] = skill(obs["mrz"], run(base_seed))
    tab = pd.concat(tabs, names=["model"]).droplevel(1)
    tab.to_csv(f"{tag}_calval.csv", float_format="%.4g")
    pd.set_option("display.width", 200)
    print(tab.to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 10 else f"{v:.0f}"))


if __name__ == "__main__":
    main()
