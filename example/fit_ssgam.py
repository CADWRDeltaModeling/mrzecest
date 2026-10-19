"""Fit the ssgam tide model (monotone spline profile in normalized distance).

Seeds taps (km), beta_log10, area_coef and g0 from a DSG model (or warm-starts
from an ssgam model), fixes the intrusion-scale exponent b, and fits on the
config's calibration window.

Run from example/ with PYTHONPATH including ../src:
  python fit_ssgam.py --seed model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml --energy both
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mrzecest.fitting_util import parse_config, read_model_yaml
from mrzecest.logging_config import configure_logging
from mrzecest.ssgam import (eval_log_profile, is_ssgam_yaml, read_ssgam_yaml, rescale_exponent,
                            write_ssgam_yaml)
from mrzecest.ssgam_fit import fit_ssgam
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", default="model_ndoi_smcd_dsg.yaml", help="dsg or ssgam model YAML")
    p.add_argument("--config", default="fitting_config_pinned.yaml",
                   help="supplies fit_run start/end and beta_log10 bounds")
    p.add_argument("--ndo-source", default="ndoi_smcd")
    p.add_argument("--fit-start", default=None, help="first fitted day; default fit_run.start of --config")
    p.add_argument("--fit-end", default=None, help="last fitted day; default fit_run.end of --config")
    p.add_argument("--out", default=None, help="output model YAML; default model_<ndo source>_<tag>.yaml")
    p.add_argument("--x2-exponent", type=float, default=-0.19, help="fixed b in L = c (G/g_ref)**b")
    p.add_argument("--n-basis", type=int, default=7, help="number of cubic B-spline basis functions")
    p.add_argument("--x-station", type=float, default=54.0, help="Martinez distance from Golden Gate (km)")
    p.add_argument("--g-ref", type=float, default=1.0e4, help="reference flow (cfs) for L")
    p.add_argument("--sb", type=float, default=200.0, help="fresh end-member EC (uS/cm)")
    p.add_argument("--error-abs", type=float, default=0.0, help="absolute EC error (uS/cm); 0 and 0 = equal weights")
    p.add_argument("--error-rel", type=float, default=0.0, help="relative error on EC - sb")
    p.add_argument("--penalty", type=float, default=0.0, help="curvature penalty on spline coefficients")
    p.add_argument("--energy", choices=("none", "g", "xi", "both"), default="none",
                   help="tidal-energy exponents to fit: g = kappa (L uses G (E/E_ref)**-kappa), "
                        "xi = gamma (displacement x (E/E_ref)**-gamma)")
    p.add_argument("--energy-ref", type=float, default=None,
                   help="reference tidal energy (ft^2); default May-Oct median over the fit window")
    p.add_argument("--memory-gamma", type=float, default=None,
                   help="memory-law exponent of G: 1 = g-model, 0 = Monismith (2017) prismatic; "
                        "default the seed's (1 for a dsg seed)")
    p.add_argument("--tag", default=None, help="output suffix; default ssgam_b<|b|>_k<n_basis>")
    args = p.parse_args()

    suffix = {"none": "", "g": "_eg", "xi": "_exi", "both": "_energy"}[args.energy]
    if args.memory_gamma is not None and args.memory_gamma != 1.0:
        suffix += f"_mg{args.memory_gamma:g}"
    tag = args.tag or f"ssgam_b{abs(args.x2_exponent):g}_k{args.n_basis}" + suffix
    configure_logging(package_name="mrzecest", level=logging.INFO,
                      logdir=Path("logs"), logfile_prefix=f"fit_{args.ndo_source}_{tag}")
    cfg = parse_config(args.config)
    fit_run = cfg["fit_run"]
    beta_bounds = next(tuple(float(b) for b in q["bounds"]) for q in fit_run["outer_params"]
                       if q["key"] == "beta_log10")
    seed = read_ssgam_yaml(args.seed) if is_ssgam_yaml(args.seed) else read_model_yaml(args.seed)
    if seed["tide_model"] == "ssgam" and float(seed["x2_exponent"]) != args.x2_exponent:
        seed = rescale_exponent(seed, args.x2_exponent)
    error_model = None if args.error_abs == 0.0 and args.error_rel == 0.0 else (args.error_abs, args.error_rel)

    ndo = get_ndo(args.ndo_source, "15min")
    elev, _, obs_ec15 = load_elev_ec()
    valid_start, valid_end = pd.Timestamp(2004, 1, 1), pd.Timestamp(2025, 9, 20)
    ndo = ndo.loc[valid_start:valid_end]
    elev = elev.loc[valid_start - pd.Timedelta(hours=96):valid_end + pd.Timedelta(hours=99)]
    obs_ec15 = obs_ec15.loc[valid_start:valid_end]

    t0 = time.perf_counter()
    model, result = fit_ssgam(
        seed, ndo, elev, obs_ec15, start=args.fit_start or fit_run["start"], end=args.fit_end or fit_run["end"],
        x2_exponent=args.x2_exponent, n_basis=args.n_basis, x_station_km=args.x_station,
        g_ref=args.g_ref, sb=args.sb, beta_bounds=beta_bounds, error_model=error_model,
        curvature_penalty=args.penalty, fit_energy_g=args.energy in ("g", "both"),
        fit_energy_xi=args.energy in ("xi", "both"), energy_ref=args.energy_ref,
        memory_gamma=args.memory_gamma,
    )
    print(f"ssgam fit: success={result.success} cost={result.cost:.6g} nfev={result.nfev} "
          f"in {time.perf_counter() - t0:.0f} s")
    print(f"beta_log10={model['beta_log10']:.4f} (seed {seed['beta_log10']:.4f})  "
          f"c={model['x2_scale_km']:.3f} km  b={model['x2_exponent']:g}  area_coef={model['area_coef']:.3g}  "
          f"memory_gamma={model['memory_gamma']:g}")
    print(f"taps (km): {[round(a, 3) for a in model['afilt']]}  sum={sum(model['afilt']):.3f}")
    print(f"energy: E_ref={model['energy_ref']:.4g} ft^2  kappa (G in L)={model['energy_g_exponent']:+.3f}  "
          f"gamma (xi)={model['energy_xi_exponent']:+.3f}")
    r_k = np.unique(model["knots"])
    ec_k = model["sb"] + np.exp(eval_log_profile(r_k, model["knots"], model["coefs"]))
    print(f"knots r: {np.round(r_k, 3).tolist()}")
    print(f"F(r) at knots (uS/cm): {np.round(ec_k, 0).tolist()}")
    out = args.out or f"model_{args.ndo_source}_{tag}.yaml"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    write_ssgam_yaml(model, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
