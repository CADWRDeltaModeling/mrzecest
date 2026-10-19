"""Fit the DSG tide form (tide as displacement along a self-similar profile) by LS touch-up.

Seeds from an existing gate-form model (default: the pinned ndoi_smcd fit),
switches it to ``tide_model: dsg`` with fixed station distance and profile
exponent, converts the tidal taps from log-ratio units to km, and runs
``touchup_least_squares`` on the same config window. X2 is not used.

Run from example/ with PYTHONPATH including ../src:
  python fit_dsg_touchup.py
  python fit_dsg_touchup.py --x-station 56 --exponent 7 --tag dsg
"""

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from mrzecest.ec_boundary_fit import touchup_least_squares
from mrzecest.fitting_util import parse_config, read_model_yaml, write_model_yaml
from mrzecest.logging_config import configure_logging
from fitting_example import load_elev_ec
from ndo_chooser import get_ndo

PRINT_KEYS = ("beta_log10", "npow", "energy_coef", "so", "b0", "b1", "area_coef",
              "so_x2_scale_km", "so_x2_exponent")


def to_dsg(model, x_station_km, exponent, g_ref):
    """Gate-form model -> dsg seed; taps matched to first order at ``g_ref`` where W(g)~1.

    A model that is already dsg is returned unchanged.
    """
    if model["tide_model"] == "dsg":
        return dict(model)
    # gate tide term ~ z_gate; dsg ~ b1 g^npow * m * xi / X_M  =>  xi = z_gate * X_M / (m b1 g^npow)
    scale = x_station_km / (exponent * float(model["b1"]) * g_ref ** float(model["npow"]))
    out = dict(model)
    out.update(tide_model="dsg", x_station_km=float(x_station_km), profile_exponent=float(exponent),
               afilt=[float(a) * scale for a in model["afilt"]])
    return out


def configure_touchup(cfg, seed, args):
    """Apply the error model, npow upper bound and energy_coef hold to the in-memory config."""
    fit_run = cfg["fit_run"]
    if args.error_abs > 0.0 or args.error_rel > 0.0:
        fit_run["touchup_error_model"] = {"abs": args.error_abs, "rel": args.error_rel}
        fit_run["touchup_weight_power"] = 0.0
    for p in fit_run["outer_params"]:
        scale = float(p.get("scale", 1.0))
        if p["key"] == "npow":
            p["bounds"] = [float(p["bounds"][0]), args.npow_hi]
        elif p["key"] == "energy_coef" and not args.free_energy:
            v = float(seed["energy_coef"]) / scale
            p["x0"], p["bounds"] = v, [v, v]
    if args.so_fixed:
        fit_run["outer_params"].append({"key": "so", "x0": float(seed["so"]), "bounds": [float(seed["so"])] * 2})


def bound_hits(model, cfg):
    hits = []
    for p in cfg["fit_run"]["outer_params"]:
        scale = float(p.get("scale", 1.0))
        lo, hi = (float(b) * scale for b in p["bounds"])
        if hi > lo:
            tol = 0.005 * (hi - lo)
            v = model[p["key"]]
            if v - lo < tol or hi - v < tol:
                hits.append(f"{p['key']}={v:.4g} in [{lo:.4g}, {hi:.4g}]")
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", default="model_ndoi_smcd_pinned.yaml")
    p.add_argument("--config", default="fitting_config_pinned.yaml")
    p.add_argument("--ndo-source", default="ndoi_smcd")
    p.add_argument("--x-station", type=float, default=56.0, help="Martinez distance from Golden Gate (km)")
    p.add_argument("--exponent", type=float, default=7.0,
                   help="profile exponent m = -1/Phi2 (Hutton et al. 2016: Phi2 = -0.193 gives 5.18)")
    p.add_argument("--g-ref", type=float, default=30000.0, help="flow (cfs) at which seed taps are matched")
    p.add_argument("--tag", default="dsg")
    p.add_argument("--error-abs", type=float, default=50.0, help="touch-up absolute EC error (uS/cm)")
    p.add_argument("--error-rel", type=float, default=0.1,
                   help="touch-up relative error on EC-sb; --error-abs 0 --error-rel 0 keeps config weighting")
    p.add_argument("--npow-hi", type=float, default=1.2, help="upper bound for npow (DSG at a fixed station implies ~1)")
    p.add_argument("--free-energy", action="store_true", help="let the touch-up move energy_coef (default: hold at seed)")
    p.add_argument("--so-x2-scale", type=float, default=0.0,
                   help="seed X2 scale (km) for Hutton eq. 6 So(X2); 0 keeps so fixed")
    p.add_argument("--so-x2-exponent", type=float, default=3.0, help="seed exponent for Hutton eq. 6")
    p.add_argument("--so", type=float, default=None, help="seed ocean end-member so (uS/cm)")
    p.add_argument("--so-fixed", action="store_true", help="hold so at its seed value (see --so)")
    args = p.parse_args()

    configure_logging(package_name="mrzecest", level=logging.INFO,
                      logdir=Path("logs"), logfile_prefix=f"fit_{args.ndo_source}_{args.tag}")
    cfg = parse_config(args.config)
    seed = to_dsg(read_model_yaml(args.seed), args.x_station, args.exponent, args.g_ref)
    if args.so_x2_scale > 0.0:
        seed.update(so_x2_scale_km=args.so_x2_scale, so_x2_exponent=args.so_x2_exponent)
    if args.so is not None:
        seed["so"] = args.so
    configure_touchup(cfg, seed, args)
    print(f"seed taps (km): {[round(a, 3) for a in seed['afilt']]}  sum={sum(seed['afilt']):.3f}")

    ndo = get_ndo(args.ndo_source, "15min")
    elev, _, obs_ec15 = load_elev_ec()
    # Same input window as fitting_example.py; validate_inputs rejects NaNs anywhere in elev.
    valid_start, valid_end = pd.Timestamp(2004, 1, 1), pd.Timestamp(2025, 9, 20)
    ndo = ndo.loc[valid_start:valid_end]
    elev = elev.loc[valid_start - pd.Timedelta(hours=96):valid_end + pd.Timedelta(hours=99)]
    obs_ec15 = obs_ec15.loc[valid_start:valid_end]

    t0 = time.perf_counter()
    model_ls, result = touchup_least_squares(cfg, seed, elev=elev, ndo=ndo, ec_obs=obs_ec15)
    print(f"touch-up: success={result.success} cost={result.cost:.6g} nfev={result.nfev} "
          f"in {time.perf_counter() - t0:.0f} s")

    out = f"model_{args.ndo_source}_{args.tag}.yaml"
    write_model_yaml(model_ls, out)
    rows = {k: (seed.get(k, 0.0), model_ls.get(k, 0.0)) for k in PRINT_KEYS}
    print(pd.DataFrame(rows, index=["seed", "fit"]).T.to_string(float_format=lambda v: f"{v:.5g}"))
    print(f"taps (km): {[round(a, 3) for a in model_ls['afilt']]}  sum={sum(model_ls['afilt']):.3f}")
    print(f"on bounds: {bound_hits(model_ls, cfg) or 'none'}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
