"""Spring-neap band of the EC residual at each station of a (multi-station) AFTERSYM model.

The 15-min residual (observed - model, uS/cm) is low-passed (40h), averaged daily and
band-passed by removing a centered 31-day mean; the same is done to log tidal energy.
Reports, for calibration-era Jun-Nov days, the band residual std per station and its
correlation with the energy anomaly at lags in days (positive lag: residual follows energy).
A model that captures the spring-neap response leaves small std and correlations.

Run from example/ with PYTHONPATH including ../src:
  python neap_band_diagnostic.py
  python neap_band_diagnostic.py --model model_ndoi_smcd_ssgam2_carqb_xfix.yaml
"""

import argparse

import numpy as np
import pandas as pd
from vtools import cosine_lanczos

from fit_ssgam_multi import read_station_ec
from fitting_example import load_elev_ec
from mrzecest.ssgam import ec_est_ssgam, read_ssgam_yaml, station_models
from ndo_chooser import get_ndo

PAD = pd.Timedelta("9D")


def band(s):
    d = cosine_lanczos(s, "40h").resample("D").mean()
    return d - d.rolling(31, center=True, min_periods=20).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="model_ndoi_smcd_ssgam2_carqb.yaml")
    p.add_argument("--station", default="carqb@upper", help="repository id of the second station")
    p.add_argument("--start", default="2015-05-05")
    p.add_argument("--end", default="2025-09-01")
    p.add_argument("--months", default="6-11", help="first-last month included")
    args = p.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    m0, m1 = (int(v) for v in args.months.split("-"))
    model = read_ssgam_yaml(args.model)
    s0 = start - pd.Timedelta("60D")
    ndo = get_ndo("ndoi_smcd", "15min").loc[s0:end]
    elev, _, mrz = load_elev_ec()
    obs = {model.get("reference_station", "mrz"): mrz.squeeze()}
    if model.get("stations"):
        obs[args.station.split("@")[0]] = read_station_ec(args.station, "screened")
    rows = {}
    for s, m in station_models(model).items():
        ec, comp = ec_est_ssgam(ndo, elev.loc[s0 - PAD:end + PAD], m, return_components=True)
        rows[s] = band((obs[s].reindex(ec.index) - ec).interpolate(limit=8))
    rows["e"] = band(np.log(comp["energy"]))
    d = pd.DataFrame(rows)
    d = d[(d.index >= start) & (d.index <= end) & d.index.month.isin(range(m0, m1 + 1))]
    names = [c for c in d.columns if c != "e"]
    print(f"{args.model}: band residual std (uS/cm):", d[names].std().round(0).to_dict())
    print("corr(band residual(t), log energy anomaly(t - lag)), lag in days:")
    tab = pd.DataFrame({lag: {s: d[s].corr(d["e"].shift(lag)) for s in names} for lag in range(-8, 13, 2)})
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
