"""Estimate area_coef from SCHISM-modeled flow at Martinez and Chipps Island.

Same analysis as ndo_area_coef_from_gauges.py, with the gauged sum replaced by
tidally filtered SCHISM flux at ben_bridge (Martinez), chipps1 (Chipps Island)
and the sum of the modeled gauge sections (srv, tsl, sjj, dsj). The observed
gauge sum over the same window is included as a reference.

Run from the example directory (ndo_chooser uses ./data paths).
"""

from pathlib import Path

import pandas as pd
from vtools import cosine_lanczos
from vtools.functions.unit_conversions import CMS2CFS
from schimpy.station import read_flux_out

from ndo_area_coef_from_gauges import FILTER, FREQ, d_elev_filt, daily_mean, fit_and_report, gauged_outflow

RUN_DIR = Path(r"Z:\schism\postpro\hindcast_2026\hcast_2014")
RUN_START = pd.Timestamp("2014-02-11")
SPINUP = pd.Timedelta("14d")
FLUX_SITES = {"martinez": ["ben_bridge"], "chipps": ["chipps1"], "schism_gauges": ["srv", "tsl", "sjj", "dsj"]}
# Martinez is seaward of Suisun Marsh, so it gets NDO net of Suisun Marsh channel depletions.
PAIRS = [
    ("martinez", "ndoi_smcd"),
    ("chipps", "dsm2"),
    ("chipps", "dayflow"),
    ("schism_gauges", "dsm2"),
    ("schism_gauges", "dayflow"),
    ("gauges", "dsm2"),
    ("gauges", "dayflow"),
]


def schism_subtidal_flows():
    """40h-filtered SCHISM flux (cfs) on a 15-min index; multi-site entries are summed."""
    flux = read_flux_out(str(RUN_DIR / "flux.out"), str(RUN_DIR / "fluxflag.prop"), reftime=RUN_START)
    out = {}
    for label, sites in FLUX_SITES.items():
        q = flux[sites].sum(axis=1).resample(FREQ).interpolate() * CMS2CFS
        print(f"{label:>13s}: {q.index[0]} .. {q.index[-1]}  mean={q.mean():9.0f} cfs")
        out[label] = cosine_lanczos(q, FILTER)
    return out


def main():
    flows = schism_subtidal_flows()
    start = RUN_START + SPINUP
    end = max(q.last_valid_index() for q in flows.values())
    flows["gauges"] = gauged_outflow()
    daily = {label: daily_mean(q).loc[start:end] for label, q in flows.items()}
    fit_and_report(daily, PAIRS, d_elev_filt(), tag="schism", min_wy_days=150)


if __name__ == "__main__":
    main()
