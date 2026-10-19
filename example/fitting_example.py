from mrzecest.ec_boundary_fit import (
    fit_mrz_ecest,
    glm_afilt_cov,
    tidal_filter_frequency_response,
    plot_tidal_filter_frequency_response,
)
from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.fitting_util import build_model_from_fit, write_model_yaml

import argparse
from pathlib import Path
import matplotlib
from vtools import rhistinterp, hours
import pandas as pd
import matplotlib.pyplot as plt
from dms_datastore.read_ts import read_ts
from ndo_chooser import get_ndo, NDO_SOURCES
import numpy as np
import logging

from mrzecest.logging_config import configure_logging


def load_elev_ec():
    """Load Martinez elevation and observed EC (15min) used by the fitting examples."""
    elev = pd.read_csv(
        "./data/dms_mrz_elev_filled.csv",
        header=0,
        index_col=0,
        parse_dates=["datetime"],
    )
    elev = elev.asfreq("15min")
    obs_ec = pd.read_csv(
        "./data/dms_mrz@upper_ec.csv",
        header=0,
        index_col=0,
        parse_dates=["datetime"],
        comment="#",
    )
    obs_ec15 = obs_ec.resample("15min").interpolate(limit=4)
    obs_ec15 = obs_ec.interpolate(limit=4)
    obs_ec15 = obs_ec15.clip(lower=201).resample("15min").asfreq("15min")
    return elev, obs_ec, obs_ec15


def main():
    parser = argparse.ArgumentParser(description="Fit the Martinez EC model for one NDO source.")
    parser.add_argument("--ndo-source", default="ndoi_smcd", choices=NDO_SOURCES)
    parser.add_argument("--config", default="fitting_config.yaml")
    parser.add_argument("--show", action="store_true", help="show plots interactively (blocks)")
    parser.add_argument("--tag", default="", help="suffix for output names, e.g. 'wide' -> model_dayflow_wide.yaml")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")

    ndo_source = args.ndo_source
    config = args.config
    run_name = f"{ndo_source}_{args.tag}" if args.tag else ndo_source
    model_out = f"model_{run_name}.yaml"

    configure_logging(
        package_name="mrzecest",
        level=logging.INFO,
        logdir=Path("logs"),
        logfile_prefix=f"fit_{run_name}",
    )

    ndo15 = get_ndo(ndo_source, "15min")
    elev, obs_ec, obs_ec15 = load_elev_ec()

    ndo15_valid = ndo15.dropna(how="all")
    if ndo15_valid.empty:
        raise ValueError("ndo15 has no valid data to determine bounds.")

    # End of Dayflow; common to all sources so their fits see identical windows.
    valid_start = pd.Timestamp(2004, 1, 1)
    valid_end = pd.Timestamp(2025, 9, 20)
    ndo15 = ndo15.loc[valid_start:valid_end]
    elev = elev.loc[
        (valid_start - hours(96)) : valid_end + hours(99)
    ]  # extra buffer for filtering
    obs_ec = obs_ec.loc[valid_start:valid_end]
    obs_ec15 = obs_ec15.loc[valid_start:valid_end]

    print("Done with load")

    x_res, coefs, pred_df, front_spec, glm_result = fit_mrz_ecest(
        config, elev=elev, ndo=ndo15, ec_obs=obs_ec15
    )

    print("Done with fit")
    # Build the canonical model dict from the fit result and fitting config.
    # This keeps constants (so/sb) and filter setup single-sourced.
    model = build_model_from_fit(config, x_res, coefs, front_spec=front_spec)
    write_model_yaml(model, model_out)

    # Frequency-domain identifiability check on the fitted afilt taps (see
    # README "Lessons Learned" / Ateljevich 2001 Figs 11-5/11-6): the
    # individual lagged-tide coefficients are weakly identified on their own,
    # but the gain/phase transfer function is well-constrained near 1-2 c/d.
    afilt, afilt_cov = glm_afilt_cov(glm_result, len(model["afilt"]))
    freq_df = tidal_filter_frequency_response(afilt, afilt_cov, model["filter_setup"])
    freq_df.to_csv(f"freqresp_{run_name}.csv", float_format="%.6g")
    ax_gain, _ = plot_tidal_filter_frequency_response(freq_df, label=f"GLM ({ndo_source})")
    ax_gain.figure.savefig(f"freqresp_{run_name}.png", dpi=150)

    eval_start = pd.Timestamp("2006-01-05")
    eval_end = pd.Timestamp("2018-01-01")

    pad = pd.Timedelta("9d")  # documented example choice

    ndo_in = ndo15.loc[eval_start:eval_end]
    elev_in = elev.loc[eval_start - pad : eval_end + pad]

    mrzecest = ec_est_yaml(ndo_in, elev_in, model_out)

    ####
    obs_ec_plot = obs_ec.loc[eval_start:eval_end]

    fig, ax = plt.subplots(1)
    ax.plot(obs_ec_plot.index, obs_ec_plot.values)
    ax.plot(mrzecest.index, mrzecest.values)
    ax.legend(["obs", "est"])
    ax.set_title(f"NDO source: {ndo_source}")
    fig.savefig(f"fit_eval_{run_name}.png", dpi=150)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
