"""Compare the baseline Gamma-GLM/deviance fit against a least-squares
'touch-up' of the same model.

The touch-up is a *local* minimization (scipy least_squares, TRF) of the plain
sum-of-squared EC residuals, seeded at the GLM outcome, over all model
parameters simultaneously. The stratification gating geometry (front spec) is
frozen so the refinement is well defined up to bounds-hugging.

We compare the two fits with three metrics that span different error
philosophies:
    - RMSE  : the touch-up (LS) criterion
    - MAE   : a neutral L1 norm matching neither fit
    - Gamma deviance : the baseline GLM criterion

Metrics are reported both on the fit window (in-sample) and on an out-of-sample
window that lies entirely after the fit period.
"""

import pandas as pd
import matplotlib.pyplot as plt

from ndo_chooser import get_ndo

from mrzecest.ec_boundary_fit import (
    fit_mrz_ecest,
    touchup_least_squares,
    glm_afilt_cov,
    lstsq_afilt_cov,
    tidal_filter_frequency_response,
    plot_tidal_filter_frequency_response,
    touchup_param_correlation,
    top_correlated_param_pairs,
    touchup_conditioning_check,
)
from mrzecest.ec_boundary import ec_est_yaml
from mrzecest.fitting_util import (
    build_model_from_fit,
    write_model_yaml,
    parse_config,
    compare_metrics,
)
import logging
import time

from mrzecest.logging_config import configure_logging


logger = logging.getLogger(__name__)

# Elevation must cover [eval_start - PAD, eval_end + PAD] for every call into
# build_common_features (see fit_mrz_ecest / touchup_least_squares, both of
# which pass pad=pd.Timedelta("9d")). Keep this in sync with that value.
PAD = pd.Timedelta("9d")


def _load_inputs():
    ndo_source = "dayflow"  # "dsm2" or "dayflow"
    ndo15 = get_ndo(ndo_source, "15min")

    elev = pd.read_csv(
        "./data/dms_mrz_elev_filled.csv",
        header=0,
        index_col=0,
        parse_dates=["datetime"],
    ).asfreq("15min")

    obs_ec = pd.read_csv(
        "./data/dms_mrz@upper_ec.csv",
        header=0,
        index_col=0,
        parse_dates=["datetime"],
        comment="#",
    )
    obs_ec15 = obs_ec.interpolate(limit=4)
    obs_ec15 = obs_ec15.clip(lower=201).resample("15min").asfreq("15min")

    valid_start = pd.Timestamp(2004, 1, 1)

    # Don't assume where the fit/OOS window sits inside the loaded range --
    # derive the usable end from what the three sources actually contain.
    # ndo/obs_ec15 must have real data through valid_end itself; elev must
    # additionally extend PAD beyond valid_end (or build_common_features's
    # padding check will fail for any window ending near valid_end).
    ndo_last = ndo15.last_valid_index()
    elev_last = elev.last_valid_index()
    obs_ec15_last = obs_ec15.last_valid_index()
    valid_end = min(ndo_last, elev_last - PAD, obs_ec15_last)
    logger.info(
        "_load_inputs: last valid ndo=%s elev=%s obs_ec15=%s -> valid_end=%s",
        ndo_last, elev_last, obs_ec15_last, valid_end,
    )

    ndo15 = ndo15.loc[valid_start:valid_end]
    elev = elev.loc[(valid_start - PAD) : (valid_end + PAD)]
    obs_ec = obs_ec.loc[valid_start:valid_end]
    obs_ec15 = obs_ec15.loc[valid_start:valid_end]
    return ndo15, elev, obs_ec, obs_ec15


def _metrics_table(name, obs, pred, so, sb):
    m = compare_metrics(obs, pred, so, sb)
    print(
        f"  {name:<10s}  RMSE={m['rmse']:>10.1f}  MAE={m['mae']:>10.1f}  "
        f"GammaDev={m['gamma_deviance']:>12.3f}  n={m['n']}"
    )
    return m


def main():
    configure_logging(package_name="mrzecest", level=logging.INFO)

    config = "fitting_config.yaml"
    cfg = parse_config(config)
    so_cfg = float(cfg["so"])
    sb_cfg = float(cfg["sb"])

    ndo15, elev, obs_ec, obs_ec15 = _load_inputs()
    print("Done with load")

    # --- baseline Gamma-GLM/deviance fit -------------------------------------
    t0 = time.perf_counter()
    x_res, coefs, pred_df, front_spec, glm_result = fit_mrz_ecest(
        config, elev=elev, ndo=ndo15, ec_obs=obs_ec15
    )
    glm_elapsed = time.perf_counter() - t0
    logger.info("GLM fit (fit_mrz_ecest) took %.3f s", glm_elapsed)
    model_glm = build_model_from_fit(config, x_res, coefs, front_spec=front_spec)
    write_model_yaml(model_glm, "model.yaml")
    print("Done with baseline fit -> model.yaml")

    # --- least-squares touch-up (local, seeded at GLM outcome) ---------------
    t0 = time.perf_counter()
    model_ls, ls_result = touchup_least_squares(
        config, model_glm, elev=elev, ndo=ndo15, ec_obs=obs_ec15
    )
    ls_elapsed = time.perf_counter() - t0
    logger.info("LS touch-up (touchup_least_squares) took %.3f s", ls_elapsed)
    write_model_yaml(model_ls, "model_ls.yaml")
    print(
        f"Done with LS touch-up -> model_ls.yaml (success={ls_result.success}, "
        f"cost={ls_result.cost:.6g})"
    )

    # --- afilt identifiability: GLM (naive IRLS) vs. LS (Gauss-Newton) -------
    # Both covariances are optimistic (unmodeled residual autocorrelation, and
    # in the LS case a purely local/asymptotic approximation), but comparing
    # them shows whether jointly re-fitting afilt with the other ~19
    # parameters (LS) widens or narrows the frequency-domain bands relative
    # to the conditional GLM fit.
    inner_spec = cfg.get("fit_run", {}).get("inner") or {}
    fix_b0 = bool((inner_spec.get("b0") or {}).get("fix", False))

    # --- full parameter correlation check (PEST Table 7-2 style) -------------
    # Flags any near-±1 collinear pairs in the LS touch-up's joint parameter
    # set (e.g. an so/b0-style redundancy) before trusting individual values.
    corr_df = touchup_param_correlation(ls_result, model_glm, fix_b0=fix_b0)
    top_pairs = top_correlated_param_pairs(corr_df, threshold=0.9)
    if top_pairs.empty:
        print("No |corr| >= 0.9 parameter pairs found in LS touch-up fit.")
    else:
        print("Highly correlated LS touch-up parameter pairs (|corr| >= 0.9):")
        print(top_pairs.to_string(index=False))

    # --- conditioning fix sanity check (no re-fit needed) ---------------------
    # Same ls_result.jac, compared with/without column equilibration before
    # the pinv, to see whether the Jacobi-preconditioning fix actually moved
    # the correlation numbers for this fit (vs. just being theoretically
    # cleaner but numerically immaterial here).
    cond_df = touchup_conditioning_check(ls_result, model_glm, fix_b0=fix_b0)
    print("\nConditioning fix check (top 5 by |corr_eq - corr_raw|):")
    print(cond_df.head(5).to_string(index=False))

    afilt_glm, cov_glm = glm_afilt_cov(glm_result, len(model_glm["afilt"]))
    freq_glm = tidal_filter_frequency_response(afilt_glm, cov_glm, model_glm["filter_setup"])

    afilt_ls, cov_ls = lstsq_afilt_cov(ls_result, model_glm, fix_b0=fix_b0)
    freq_ls = tidal_filter_frequency_response(afilt_ls, cov_ls, model_ls["filter_setup"])

    freq_axes = None
    freq_axes = plot_tidal_filter_frequency_response(freq_glm, axes=freq_axes, label="GLM")
    plot_tidal_filter_frequency_response(freq_ls, axes=freq_axes, label="LS touch-up")
    freq_axes[0].legend()
    freq_axes[0].set_title("afilt transfer function: GLM vs. LS touch-up")

    # --- evaluation windows --------------------------------------------------
    # In-sample = fit window; out-of-sample = strictly after the fit period.
    # Dayflow NDO covers 2000 .. 2024-10, so the holdout runs to 2024-09.
    fit_run = cfg["fit_run"]
    fit_start = pd.Timestamp(fit_run["start"])
    fit_end = pd.Timestamp(fit_run["end"])
    oos_start = pd.Timestamp("2018-06-01")
    oos_end = pd.Timestamp("2024-09-15")

    oos_start = pd.Timestamp("2004-06-05")
    oos_end = pd.Timestamp("2015-05-29")

    pad = pd.Timedelta("9d")

    def _eval(model_yaml, start, end):
        ndo_in = ndo15.loc[start:end]
        elev_in = elev.loc[start - pad : end + pad]
        return ec_est_yaml(ndo_in, elev_in, model_yaml)

    so = float(model_glm["so"])  # for deviance normalization (GLM so)

    windows = [
        ("IN-SAMPLE (fit)", fit_start, fit_end),
        ("OUT-OF-SAMPLE", oos_start, oos_end),
    ]

    results = {}
    for label, start, end in windows:
        print(f"\n{label}: {start.date()} .. {end.date()}")
        est_glm = _eval("model.yaml", start, end)
        est_ls = _eval("model_ls.yaml", start, end)
        obs_win = obs_ec.loc[start:end].squeeze()
        _metrics_table("GLM", obs_win, est_glm, so, sb_cfg)
        _metrics_table("LS", obs_win, est_ls, so, sb_cfg)
        results[label] = (obs_win, est_glm, est_ls)

    # --- plots ---------------------------------------------------------------
    fig, axes = plt.subplots(len(windows), 1, figsize=(12, 8), sharex=False)
    for ax, (label, start, end) in zip(axes, windows):
        obs_win, est_glm, est_ls = results[label]
        ax.plot(obs_win.index, obs_win.values, label="obs", color="0.3", lw=1.0)
        ax.plot(est_glm.index, est_glm.values, label="GLM", lw=1.0)
        ax.plot(est_ls.index, est_ls.values, label="LS touch-up", lw=1.0)
        ax.set_title(label)
        ax.set_ylabel("EC (uS/cm)")
        ax.legend(loc="upper right")
    fig.tight_layout()

    # Residual-vs-level scatter (out-of-sample) to expose the character shift.
    obs_win, est_glm, est_ls = results["OUT-OF-SAMPLE"]
    common = obs_win.dropna().index.intersection(est_glm.dropna().index)
    common = common.intersection(est_ls.dropna().index)
    o = obs_win.loc[common].to_numpy()
    fig2, ax2 = plt.subplots(1, figsize=(7, 6))
    ax2.scatter(o, (est_glm.loc[common].to_numpy() - o), s=3, alpha=0.3, label="GLM")
    ax2.scatter(o, (est_ls.loc[common].to_numpy() - o), s=3, alpha=0.3, label="LS")
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel("observed EC (uS/cm)")
    ax2.set_ylabel("residual pred - obs (uS/cm)")
    ax2.set_title("Residual vs level (out-of-sample)")
    ax2.legend()
    fig2.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
