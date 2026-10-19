"""Micro-benchmark: isolate where a single outer_fit() call spends its time.

touchup_compare_example.py logged the GLM outer optimization taking
2038s / 315 calls = 6.47s per outer_fit call. Each outer_fit call does:
    - 2x gcalc() integration (base pass + stratification-corrected pass)
    - 2x _fit_glm_given_g() (first-pass g_base fit, final fit)
    - (at DEBUG level, but arguments are eagerly evaluated regardless of
      logging level) np.linalg.cond(X_clean) and result.summary()

This script loads the real data once, builds common features once, then
times each of those pieces in isolation (with a warm-up call first, so JIT
compilation cost for gcalc's numba kernel is not confused with its
steady-state per-call cost).
"""

import time
import logging

import numpy as np
import pandas as pd

from ndo_chooser import get_ndo

from mrzecest.ec_boundary import build_common_features, gcalc, ndo_mod
from mrzecest.ec_boundary_fit import _fit_glm_given_g
from mrzecest.fitting_util import parse_config
from mrzecest.logging_config import configure_logging

configure_logging(package_name="mrzecest", level=logging.WARNING)

PAD = pd.Timedelta("9d")


def _load_inputs():
    ndo_source = "dayflow"
    ndo15 = get_ndo(ndo_source, "15min")

    elev = pd.read_csv(
        "./data/dms_mrz_elev_filled.csv", header=0, index_col=0, parse_dates=["datetime"]
    ).asfreq("15min")

    obs_ec = pd.read_csv(
        "./data/dms_mrz@upper_ec.csv", header=0, index_col=0, parse_dates=["datetime"], comment="#"
    )
    obs_ec15 = obs_ec.interpolate(limit=4)
    obs_ec15 = obs_ec15.clip(lower=201).resample("15min").asfreq("15min")

    valid_start = pd.Timestamp(2004, 1, 1)
    ndo_last = ndo15.last_valid_index()
    elev_last = elev.last_valid_index()
    obs_ec15_last = obs_ec15.last_valid_index()
    valid_end = min(ndo_last, elev_last - PAD, obs_ec15_last)

    ndo15 = ndo15.loc[valid_start:valid_end]
    elev = elev.loc[(valid_start - PAD):(valid_end + PAD)]
    obs_ec = obs_ec.loc[valid_start:valid_end]
    obs_ec15 = obs_ec15.loc[valid_start:valid_end]
    return ndo15, elev, obs_ec, obs_ec15


def main():
    t0 = time.perf_counter()
    ndo15, elev, obs_ec, obs_ec15 = _load_inputs()
    print(f"load: {time.perf_counter() - t0:.3f}s")

    config = "fitting_config.yaml"
    cfg = parse_config(config)
    fit_run = cfg["fit_run"]
    start = pd.to_datetime(fit_run["start"])
    end = pd.to_datetime(fit_run["end"])

    t0 = time.perf_counter()
    ctx = build_common_features(
        ndo=ndo15, elev=elev, filter_setup=cfg["filter_setup"], pad=PAD, start=start, end=end
    )
    print(f"build_common_features: {time.perf_counter() - t0:.3f}s (n_rows={len(ctx['eval_index'])})")

    eval_index = ctx["eval_index"]
    solu_df = pd.concat(
        (
            obs_ec15.loc[eval_index],
            ctx["ndo"],
            ctx["elev_filt"],
            ctx["elev_tidal"],
            ctx["d_elev_filt"],
            ctx["energy"],
            ctx["Z"],
        ),
        axis=1,
    )
    solu_df.columns = [
        "ec_obs", "ndo", "elev_filt", "elev_tidal", "d_elev_filt", "energy",
    ] + list(ctx["Z"].columns)

    # Representative outer-parameter values (near the x0 in fitting_config.yaml)
    log10beta = 10.32
    npow = 0.62
    area_coef = -2.97e9
    energy_coef = 3.59
    g_thr_tide = 27000.0
    so = float(cfg["so"])
    sb = float(cfg["sb"])
    width_tide = max(1e-6, 0.6 * g_thr_tide)
    inner = fit_run.get("inner") or {}
    b0spec = inner.get("b0") or {}
    fix_b0 = bool(b0spec.get("fix", False))
    b0_value = float(b0spec.get("value", 0.0))
    weight_power = float(inner.get("weight_power", 0.0))

    ndomod_base = ndo_mod(solu_df["ndo"], solu_df["d_elev_filt"], area_coef, solu_df["energy"], energy_coef).squeeze()

    # --- gcalc: warm-up call (pays any numba JIT compile cost) then timed calls ---
    t0 = time.perf_counter()
    _ = gcalc(ndomod_base, log10beta=log10beta, g0=1000.0)
    print(f"gcalc warm-up call (incl. any JIT compile): {time.perf_counter() - t0:.3f}s")

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        g_base = gcalc(ndomod_base, log10beta=log10beta, g0=1000.0)
        times.append(time.perf_counter() - t0)
    print(f"gcalc steady-state calls: {[f'{t:.3f}' for t in times]}s (mean={np.mean(times):.3f}s)")

    # --- _fit_glm_given_g: warm-up + timed, plus isolate summary()/cond() cost ---
    t0 = time.perf_counter()
    result, X_clean, y_clean, preds, params = _fit_glm_given_g(
        g_base, solu_df, npow=npow, sb=sb, so=so,
        fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
        weight_power=weight_power,
    )
    print(f"_fit_glm_given_g warm-up call (includes mod.fit()): {time.perf_counter() - t0:.3f}s")
    fh = getattr(result, "fit_history", None)
    print(f"X_clean shape: {X_clean.shape}, columns: {list(X_clean.columns)}")
    print(f"IRLS fit_history: {fh}")
    print(f"converged: {getattr(result, 'converged', 'n/a')}  method: {result.method}")
    print(f"params (first 3): {result.params.to_numpy(dtype=float)[:3]}")

    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        result, X_clean, y_clean, preds, params = _fit_glm_given_g(
            g_base, solu_df, npow=npow, sb=sb, so=so,
            fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
            weight_power=weight_power,
        )
        times.append(time.perf_counter() - t0)
    print(f"_fit_glm_given_g steady-state calls: {[f'{t:.3f}' for t in times]}s (mean={np.mean(times):.3f}s)")

    t0 = time.perf_counter()
    cond = np.linalg.cond(X_clean)
    print(f"np.linalg.cond(X_clean) alone: {time.perf_counter() - t0:.3f}s (cond={cond:.3g})")

    t0 = time.perf_counter()
    summ = result.summary()
    print(f"result.summary() alone: {time.perf_counter() - t0:.3f}s")

    # --- warm-started calls: reuse the converged params as start_params ---
    warm_params = result.params.to_numpy(dtype=float)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        result_w, *_ = _fit_glm_given_g(
            g_base, solu_df, npow=npow, sb=sb, so=so,
            fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
            weight_power=weight_power, start_params=warm_params,
        )
        times.append(time.perf_counter() - t0)
    print(f"_fit_glm_given_g warm-started (same point) calls: {[f'{t:.3f}' for t in times]}s (mean={np.mean(times):.3f}s)")

    # --- warm-started calls at a NEARBY (perturbed) point, mimicking an outer
    # optimizer step that moved slightly -- the realistic case for the cache ---
    ndomod_base2 = ndo_mod(solu_df["ndo"], solu_df["d_elev_filt"], area_coef * 1.01, solu_df["energy"], energy_coef * 1.01).squeeze()
    g_base2 = gcalc(ndomod_base2, log10beta=log10beta * 1.001, g0=1000.0)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        result_w2, *_ = _fit_glm_given_g(
            g_base2, solu_df, npow=npow, sb=sb, so=so,
            fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
            weight_power=weight_power, start_params=warm_params,
        )
        times.append(time.perf_counter() - t0)
    print(f"_fit_glm_given_g warm-started (nearby point) calls: {[f'{t:.3f}' for t in times]}s (mean={np.mean(times):.3f}s)")

    # --- tolerance sweep: cold (no warm start) fits at various glm_tol, vs the
    # tight statsmodels default (1e-8), to see iteration count / time / how much
    # params & deviance actually shift relative to the fully-converged fit ---
    ref_params = result.params.to_numpy(dtype=float)
    ref_deviance = float(result.deviance)
    print(f"\nReference (glm_tol=1e-8, fully converged): deviance={ref_deviance:.6f}")
    for test_tol in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        t0 = time.perf_counter()
        result_t, *_ = _fit_glm_given_g(
            g_base, solu_df, npow=npow, sb=sb, so=so,
            fix_b0=fix_b0, b0_value=b0_value, g_thr_tide=g_thr_tide, width_tide=width_tide,
            weight_power=weight_power, glm_tol=test_tol,
        )
        elapsed = time.perf_counter() - t0
        n_iter = result_t.fit_history["iteration"]
        dev_t = float(result_t.deviance)
        params_t = result_t.params.to_numpy(dtype=float)
        max_rel_param_diff = float(np.max(np.abs((params_t - ref_params) / np.where(ref_params != 0, ref_params, 1.0))))
        print(
            f"glm_tol={test_tol:.0e}: {elapsed:.3f}s  n_iter={n_iter}  "
            f"deviance={dev_t:.6f} (rel_diff={abs(dev_t - ref_deviance) / ref_deviance:.3e})  "
            f"max_rel_param_diff={max_rel_param_diff:.3e}"
        )


if __name__ == "__main__":
    main()
