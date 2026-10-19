"""Tests for the UKF/URTS EC smoother layer (mrzecest.ec_filter).

Self-contained: synthetic ndo/elev drivers + the fitted example/model.yaml.
Covers (1) equivalence with the deterministic operator, (2) gaps do not blow up
under a perfect model, and (3) the smart-persistence win over the deterministic
estimate when a slow bias is present.
"""

import os

import numpy as np
import pandas as pd
import pytest

from mrzecest.ec_filter import (
    FilterConfig,
    compute_drivers,
    run_smoother,
    make_gap_mask,
    gap_metrics,
    held_out_loglik,
    _obs_log_ratio,
    _ec_from_y,
    _g_step,
)

MODEL_YAML = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "example",
    "model.yaml",
)


def _synthetic_drivers(freq="1h", months=3):
    """Salt-season-like synthetic ndo (low outflow) + tidal elevation."""
    start = pd.Timestamp("2010-08-01")
    end = start + pd.DateOffset(months=months)
    pad = pd.Timedelta("9d")

    idx_ndo = pd.date_range(start, end, freq=freq)
    idx_elev = pd.date_range(start - pad, end + pad, freq=freq)

    def _hours(idx):
        return (idx - idx[0]).total_seconds().to_numpy() / 3600.0

    th = _hours(idx_elev)
    tidal = (
        2.0 * np.sin(2 * np.pi * th / 12.42)
        + 1.0 * np.sin(2 * np.pi * th / 24.0)
        + 0.4 * np.sin(2 * np.pi * th / (14 * 24.0))  # spring/neap
    )
    subtidal = 0.5 * np.sin(2 * np.pi * th / (30 * 24.0))
    elev = pd.Series(subtidal + tidal, index=idx_elev, name="elev")

    tn = _hours(idx_ndo)
    ndo = pd.Series(
        9000.0 + 5000.0 * np.sin(2 * np.pi * tn / (45 * 24.0)),
        index=idx_ndo,
        name="ndo",
    )
    return ndo, elev, start, end


@pytest.fixture(scope="module")
def drivers_params():
    ndo, elev, start, end = _synthetic_drivers()
    drivers, params = compute_drivers(ndo, elev, MODEL_YAML)
    return ndo, elev, drivers, params


def test_no_obs_reproduces_deterministic(drivers_params):
    """With no observations, tiny P0 and zero g-process noise, the smoother must
    collapse onto the deterministic operator (validates drivers + dynamics + the
    observation reconstruction all match ec_est)."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    ec_obs = pd.Series(np.nan, index=idx)  # nothing to assimilate

    cfg = FilterConfig(
        q_logg_per_day=0.0,
        sigma_b=1e-8,
        init_logg_std=1e-4,
        init_b_std=1e-8,
        r_std=0.05,
    )
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    # ec_det[0] is NaN by construction (kernel leaves first sample undefined).
    m = np.isfinite(res["ec_det"].to_numpy())
    np.testing.assert_allclose(
        res["ec_smooth"].to_numpy()[m], res["ec_det"].to_numpy()[m], rtol=2e-3
    )
    # g dynamics reproduce the deterministic g-model trajectory (index 0 may
    # differ slightly since the filter's initial state can be nudged by an
    # observation update at k=0; compare from the first integrated step).
    np.testing.assert_allclose(
        res["g_smooth"].to_numpy()[1:], drivers["g_det"].to_numpy()[1:], rtol=2e-3
    )
    # Bias state never moves without observations.
    assert np.nanmax(np.abs(res["b_smooth"].to_numpy())) < 1e-6


def test_perfect_obs_gap_does_not_blow_up(drivers_params):
    """Assimilating the deterministic EC itself (perfect model). Even across a
    multi-day gap the smoother stays on the deterministic solution."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    truth = drivers["ec_det"]

    held = make_gap_mask(idx, gaps=[("3D", 1)], seed=1)
    ec_obs = truth.copy()
    ec_obs[held.to_numpy()] = np.nan

    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=FilterConfig(r_std=0.02))

    stats = gap_metrics(res, truth, held)
    assert stats["n"] > 0
    # Deterministic fallback in the gap keeps relative error small.
    assert stats["rmse_log"] < 0.05


def test_smart_persistence_beats_deterministic(drivers_params):
    """Introduce a slow log-space bias absent from the deterministic model. The
    smoother should learn it (via b_y) and impute held-out gaps better than the
    deterministic estimate."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    g_det = drivers["g_det"].to_numpy()

    # Synthetic truth = deterministic kernel + slow bias b(t) (unknown to model).
    z = drivers["z_sum"].to_numpy()
    y0 = _obs_log_ratio(g_det, z, params)
    tdays = (idx - idx[0]).total_seconds().to_numpy() / 86400.0
    bias = 0.30 * np.sin(2 * np.pi * tdays / 40.0)
    truth = pd.Series(_ec_from_y(y0 + bias, params), index=idx)

    held = make_gap_mask(idx, gaps=[("12h", 4), ("2D", 3), ("10D", 1)], seed=7)
    ec_obs = truth.copy()
    ec_obs[held.to_numpy()] = np.nan

    cfg = FilterConfig(q_logg_per_day=0.0, tau_b_days=5.0, sigma_b=0.4, r_std=0.02)
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    stats = gap_metrics(res, truth, held)
    assert stats["n"] > 0
    assert stats["rmse"] < stats["rmse_det"]


# --------------------------------------------------------------------------- #
# Phase 1b: flow bias b_q (bias_mode="flow")
# --------------------------------------------------------------------------- #
def test_flow_mode_reproduces_deterministic(drivers_params):
    """Flow mode with no observations and no flow-bias variance must collapse
    onto the deterministic operator (b_q pinned at 0 => forcing unchanged)."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    ec_obs = pd.Series(np.nan, index=idx)

    cfg = FilterConfig(
        bias_mode="flow",
        q_logg_per_day=0.0,
        sigma_b=1e-6,
        init_logg_std=1e-4,
        init_b_std=1e-3,
    )
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    m = np.isfinite(res["ec_det"].to_numpy())
    np.testing.assert_allclose(
        res["ec_smooth"].to_numpy()[m], res["ec_det"].to_numpy()[m], rtol=3e-3
    )
    assert np.nanmax(np.abs(res["b_smooth"].to_numpy())) < 1e-2


def test_flow_mode_recovers_injected_ndo_bias(drivers_params):
    """Generate truth from g driven by a KNOWN slow flow offset b_q(t). Flow mode
    should (a) recover b_q(t) (strong correlation) and (b) reconstruct EC far
    better than the deterministic estimate that used the biased flow."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    N = len(idx)
    q = drivers["q"].to_numpy()
    z = drivers["z_sum"].to_numpy()

    # Injected slow NDO bias (cfs): gentle ramp, well within the b_q passband.
    tfrac = (idx - idx[0]).total_seconds().to_numpy() / (
        idx[-1] - idx[0]
    ).total_seconds()
    bq_true = -2000.0 * tfrac  # 0 -> -2000 cfs over the window

    # Build the "true" g driven by q + bq_true (same seeding convention as filter).
    g_true = np.empty(N)
    g_true[0] = q[0]
    for k in range(1, N):
        g_true[k] = _g_step(
            g_true[k - 1], q[k - 1] + bq_true[k - 1], q[k] + bq_true[k], params.div2dt
        )
    truth = pd.Series(_ec_from_y(_obs_log_ratio(g_true, z, params), params), index=idx)

    cfg = FilterConfig(
        bias_mode="flow",
        q_logg_per_day=0.01,
        tau_b_days=20.0,
        sigma_b=2000.0,
        init_b_std=2000.0,
        r_std=0.02,
    )
    res = run_smoother(ndo, elev, MODEL_YAML, truth, cfg=cfg)

    # (a) recovered b_q tracks the injected flow bias.
    bq_hat = res["b_smooth"].to_numpy()
    corr = np.corrcoef(bq_hat, bq_true)[0, 1]
    assert corr > 0.7

    # (b) flow-mode EC reconstruction beats the deterministic (biased-flow) run.
    m = np.isfinite(res["ec_det"].to_numpy())
    rmse_flow = np.sqrt(np.mean((res["ec_smooth"].to_numpy()[m] - truth.to_numpy()[m]) ** 2))
    rmse_det = np.sqrt(np.mean((res["ec_det"].to_numpy()[m] - truth.to_numpy()[m]) ** 2))
    assert rmse_flow < rmse_det


def test_gstate_mode_reproduces_deterministic(drivers_params):
    """gstate with no observations and negligible b_g variance must collapse onto
    the deterministic operator (g_eff = g_det * exp(0) = g_det)."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    ec_obs = pd.Series(np.nan, index=idx)

    cfg = FilterConfig(
        bias_mode="gstate",
        sigma_b=1e-8,
        init_b_std=1e-6,
    )
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    m = np.isfinite(res["ec_det"].to_numpy())
    np.testing.assert_allclose(
        res["ec_smooth"].to_numpy()[m], res["ec_det"].to_numpy()[m], rtol=3e-3
    )
    # b_g (log-g deviation) stays put without observations.
    assert np.nanmax(np.abs(res["b_smooth"].to_numpy())) < 1e-4


def test_gstate_mode_imputes_bias(drivers_params):
    """gstate should learn a slow log-g deviation from a biased truth and impute
    held-out gaps better than the deterministic estimate."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    g_det = drivers["g_det"].to_numpy()
    z = drivers["z_sum"].to_numpy()

    # Truth = kernel evaluated at a perturbed transport g_det*exp(delta(t)).
    tdays = (idx - idx[0]).total_seconds().to_numpy() / 86400.0
    delta = 0.25 * np.sin(2 * np.pi * tdays / 45.0)
    truth = pd.Series(_ec_from_y(_obs_log_ratio(g_det * np.exp(delta), z, params), params), index=idx)

    held = make_gap_mask(idx, gaps=[("2D", 3), ("10D", 1)], seed=11)
    ec_obs = truth.copy()
    ec_obs[held.to_numpy()] = np.nan

    cfg = FilterConfig(bias_mode="gstate", tau_b_days=15.0, sigma_b=0.4,
                       init_b_std=0.3, r_std=0.02)
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    stats = gap_metrics(res, truth, held)
    assert stats["n"] > 0
    assert stats["rmse"] < stats["rmse_det"]


def test_eps_mode_reproduces_deterministic(drivers_params):
    """eps (additive OU derivative forcing) with no obs and negligible eps
    variance must collapse onto the deterministic operator (eps = 0)."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    ec_obs = pd.Series(np.nan, index=idx)

    cfg = FilterConfig(
        bias_mode="eps",
        q_logg_per_day=0.0,
        sigma_b=1e-8,
        init_logg_std=1e-4,
        init_b_std=1e-6,
    )
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    m = np.isfinite(res["ec_det"].to_numpy())
    np.testing.assert_allclose(
        res["ec_smooth"].to_numpy()[m], res["ec_det"].to_numpy()[m], rtol=3e-3
    )


def test_eps_mode_imputes_bias(drivers_params):
    """eps mode should learn a slow derivative forcing that reshapes g and impute
    a biased truth better than the deterministic estimate."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    g_det = drivers["g_det"].to_numpy()
    z = drivers["z_sum"].to_numpy()

    tdays = (idx - idx[0]).total_seconds().to_numpy() / 86400.0
    delta = 0.25 * np.sin(2 * np.pi * tdays / 45.0)
    truth = pd.Series(_ec_from_y(_obs_log_ratio(g_det * np.exp(delta), z, params), params), index=idx)

    held = make_gap_mask(idx, gaps=[("2D", 3), ("10D", 1)], seed=13)
    ec_obs = truth.copy()
    ec_obs[held.to_numpy()] = np.nan

    cfg = FilterConfig(bias_mode="eps", q_logg_per_day=0.0, tau_b_days=15.0,
                       sigma_b=800.0, init_b_std=800.0, r_std=0.02)
    res = run_smoother(ndo, elev, MODEL_YAML, ec_obs, cfg=cfg)

    stats = gap_metrics(res, truth, held)
    assert stats["n"] > 0
    assert stats["rmse"] < stats["rmse_det"]


# --------------------------------------------------------------------------- #
# Cross-validated (held-out) predictive log-likelihood
# --------------------------------------------------------------------------- #
def test_held_out_loglik_prefers_matching_timescale(drivers_params):
    """A bias state fast/noisy enough to shadow every observation pointwise
    maximizes the full in-sample forward marginal likelihood (filter_loglik)
    but cannot bridge an actual gap. held_out_loglik must NOT prefer it: a
    config whose tau/sigma roughly matches the true (slow) injected bias
    should score higher than a degenerate, near-white-noise config, since only
    the former can reconstruct genuinely withheld spans."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    g_det = drivers["g_det"].to_numpy()
    z = drivers["z_sum"].to_numpy()

    y0 = _obs_log_ratio(g_det, z, params)
    tdays = (idx - idx[0]).total_seconds().to_numpy() / 86400.0
    bias = 0.30 * np.sin(2 * np.pi * tdays / 40.0)  # slow (40-day) bias
    truth = pd.Series(_ec_from_y(y0 + bias, params), index=idx)

    gaps = [("2D", 3), ("5D", 2)]

    cfg_good = FilterConfig(q_logg_per_day=0.0, tau_b_days=15.0, sigma_b=0.4, r_std=0.02)
    cfg_degenerate = FilterConfig(q_logg_per_day=0.0, tau_b_days=0.2, sigma_b=5.0, r_std=0.02)

    ll_good = held_out_loglik(drivers, params, truth, cfg_good, gaps=gaps, seed=3)
    ll_degenerate = held_out_loglik(drivers, params, truth, cfg_degenerate, gaps=gaps, seed=3)

    assert np.isfinite(ll_good)
    assert np.isfinite(ll_degenerate)
    assert ll_good > ll_degenerate


def test_held_out_loglik_return_diag(drivers_params):
    """return_diag=True must expose EC-space RMSE (vs the deterministic
    baseline) on the SAME held-out points scored by the log-likelihood, with
    no extra smoother run -- this is what lets a log-likelihood ranking be
    cross-checked against a plain point-accuracy (RMSE) ranking."""
    ndo, elev, drivers, params = drivers_params
    idx = drivers.index
    g_det = drivers["g_det"].to_numpy()
    z = drivers["z_sum"].to_numpy()

    y0 = _obs_log_ratio(g_det, z, params)
    tdays = (idx - idx[0]).total_seconds().to_numpy() / 86400.0
    bias = 0.30 * np.sin(2 * np.pi * tdays / 40.0)
    truth = pd.Series(_ec_from_y(y0 + bias, params), index=idx)

    gaps = [("2D", 3), ("5D", 2)]
    cfg_good = FilterConfig(q_logg_per_day=0.0, tau_b_days=15.0, sigma_b=0.4, r_std=0.02)

    ll, diag = held_out_loglik(drivers, params, truth, cfg_good, gaps=gaps, seed=3,
                               return_diag=True)

    assert np.isfinite(ll)
    assert diag["n"] > 0
    assert np.isfinite(diag["rmse"])
    assert np.isfinite(diag["rmse_det"])
    # The smoother learned the injected bias -- it should beat the biased
    # deterministic estimate on the same held-out points.
    assert diag["rmse"] < diag["rmse_det"]


def test_make_gap_mask_min_spacing(drivers_params):
    """With min_spacing set, every pair of held-out spans must be separated by
    at least that much -- the property the 30-gap single-pass identifiability
    scan design relies on to treat gaps as roughly independent samples."""
    _, _, drivers, _ = drivers_params
    idx = drivers.index

    gaps = [("6h", 6), ("2D", 6), ("5D", 4)]
    min_spacing = pd.Timedelta("5D")
    held = make_gap_mask(idx, gaps=gaps, seed=5, min_spacing="5D")
    held_np = held.to_numpy()
    assert held_np.any()

    # Extract contiguous held spans and check pairwise separation.
    on = np.flatnonzero(held_np)
    breaks = np.flatnonzero(np.diff(on) > 1)
    starts = np.r_[on[0], on[breaks + 1]]
    ends = np.r_[on[breaks], on[-1]]
    span_starts = idx[starts]
    span_ends = idx[ends]
    for i in range(1, len(span_starts)):
        gap_between = span_starts[i] - span_ends[i - 1]
        assert gap_between >= min_spacing

