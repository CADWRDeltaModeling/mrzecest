"""Tests for the AFTERSYM UKF/URTS smoother (mrzecest.ssgam_filter).

Synthetic drivers with the fitted AFTERSYM model in example/.
"""

import os

import numpy as np
import pandas as pd
import pytest

from mrzecest.ec_filter import gap_metrics, make_gap_mask
from mrzecest.ssgam import ec_est_ssgam, read_ssgam_yaml
from mrzecest.ssgam_filter import (
    SsgamFilterConfig, compute_ssgam_drivers, run_ssgam_filter, transport_partition,
)

MODEL_YAML = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "example",
                          "model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml")


def _synthetic(ndo_mean=6000.0, ndo_amp=2500.0, freq="1h", months=3):
    start = pd.Timestamp("2010-08-01")
    end = start + pd.DateOffset(months=months)
    pad = pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq=freq)
    idx_elev = pd.date_range(start - pad, end + pad, freq=freq)
    th = (idx_elev - idx_elev[0]).total_seconds().to_numpy() / 3600.0
    elev = pd.Series(
        (1.5 + 0.6 * np.cos(2 * np.pi * th / (14.77 * 24.0))) * np.sin(2 * np.pi * th / 12.42)
        + 0.8 * np.sin(2 * np.pi * th / 23.93) + 0.3 * np.sin(2 * np.pi * th / (30 * 24.0)),
        index=idx_elev)
    tn = (idx_ndo - idx_ndo[0]).total_seconds().to_numpy() / 86400.0
    ndo = pd.Series(ndo_mean + ndo_amp * np.sin(2 * np.pi * tn / 45.0), index=idx_ndo)
    return ndo, elev


@pytest.fixture(scope="module")
def salty():
    ndo, elev = _synthetic()
    drivers, model = compute_ssgam_drivers(ndo, elev, MODEL_YAML)
    return ndo, elev, drivers, model


def test_rejects_non_ssgam_model():
    ndo, elev = _synthetic(months=1)
    gate_yaml = os.path.join(os.path.dirname(MODEL_YAML), "model_ndoi_smcd_pinned.yaml")
    with pytest.raises(ValueError):
        compute_ssgam_drivers(ndo, elev, gate_yaml)


def test_no_obs_reproduces_deterministic(salty):
    _, _, drivers, model = salty
    cfg = SsgamFilterConfig(sigma_q_cfs=1e-6, init_logg_std=1e-8)
    res = run_ssgam_filter(drivers, model, pd.Series(np.nan, index=drivers.index), cfg)
    np.testing.assert_allclose(res["g_smooth"], drivers["g_det"], rtol=1e-6)
    np.testing.assert_allclose(res["ec_smooth"], drivers["ec_det"], rtol=1e-5)
    np.testing.assert_allclose(res["ec_filt"], drivers["ec_det"], rtol=1e-5)
    assert np.abs(res["dq"]).max() < 1e-6


def test_recovers_injected_ndo_error(salty):
    ndo, elev, drivers, model = salty
    tfrac = np.linspace(0.0, 1.0, len(ndo))
    dq_true = -1500.0 * tfrac
    truth = ec_est_ssgam(ndo + dq_true, elev, read_ssgam_yaml(MODEL_YAML))

    cfg = SsgamFilterConfig(tau_q_days=20.0, sigma_q_cfs=2000.0, error_rel=0.05)
    res = run_ssgam_filter(drivers, model, truth, cfg)
    late = tfrac > 0.3
    assert np.corrcoef(res["dq"][late], dq_true[late])[0, 1] > 0.9
    assert np.abs(res["dq"][late] - dq_true[late]).mean() < 300.0
    rmse = lambda x: float(np.sqrt(np.mean((x - truth) ** 2)))
    assert rmse(res["ec_smooth"]) < 0.2 * rmse(res["ec_det"])
    assert np.abs(res["dep_smooth"]).max() < 1e-5
    # without G error the whole transport correction comes from dq
    part = transport_partition(res)
    assert part.loc["g", "std"] < 0.05 * part.loc["flow", "std"]


def test_perfect_obs_gap_stays_on_model(salty):
    _, _, drivers, model = salty
    truth = drivers["ec_det"]
    held = make_gap_mask(drivers.index, gaps=[("3D", 1)], seed=1)
    obs = truth.mask(held)
    res = run_ssgam_filter(drivers, model, obs, SsgamFilterConfig())
    stats = gap_metrics(res, truth, held)
    assert stats["n"] > 0
    assert stats["rmse_log"] < 0.05


def test_ec_departure_bridges_gaps(salty):
    """With the EC departure on, a slow multiplicative error unknown to the model is bridged."""
    _, _, drivers, model = salty
    sb = float(model["sb"])
    tdays = (drivers.index - drivers.index[0]).total_seconds().to_numpy() / 86400.0
    truth = sb + (drivers["ec_det"] - sb) * np.exp(0.3 * np.sin(2 * np.pi * tdays / 20.0))
    held = make_gap_mask(drivers.index, gaps=[("12h", 4), ("2D", 3)], seed=7, min_spacing="3D")
    cfg = SsgamFilterConfig(sigma_dep=0.3, tau_dep_days=5.0)
    res = run_ssgam_filter(drivers, model, truth.mask(held), cfg)
    stats = gap_metrics(res, truth, held)
    assert stats["rmse"] < 0.5 * stats["rmse_det"]


def test_fresh_water_carries_no_flow_information():
    """At high outflow, noisy fresh EC leaves b_q essentially at its prior."""
    ndo, elev = _synthetic(ndo_mean=150000.0, ndo_amp=15000.0, months=2)
    drivers, model = compute_ssgam_drivers(ndo, elev, MODEL_YAML)
    assert drivers["ec_det"].median() < 400.0
    obs = drivers["ec_det"] + np.random.default_rng(0).normal(0.0, 100.0, len(drivers))
    cfg = SsgamFilterConfig(sigma_q_cfs=800.0)
    res = run_ssgam_filter(drivers, model, obs, cfg)
    # high-tide spikes (~1800 uS/cm here) carry some flow information
    assert res["dq_sd"].median() > 0.75 * cfg.sigma_q_cfs
    assert np.abs(res["dq"]).max() < cfg.sigma_q_cfs


def test_flow_error_fills_gaps_from_ndo_bias(salty):
    """Default (flow error only): gaps in EC driven by a biased NDO are filled better than AFTERSYM."""
    ndo, elev, drivers, model = salty
    truth = ec_est_ssgam(ndo - 800.0, elev, read_ssgam_yaml(MODEL_YAML))
    held = make_gap_mask(drivers.index, gaps=[("12h", 4), ("2D", 3), ("7D", 1)], seed=3, min_spacing="3D")
    res = run_ssgam_filter(drivers, model, truth.mask(held), SsgamFilterConfig())
    stats = gap_metrics(res, truth, held)
    assert stats["rmse"] < 0.5 * stats["rmse_det"]


@pytest.fixture(scope="module")
def two_station(tmp_path_factory):
    from mrzecest.ssgam import station_models, write_ssgam_yaml

    m = read_ssgam_yaml(MODEL_YAML)
    m.update(ocean_ec=53000.0, reference_station="mrz",
             stations={"carqb": {"x_station_km": 46.0, "afilt": [0.8 * a for a in m["afilt"]]}})
    fn = tmp_path_factory.mktemp("multi") / "multi.yaml"
    write_ssgam_yaml(m, fn)
    ndo, elev = _synthetic()
    drivers, model = compute_ssgam_drivers(ndo, elev, str(fn))
    dq_true = -1500.0 * np.linspace(0.0, 1.0, len(ndo))
    truth = {s: ec_est_ssgam(ndo + dq_true, elev, v) for s, v in station_models(model).items()}
    return drivers, model, truth, dq_true


def test_multi_drivers_and_single_station_equivalence(two_station):
    drivers, model, truth, _ = two_station
    np.testing.assert_allclose(drivers["xi_mrz"], drivers["xi"])
    assert (drivers["ec_det_carqb"] > drivers["ec_det_mrz"]).all()
    cfg = SsgamFilterConfig(tau_q_days=20.0, sigma_q_cfs=2000.0, error_rel=0.05)
    single = run_ssgam_filter(drivers, model, truth["mrz"], cfg)
    multi = run_ssgam_filter(drivers, model, {"mrz": truth["mrz"],
                                              "carqb": pd.Series(np.nan, index=drivers.index)}, cfg)
    # equal up to the unscented spread, which grows with the state dimension
    np.testing.assert_allclose(multi["ec_smooth_mrz"], single["ec_smooth"], rtol=1e-5)
    np.testing.assert_allclose(multi["dq"], single["dq"], atol=1.0)
    with pytest.raises(ValueError):
        run_ssgam_filter(drivers, model, {"nowhere": truth["mrz"]}, cfg)


def test_other_station_bridges_gap(two_station):
    """A Martinez gap is filled better when Carquinez is observed than when both are missing."""
    drivers, model, truth, dq_true = two_station
    held = make_gap_mask(drivers.index, gaps=[("10D", 1)], seed=2)
    cfg = SsgamFilterConfig(tau_q_days=20.0, sigma_q_cfs=2000.0, error_rel=0.05)
    other = run_ssgam_filter(drivers, model, {"mrz": truth["mrz"].mask(held), "carqb": truth["carqb"]}, cfg)
    both = run_ssgam_filter(drivers, model, {s: t.mask(held) for s, t in truth.items()}, cfg)
    err = lambda r: float(np.sqrt(np.mean((r["ec_smooth_mrz"] - truth["mrz"])[held] ** 2)))
    assert err(other) < 0.5 * err(both)
    late = np.linspace(0.0, 1.0, len(drivers)) > 0.3
    assert np.abs(other["dq"][late] - dq_true[late]).mean() < 300.0


def test_dep_common_fraction_keeps_common_shift_in_dq(two_station):
    """f = 0: departures sum to zero, so a flow error seen at both stations stays in dq."""
    drivers, model, truth, dq_true = two_station
    late = np.linspace(0.0, 1.0, len(drivers)) > 0.3
    runs = {}
    for f in (1.0, 0.0):
        cfg = SsgamFilterConfig(tau_q_days=20.0, sigma_q_cfs=2000.0, error_rel=0.05, sigma_dep=0.3,
                                tau_dep_days=30.0, dep_common_fraction=f)
        runs[f] = run_ssgam_filter(drivers, model, truth, cfg)
    np.testing.assert_allclose(runs[0.0]["dep_smooth_mrz"], -runs[0.0]["dep_smooth_carqb"], atol=1e-6)
    dq_err = {f: float(np.abs(r["dq"][late] - dq_true[late]).mean()) for f, r in runs.items()}
    assert dq_err[0.0] < dq_err[1.0]
    with pytest.raises(ValueError):
        SsgamFilterConfig(dep_common_fraction=1.5)
