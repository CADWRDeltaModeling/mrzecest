import numpy as np
import pandas as pd
import pytest

from mrzecest.seasonal_inverse import (SeasonalProblem, TimeSplineProblem, doy_of, fit_seasonal_correction,
                                       fit_time_spline, periodic_seasonal_basis, seasonal_basis,
                                       seasonal_knots)
from mrzecest.ssgam import ec_est_ssgam

from tests.test_ssgam import _model

KNOTS = ["06-01", "07-01", "08-01", "09-01", "10-01", "11-01", "12-01"]


def test_basis_support_and_smooth_edges():
    knots = seasonal_knots(KNOTS)
    doy = np.arange(0.0, 365.0, 0.25)
    B = seasonal_basis(doy, knots)
    assert B.shape[1] == len(KNOTS) - 2
    lo, hi = doy_of(KNOTS[0]), doy_of(KNOTS[-1])
    outside = (doy < lo) | (doy > hi)
    assert np.all(B[outside] == 0.0)
    s = B @ np.ones(B.shape[1])
    edge = np.abs(doy - lo) < 1.0
    assert np.max(np.abs(s[edge])) < 1e-3
    assert s[(doy > doy_of("08-15")) & (doy < doy_of("09-15"))].min() > 0.5


def _inputs():
    start, end, pad = pd.Timestamp("2004-01-01"), pd.Timestamp("2004-12-31"), pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    elev = pd.Series(2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0), index=idx_elev)
    doy = idx_ndo.dayofyear.to_numpy()
    ndo = pd.Series(6000.0 + 20000.0 * np.exp(-((doy - 60) / 40.0) ** 2), index=idx_ndo)
    return ndo, elev, start, end


def test_zero_correction_reproduces_model():
    m = _model()
    ndo, elev, start, end = _inputs()
    base = ec_est_ssgam(ndo, elev, m)
    prob = SeasonalProblem(m, ndo, elev, base, start=start, end=end, years=[2004], knot_dates=KNOTS)
    np.testing.assert_allclose(prob.ec(np.zeros(prob.index.size)), base.to_numpy(), rtol=1e-10)


def test_zero_correction_reproduces_gate_model(tmp_path):
    from mrzecest.ec_boundary import ec_est_yaml
    from mrzecest.fitting_util import read_model_yaml, write_model_yaml

    gate = {
        "so": 60000.0, "sb": 200.0, "area_coef": -4.0e9, "energy_coef": 2000.0, "beta_log10": 10.1,
        "npow": 0.5, "g_thr_tide": 20000.0, "width_frac_tide": 0.4, "g0": 5000.0, "b0": 0.0, "b1": -0.009,
        "filter_setup": {"dt": "3h", "k0": 6, "filter_length": 13, "centering": "causal"},
        "afilt": [0.01 * (-1) ** k for k in range(13)],
        "front": {"ec_target": 20000.0, "gthr": 10000.0, "energy_ref": 2.5, "width_frac": 0.1},
        "tide_model": "gate",
    }
    fn = tmp_path / "gate.yaml"
    write_model_yaml(gate, fn)
    m = read_model_yaml(fn)
    ndo, elev, start, end = _inputs()
    base = ec_est_yaml(ndo, elev, str(fn)).squeeze()
    prob = SeasonalProblem(m, ndo, elev, base, start=start, end=end, years=[2004], knot_dates=KNOTS)
    np.testing.assert_allclose(prob.ec(np.zeros(prob.index.size)), base.to_numpy(), rtol=1e-10,
                               equal_nan=True)


@pytest.mark.parametrize("so_x2_scale_km", [0.0, 80.0])
def test_zero_correction_reproduces_dsg_model(tmp_path, so_x2_scale_km):
    from mrzecest.ec_boundary import ec_est_yaml
    from mrzecest.fitting_util import read_model_yaml, write_model_yaml

    dsg = {
        "so": 40000.0, "sb": 200.0, "area_coef": -4.0e9, "energy_coef": 2000.0, "beta_log10": 10.1,
        "npow": 0.5, "g_thr_tide": 20000.0, "width_frac_tide": 0.4, "g0": 5000.0, "b0": 0.0, "b1": -0.009,
        "filter_setup": {"dt": "3h", "k0": 6, "filter_length": 13, "centering": "causal"},
        "afilt": [0.5 * (-1) ** k for k in range(13)],
        "front": {"ec_target": 20000.0, "gthr": 10000.0, "energy_ref": 2.5, "width_frac": 0.1},
        "tide_model": "dsg", "x_station_km": 56.0, "profile_exponent": 7.0,
        "so_x2_scale_km": so_x2_scale_km, "so_x2_exponent": 2.0 if so_x2_scale_km else 0.0,
    }
    fn = tmp_path / "dsg.yaml"
    write_model_yaml(dsg, fn)
    m = read_model_yaml(fn)
    ndo, elev, start, end = _inputs()
    base = ec_est_yaml(ndo, elev, str(fn)).squeeze()
    prob = SeasonalProblem(m, ndo, elev, base, start=start, end=end, years=[2004], knot_dates=KNOTS)
    np.testing.assert_allclose(prob.ec(np.zeros(prob.index.size)), base.to_numpy(), rtol=1e-10,
                               equal_nan=True)
    # a positive outflow correction freshens the model
    more = prob.ec(np.full(prob.index.size, 5000.0))
    assert np.nanmean(more) < np.nanmean(base.to_numpy())


def test_recovers_injected_seasonal_correction():
    m = _model()
    ndo, elev, start, end = _inputs()
    prob = SeasonalProblem(m, ndo, elev, ec_est_ssgam(ndo, elev, m), start=start, end=end, years=[2004],
                           knot_dates=KNOTS)
    theta_true = np.array([-800.0, -1500.0, -1200.0, -600.0, -200.0])
    obs = pd.Series(prob.ec(prob.dq(theta_true, [1.0])), index=prob.index)
    prob = SeasonalProblem(m, ndo, elev, obs, start=start, end=end, years=[2004], knot_dates=KNOTS)
    fit = fit_seasonal_correction(prob, prior_sd_cfs=1e5, obs_sd=1000.0, amp_prior_sd=10.0)
    s_true = prob.dq(theta_true, [1.0])
    window = (prob.index.month >= 7) & (prob.index.month <= 10)
    err = fit["dq"].to_numpy()[window] - s_true[window]
    assert np.sqrt(np.mean(err**2)) < 0.05 * np.sqrt(np.mean(s_true[window] ** 2))


SEGMENT = [("2004-07-01", "2004-10-31")]


def test_time_spline_zero_outside_adjustment_and_free_count():
    m = _model()
    ndo, elev, start, end = _inputs()
    base = ec_est_ssgam(ndo, elev, m)
    prob = TimeSplineProblem(m, ndo, elev, base, start=start, end=end, segments=SEGMENT, stagger_months=1)
    assert prob.B.shape[1] == 5  # knots Jun 1..Dec 1, four end coefficients fixed at zero
    dq = prob.dq(np.ones(prob.B.shape[1]) * 1000.0)
    outside = (prob.index < pd.Timestamp("2004-06-01")) | (prob.index > pd.Timestamp("2004-12-01"))
    assert np.all(dq[outside] == 0.0)
    near_edge = np.abs((prob.index - pd.Timestamp("2004-06-01")) / pd.Timedelta("1D")) < 1.0
    assert np.max(np.abs(dq[near_edge])) < 5.0  # cubic onset: ~1.5 cfs one day in at 1000 cfs coefs
    np.testing.assert_allclose(prob.ec(np.zeros(prob.index.size)), base.to_numpy(), rtol=1e-10)
    free = TimeSplineProblem(m, ndo, elev, base, start=start, end=end, segments=SEGMENT, stagger_months=0)
    assert free.B.shape[1] == 3 + 4  # knots Jul 1..Nov 1, all coefficients free


def test_time_spline_recovers_injected_correction():
    m = _model()
    ndo, elev, start, end = _inputs()
    prob = TimeSplineProblem(m, ndo, elev, ec_est_ssgam(ndo, elev, m), start=start, end=end,
                             segments=SEGMENT, stagger_months=1)
    theta_true = np.array([-600.0, -1800.0, 400.0, -1500.0, -300.0])
    obs = pd.Series(prob.ec(prob.dq(theta_true)), index=prob.index)
    prob = TimeSplineProblem(m, ndo, elev, obs, start=start, end=end, segments=SEGMENT, stagger_months=1)
    fit = fit_time_spline(prob, prior_sd_cfs=1e5, obs_sd=1000.0)
    s_true = prob.dq(theta_true)
    window = (prob.index.month >= 7) & (prob.index.month <= 10)
    err = fit["dq"].to_numpy()[window] - s_true[window]
    assert np.sqrt(np.mean(err**2)) < 0.05 * np.sqrt(np.mean(s_true[window] ** 2))
    assert np.all(np.isfinite(fit["dq_sd_daily"].to_numpy()))


MONTHS = [f"{m:02d}-01" for m in range(1, 13)]


def test_periodic_basis_partition_of_unity_and_wrap():
    knots = [doy_of(m) for m in MONTHS]
    doy = np.arange(-10.0, 375.0, 0.25)
    B = periodic_seasonal_basis(doy, knots)
    assert B.shape == (doy.size, 12)
    np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-12)
    theta = np.sin(np.arange(12.0))
    s = B @ theta
    s_wrap = periodic_seasonal_basis(doy + 365.0, knots) @ theta
    np.testing.assert_allclose(s, s_wrap, atol=1e-10)
    edge = periodic_seasonal_basis(np.array([364.999, 0.0]), knots) @ theta
    assert edge[0] == pytest.approx(edge[1], abs=1e-3)


def test_periodic_requires_consecutive_years():
    m = _model()
    ndo, elev, start, end = _inputs()
    with pytest.raises(ValueError):
        SeasonalProblem(m, ndo, elev, ec_est_ssgam(ndo, elev, m), start=start, end=end, years=[2004, 2006],
                        knot_dates=MONTHS, periodic=True)


def test_periodic_recovers_injected_correction_all_days():
    m = _model()
    ndo, elev, start, end = _inputs()
    base = ec_est_ssgam(ndo, elev, m)
    prob = SeasonalProblem(m, ndo, elev, base, start=start, end=end, years=[2004], knot_dates=MONTHS,
                           fit_window=None, periodic=True)
    np.testing.assert_allclose(prob.ec(np.zeros(prob.index.size)), base.to_numpy(), rtol=1e-10)
    theta_true = np.array([0.0, 0.0, 0.0, 0.0, -300.0, -800.0, -1500.0, -1200.0, -900.0, -600.0, -300.0, 0.0])
    obs = pd.Series(prob.ec(prob.dq(theta_true, [1.0])), index=prob.index)
    prob = SeasonalProblem(m, ndo, elev, obs, start=start, end=end, years=[2004], knot_dates=MONTHS,
                           fit_window=None, periodic=True)
    fit = fit_seasonal_correction(prob, prior_sd_cfs=1e5, obs_sd=1000.0, amp_prior_sd=10.0)
    s_true = prob.dq(theta_true, [1.0])
    window = (prob.index.month >= 7) & (prob.index.month <= 10)
    err = fit["dq"].to_numpy()[window] - s_true[window]
    assert np.sqrt(np.mean(err**2)) < 0.05 * np.sqrt(np.mean(s_true[window] ** 2))


def _inputs_two_years():
    start, end, pad = pd.Timestamp("2004-01-01"), pd.Timestamp("2005-12-31"), pd.Timedelta("9D")
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    elev = pd.Series(2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0), index=idx_elev)
    doy = idx_ndo.dayofyear.to_numpy()
    ndo = pd.Series(6000.0 + 20000.0 * np.exp(-((doy - 60) / 40.0) ** 2), index=idx_ndo)
    return ndo, elev, start, end


def test_periodic_groups_single_group_matches_and_recovers_two_shapes():
    m = _model()
    ndo, elev, start, end = _inputs_two_years()
    base = ec_est_ssgam(ndo, elev, m)
    kw = dict(start=start, end=end, years=[2004, 2005], knot_dates=MONTHS, fit_window=None, periodic=True)
    one = SeasonalProblem(m, ndo, elev, base, **kw)
    same = SeasonalProblem(m, ndo, elev, base, groups=["a", "a"], **kw)
    theta = np.linspace(-1000.0, 500.0, 12)
    np.testing.assert_allclose(one.dq(theta, [1.2, 0.7]), same.dq(theta, [1.2, 0.7]))

    two = SeasonalProblem(m, ndo, elev, base, groups=["dry", "wet"], **kw)
    assert two.n_shape == 24 and two.group_names == ["dry", "wet"]
    theta_true = np.concatenate([
        [0.0, 0.0, 0.0, 0.0, -300.0, -900.0, -1500.0, -1200.0, -900.0, -600.0, -300.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 300.0, 800.0, 600.0, 200.0, 0.0, 0.0, 0.0]])
    obs = pd.Series(two.ec(two.dq(theta_true, [1.0, 1.0])), index=two.index)
    two = SeasonalProblem(m, ndo, elev, obs, groups=["dry", "wet"], **kw)
    fit = fit_seasonal_correction(two, prior_sd_cfs=1e5, obs_sd=1000.0, amp_prior_sd=10.0)
    s_true = two.dq(theta_true, [1.0, 1.0])
    window = (two.index.month >= 7) & (two.index.month <= 10)
    err = fit["dq"].to_numpy()[window] - s_true[window]
    assert np.sqrt(np.mean(err**2)) < 0.1 * np.sqrt(np.mean(s_true[window] ** 2))
    assert fit["theta_cov"].shape == (24, 24)


def test_groups_require_periodic():
    m = _model()
    ndo, elev, start, end = _inputs_two_years()
    with pytest.raises(ValueError, match="periodic"):
        SeasonalProblem(m, ndo, elev, ec_est_ssgam(ndo, elev, m), start=start, end=end, years=[2004, 2005],
                        knot_dates=KNOTS, groups=["a", "b"])


def test_time_spline_banded_jacobian_and_warm_start():
    m = _model()
    ndo, elev, start, end = _inputs()
    seg = [("2004-03-01", "2004-11-30")]
    prob = TimeSplineProblem(m, ndo, elev, ec_est_ssgam(ndo, elev, m), start=start, end=end,
                             segments=seg, stagger_months=0)
    rng = np.random.default_rng(1)
    theta_true = -800.0 + 400.0 * rng.standard_normal(prob.B.shape[1])
    obs = pd.Series(prob.ec(prob.dq(theta_true)), index=prob.index)
    prob = TimeSplineProblem(m, ndo, elev, obs, start=start, end=end, segments=seg, stagger_months=0)
    calls = {"n": 0}
    ec = prob.ec

    def counting_ec(dq):
        calls["n"] += 1
        return ec(dq)

    prob.ec = counting_ec
    fit = fit_time_spline(prob, prior_sd_cfs=1e5, obs_sd=1000.0, memory_days=60,
                          theta0=theta_true + 200.0)
    s_true = prob.dq(theta_true)
    window = (prob.index.month >= 6) & (prob.index.month <= 10)
    err = fit["dq"].to_numpy()[window] - s_true[window]
    assert np.sqrt(np.mean(err**2)) < 0.05 * np.sqrt(np.mean(s_true[window] ** 2))
    r = fit["result"]
    # grouped finite differences: fewer forward runs per Jacobian than coefficients
    assert (calls["n"] - r.nfev - 2) / r.njev < prob.B.shape[1]
