import numpy as np
import pandas as pd
import pytest

from mrzecest.ec_boundary import g_kernel
from mrzecest.memory_law import g_kernel_memory, memory_m
from mrzecest.ssgam import (
    basis_at, coefs_from_phi, ec_est_ssgam, read_ssgam_yaml, write_ssgam_yaml,
)

BETA = 1.0e10
Q0 = 1.0e4
DT = 900.0
M_MON = memory_m(-0.19, 0.0)


def test_memory_m():
    assert memory_m(-0.19, 1.0) == 0.0
    assert memory_m(-0.19, 0.0) == pytest.approx(0.19)
    with pytest.raises(ValueError):
        memory_m(0.1, 0.0)


def test_m_zero_reproduces_g_kernel():
    rng = np.random.default_rng(0)
    q = 15000.0 + 12000.0 * np.sin(np.arange(20000) / 700.0) + 500.0 * rng.standard_normal(20000)
    q[5000:5300] = -6000.0
    np.testing.assert_allclose(g_kernel_memory(q, BETA, 5000.0, DT, Q0, 0.0),
                               g_kernel(q, BETA, 5000.0, DT), rtol=1e-10)


@pytest.mark.parametrize("m", [0.0, M_MON])
def test_constant_flow_equilibrium(m):
    g = g_kernel_memory(np.full(40000, 20000.0), BETA, 5000.0, DT, Q0, m)
    assert g[-1] == pytest.approx(20000.0, rel=1e-8)


@pytest.mark.parametrize("m", [0.0, M_MON])
def test_zero_flow_analytic(m):
    n = 3000
    g = g_kernel_memory(np.zeros(n), BETA, 5000.0, DT, Q0, m)
    t = DT * np.arange(n)
    exact = (5000.0 ** -(m + 1.0) + (m + 1.0) * t / (BETA * Q0**m)) ** (-1.0 / (m + 1.0))
    np.testing.assert_allclose(g, exact, rtol=1e-6)


@pytest.mark.parametrize("m", [0.0, M_MON])
def test_local_efolding_time(m):
    qbar = 3.0e4
    tau = (BETA / Q0) * (qbar / Q0) ** (-(m + 1.0))
    n = int(round(tau / DT)) + 1
    g = g_kernel_memory(np.full(n, qbar), BETA, qbar * (1.0 + 1e-5), DT, Q0, m)
    t = DT * (n - 1)
    assert np.log((g[-1] - qbar) / (g[0] - qbar)) == pytest.approx(-t / tau, rel=1e-3)


def test_negative_flow_episode_stays_positive():
    q = np.full(3000, 5000.0)
    q[1000:1200] = -8000.0
    g = g_kernel_memory(q, BETA, 5000.0, DT, Q0, M_MON)
    assert np.isfinite(g).all() and (g > 0.0).all()
    assert (np.diff(g[1000:1200]) < 0.0).all()


def test_monismith_slower_at_low_flow_faster_at_high():
    """With matched tau0 at Q0, m > 0 relaxes more slowly below Q0 and faster above."""
    for qbar, slower in ((3000.0, True), (60000.0, False)):
        n = int(round((BETA / qbar) / DT)) + 1
        q = np.full(n, qbar)
        g1 = g_kernel_memory(q, BETA, 2.0 * qbar, DT, Q0, 0.0)
        gm = g_kernel_memory(q, BETA, 2.0 * qbar, DT, Q0, M_MON)
        assert (gm[-1] - qbar > g1[-1] - qbar) == slower


def test_nonfinite_forcing_raises():
    q = np.full(100, 5000.0)
    q[50] = np.nan
    with pytest.raises(ValueError, match="step 50"):
        g_kernel_memory(q, BETA, 5000.0, DT, Q0, M_MON)
    with pytest.raises(ValueError):
        g_kernel_memory(np.full(10, 5000.0), BETA, 0.0, DT, Q0, M_MON)


SB, ANCHOR, DEG = 200.0, 2640.0, 3
KNOTS = np.concatenate([np.full(4, 0.4), [0.8, 1.1, 1.4], np.full(4, 2.0)])
PHI = np.log([0.3, 0.5, 0.8, 1.0, 0.9, 0.6])


def _model(**kw):
    coefs = coefs_from_phi(PHI, basis_at(1.0, KNOTS, DEG)[0], np.log(ANCHOR - SB))
    m = {
        "tide_model": "ssgam", "sb": SB, "area_coef": -4.0e9, "beta_log10": 10.1, "g0": 5000.0,
        "filter_setup": {"dt": "3h", "k0": 6, "filter_length": 13, "centering": "causal"},
        "afilt": [0.1 * (-1) ** k for k in range(13)],
        "x_station_km": 54.0, "x2_exponent": -0.19, "x2_scale_km": 60.0, "g_ref": 1.0e4,
        "anchor_ec": ANCHOR, "spline_degree": DEG, "knots": KNOTS.tolist(), "coefs": coefs.tolist(),
    }
    m.update(kw)
    return m


def _inputs(days=90):
    start, pad = pd.Timestamp("2004-02-01"), pd.Timedelta("9D")
    end = start + pd.Timedelta(days=days)
    idx_ndo = pd.date_range(start, end, freq="1h")
    idx_elev = pd.date_range(start - pad, end + pad, freq="1h")
    th = (idx_elev - idx_elev[0]).total_seconds().values / 3600.0
    elev = pd.Series(2.0 * np.sin(2 * np.pi * th / 12.42) + np.sin(2 * np.pi * th / 24.0), index=idx_elev)
    ndo = pd.Series(9000.0 + 6000.0 * np.sin(np.arange(len(idx_ndo)) / 300.0), index=idx_ndo)
    return ndo, elev, start, end


def test_ec_est_default_and_monismith(tmp_path):
    ndo, elev, _, _ = _inputs(60)
    base = ec_est_ssgam(ndo, elev, _model())
    np.testing.assert_array_equal(ec_est_ssgam(ndo, elev, _model(memory_gamma=1.0)).to_numpy(),
                                  base.to_numpy())
    mon = ec_est_ssgam(ndo, elev, _model(memory_gamma=0.0))
    assert np.isfinite(mon.to_numpy()).all()
    assert not np.allclose(mon.to_numpy(), base.to_numpy())

    fn = tmp_path / "mon.yaml"
    write_ssgam_yaml(_model(memory_gamma=0.0), fn)
    assert read_ssgam_yaml(fn)["memory_gamma"] == 0.0
    np.testing.assert_array_equal(ec_est_ssgam(ndo, elev, read_ssgam_yaml(fn)).to_numpy(), mon.to_numpy())
    write_ssgam_yaml(_model(), tmp_path / "base.yaml")
    assert "memory_gamma" not in (tmp_path / "base.yaml").read_text()


def test_fit_recovers_monismith_truth():
    from mrzecest.ssgam_fit import fit_ssgam

    truth = _model(memory_gamma=0.0)
    ndo, elev, start, end = _inputs(90)
    obs = ec_est_ssgam(ndo, elev, truth)
    seed = dict(truth, beta_log10=10.3, afilt=[0.8 * a for a in truth["afilt"]])
    model, result = fit_ssgam(seed, ndo, elev, obs, start=start, end=end, x2_exponent=-0.19,
                              n_basis=7, beta_bounds=(9.5, 11.5))
    assert model["memory_gamma"] == 0.0
    fit = ec_est_ssgam(ndo, elev, model)
    assert result.status >= 0
    assert float(np.sqrt(np.mean((fit - obs) ** 2))) < 0.02 * float(obs.std())


def test_filter_and_multi_reject_other_memory_law():
    from mrzecest.ssgam_filter import run_ssgam_filter
    from mrzecest.ssgam_fit import fit_ssgam_multi

    m = _model(memory_gamma=0.0)
    with pytest.raises(ValueError, match="memory_gamma"):
        run_ssgam_filter(pd.DataFrame(), m, pd.Series(dtype=float))
    with pytest.raises(ValueError, match="memory_gamma"):
        fit_ssgam_multi(m, None, None, {"mrz": None, "carqb": None}, start=None, end=None,
                        x_prior={"carqb": (45.0, 2.0)})
