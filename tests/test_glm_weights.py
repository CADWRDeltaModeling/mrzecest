import numpy as np
import pandas as pd
import pytest

from mrzecest.ec_boundary_fit import _fit_glm_given_g, glm_var_weights
from mrzecest.fitting_util import validate_fit_config

SB, SO = 200.0, 60000.0


def test_zero_floor_reproduces_weight_power_weights():
    rng = np.random.default_rng(0)
    ec = SB + 1.0 + rng.uniform(0.0, 30000.0, 500)
    y = (ec - SB) / (SO - SB)
    for p in (0.0, 0.7):
        np.testing.assert_array_equal(
            glm_var_weights(y, ec, SB, weight_power=p, ec_abs_floor=0.0), np.power(y, p)
        )


def test_floor_factor_values():
    ec = np.array([SB + 1.0, SB + 300.0, SB + 30000.0])
    y = (ec - SB) / (SO - SB)
    w = glm_var_weights(y, ec, SB, weight_power=0.0, ec_abs_floor=300.0)
    np.testing.assert_allclose(w, [1.0 / (1.0 + 300.0**2), 0.5, 30000.0**2 / (30000.0**2 + 300.0**2)])


def test_negative_floor_rejected():
    with pytest.raises(ValueError):
        glm_var_weights([0.1], [500.0], SB, ec_abs_floor=-1.0)
    cfg = {"so": SO, "sb": SB, "filter_setup": {"dt": "3h", "k0": 6, "filter_length": 2},
           "fit_run": {"inner": {"ec_abs_floor": -5.0}}}
    with pytest.raises(ValueError):
        validate_fit_config(cfg)


def _synthetic_glm_data(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="15min")
    g = pd.Series(np.geomspace(3000.0, 300000.0, n), index=idx)
    b1, npow = -0.009, 0.52
    frac = np.exp(b1 * g.to_numpy() ** npow) * rng.lognormal(0.0, 0.2, n)
    ec = SB + (SO - SB) * frac + rng.normal(0.0, 30.0, n)
    data = pd.DataFrame({"ec_obs": ec, "z0": rng.normal(0.0, 0.1, n), "z1": rng.normal(0.0, 0.1, n)}, index=idx)
    return g, data


def test_fit_with_zero_floor_matches_default():
    g, data = _synthetic_glm_data()
    kw = dict(npow=0.52, sb=SB, so=SO, fix_b0=True, b0_value=0.0,
              g_thr_tide=20000.0, width_tide=10000.0, weight_power=0.7)
    base = _fit_glm_given_g(g, data, **kw)[0]
    zero = _fit_glm_given_g(g, data, ec_abs_floor=0.0, **kw)[0]
    floored = _fit_glm_given_g(g, data, ec_abs_floor=300.0, **kw)[0]
    np.testing.assert_array_equal(base.params.to_numpy(), zero.params.to_numpy())
    assert not np.allclose(base.params.to_numpy(), floored.params.to_numpy())
