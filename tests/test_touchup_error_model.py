import numpy as np
import pytest

from mrzecest.ec_boundary_fit import _build_touchup_problem, touchup_error_weights
from mrzecest.fitting_util import validate_fit_config

from .test_touchup import _config, _seed_model, _synthetic_inputs


def test_error_weights_formula_and_normalization():
    obs = np.array([201.0, 700.0, 5200.0, 20200.0])
    w = touchup_error_weights(obs, 200.0, 50.0, 0.1)
    sigma = np.sqrt(50.0**2 + (0.1 * (obs - 200.0)) ** 2)
    np.testing.assert_allclose(w, (1.0 / sigma) / np.median(1.0 / sigma))
    assert w[0] > w[1] > w[2] > w[3]


def test_error_weights_reject_bad_args():
    with pytest.raises(ValueError):
        touchup_error_weights([500.0], 200.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        touchup_error_weights([500.0], 200.0, -1.0, 0.1)


def test_error_model_and_weight_power_exclusive():
    cfg = _config()
    cfg["fit_run"]["touchup_error_model"] = {"abs": 50.0, "rel": 0.1}
    cfg["fit_run"]["touchup_weight_power"] = 0.7
    with pytest.raises(ValueError):
        validate_fit_config(cfg)


def test_problem_uses_error_model_weights():
    ndo, elev, ec_obs, _, _ = _synthetic_inputs()
    cfg = _config()
    cfg["fit_run"]["touchup_error_model"] = {"abs": 50.0, "rel": 0.1}
    model = _seed_model()
    prob = _build_touchup_problem(cfg, model, elev=elev, ndo=ndo, ec_obs=ec_obs)
    assert prob["touchup_error_model"] == {"abs": 50.0, "rel": 0.1}
    assert np.median(prob["touchup_weight"]) == pytest.approx(1.0)
