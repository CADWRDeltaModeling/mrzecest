"""Tests that gcalc's numerical g-model integration converges to the known
closed-form analytical solution of its underlying ODE.

The g-model ODE is beta * dg/dt = g * (q - g). For a constant drive q(t) = q0,
this is exactly the logistic equation dg/dt = r * g * (1 - g/q0) with
r = q0 / beta and carrying capacity K = q0, whose closed-form solution is

    g(t) = q0 / (1 + ((q0 - g0) / g0) * exp(-r * t))

gcalc solves the ODE with an implicit trapezoidal (Crank-Nicolson) step, which
is second-order accurate, so halving the time step should reduce the error by
roughly a factor of 4.
"""

import numpy as np
import pandas as pd
import pytest

from mrzecest.ec_boundary import gcalc

Q0 = 5000.0
BETA = 1.0e9
G0 = 2000.0
LOG10BETA = np.log10(BETA)


def _logistic_exact(t, q0=Q0, beta=BETA, g0=G0):
    r = q0 / beta
    return q0 / (1.0 + ((q0 - g0) / g0) * np.exp(-r * t))


def _run_gcalc(freq, seconds_per_step, n):
    idx = pd.date_range("2000-01-01", periods=n, freq=freq)
    ndo = pd.Series(np.full(n, Q0), index=idx, name="ndo")
    g = gcalc(ndo, log10beta=LOG10BETA, g0=G0)
    t = np.arange(n) * seconds_per_step
    return g.to_numpy(dtype=float), _logistic_exact(t)


def test_gcalc_matches_logistic_analytical_solution():
    """Under a constant NDO drive, g(t) should track the closed-form logistic
    solution of beta*dg/dt = g*(q-g) to tight tolerance."""
    g_num, g_exact = _run_gcalc("1h", 3600.0, 24 * 20)

    assert g_num[0] == pytest.approx(G0)
    # Should approach the carrying capacity (q0) at long time.
    assert g_num[-1] == pytest.approx(Q0, rel=1e-3)

    max_rel_err = np.max(np.abs(g_num - g_exact) / np.abs(g_exact))
    assert max_rel_err < 1e-4


def test_gcalc_converges_at_second_order():
    """Halving the step size (1h -> 15min) should shrink the error roughly
    4x (Crank-Nicolson is second-order), confirming convergence rather than
    a fortuitous match at one particular step size."""
    g_coarse, exact_coarse = _run_gcalc("1h", 3600.0, 24 * 20)
    g_fine, exact_fine = _run_gcalc("15min", 900.0, 96 * 20)

    err_coarse = np.max(np.abs(g_coarse - exact_coarse))
    err_fine = np.max(np.abs(g_fine - exact_fine))

    assert err_fine < err_coarse
    ratio = err_coarse / err_fine
    # Expect ~16x (4x step-size reduction, 2nd-order scheme); allow generous
    # margin so the test isn't flaky.
    assert 8.0 < ratio < 32.0
