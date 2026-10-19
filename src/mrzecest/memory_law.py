"""Memory laws for the antecedent outflow ``G`` (Monismith-like generalization).

The proposal's family for the dimensionless intrusion length ``l = L/L0``,

    dl/dt = 1/(k tau0) * l**gamma * (l**(-k) - q),    q = Qc/Q0,  k = -1/p,

becomes, with ``l = (G/Q0)**p`` and ``beta = tau0 Q0``,

    d ln G/dt = (G/Q0)**m * (Qc - G) / beta,           m = -p (1 - gamma).

``gamma = 1`` (``m = 0``) is the current g-model (:func:`mrzecest.ec_boundary.g_kernel`);
``gamma = 0`` is Monismith's (2017) prismatic dynamics. Every member has the
equilibrium ``G = Qc`` and the e-folding time ``tau0 = beta/Q0`` at ``Qc = Q0``, so
``L = c (G/g_ref)**b`` with ``p = b`` and ``Q0 = g_ref`` leaves the profile, the
taps and ``beta_log10`` meaning what they did. ``Q0`` and ``beta`` are not separately
identifiable once ``m != 0``: only ``beta Q0**m`` enters.

``l -> 0`` is ``G -> inf`` and ``l -> inf`` is ``G -> 0``; integrating ``ln G`` keeps
the state positive for zero and negative ``Qc`` without clipping.
"""

import numba
import numpy as np


def memory_m(x2_exponent, memory_gamma):
    """Exponent ``m = -p (1 - gamma)`` of the ``(G/Q0)**m`` rate factor."""
    x2_exponent, memory_gamma = float(x2_exponent), float(memory_gamma)
    if not x2_exponent < 0.0:
        raise ValueError(f"x2_exponent must be < 0, got {x2_exponent}")
    if not np.isfinite(memory_gamma):
        raise ValueError(f"memory_gamma must be finite, got {memory_gamma}")
    return -x2_exponent * (1.0 - memory_gamma)


@numba.njit(cache=True)
def _g_kernel_memory(q, beta, g0, dt, q_ref, m):
    a = dt / (2.0 * beta)
    s = np.log(q_ref)
    n = q.size
    g = np.empty(n, dtype=np.float64)
    g[0] = g0
    u = np.log(g0)
    for i in range(1, n):
        qo, qn = q[i - 1], q[i]
        if not (np.isfinite(qo) and np.isfinite(qn)):
            return g, i
        # trapezoid in u = ln G: x = u + a*[h(u, qo) + h(x, qn)], h(x, q) = exp(m(x - s)) (q - exp(x))
        c = u + a * np.exp(m * (u - s)) * (qo - np.exp(u))
        x = u
        ok = False
        for _ in range(50):
            fac = a * np.exp(m * (x - s))
            ex = np.exp(x)
            fx = x - c - fac * (qn - ex)
            dfx = 1.0 + fac * ((m + 1.0) * ex - m * qn)
            if not dfx > 0.0:
                return g, i
            dx = fx / dfx
            x -= dx
            if abs(dx) < 1e-12:
                ok = True
                break
        if not (ok and np.isfinite(x)):
            return g, i
        u = x
        g[i] = np.exp(u)
    return g, -1


def g_kernel_memory(q, beta, g0, dt, q_ref, m):
    """Antecedent outflow ``G`` (cfs) under the memory law with exponent ``m``.

    Implicit trapezoid in ``ln G`` solved by Newton's method; ``m = 0`` is the
    step of :func:`mrzecest.ec_boundary.g_kernel`.

    Parameters
    ----------
    q : array-like
        Area-adjusted outflow ``Qc`` (cfs) at each step; may be zero or negative.
    beta : float
        ``10**beta_log10`` (cfs s).
    g0 : float
        Initial ``G`` (cfs), > 0.
    dt : float
        Time step (s).
    q_ref : float
        Reference flow ``Q0`` (cfs), > 0; ``g_ref`` of the ssgam model.
    m : float
        Rate exponent from :func:`memory_m`.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        On non-finite forcing or a step whose Newton solve fails.
    """
    q = np.ascontiguousarray(q, dtype=np.float64)
    for name, v in (("beta", beta), ("g0", g0), ("dt", dt), ("q_ref", q_ref)):
        if not float(v) > 0.0:
            raise ValueError(f"{name} must be > 0, got {v}")
    if not np.isfinite(m):
        raise ValueError(f"m must be finite, got {m}")
    g, fail = _g_kernel_memory(q, float(beta), float(g0), float(dt), float(q_ref), float(m))
    if fail >= 0:
        raise ValueError(f"memory-law integration failed at step {fail} (q={q[fail - 1]:.6g}, "
                         f"{q[fail]:.6g}; G before={g[fail - 1]:.6g})")
    return g
