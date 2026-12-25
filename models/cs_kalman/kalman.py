"""Scalar Kalman filter and RTS smoother for the form deviation u.

u_w = rho * u_{w-1} + eta,  eta ~ N(0, su^2)
z_i = u_{w(i)} + e_i,       e_i ~ N(0, r_i), or for pulse readings a two-part mixture
                            (1 - pi) N(0, r_i) + pi N(0, kappa^2 r_i) that gives odd runs less weight.
"""

import math

import numpy as np
from numba import njit

_LOG_2PI = math.log(2 * math.pi)


@njit(cache=True)
def _filter(week, z, r, robust, rho, su, pi, kappa, n_weeks, upto):
    """Compiled core of kalman_filter; see there."""
    n = len(z)
    ll, pm, pv = np.full(n, np.nan), np.zeros(n), np.zeros(n)
    up, pp, uf, pf = (
        np.zeros(n_weeks),
        np.zeros(n_weeks),
        np.zeros(n_weeks),
        np.zeros(n_weeks),
    )
    u, p = 0.0, su * su / (1 - rho * rho)
    j = 0
    for w in range(n_weeks):
        if w > 0:
            u, p = rho * u, rho * rho * p + su * su
        up[w], pp[w] = u, p
        while j < n and week[j] == w:
            v = z[j] - u
            s1 = p + r[j]
            pm[j], pv[j] = u, s1
            if robust[j] and pi > 0:
                s2 = p + kappa * kappa * r[j]
                l1 = math.log(1 - pi) - 0.5 * (_LOG_2PI + math.log(s1) + v * v / s1)
                l2 = math.log(pi) - 0.5 * (_LOG_2PI + math.log(s2) + v * v / s2)
                mx = max(l1, l2)
                ll[j] = mx + math.log(math.exp(l1 - mx) + math.exp(l2 - mx))
                g = math.exp(l2 - ll[j])
                r_eff = 1.0 / ((1 - g) / r[j] + g / (kappa * kappa * r[j]))
            else:
                ll[j] = -0.5 * (_LOG_2PI + math.log(s1) + v * v / s1)
                r_eff = r[j]
            if w < upto:
                k = p / (p + r_eff)
                u, p = u + k * v, (1 - k) * p
            j += 1
        uf[w], pf[w] = u, p
    return ll, pm, pv, up, pp, uf, pf


def kalman_filter(
    week: np.ndarray,
    z: np.ndarray,
    r: np.ndarray,
    robust: np.ndarray,
    rho: float,
    su: float,
    pi: float,
    kappa: float,
    n_weeks: int,
    upto: int | None = None,
) -> dict:
    """Filter in week order. Observations must be sorted by week. Readings in weeks >= upto are scored but not used.

    Returns per-observation predictive log density (``ll``), mean (``pm``) and variance (``pv``),
    and per week the predicted (``up``, ``Pp``) and filtered (``uf``, ``Pf``) moments of u.
    Compiled with numba (the first call in a fresh cache compiles, about a second).
    """
    ll, pm, pv, up, pp, uf, pf = _filter(
        np.ascontiguousarray(week, dtype=np.int64),
        np.ascontiguousarray(z, dtype=np.float64),
        np.ascontiguousarray(r, dtype=np.float64),
        np.ascontiguousarray(robust, dtype=np.bool_),
        float(rho),
        float(su),
        float(pi),
        float(kappa),
        int(n_weeks),
        int(n_weeks if upto is None else upto),
    )
    return {"ll": ll, "pm": pm, "pv": pv, "up": up, "Pp": pp, "uf": uf, "Pf": pf}


@njit(cache=True)
def _smooth(uf, pf, up, pp, rho):
    us, ps = uf.copy(), pf.copy()
    for w in range(len(us) - 2, -1, -1):
        jg = rho * pf[w] / pp[w + 1]
        us[w] = uf[w] + jg * (us[w + 1] - up[w + 1])
        ps[w] = pf[w] + jg * jg * (ps[w + 1] - pp[w + 1])
    return us, ps


def rts_smoother(out: dict, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed mean and variance of u per week, using all data."""
    return _smooth(out["uf"], out["Pf"], out["up"], out["Pp"], float(rho))
