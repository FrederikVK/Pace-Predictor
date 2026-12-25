"""The speed-duration curve and race times."""

import math

from models.cs_kalman import settings


def max_speed(t_s: float, cs: float, d_prime: float, fatigue: float) -> float:
    """Highest average speed (m/s) that can be held for t_s seconds."""
    return cs + d_prime / t_s - fatigue * math.log(max(t_s / settings.T_STAR_S, 1.0))


def cs_from_effort(dist_m: float, t_s: float, d_prime: float, fatigue: float) -> float:
    """CS implied by a maximal effort over dist_m in t_s seconds."""
    return (dist_m - d_prime) / t_s + fatigue * math.log(
        max(t_s / settings.T_STAR_S, 1.0)
    )


def race_time(dist_m: float, cs: float, d_prime: float, fatigue: float) -> float:
    """Time (s) to run dist_m flat out: solves dist = max_speed(T) * T by bisection."""
    lo, hi = 30.0, 8 * 3600.0
    for _ in range(100):
        t = 0.5 * (lo + hi)
        if max_speed(t, cs, d_prime, fatigue) * t > dist_m:
            hi = t
        else:
            lo = t
    return 0.5 * (lo + hi)
