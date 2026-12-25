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


def longest_useful_time(cs: float, fatigue: float) -> float:
    """Duration (s) where the distance max_speed(T) * T peaks; past it, going longer covers less.

    d/dT [cs*T + D' - A*T*ln(T/T*)] = cs - A*(ln(T/T*) + 1) = 0 gives T* * exp(cs/A - 1).
    """
    if fatigue <= 0:
        return math.inf
    return settings.T_STAR_S * math.exp(max(cs / fatigue - 1, 0.0))


def race_time(dist_m: float, cs: float, d_prime: float, fatigue: float) -> float:
    """Time (s) to run dist_m flat out, or inf if the curve never reaches dist_m.

    Solves dist = max_speed(T) * T by bisection on the rising part of the curve only.
    """
    lo, hi = 30.0, min(8 * 3600.0, longest_useful_time(cs, fatigue))
    if max_speed(hi, cs, d_prime, fatigue) * hi < dist_m:
        return math.inf
    for _ in range(100):
        t = 0.5 * (lo + hi)
        if max_speed(t, cs, d_prime, fatigue) * t > dist_m:
            hi = t
        else:
            lo = t
    return 0.5 * (lo + hi)
