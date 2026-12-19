"""Running formulas. CTL/ATL live in data/curate/metrics.py."""


def riegel_equivalent_speed(time_min, dist_km, target_dist_km=5, k=1.06):
    duration = (
        time_min * (target_dist_km / dist_km) ** k
    )  # time at target distance, still in minutes
    return target_dist_km / (duration / 60)  # speed in km/h (since duration/60 = hours)
