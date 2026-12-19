from datetime import timedelta


def pace_to_str(pace):
    minutes = int(pace)
    seconds = int(round((pace - minutes) * 60))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes}:{seconds:02d}"


def format_seconds_to_hhmmss(seconds):
    td = timedelta(seconds=int(seconds))
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes}:{secs:02d}"


def tuple_to_minutes(t):
    if len(t) == 2:
        minutes, seconds = t
        return minutes + seconds / 60
    elif len(t) == 3:
        hours, minutes, seconds = t
        return hours * 60 + minutes + seconds / 60
    else:
        raise ValueError("Unexpected tuple length")


def km_pr_hour(speed_mps):
    """
    Convert speed from meters per second to kilometers per hour.

    Args:
        speed_mps (float or array-like): Speed in meters per second.

    Returns:
        float or array-like: Speed in kilometers per hour.
    """
    return 3.6 * speed_mps  # km per hour
