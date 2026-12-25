"""Constants for the CS Kalman model. Personal values come from the existing configs."""

from data import config as data_config
from models import config as model_config

HR_MAX = float(model_config.MAX_HR)  # bpm
HR_REST = float(data_config.RESTING_HR)  # bpm, pulse-TSS on days without a resting HR
LTHR = float(data_config.LTHR)  # bpm

# Pulse readings
HR_LOW, HR_HIGH = (
    0.65,
    0.95,
)  # steady segments used to fit the pulse correction (fraction of HRmax)
HR_OBS_MAX = 0.90  # readings of CS only below this: above CS the pulse saturates
CADENCE_LOCK_MAX = 0.10  # drop runs where the pulse seems locked to cadence
HARD_HR = 0.85  # "hard" time: pulse at or above this fraction of HRmax
BLOCK_DAYS = 28  # CS is held fixed inside blocks when the pulse correction is fitted

# Maximal efforts
MAX_MIN_S, MAX_MAX_S = 120, 4 * 3600
SHORT_MAX_S = 2700  # RPE 8 or missing RPE only counts up to 45 min
END_HR_RPE9 = (
    0.85  # finishing pulse (last 60 s, fraction of HRmax) needed with RPE >= 9
)
END_HR_RPE8 = 0.93  # ... with RPE 8
END_HR_NO_RPE = 0.935  # ... with no RPE
MIN_MINUTE_S = (
    30  # a minute counts in the steadiness check with at least this much data
)
SLOW_MINUTE_FRAC = (
    0.8  # "slow" minute: grade-adjusted speed below this share of the median
)
MAX_SLOW_SHARE = 0.05  # races here have <= 3 % slow minutes, interval sessions >= 9 %
TRACK_DISTANCES_M = (400, 800, 1000, 1500, 1609.34, 2000, 3000, 5000, 10000)
ROAD_DISTANCES_M = (5000, 10000, 21097.5, 42195)
TRACK_SNAP, ROAD_SNAP = (
    0.03,
    0.02,
)  # snap GPS distance to a standard one within this share

# Curve
T_STAR_S = 1800.0  # fatigue term starts after 30 min
D_PRIME_PRIOR = (180.0, 0.5)  # median (m) and sd of log
FATIGUE_PRIOR = (0.35, 1.0)  # median (m/s per ln unit) and sd of log

EFFORT_CS_LOG_MIN = (
    1.0  # m/s; below this an effort's log CS goes on linearly (see effort_log_cs)
)

# Load
LOAD_TAU_D = 42  # days
MAX_SAMPLE_GAP_S = 10  # a longer gap between pulse samples is a pause: count 10 s of it
LOAD_CENTER, LOAD_SCALE = 40.0, 10.0  # mu uses (L - 40) / 10

# Fit
THETA_BOUND = 20.0  # unconstrained parameters are clipped to +-this before transforms

# Noise
MAX_EFFORT_SD = 0.02  # race-day spread of a maximal effort (log CS)
OUTLIER_SCALE = 5.0  # odd runs: noise this many times larger
