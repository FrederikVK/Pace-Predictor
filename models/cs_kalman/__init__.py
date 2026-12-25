"""Critical speed (CS) tracked week by week with a Kalman filter.

The model, in one line per part:

* Curve:  max speed over a duration T is CS + D'/T - A*ln(T/30 min) (last term only past 30 min).
* State:  log CS = mu + u.  mu = a + b * (42-day pulse-TSS from all sports), u = form beyond the
  load, an AR(1) that is forgotten with rho per week.
* Pulse:  every easy-to-moderate run (< 0.90 HRmax) is a noisy reading of log CS through the
  pulse line, after the pulse is corrected for heat, duration, prior intensity and fatigue.
  Its calibration may differ by sensor and drift slowly in time; a few odd runs get less weight
  (a two-part noise mixture).
* Maximal efforts (RPE >= 9, or RPE 8 with a high finishing pulse) run at an even pace are direct
  points on the curve, with their distance grade-adjusted.

Modules: ``hr_adjust`` (pulse correction), ``observations`` (one reading per run), ``load``
(training load), ``kalman`` (filter and smoother), ``curve`` (race times), ``model`` (fit,
forecast, outputs) and ``run`` (the command line entry point).
"""
