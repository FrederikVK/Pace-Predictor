"""Fit the CS Kalman model and write its outputs to models/output/.

uv run python -m models.cs_kalman.run              # fit and export
uv run python -m models.cs_kalman.run --backtest   # also the out-of-sample backtest (~2 min)
"""

import argparse
import math
from pathlib import Path

from models.cs_kalman import model

OUT = Path("models/output")


def fmt(s: float) -> str:
    if not math.isfinite(s):
        return "-"
    s = round(s)
    h, m, r = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{r:02d}" if h else f"{m}:{r:02d}"


def main(backtest: bool = False) -> None:
    data = model.load_data()
    x = model.build_inputs(data)
    print(
        f"{x.obs.filter(x.obs['kind'] == 'pulse').height} pulse runs, {int(x.is_max.sum())} maximal efforts, {x.n_weeks} weeks"
    )
    theta = model.fit(x)
    s = model.states(theta, x)
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "weekly": model.weekly_table(s, x),
        "races": model.race_table(s),
        "params": model.params_table(theta, s),
        "max_efforts": model.max_effort_table(s, x),
    }
    for name, df in tables.items():
        df.write_parquet(OUT / f"cs_kalman_{name}.parquet")
    q = s["q"]
    print(
        f"CS now {fmt(1000 / math.exp(s['filtered'][-1]))}/km ± {100 * 1.645 * math.sqrt(s['filtered_var'][-1]):.1f} %, "
        f"D' {q['d_prime']:.0f} m, +{100 * q['b']:.1f} % CS per 10 TSS/day, form half-life {math.log(0.5) / math.log(q['rho']):.1f} weeks"
    )
    for r in tables["races"].iter_rows(named=True):
        print(
            f"  {r['distance']:14s} {fmt(r['time_s']):>8s}  ({fmt(r['fast_s'])}-{fmt(r['slow_s'])}, {r['kind']})"
        )
    if backtest:
        bt = model.backtest(x, data)
        if not bt["origins"]:
            print("backtest skipped: too few weeks of data for one origin")
            return
        print(
            f"backtest ({bt['origins']} origins): log density {bt['log_density']:.3f} per reading; weekly level MAE "
            + ", ".join(
                f"{h} wk {v:.1f} %"
                for h, v in bt["mae_pct"].items()
                if h in (1, 4, 8, 12)
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backtest", action="store_true")
    main(p.parse_args().backtest)
