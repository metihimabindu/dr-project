
import pandas as pd
from pathlib import Path

metrics = {
    "w_avail": 1,
    "crit_time": -1,
    "cost_per_unit": -1,
    "carbon_per_unit": -1,
}

for condition in ["no_drift", "drift", "stress"]:
    path = Path("results") / f"experiment_paired_t95_{condition}.csv"
    df = pd.read_csv(path)

    print(f"\n=== {condition.upper()} ===")

    for metric, direction in metrics.items():
        difference = df[metric]
        half_width = df[f"{metric}_ci"]

        lower = difference - half_width
        upper = difference + half_width

        if direction == 1:
            favorable = lower > 0
            unfavorable = upper < 0
        else:
            favorable = upper < 0
            unfavorable = lower > 0

        inconclusive = ~(favorable | unfavorable)

        print(
            f"{metric}: "
            f"favorable={int(favorable.sum())}, "
            f"unfavorable={int(unfavorable.sum())}, "
            f"inconclusive={int(inconclusive.sum())}"
        )
