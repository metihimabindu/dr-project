
import pandas as pd
from pathlib import Path

baselines = ["paper", "topsis_basic", "cheapest", "carbon_only"]
metrics = {
    "w_avail": "higher is better",
    "crit_time": "lower is better",
    "cost_per_unit": "lower is better",
    "carbon_per_unit": "lower is better",
}

rows = []

for condition in ["no_drift", "drift", "stress"]:
    path = Path("results") / f"experiment_paired_t95_{condition}.csv"
    df = pd.read_csv(path)

    for baseline in baselines:
        match = df[df["vs"] == baseline]

        if match.empty:
            print(f"Missing baseline: {baseline} in {condition}")
            continue

        for metric, direction in metrics.items():
            difference = float(match.iloc[0][metric])
            half_width = float(match.iloc[0][f"{metric}_ci"])

            rows.append({
                "condition": condition,
                "baseline": baseline,
                "metric": metric,
                "difference_fb_minus_baseline": difference,
                "ci95_lower": difference - half_width,
                "ci95_upper": difference + half_width,
                "interpretation": direction,
            })

result = pd.DataFrame(rows)
result.to_csv("results/paper_key_comparisons.csv", index=False)

print(result.round(6).to_string(index=False))
print("\nSaved: results/paper_key_comparisons.csv")
