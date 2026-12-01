
import pandas as pd
from pathlib import Path

source = Path("live_request_benchmark.csv")
output = Path("live_request_summary.csv")

df = pd.read_csv(source)
rows = []

for phase, group in df.groupby("phase"):
    latency = group["latency_ms"]
    successful = (group["http_status"] == 200).sum()
    total = len(group)

    rows.append({
        "phase": phase,
        "total_requests": total,
        "successful_requests": successful,
        "success_rate_percent": round(100 * successful / total, 2),
        "mean_latency_ms": round(latency.mean(), 2),
        "median_latency_ms": round(latency.median(), 2),
        "p95_latency_ms": round(latency.quantile(0.95), 2),
        "min_latency_ms": round(latency.min(), 2),
        "max_latency_ms": round(latency.max(), 2),
    })

summary = pd.DataFrame(rows)
summary.to_csv(output, index=False)

print(summary.to_string(index=False))
print(f"\nSaved: {output.resolve()}")
