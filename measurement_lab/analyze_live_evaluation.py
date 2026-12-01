
from pathlib import Path
import pandas as pd
import statistics

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "measurement_lab"
OUT = ROOT / "results" / "live_evaluation_summary.csv"

rows = []
trial_results = []


def add(metric, value, note):
    rows.append({
        "metric": metric,
        "value": value,
        "notes": note
    })


# 1. Successful abrupt-failover trials
trial_files = [
    "live_failover_abrupt_run1.csv",
    "live_failover_abrupt_run2.csv",
    "live_failover_abrupt_run4.csv",
]

for filename in trial_files:
    path = LAB / filename

    if not path.exists():
        print(f"WARNING: Missing trial file: {filename}")
        continue

    f = pd.read_csv(path)

    required = {
        "elapsed_seconds", "http_status", "instance", "latency_ms"
    }
    if not required.issubset(f.columns):
        print(f"WARNING: Invalid columns in {filename}; skipped.")
        continue

    f["elapsed_seconds"] = pd.to_numeric(
        f["elapsed_seconds"], errors="coerce"
    )
    f["http_status"] = pd.to_numeric(
        f["http_status"], errors="coerce"
    )
    f["latency_ms"] = pd.to_numeric(
        f["latency_ms"], errors="coerce"
    )

    first_failure = f.index[
        f["http_status"].ne(200) | f["http_status"].isna()
    ]

    if len(first_failure) == 0:
        print(f"WARNING: No failed probe in {filename}; skipped.")
        continue

    failure_idx = first_failure[0]
    failure_time = f.loc[failure_idx, "elapsed_seconds"]

    later = f.loc[f.index > failure_idx]
    recovered = later[
        later["http_status"].eq(200)
        & later["instance"].eq("node-B")
    ]

    if recovered.empty:
        print(f"WARNING: No successful node-B recovery in {filename}.")
        continue

    first = recovered.iloc[0]
    outage = float(first["elapsed_seconds"] - failure_time)

    result = {
        "trial": filename,
        "probes": len(f),
        "observed_outage_s": round(outage, 4),
        "node_B_response_latency_ms": round(
            float(first["latency_ms"]), 2
        ),
    }
    trial_results.append(result)

    add(f"{filename}_probe_count", len(f),
        "Probes recorded in this successful trial")
    add(f"{filename}_observed_outage_s", round(outage, 4),
        "First failed probe to first subsequent HTTP 200 from node-B")
    add(f"{filename}_node_B_latency_ms",
        round(float(first["latency_ms"]), 2),
        "Latency of first successful node-B response")


# Summary statistics across successful trials
if trial_results:
    outages = [x["observed_outage_s"] for x in trial_results]

    add("successful_failover_trials", len(trial_results),
        "Only trials with a recorded node-B recovery")
    add("mean_observed_outage_s", round(statistics.mean(outages), 4),
        "Arithmetic mean across successful trials")
    add("median_observed_outage_s",
        round(statistics.median(outages), 4),
        "Median across successful trials")
    add("minimum_observed_outage_s", round(min(outages), 4),
        "Minimum across successful trials")
    add("maximum_observed_outage_s", round(max(outages), 4),
        "Maximum across successful trials")
else:
    add("successful_failover_trials", 0,
        "No valid successful trial files found")


# 2. Resource measurements from a separate sampling run
resource_path = LAB / "resource_metrics.csv"

if resource_path.exists():
    r = pd.read_csv(resource_path)

    for container, group in r.groupby("container"):
        add(f"{container}_mean_cpu_percent",
            round(group["cpu_percent"].mean(), 4),
            f"Mean of {len(group)} recorded samples; separate run")
        add(f"{container}_mean_memory_percent",
            round(group["memory_percent"].mean(), 4),
            f"Mean of {len(group)} recorded samples; separate run")
else:
    print("WARNING: resource_metrics.csv not found.")


# 3. Existing cumulative TOPSIS controller log
controller_path = LAB / "live_topsis_decisions.csv"

if controller_path.exists():
    d = pd.read_csv(controller_path)

    add("controller_log_observations", len(d),
        "Cumulative log; may include multiple runs")

    if "route_updated" in d.columns:
        updates = (
            d["route_updated"].astype(str).str.lower().eq("true").sum()
        )
        add("controller_log_route_updates", int(updates),
            "Cumulative count; not necessarily one run")


# 4. Save evaluation summary
OUT.parent.mkdir(parents=True, exist_ok=True)
summary = pd.DataFrame(rows)
summary.to_csv(OUT, index=False)

print("\nLIVE EVALUATION SUMMARY")
print(summary.to_string(index=False))

if trial_results:
    print("\nSUCCESSFUL FAILOVER TRIALS")
    print(pd.DataFrame(trial_results).to_string(index=False))

print(f"\nSaved evaluation summary: {OUT}")
