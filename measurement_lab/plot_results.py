
import pandas as pd
import matplotlib.pyplot as plt

# Load actual experimental results
failures = pd.read_csv("failover_results.csv")
resources = pd.read_csv("resource_metrics.csv")

# Exclude the first normal-stop trial
failures = failures.iloc[1:].copy()
failures["recovery_time_seconds"] = pd.to_numeric(
    failures["recovery_time_seconds"], errors="coerce"
)
failures = failures.dropna(subset=["recovery_time_seconds"])

# Chart 1: Failover time per trial
plt.figure(figsize=(8, 5))
plt.bar(
    range(1, len(failures) + 1),
    failures["recovery_time_seconds"]
)
plt.xlabel("Immediate-stop trial")
plt.ylabel("Measured recovery time (seconds)")
plt.title("Local Docker Failover Time")
plt.xticks(range(1, len(failures) + 1))
plt.tight_layout()
plt.savefig("failover_chart.png", dpi=300)
plt.close()

# Convert resource metrics to numeric values
for column in ["cpu_percent", "memory_percent"]:
    resources[column] = pd.to_numeric(
        resources[column], errors="coerce"
    )

averages = resources.groupby("container")[
    ["cpu_percent", "memory_percent"]
].mean()

# Chart 2: Average CPU usage
plt.figure(figsize=(9, 5))
averages["cpu_percent"].plot(kind="bar")
plt.xlabel("Docker container")
plt.ylabel("Average CPU usage (%)")
plt.title("Average CPU Usage Under Generated Workload")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("cpu_usage_chart.png", dpi=300)
plt.close()

print("Charts saved:")
print("failover_chart.png")
print("cpu_usage_chart.png")
print("\nFailover statistics:")
print(failures["recovery_time_seconds"].describe().round(4))
print("\nAverage resource usage:")
print(averages.round(3))
