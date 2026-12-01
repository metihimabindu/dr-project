
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("results/lstm_existing_model_metrics.csv")
os.makedirs("results", exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
x = np.arange(len(df))
width = 0.35

charts = [
    ("cpu_MAE", "naive_cpu_MAE", "CPU prediction MAE"),
    ("memory_MAE", "naive_memory_MAE", "Memory prediction MAE"),
]

for ax, (lstm_col, naive_col, title) in zip(axes, charts):
    ax.bar(x - width / 2, df[lstm_col], width, label="LSTM")
    ax.bar(x + width / 2, df[naive_col], width, label="Naive baseline")
    ax.set_title(title)
    ax.set_xlabel("Recovery zone")
    ax.set_ylabel("MAE (percentage points)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["zone"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("results/lstm_prediction_mae_comparison.png", dpi=300)
plt.close()

print("Saved: results/lstm_prediction_mae_comparison.png")
