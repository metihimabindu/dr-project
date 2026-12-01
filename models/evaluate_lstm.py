
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras

LOOKBACK = 12
HORIZON = 3

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/zone_data.csv", parse_dates=["timestamp"])


def add_time_features(data):
    hour = data["timestamp"].dt.hour + data["timestamp"].dt.minute / 60
    dow = data["timestamp"].dt.dayofweek

    data["h_sin"] = np.sin(2 * np.pi * hour / 24)
    data["h_cos"] = np.cos(2 * np.pi * hour / 24)
    data["d_sin"] = np.sin(2 * np.pi * dow / 7)
    data["d_cos"] = np.cos(2 * np.pi * dow / 7)
    return data


def make_windows(X):
    xs, ys, starts = [], [], []

    for i in range(len(X) - LOOKBACK - HORIZON + 1):
        start = i + LOOKBACK
        xs.append(X[i:i + LOOKBACK])
        ys.append(X[start:start + HORIZON, :2].reshape(-1))
        starts.append(start)

    return np.asarray(xs), np.asarray(ys), np.asarray(starts)


def calculate_metrics(actual, predicted):
    error = actual - predicted
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2)))
    }


results = []

for zone, group in df.groupby("zone"):
    group = add_time_features(
        group.sort_values("timestamp").reset_index(drop=True)
    )

    values = group[["cpu", "memory"]].values
    split_row = int(len(group) * 0.7)

    # Fit the scaler on training-period observations only.
    scaler = MinMaxScaler().fit(values[:split_row])
    scaled = scaler.transform(values)

    features = np.hstack([
        scaled,
        group[["h_sin", "h_cos", "d_sin", "d_cos"]].values
    ])

    X, y, target_starts = make_windows(features)

    # Match the chronological split used during model training.
    test_mask = target_starts >= split_row
    X_test = X[test_mask]
    y_test = y[test_mask]

    if len(X_test) == 0:
        raise ValueError(f"No test windows for zone {zone}")

    model_path = f"models/lstm_zone_{zone}.keras"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing saved model: {model_path}")

    # Load and evaluate the existing model; do not retrain it.
    model = keras.models.load_model(model_path, compile=False)
    predicted_scaled = model.predict(X_test, verbose=0)

    predicted = scaler.inverse_transform(
        predicted_scaled.reshape(-1, 2)
    ).reshape(-1, HORIZON, 2)

    actual = scaler.inverse_transform(
        y_test.reshape(-1, 2)
    ).reshape(-1, HORIZON, 2)

    # Compare against a simple baseline that repeats the last observation.
    last_value = scaler.inverse_transform(X_test[:, -1, :2])
    naive = np.repeat(last_value[:, None, :], HORIZON, axis=1)

    row = {
        "zone": zone,
        "test_windows": len(X_test),
        "cpu_MAE": calculate_metrics(
            actual[:, :, 0], predicted[:, :, 0]
        )["MAE"],
        "cpu_RMSE": calculate_metrics(
            actual[:, :, 0], predicted[:, :, 0]
        )["RMSE"],
        "memory_MAE": calculate_metrics(
            actual[:, :, 1], predicted[:, :, 1]
        )["MAE"],
        "memory_RMSE": calculate_metrics(
            actual[:, :, 1], predicted[:, :, 1]
        )["RMSE"],
        "naive_cpu_MAE": calculate_metrics(
            actual[:, :, 0], naive[:, :, 0]
        )["MAE"],
        "naive_cpu_RMSE": calculate_metrics(
            actual[:, :, 0], naive[:, :, 0]
        )["RMSE"],
        "naive_memory_MAE": calculate_metrics(
            actual[:, :, 1], naive[:, :, 1]
        )["MAE"],
        "naive_memory_RMSE": calculate_metrics(
            actual[:, :, 1], naive[:, :, 1]
        )["RMSE"],
    }

    results.append(row)
    print(f"Evaluated zone {zone}: {len(X_test)} test windows")

output = pd.DataFrame(results).sort_values("zone").round(4)
output.to_csv("results/lstm_existing_model_metrics.csv", index=False)

print("\nLSTM evaluation results:")
print(output.to_string(index=False))
print("\nSaved: results/lstm_existing_model_metrics.csv")
