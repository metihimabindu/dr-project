
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

URL = "http://localhost:8080/health"
CONTAINER = "measurement_lab-app1-1"
OUTPUT = Path("live_failover_duration_test.csv")


def check_health():
    started = time.perf_counter()
    try:
        with urlopen(URL, timeout=2) as response:
            data = json.loads(response.read().decode())
            return response.status, data.get("instance", "unknown"), (
                time.perf_counter() - started
            ) * 1000
    except Exception:
        return 0, "unavailable", (time.perf_counter() - started) * 1000


status, instance, _ = check_health()

if status != 200 or instance != "node-A":
    raise SystemExit(
        f"Expected node-A before the test; got {instance}, HTTP {status}. "
        "Restore node-A and restart the controller before retrying."
    )

print("Baseline confirmed: node-A is serving requests.")
print("Failure will start in 5 seconds...")
time.sleep(5)

rows = []
start = time.perf_counter()

# Start the failure without blocking the health-check loop.
stop_process = subprocess.Popen(
    ["docker", "stop", CONTAINER],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

print("node-A failure initiated. Monitoring for node-B...")

switched = False
deadline = time.perf_counter() + 30

while time.perf_counter() < deadline:
    status, instance, latency = check_health()
    elapsed = time.perf_counter() - start

    rows.append({
        "timestamp": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": round(elapsed, 4),
        "http_status": status,
        "instance": instance,
        "latency_ms": round(latency, 2),
    })

    if status == 200 and instance == "node-B":
        switched = True
        break

    time.sleep(0.1)

try:
    stdout, stderr = stop_process.communicate(timeout=15)
except subprocess.TimeoutExpired:
    stop_process.kill()
    stdout, stderr = stop_process.communicate()

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=[
        "timestamp", "elapsed_seconds", "http_status",
        "instance", "latency_ms"
    ])
    writer.writeheader()
    writer.writerows(rows)

if switched:
    print(f"Observed failover duration: {elapsed:.3f} seconds")
    print(f"First successful backup response: {instance}, HTTP {status}")
else:
    print("No successful node-B response observed within 30 seconds.")
    print("Inspect the controller output before retrying.")

print(f"Recorded {len(rows)} checks in {OUTPUT}")
print("Docker stop output:", stdout.strip())
if stderr.strip():
    print("Docker stop errors:", stderr.strip())
