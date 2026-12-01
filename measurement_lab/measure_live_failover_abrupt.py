
"""Measure end-to-end failover on the local Docker testbed."""
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

URL = "http://localhost:8080/health"
PRIMARY_CONTAINER = "measurement_lab-app1-1"
CONTROLLER_LOG = Path("live_routing_decisions.csv")
OUTPUT = Path("live_failover_abrupt_test.csv")
MAX_WAIT_SECONDS = 45
PROBE_TIMEOUT_SECONDS = 1


def check_health():
    started = time.perf_counter()
    try:
        with urlopen(URL, timeout=PROBE_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
            return (
                response.status,
                payload.get("instance", "unknown"),
                (time.perf_counter() - started) * 1000,
            )
    except Exception:
        return 0, "unavailable", (time.perf_counter() - started) * 1000


def main():
    if not CONTROLLER_LOG.exists():
        raise SystemExit(
            "Controller log missing. Start live_routing_controller.py first."
        )

    age = time.time() - CONTROLLER_LOG.stat().st_mtime
    if age > 20:
        raise SystemExit(
            f"Controller log is {age:.1f}s old. Start the controller "
            "and wait for fresh log entries. No container was stopped."
        )

    status, instance, _ = check_health()
    if status != 200 or instance != "node-A":
        raise SystemExit(
            f"Expected node-A before testing; got {instance}, HTTP {status}. "
            "Restore node-A and route to it first. No container was stopped."
        )

    print("Preconditions passed. Starting failover measurement.", flush=True)
    print("Stopping node-A abruptly...", flush=True)

    start = time.perf_counter()
    stop_process = subprocess.Popen(
        ["docker", "stop", "--time", "0", PRIMARY_CONTAINER],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    rows = []
    recovered_at = None
    recovered_latency = None

    try:
        deadline = start + MAX_WAIT_SECONDS

        while time.perf_counter() < deadline:
            status, instance, latency_ms = check_health()
            elapsed = time.perf_counter() - start

            rows.append({
                "timestamp": datetime.now().astimezone().isoformat(),
                "elapsed_seconds": round(elapsed, 4),
                "http_status": status,
                "instance": instance,
                "latency_ms": round(latency_ms, 2),
            })

            if status == 200 and instance == "node-B":
                recovered_at = elapsed
                recovered_latency = latency_ms
                break

            time.sleep(0.1)

    finally:
        try:
            stop_stdout, stop_stderr = stop_process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            stop_process.kill()
            stop_stdout, stop_stderr = stop_process.communicate()

        with OUTPUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "timestamp", "elapsed_seconds", "http_status",
                "instance", "latency_ms"
            ])
            writer.writeheader()
            writer.writerows(rows)

        print("Starting node-A again...", flush=True)
        restore = subprocess.run(
            ["docker", "start", PRIMARY_CONTAINER],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if restore.returncode != 0:
            print("WARNING: node-A restart failed:", restore.stderr, flush=True)

    if recovered_at is None:
        print(f"Node-B did not respond within {MAX_WAIT_SECONDS} seconds.")
    else:
        print(f"Observed failover duration: {recovered_at:.3f} seconds")
        print(f"First node-B response latency: {recovered_latency:.2f} ms")

    print(f"Probes recorded: {len(rows)}")
    print(f"Results saved to: {OUTPUT.resolve()}")
    print("Docker stop output:", stop_stdout.strip())
    if stop_stderr.strip():
        print("Docker stop message:", stop_stderr.strip())


if __name__ == "__main__":
    main()
