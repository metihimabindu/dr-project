
import csv
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

URL = "http://localhost:8080/work?delay_ms=100"
OUTPUT = Path("live_request_benchmark.csv")


def measure(phase, count=30):
    with OUTPUT.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if f.tell() == 0:
            writer.writerow([
                "timestamp", "phase", "request_number",
                "http_status", "latency_ms"
            ])

        for i in range(1, count + 1):
            start = time.perf_counter()
            status = 0

            try:
                with urllib.request.urlopen(URL, timeout=5) as response:
                    status = response.status
                    response.read()
            except urllib.error.HTTPError as e:
                status = e.code
            except Exception:
                status = 0

            latency = (time.perf_counter() - start) * 1000

            writer.writerow([
                datetime.now().astimezone().isoformat(),
                phase, i, status, round(latency, 3)
            ])

            print(
                f"{phase} request {i:02d}: "
                f"HTTP {status}, {latency:.2f} ms"
            )

    print(f"Saved measurements to {OUTPUT.resolve()}")


if __name__ == "__main__":
    phase = input(
        "Enter phase name (normal or failover): "
    ).strip().lower()

    if phase not in {"normal", "failover"}:
        raise SystemExit("Enter normal or failover.")

    measure(phase)
