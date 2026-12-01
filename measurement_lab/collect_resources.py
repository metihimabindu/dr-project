
import csv
import subprocess
import threading
import time
from datetime import datetime

import requests

URL = "http://localhost:8080/work?delay_ms=100"
OUTPUT = "resource_metrics.csv"
SAMPLES = 30
INTERVAL = 2

stop_load = threading.Event()


def generate_load():
    while not stop_load.is_set():
        try:
            requests.get(URL, timeout=2)
        except requests.RequestException:
            pass


def main():
    load_thread = threading.Thread(
        target=generate_load,
        daemon=True
    )
    load_thread.start()

    print("Collecting CPU and memory metrics...")
    print(f"Samples: {SAMPLES}, interval: {INTERVAL} seconds")

    try:
        with open(OUTPUT, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "timestamp",
                "sample",
                "container",
                "cpu_percent",
                "memory_usage",
                "memory_percent"
            ])

            for sample in range(1, SAMPLES + 1):
                result = subprocess.run(
                    [
                        "docker", "stats", "--no-stream",
                        "--format",
                        "{{.Name}},{{.CPUPerc}},"
                        "{{.MemUsage}},{{.MemPerc}}"
                    ],
                    capture_output=True,
                    text=True,
                    check=True
                )

                timestamp = datetime.now().isoformat(
                    timespec="seconds"
                )

                for line in result.stdout.splitlines():
                    parts = line.split(",", 3)

                    if len(parts) != 4:
                        continue

                    name, cpu, memory, mem_percent = parts

                    writer.writerow([
                        timestamp,
                        sample,
                        name,
                        cpu.replace("%", ""),
                        memory,
                        mem_percent.replace("%", "")
                    ])

                file.flush()
                print(f"Recorded sample {sample}/{SAMPLES}")
                time.sleep(INTERVAL)

    finally:
        stop_load.set()
        load_thread.join(timeout=3)

    print(f"\nFinished. Results saved to {OUTPUT}")


if __name__ == "__main__":
    main()
