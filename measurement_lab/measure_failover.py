
import subprocess
import time
import requests
import csv
from datetime import datetime

URL = "http://localhost:8080/health"
CONTAINER = "measurement_lab-app1-1"
RESULT_FILE = "failover_results.csv"


def check_health():
    try:
        response = requests.get(URL, timeout=1)
        return response.status_code == 200
    except requests.RequestException:
        return False


def run_command(command):
    subprocess.run(command, check=True, shell=True)


def main():
    print("Checking initial health...")

    if not check_health():
        print("Router is not healthy. Check Docker Compose first.")
        return

    print("Initial health check passed.")
    input("Press Enter to stop node A and start the measurement...")

    start = time.perf_counter()
    run_command(f"docker stop --timeout 0 {CONTAINER}")
    recovered = False
    recovery_time = None

    while time.perf_counter() - start < 30:
        if check_health():
            recovery_time = time.perf_counter() - start
            recovered = True
            break
        time.sleep(0.05)

    with open(RESULT_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        if file.tell() == 0:
            writer.writerow([
                "timestamp",
                "failed_node",
                "recovered",
                "recovery_time_seconds"
            ])

        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            "node-A",
            recovered,
            round(recovery_time, 4) if recovered else ""
        ])

    print("Recovered:", recovered)
    print("Measured time (seconds):", recovery_time)
    print("Results saved to:", RESULT_FILE)

    run_command(f"docker start {CONTAINER}")
    print("Node A restarted.")


if __name__ == "__main__":
    main()
