"""Run one live failover trial and record its measured outcome."""
import csv
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
RAW = ROOT / "live_failover_abrupt_test.csv"
RESULTS = PROJECT / "results"
FEEDBACK = RESULTS / "live_failover_feedback.csv"

FIELDS = [
    "recorded_at_utc",
    "source",
    "source_file",
    "source_node",
    "destination_node",
    "observed_outage_seconds",
    "destination_response_latency_ms",
    "outcome",
    "environment",
    "cost_status",
    "carbon_status",
]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Record the start time to distinguish fresh probe data from stale data.
    started_ns = time.time_ns()

    # Run the existing real Docker failover measurement.
    result = subprocess.run(
        [sys.executable, "measure_live_failover_abrupt.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, file=sys.stderr)

    match_outage = re.search(
        r"Observed failover duration:\s*([\d.]+)\s*seconds",
        result.stdout,
    )
    match_latency = re.search(
        r"First node-B response latency:\s*([\d.]+)\s*ms",
        result.stdout,
    )

    # Archive fresh raw probes regardless of whether the trial succeeded.
    archive = None

    if RAW.exists() and RAW.stat().st_mtime_ns >= started_ns:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        archive = RESULTS / f"live_failover_abrupt_{stamp}.csv"

        shutil.copy2(RAW, archive)
        print(f"Archived raw probes: {archive}")

    else:
        print("No fresh raw probe CSV was produced.")

    # A failed or incomplete attempt must never update successful feedback.
    if (
        result.returncode != 0
        or match_outage is None
        or match_latency is None
    ):
        if archive is not None:
            print(
                "Attempt archived, but successful feedback was not updated."
            )
        else:
            print(
                "Raw evidence was not archived because no fresh CSV "
                "was detected. Check whether the measurement preconditions "
                "failed before probing began."
            )

        raise SystemExit(
            "Trial unsuccessful or incomplete. Feedback was not updated."
        )

    if archive is None:
        raise SystemExit(
            "Raw probe CSV missing or stale; feedback was not updated."
        )

    # Append feedback only after a successful measured failover.
    row = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "new_live_measurement",
        "source_file": archive.name,
        "source_node": "node-A",
        "destination_node": "node-B",
        "observed_outage_seconds": float(match_outage.group(1)),
        "destination_response_latency_ms": float(match_latency.group(1)),
        "outcome": "success",
        "environment": "local Docker testbed",
        "cost_status": "not measured",
        "carbon_status": "not measured",
    }

    new_file = not FEEDBACK.exists() or FEEDBACK.stat().st_size == 0

    with FEEDBACK.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if new_file:
            writer.writeheader()

        writer.writerow(row)

    print(f"Live feedback updated: {FEEDBACK}")
    print("Only a successful trial was added to feedback.")


if __name__ == "__main__":
    main()