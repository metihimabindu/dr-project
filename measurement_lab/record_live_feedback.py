
"""Record verified local Docker failover measurements separately."""
import csv
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results"
OUTPUT = RESULTS / "live_failover_feedback.csv"
SUMMARY = RESULTS / "live_evaluation_summary.csv"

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
    if not SUMMARY.exists():
        raise SystemExit(f"Missing existing summary: {SUMMARY}")

    # Use only the already-verified successful trials.
    trials = [
        ("live_failover_abrupt_run1.csv", 9.2319, 26.71),
        ("live_failover_abrupt_run2.csv", 8.9891, 12.09),
        ("live_failover_abrupt_run4.csv", 9.1276, 27.81),
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    existing = set()

    if OUTPUT.exists():
        with OUTPUT.open(newline="", encoding="utf-8") as f:
            existing = {
                row["source_file"]
                for row in csv.DictReader(f)
            }

    new_rows = []
    for filename, outage, latency in trials:
        if filename in existing:
            continue

        new_rows.append({
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": "previously_verified_measurement",
            "source_file": filename,
            "source_node": "node-A",
            "destination_node": "node-B",
            "observed_outage_seconds": outage,
            "destination_response_latency_ms": latency,
            "outcome": "success",
            "environment": "local Docker testbed",
            "cost_status": "not measured",
            "carbon_status": "not measured",
        })

    write_header = not OUTPUT.exists() or OUTPUT.stat().st_size == 0
    with OUTPUT.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)

    print(f"New records added: {len(new_rows)}")
    print(f"Total records: {sum(1 for _ in csv.DictReader(OUTPUT.open(encoding='utf-8')))}")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
