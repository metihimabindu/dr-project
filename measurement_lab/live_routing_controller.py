
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from statistics import median

NODES = {
    "node-A": {
        "host": "app1",
        "container": "measurement_lab-app1-1",
    },
    "node-B": {
        "host": "app2",
        "container": "measurement_lab-app2-1",
    },
}

ROUTER = "measurement_lab-router-1"
CONFIG = Path("nginx.conf")
LOG = Path("live_routing_decisions.csv")

FEEDBACK = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "live_failover_feedback.csv"
)

DEFAULT_HOLD_SECONDS = 5.0
MIN_HOLD_SECONDS = 1.0
MAX_HOLD_SECONDS = 30.0
SWITCH_THRESHOLD = 5.0


def run(command, timeout=5):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def healthy(host):
    try:
        result = run([
            "docker", "exec", ROUTER,
            "wget", "-qO-", f"http://{host}:5000/health",
        ])

        data = (
            json.loads(result.stdout)
            if result.returncode == 0
            else {}
        )
        return data.get("status") == "healthy"

    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
    ):
        return False


def resources(container):
    try:
        result = run([
            "docker", "stats", "--no-stream",
            "--format", "{{.CPUPerc}},{{.MemPerc}}",
            container,
        ])

        if result.returncode != 0:
            return None

        cpu, memory = (
            result.stdout.strip()
            .replace("%", "")
            .split(",")
        )

        return float(cpu), float(memory)

    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
    ):
        return None


def learned_hold_seconds():
    """Derive a bounded hold-down from successful measured trials."""
    try:
        with FEEDBACK.open(
            newline="",
            encoding="utf-8",
        ) as f:
            rows = csv.DictReader(f)

            outages = [
                float(row["observed_outage_seconds"])
                for row in rows
                if row.get("outcome") == "success"
                and row.get("observed_outage_seconds")
            ]

        if not outages:
            return DEFAULT_HOLD_SECONDS

        value = median(outages)

        return max(
            MIN_HOLD_SECONDS,
            min(value, MAX_HOLD_SECONDS),
        )

    except (OSError, ValueError, KeyError):
        print(
            "Feedback unavailable or invalid; "
            f"using default hold-down of {DEFAULT_HOLD_SECONDS}s."
        )
        return DEFAULT_HOLD_SECONDS


def make_config(primary):
    return f"""worker_processes auto;

events {{
    worker_connections 1024;
}}

http {{
    server {{
        listen 80;

        location / {{
            proxy_pass http://{primary}:5000;
            proxy_connect_timeout 2s;
            proxy_read_timeout 30s;
            proxy_next_upstream error timeout http_502 http_503 http_504;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
        }}
    }}
}}
"""


def apply_route(primary):
    old_config = CONFIG.read_text(encoding="utf-8")

    try:
        CONFIG.write_text(
            make_config(primary),
            encoding="utf-8",
        )

        test = run([
            "docker", "exec", ROUTER,
            "nginx", "-t",
        ])

        if test.returncode != 0:
            CONFIG.write_text(
                old_config,
                encoding="utf-8",
            )
            print("Nginx validation failed; restored previous config.")
            print(test.stderr or test.stdout)
            return False

        reload_result = run([
            "docker", "exec", ROUTER,
            "nginx", "-s", "reload",
        ])

        if reload_result.returncode != 0:
            CONFIG.write_text(
                old_config,
                encoding="utf-8",
            )
            print("Nginx reload failed; restored previous config.")
            print(reload_result.stderr or reload_result.stdout)
            return False

        print(f"Traffic route updated: {primary} is primary.")
        return True

    except (
        OSError,
        subprocess.SubprocessError,
    ) as error:
        CONFIG.write_text(
            old_config,
            encoding="utf-8",
        )
        print(f"Routing update failed: {error}")
        return False


def main():
    if not CONFIG.exists():
        print("nginx.conf not found. Run from measurement_lab.")
        return

    config_text = CONFIG.read_text(encoding="utf-8")

    if "proxy_pass http://app1:5000" in config_text:
        selected = "node-A"
    elif "proxy_pass http://app2:5000" in config_text:
        selected = "node-B"
    else:
        raise SystemExit(
            "Could not identify the initial Nginx route."
        )

    feedback_hold_seconds = learned_hold_seconds()
    last_route_change = time.monotonic()

    new_log = not LOG.exists() or LOG.stat().st_size == 0

    with LOG.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        if new_log:
            writer.writerow([
                "timestamp",
                "node",
                "healthy",
                "cpu_percent",
                "memory_percent",
                "selected_primary",
                "route_updated",
            ])

        print("Live routing controller started. Ctrl+C to stop.")
        print(f"Initial primary: {selected}")
        print(
            "Feedback-derived healthy-node hold-down: "
            f"{feedback_hold_seconds:.3f} seconds"
        )

        try:
            while True:
                cycle_start = time.perf_counter()

                timestamp = datetime.now().astimezone().isoformat(
                    timespec="seconds"
                )

                candidates = []
                observations = {}

                for node, info in NODES.items():
                    is_healthy = healthy(info["host"])
                    usage = resources(info["container"])

                    cpu, memory = (
                        usage if usage is not None
                        else (None, None)
                    )

                    observations[node] = (
                        is_healthy,
                        cpu,
                        memory,
                    )

                    if is_healthy and usage is not None:
                        score = (cpu + memory) / 2
                        candidates.append((
                            score,
                            node,
                            info["host"],
                        ))

                route_updated = False

                if candidates:
                    best_score, best_node, best_host = min(
                        candidates
                    )

                    current = next(
                        (
                            item for item in candidates
                            if item[1] == selected
                        ),
                        None,
                    )

                    # Fail over immediately if the selected node
                    # is unhealthy or has no valid resource readings.
                    should_switch = current is None

                    if current is not None:
                        challenger_is_better = (
                            current[0] - best_score
                            > SWITCH_THRESHOLD
                        )

                        hold_down_elapsed = (
                            time.monotonic() - last_route_change
                            >= feedback_hold_seconds
                        )

                        # Healthy-node changes must pass both
                        # the score threshold and hold-down period.
                        should_switch = (
                            challenger_is_better
                            and hold_down_elapsed
                        )

                    if should_switch:
                        if apply_route(best_host):
                            selected = best_node
                            last_route_change = time.monotonic()
                            route_updated = True
                        else:
                            print(
                                "Route update failed; "
                                "retaining last selection."
                            )

                else:
                    print(
                        "No healthy target with valid resource readings."
                    )

                for node, (
                    is_healthy,
                    cpu,
                    memory,
                ) in observations.items():
                    writer.writerow([
                        timestamp,
                        node,
                        is_healthy,
                        cpu,
                        memory,
                        selected or "NONE",
                        route_updated if node == selected else False,
                    ])

                    print(
                        f"{node}: healthy={is_healthy}, "
                        f"CPU={cpu}, memory={memory}, "
                        f"primary={selected or 'NONE'}"
                    )

                file.flush()

                cycle_duration = (
                    time.perf_counter() - cycle_start
                )
                print(
                    "Controller cycle duration: "
                    f"{cycle_duration:.3f} seconds"
                )

                remaining = max(0, 1.0 - cycle_duration)
                time.sleep(remaining)

        except KeyboardInterrupt:
            print(f"\nStopped. Log saved to {LOG.resolve()}")


if __name__ == "__main__":
    main()
