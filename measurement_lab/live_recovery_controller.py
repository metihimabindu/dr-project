
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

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
LOG = Path("live_topsis_decisions.csv")

POLL_INTERVAL = 3
SWITCH_THRESHOLD = 0.05
SWITCH_CONFIRMATIONS = 3
MIN_ROUTE_HOLD_SECONDS = 30


def run(command, timeout=5):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def get_health(host):
    """Return True only when the node reports healthy JSON."""
    try:
        result = run([
            "docker", "exec", ROUTER,
            "wget", "-qO-", f"http://{host}:5000/health",
        ])

        if result.returncode != 0:
            return False

        data = json.loads(result.stdout)
        return data.get("status") == "healthy"

    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
    ):
        return False


def get_resources(container):
    """Read measured CPU and memory percentages from Docker."""
    try:
        result = run([
            "docker", "stats", "--no-stream",
            "--format", "{{.CPUPerc}},{{.MemPerc}}",
            container,
        ])

        if result.returncode != 0:
            return None

        values = result.stdout.strip().replace("%", "").split(",")

        if len(values) != 2:
            return None

        cpu, memory = map(float, values)
        return cpu, memory

    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
    ):
        return None


def topsis_rank(candidates):
    """
    Rank healthy nodes using measured CPU and memory.
    Both criteria are cost criteria: lower utilization is better.
    Equal weights are used.
    """
    if not candidates:
        return []

    matrix = [
        [item[2], item[3]]
        for item in candidates
    ]

    norms = [
        sum(row[j] ** 2 for row in matrix) ** 0.5
        for j in range(2)
    ]

    normalized = [
        [
            row[j] / norms[j] if norms[j] else 0.0
            for j in range(2)
        ]
        for row in matrix
    ]

    weighted = [
        [value * 0.5 for value in row]
        for row in normalized
    ]

    ideal_best = [
        min(row[j] for row in weighted)
        for j in range(2)
    ]

    ideal_worst = [
        max(row[j] for row in weighted)
        for j in range(2)
    ]

    ranked = []

    for candidate, row in zip(candidates, weighted):
        distance_best = sum(
            (row[j] - ideal_best[j]) ** 2
            for j in range(2)
        ) ** 0.5

        distance_worst = sum(
            (row[j] - ideal_worst[j]) ** 2
            for j in range(2)
        ) ** 0.5

        denominator = distance_best + distance_worst

        score = (
            distance_worst / denominator
            if denominator
            else 1.0
        )

        node, host, cpu, memory = candidate

        ranked.append((
            score, node, host, cpu, memory
        ))

    return sorted(
        ranked,
        key=lambda item: item[0],
        reverse=True,
    )


def make_config(primary):
    """Build an Nginx configuration for the selected node."""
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
    """Validate and reload Nginx before accepting a route change."""
    if not CONFIG.exists():
        print("ERROR: nginx.conf not found.")
        return False

    old_config = CONFIG.read_text(encoding="utf-8")

    try:
        CONFIG.write_text(
            make_config(primary),
            encoding="utf-8",
        )

        test = run([
            "docker", "exec", ROUTER, "nginx", "-t",
        ])

        if test.returncode != 0:
            CONFIG.write_text(old_config, encoding="utf-8")
            print("Nginx validation failed; restored configuration.")
            print(test.stderr or test.stdout)
            return False

        reload_result = run([
            "docker", "exec", ROUTER, "nginx", "-s", "reload",
        ])

        if reload_result.returncode != 0:
            CONFIG.write_text(old_config, encoding="utf-8")
            print("Nginx reload failed; restored configuration.")
            print(reload_result.stderr or reload_result.stdout)
            return False

        print(f"Route updated successfully to {primary}.")
        return True

    except (OSError, subprocess.SubprocessError) as error:
        try:
            CONFIG.write_text(old_config, encoding="utf-8")
        except OSError as restore_error:
            print(f"WARNING: Could not restore config: {restore_error}")

        print(f"Route update failed: {error}")
        return False


def main():
    if not CONFIG.exists():
        print("nginx.conf not found. Run from measurement_lab.")
        return

    new_file = not LOG.exists() or LOG.stat().st_size == 0

    selected = None
    challenger_node = None
    challenger_count = 0
    last_route_change = 0.0

    with LOG.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if new_file:
            writer.writerow([
                "timestamp",
                "node",
                "healthy",
                "cpu_percent",
                "memory_percent",
                "topsis_score",
                "selected_primary",
                "route_updated",
            ])

        print("Live TOPSIS recovery controller started.")
        print(f"Monitoring interval: {POLL_INTERVAL} seconds.")
        print(f"Switch threshold: {SWITCH_THRESHOLD}")
        print(f"Switch confirmations: {SWITCH_CONFIRMATIONS}")
        print(f"Minimum normal route hold: {MIN_ROUTE_HOLD_SECONDS}s")
        print("Press Ctrl+C to stop.\n")

        try:
            while True:
                timestamp = datetime.now().astimezone().isoformat(
                    timespec="seconds"
                )

                observations = {}
                candidates = []

                for node, info in NODES.items():
                    is_healthy = get_health(info["host"])
                    usage = get_resources(info["container"])

                    cpu, memory = (
                        usage if usage is not None
                        else (None, None)
                    )

                    observations[node] = {
                        "healthy": is_healthy,
                        "cpu": cpu,
                        "memory": memory,
                    }

                    if is_healthy and usage is not None:
                        candidates.append((
                            node,
                            info["host"],
                            cpu,
                            memory,
                        ))

                ranked = topsis_rank(candidates)

                scores = {
                    item[1]: item[0]
                    for item in ranked
                }

                route_updated = False

                if ranked:
                    best_score, best_node, best_host, _, _ = ranked[0]

                    current_data = observations.get(selected)

                    current_is_healthy = (
                        current_data is not None
                        and current_data["healthy"]
                        and current_data["cpu"] is not None
                        and current_data["memory"] is not None
                        and selected in scores
                    )

                    # First route selection.
                    if selected is None:
                        if apply_route(best_host):
                            selected = best_node
                            route_updated = True
                            last_route_change = time.monotonic()

                        challenger_node = None
                        challenger_count = 0

                    # Health-based failover bypasses the normal hold period.
                    elif not current_is_healthy:
                        print(
                            f"Selected node {selected} is unhealthy "
                            "or has invalid measurements."
                        )

                        if best_node != selected:
                            if apply_route(best_host):
                                selected = best_node
                                route_updated = True
                                last_route_change = time.monotonic()

                        challenger_node = None
                        challenger_count = 0

                    # The current node remains the best choice.
                    elif best_node == selected:
                        challenger_node = None
                        challenger_count = 0

                    else:
                        current_score = scores[selected]
                        score_difference = best_score - current_score

                        hold_elapsed = (
                            time.monotonic() - last_route_change
                        )

                        if hold_elapsed < MIN_ROUTE_HOLD_SECONDS:
                            remaining = (
                                MIN_ROUTE_HOLD_SECONDS - hold_elapsed
                            )

                            print(
                                f"Route hold active: "
                                f"{remaining:.1f}s remaining."
                            )

                            challenger_node = None
                            challenger_count = 0

                        elif score_difference > SWITCH_THRESHOLD:
                            if challenger_node == best_node:
                                challenger_count += 1
                            else:
                                challenger_node = best_node
                                challenger_count = 1

                            print(
                                f"Switch confirmation: {challenger_node}, "
                                f"score difference={score_difference:.4f}, "
                                f"cycle={challenger_count}/"
                                f"{SWITCH_CONFIRMATIONS}"
                            )

                            if challenger_count >= SWITCH_CONFIRMATIONS:
                                if apply_route(best_host):
                                    selected = best_node
                                    route_updated = True
                                    last_route_change = time.monotonic()

                                challenger_node = None
                                challenger_count = 0

                        else:
                            challenger_node = None
                            challenger_count = 0

                    print("TOPSIS ranking:")

                    for score, node, host, cpu, memory in ranked:
                        print(
                            f"  {node}: score={score:.4f}, "
                            f"CPU={cpu:.3f}%, "
                            f"memory={memory:.3f}%"
                        )

                else:
                    print(
                        "No healthy node with valid resource readings."
                    )
                    challenger_node = None
                    challenger_count = 0

                for node, data in observations.items():
                    is_selected = node == selected

                    writer.writerow([
                        timestamp,
                        node,
                        data["healthy"],
                        data["cpu"],
                        data["memory"],
                        scores.get(node),
                        selected or "NONE",
                        route_updated if is_selected else False,
                    ])

                    print(
                        f"{node}: healthy={data['healthy']}, "
                        f"CPU={data['cpu']}, "
                        f"memory={data['memory']}, "
                        f"selected={is_selected}"
                    )

                file.flush()
                time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            print(
                f"\nController stopped. Log saved to {LOG.resolve()}"
            )


if __name__ == "__main__":
    main()
