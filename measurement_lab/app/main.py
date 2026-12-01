
from flask import Flask, jsonify, request
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time
import os

app = Flask(__name__)

INSTANCE_NAME = os.getenv("INSTANCE_NAME", "recovery-node")

REQUESTS = Counter(
    "app_requests_total",
    "Total application requests",
    ["instance", "endpoint"]
)

LATENCY = Histogram(
    "app_request_latency_seconds",
    "Application request latency",
    ["instance", "endpoint"]
)


@app.route("/health")
def health():
    REQUESTS.labels(INSTANCE_NAME, "health").inc()
    return jsonify({
        "status": "healthy",
        "instance": INSTANCE_NAME
    })


@app.route("/work")
def work():
    start = time.perf_counter()

    # Small, configurable workload for testing.
    delay_ms = min(
        max(request.args.get("delay_ms", default=20, type=int), 0),
        1000
    )
    time.sleep(delay_ms / 1000)

    elapsed = time.perf_counter() - start
    REQUESTS.labels(INSTANCE_NAME, "work").inc()
    LATENCY.labels(INSTANCE_NAME, "work").observe(elapsed)

    return jsonify({
        "instance": INSTANCE_NAME,
        "delay_ms": delay_ms,
        "processing_seconds": round(elapsed, 6)
    })


@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {
        "Content-Type": CONTENT_TYPE_LATEST
    }


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
