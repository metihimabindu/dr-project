
from pathlib import Path

import pandas as pd

from decision.topsis import rank_zones
from feedback.store import FeedbackStore


ROOT = Path(__file__).resolve().parents[1]

ZONES_FILE = ROOT / "configs" / "zones.csv"
SERVICES_FILE = ROOT / "configs" / "services.csv"
RESULTS_DIR = ROOT / "results"
FEEDBACK_DB = ROOT / "feedback" / "recovery_history.db"

PLAN_FILE = RESULTS_DIR / "service_recovery_plan.csv"
RANKINGS_FILE = RESULTS_DIR / "service_recovery_rankings.csv"


def main():
    zones = pd.read_csv(ZONES_FILE)
    services = pd.read_csv(SERVICES_FILE)

    required_zone_columns = {
        "zone", "region", "capacity",
        "recovery_delay", "cost", "carbon",
    }
    required_service_columns = {
        "service", "priority", "load", "home_zone",
    }

    if not required_zone_columns.issubset(zones.columns):
        raise ValueError("zones.csv is missing required columns.")

    if not required_service_columns.issubset(services.columns):
        raise ValueError("services.csv is missing required columns.")

    zones["capacity"] = pd.to_numeric(
        zones["capacity"], errors="raise"
    )
    services["load"] = pd.to_numeric(
        services["load"], errors="raise"
    )

    # Learn from previously recorded successful recoveries.
    feedback = FeedbackStore(path=str(FEEDBACK_DB))
    adjusted_zones = feedback.corrected_zones(zones)

    print(f"Successful recoveries in feedback history: {feedback.count()}")
    print("Recovery delays adjusted using feedback history.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plan_rows = []
    ranking_rows = []

    for service in services.itertuples(index=False):
        # Exclude the unavailable home zone and insufficient-capacity zones.
        candidates = adjusted_zones[
            (adjusted_zones["zone"] != service.home_zone)
            & (adjusted_zones["capacity"] >= service.load)
        ].copy()

        if candidates.empty:
            print(
                f"WARNING: No feasible destination for "
                f"{service.service}"
            )
            plan_rows.append({
                "service": service.service,
                "priority": service.priority,
                "load": service.load,
                "home_zone": service.home_zone,
                "selected_zone": None,
                "selected_region": None,
                "topsis_score": None,
                "status": "NO_FEASIBLE_DESTINATION",
            })
            continue

        ranked = rank_zones(candidates, service.priority)

        ranked.insert(0, "service", service.service)
        ranked.insert(1, "priority", service.priority)
        ranked.insert(2, "load", service.load)
        ranked.insert(3, "home_zone", service.home_zone)
        ranked["rank"] = range(1, len(ranked) + 1)
        ranked["selected"] = ranked["rank"] == 1

        ranking_rows.extend(ranked.to_dict("records"))

        winner = ranked.iloc[0]

        plan_rows.append({
            "service": service.service,
            "priority": service.priority,
            "load": service.load,
            "home_zone": service.home_zone,
            "selected_zone": winner["zone"],
            "selected_region": winner["region"],
            "topsis_score": winner["score"],
            "status": "RANKED",
        })

    pd.DataFrame(plan_rows).to_csv(PLAN_FILE, index=False)

    ranking_columns = [
        "service", "priority", "load", "home_zone",
        "zone", "region", "score", "rank", "selected",
    ]

    pd.DataFrame(
        ranking_rows, columns=ranking_columns
    ).to_csv(RANKINGS_FILE, index=False)

    print("\nSERVICE RECOVERY PLAN")
    print(pd.DataFrame(plan_rows).to_string(index=False))

    print(f"\nSelected destinations: {PLAN_FILE}")
    print(f"All candidate rankings: {RANKINGS_FILE}")


if __name__ == "__main__":
    main()
