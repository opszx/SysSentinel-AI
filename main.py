import os
import time
import litellm
litellm.drop_params = True

from memory.sqlite_store import SQLiteStore
from memory.chroma_store import ChromaStore
from monitoring.collector import start_monitoring_loop
from monitoring.baseline import BaselineManager
from monitoring.anomaly_detector import AnomalyDetector
from monitoring.forecaster import ProphetForecaster
from agents.crew import OsAgentCrew


def main():
    print("=" * 55)
    print("  AI OS Optimization Agent — Full System")
    print("=" * 55)
    print()

    store    = SQLiteStore("os_agent.db")
    chroma   = ChromaStore()
    baseline = BaselineManager()

    print("Loading historical baseline...")
    baseline.load_from_sqlite(store)

    detector   = AnomalyDetector(baseline)
    forecaster = ProphetForecaster(store)
    crew       = OsAgentCrew(store, chroma)

    print("Training Prophet...")
    forecaster.train()

    # Crew cooldown — max one run per 10 minutes
    last_crew_run = 0
    CREW_COOLDOWN = 600

    def on_anomaly(anomalies, snapshot):
        nonlocal last_crew_run

        serious = [
            a for a in anomalies
            if a['severity'] in ('critical', 'high')
        ]
        if not serious:
            return

        now = time.time()
        if (now - last_crew_run) < CREW_COOLDOWN:
            remaining = int(CREW_COOLDOWN - (now - last_crew_run))
            print(f"  [Crew cooldown — {remaining}s remaining]")
            return

        last_crew_run = now

        trigger = "Anomalies detected: " + ", ".join([
            f"{a['metric_name']} at "
            f"{a.get('current_value', 0):.1f}% "
            f"(severity: {a['severity']})"
            for a in serious
        ])

        crew.run(trigger)

    start_monitoring_loop(
        store,
        anomaly_detector=detector,
        forecaster=forecaster,
        on_anomaly_callback=on_anomaly
    )


if __name__ == "__main__":
    main()