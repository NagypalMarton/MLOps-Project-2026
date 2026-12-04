from __future__ import annotations

import json
import subprocess
import time
from urllib.request import urlopen


PROMETHEUS_ALERTS = "http://127.0.0.1:9090/api/v1/alerts"


def _alerts() -> list[dict]:
    with urlopen(PROMETHEUS_ALERTS, timeout=5) as response:
        payload = json.loads(response.read())
    return payload.get("data", {}).get("alerts", [])


def main() -> None:
    stopped = False
    try:
        subprocess.run(
            ["docker", "compose", "--profile", "serving", "stop", "prediction-api"],
            check=True,
            text=True,
        )
        stopped = True
        deadline = time.monotonic() + 120
        state = "inactive"
        while time.monotonic() < deadline:
            alerts = [
                alert
                for alert in _alerts()
                if alert.get("labels", {}).get("alertname")
                == "HotelPredictionServiceDown"
            ]
            state = alerts[0].get("state", "unknown") if alerts else "inactive"
            print(f"HotelPredictionServiceDown={state}", flush=True)
            if state == "firing":
                print("FIRING_ALERT=" + json.dumps(alerts[0], sort_keys=True), flush=True)
                print("ALERT_FIRED", flush=True)
                return
            time.sleep(5)
        raise TimeoutError("HotelPredictionServiceDown did not reach firing in 120 seconds.")
    finally:
        if stopped:
            subprocess.run(
                ["docker", "compose", "--profile", "serving", "start", "prediction-api"],
                check=True,
                text=True,
            )
            print("prediction-api restarted", flush=True)


if __name__ == "__main__":
    main()
