from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .api import create_app

LOW_RISK_BOOKING = {
    "hotel": "Resort Hotel",
    "lead_time": 0,
    "arrival_date_year": 2015,
    "arrival_date_month": "July",
    "arrival_date_week_number": 27,
    "arrival_date_day_of_month": 1,
    "stays_in_weekend_nights": 0,
    "stays_in_week_nights": 1,
    "adults": 2,
    "children": 0.0,
    "babies": 0,
    "meal": "BB",
    "country": "FRA",
    "market_segment": "Corporate",
    "distribution_channel": "Corporate",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "assigned_room_type": "G",
    "booking_changes": 0,
    "deposit_type": "No Deposit",
    "agent": 0.0,
    "company": 110.0,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 107.42,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 0,
}

HIGH_RISK_BOOKING = {
    "hotel": "City Hotel",
    "lead_time": 629,
    "arrival_date_year": 2017,
    "arrival_date_month": "March",
    "arrival_date_week_number": 13,
    "arrival_date_day_of_month": 30,
    "stays_in_weekend_nights": 0,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0.0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Groups",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "assigned_room_type": "A",
    "booking_changes": 0,
    "deposit_type": "Non Refund",
    "agent": 1.0,
    "company": 0.0,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 62.0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 0,
}


class Client(Protocol):
    def get(self, url: str, **kwargs: Any) -> Any: ...
    def post(self, url: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def run_smoke(client: Client, expected_version: str) -> dict[str, Any]:
    checks: list[Check] = []
    health = client.get("/health")
    if health.status_code != 200:
        checks.extend(
            [
                Check("identity.health", False, f"/health returned {health.status_code}"),
                Check("identity.version", False, "version unavailable"),
                Check("identity.gate", False, "gate verdict unavailable"),
            ]
        )
    else:
        identity = health.json()
        checks.extend(
            [
                Check(
                    "identity.version",
                    identity.get("model_version") == expected_version,
                    f"expected {expected_version}, got {identity.get('model_version')}",
                ),
                Check(
                    "identity.gate",
                    identity.get("gate_verdict") == "GO",
                    f"gate_verdict={identity.get('gate_verdict')}",
                ),
            ]
        )

    illegal = {**LOW_RISK_BOOKING, "adr": -1.0}
    rejected = client.post("/predict", json=illegal)
    detail = rejected.json().get("detail", {}) if rejected.status_code == 422 else {}
    contract_name = "greater_than_or_equal_to(0)"
    contract_ok = rejected.status_code == 422 and contract_name in str(detail)
    checks.append(
        Check(
            "contract.negative_adr_rejected",
            contract_ok,
            f"HTTP {rejected.status_code}; {detail}",
        )
    )

    for name, payload, expected in (
        ("behaviour.low_risk_booking", LOW_RISK_BOOKING, 0),
        ("behaviour.high_risk_booking", HIGH_RISK_BOOKING, 1),
    ):
        response = client.post("/predict", json=payload)
        if response.status_code != 200:
            checks.append(
                Check(name, False, f"/predict returned HTTP {response.status_code}")
            )
            continue
        body = response.json()
        checks.append(
            Check(
                name,
                body["prediction"] == expected,
                f"expected={expected} actual={body['prediction']} "
                f"probability={body['probability']}",
            )
        )

    failed = [check for check in checks if not check.passed]
    return {
        "verdict": "PASS" if not failed else "FAIL",
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "checks": [asdict(check) for check in checks],
    }


def smoke_store_version(version: str) -> dict[str, Any]:
    model_path = Path("model-store") / version / "model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model-store version {version!r} is missing; publish it first."
        )
    from fastapi.testclient import TestClient

    with TestClient(create_app(model_path=model_path)) as client:
        return run_smoke(client, version)


def smoke_endpoint(url: str, expected_version: str, host: str | None = None) -> dict[str, Any]:
    import httpx

    headers = {"Host": host} if host else None
    with httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=15.0) as client:
        return run_smoke(client, expected_version)


def print_report(report: dict[str, Any]) -> None:
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status:4} {check['name']}: {check['detail']}")
    print(
        f"{report['verdict']}: {report['passed']} passed, "
        f"{report['failed']} failed"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Smoke-test a published model release.")
    parser.add_argument("--version", required=True)
    parser.add_argument("--url", help="Run against a deployed HTTP endpoint.")
    parser.add_argument("--host", help="Optional Host header for tagged KServe routes.")
    args = parser.parse_args(argv)
    report = (
        smoke_endpoint(args.url, args.version, args.host)
        if args.url
        else smoke_store_version(args.version)
    )
    print_report(report)
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
