from __future__ import annotations

import argparse
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from prefect import flow, get_run_logger, task
from prefect.client.schemas.schedules import CronSchedule
from prefect.runtime import flow_run, task_run
from prefect.tasks import exponential_backoff

from .evaluate import evaluate_and_save_metrics
from .gate import run_gate
from .prepare import prepare_data
from .provenance import read_training_record
from .train import train_pipeline
from .validate import validate_data

FAILURE_LOG = Path("reports/prefect-failures.jsonl")
DEPLOYMENT_NAME = "hotel-booking-daily-training"
SCHEDULE_CRON = "0 2 * * *"
SCHEDULE_TIMEZONE = "Europe/Budapest"


def build_failure_record(
    flow_run_id: str,
    flow_name: str,
    state_name: str,
    message: str,
    started_at: str | None,
) -> dict[str, str | None]:
    return {
        "flow_run_id": flow_run_id,
        "flow_name": flow_name,
        "state": state_name,
        "message": message,
        "started_at": started_at,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }


def record_flow_failure(flow_object: Any, run: Any, state: Any) -> None:
    FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = build_failure_record(
        flow_run_id=str(run.id),
        flow_name=flow_object.name,
        state_name=state.name,
        message=state.message or "Flow failed without an error message.",
        started_at=run.start_time.isoformat() if run.start_time else None,
    )
    with FAILURE_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")


@task(name="check-parameter-commit")
def check_parameter_commit(scheduled: bool) -> dict[str, Any]:
    record = read_training_record(scheduled=scheduled)
    get_run_logger().info(
        "Training configuration is %s; model parameters: %s",
        record["config_status"],
        record["model_params"],
    )
    return record


@task(
    name="check-mlflow-availability",
    retries=2,
    retry_delay_seconds=exponential_backoff(backoff_factor=1),
    retry_jitter_factor=0.25,
)
def check_mlflow_availability(
    simulate_transient_failure: bool = False,
) -> dict[str, Any]:
    attempt = task_run.run_count
    if simulate_transient_failure and attempt == 1:
        raise ConnectionError("Injected one-time MLflow connectivity failure.")

    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    if not simulate_transient_failure:
        with urllib.request.urlopen(f"{tracking_uri.rstrip('/')}/health", timeout=5) as response:
            if response.status != 200:
                raise ConnectionError(
                    f"MLflow health check returned HTTP {response.status}."
                )
    get_run_logger().info("MLflow is available on task attempt %s.", attempt)
    return {"available": True, "attempt": attempt}


@task(name="validate-data")
def validate_task() -> dict[str, Any]:
    result = validate_data()
    get_run_logger().info(
        "Validated %s rows and %s columns.",
        result["rows"],
        result["columns"],
    )
    return result


@task(name="prepare-data")
def prepare_task(fail_at: str | None = None) -> str:
    prepare_data()
    if fail_at == "prepare":
        raise RuntimeError("Injected failure after prepare-data completed.")
    get_run_logger().info("Prepared training and evaluation datasets.")
    return "data/prepared.csv"


@task(name="train-model")
def train_task(config_record: dict[str, Any]) -> dict[str, Any]:
    result = train_pipeline(
        config_record=config_record,
        flow_run_id=str(flow_run.id),
    )
    get_run_logger().info(
        "Training completed with MLflow run %s and parameters %s.",
        result["mlflow_run_id"],
        result["model_params"],
    )
    return result


@task(name="evaluate-model")
def evaluate_task() -> dict[str, float]:
    metrics = evaluate_and_save_metrics()
    get_run_logger().info("Evaluation metrics: %s", metrics)
    return metrics


@task(name="quality-gate")
def gate_task(register_model: bool = True) -> dict[str, Any]:
    verdict = run_gate(register_model=register_model)
    get_run_logger().info(
        "Quality gate status=%s; registered=%s.",
        verdict["status"],
        register_model,
    )
    return verdict


@flow(
    name="hotel-booking-training-pipeline",
    on_failure=[record_flow_failure],
)
def hotel_booking_training_flow(
    scheduled: bool = False,
    register_model: bool = True,
    fail_at: str | None = None,
    simulate_transient_failure: bool = False,
) -> dict[str, Any]:
    config_record = check_parameter_commit(scheduled)
    check_mlflow_availability(simulate_transient_failure)
    validate_task()
    prepare_task(fail_at)
    train_task(config_record)
    evaluate_task()
    return gate_task(register_model)


def serve_schedule() -> None:
    hotel_booking_training_flow.serve(
        name=DEPLOYMENT_NAME,
        schedules=[
            CronSchedule(
                cron=SCHEDULE_CRON,
                timezone=SCHEDULE_TIMEZONE,
            )
        ],
        parameters={"scheduled": True, "register_model": True},
        description=(
            "Daily validation, preparation, training, evaluation and gated "
            "publication of the hotel cancellation model."
        ),
        pause_on_shutdown=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Prefect training flow.")
    parser.add_argument(
        "--scheduled",
        action="store_true",
        help="Refuse to train unless params.yaml is committed.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Create the daily deployment and keep a local runner listening.",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Run the quality gate without publishing a passing model.",
    )
    parser.add_argument(
        "--fail-at",
        choices=("prepare",),
        help="Inject a demonstration failure after the selected task.",
    )
    parser.add_argument(
        "--simulate-transient-failure",
        action="store_true",
        help="Demonstrate the MLflow health-check retry once.",
    )
    args = parser.parse_args(argv)

    if args.serve:
        serve_schedule()
        return
    hotel_booking_training_flow(
        scheduled=args.scheduled,
        register_model=not args.no_register,
        fail_at=args.fail_at,
        simulate_transient_failure=args.simulate_transient_failure,
    )


if __name__ == "__main__":
    main()
