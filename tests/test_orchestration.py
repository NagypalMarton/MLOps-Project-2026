from __future__ import annotations

import json

import pytest
from prefect import flow
from prefect.testing.utilities import prefect_test_harness

from mlops_project import orchestration
from mlops_project.provenance import build_training_record


@pytest.fixture(scope="module", autouse=True)
def local_prefect_server():
    with prefect_test_harness():
        yield


def test_scheduled_config_requires_clean_params():
    params = {"model": {"max_iter": 1000}}

    record = build_training_record(params, "", scheduled=True)
    assert record["config_status"] == "committed"

    with pytest.raises(RuntimeError, match="params.yaml has staged or unstaged"):
        build_training_record(params, " M params.yaml", scheduled=True)

    manual = build_training_record(params, " M params.yaml", scheduled=False)
    assert manual["config_status"] == "uncommitted"
    assert manual["model_params"]["max_iter"] == 1000


def test_flow_runs_tasks_in_pipeline_order(monkeypatch):
    calls = []
    monkeypatch.setattr(
        orchestration,
        "check_parameter_commit",
        lambda scheduled: calls.append("check-config") or {"config_status": "committed"},
    )
    monkeypatch.setattr(
        orchestration,
        "check_mlflow_availability",
        lambda simulate: calls.append("check-mlflow"),
    )
    monkeypatch.setattr(
        orchestration,
        "validate_task",
        lambda: calls.append("validate"),
    )
    monkeypatch.setattr(
        orchestration,
        "prepare_task",
        lambda fail_at: calls.append("prepare"),
    )
    monkeypatch.setattr(
        orchestration,
        "train_task",
        lambda config: calls.append("train"),
    )
    monkeypatch.setattr(
        orchestration,
        "evaluate_task",
        lambda: calls.append("evaluate"),
    )
    monkeypatch.setattr(
        orchestration,
        "gate_task",
        lambda register: calls.append("gate") or {"status": "pass"},
    )

    result = orchestration.hotel_booking_training_flow()

    assert result == {"status": "pass"}
    assert calls == [
        "check-config",
        "check-mlflow",
        "validate",
        "prepare",
        "train",
        "evaluate",
        "gate",
    ]


def test_flow_failure_is_written_to_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        orchestration,
        "check_parameter_commit",
        lambda scheduled: {"config_status": "committed"},
    )
    monkeypatch.setattr(
        orchestration,
        "check_mlflow_availability",
        lambda simulate: {"available": True},
    )
    monkeypatch.setattr(orchestration, "validate_task", lambda: {"valid": True})

    def fail_prepare(fail_at):
        raise RuntimeError("Injected prepare failure.")

    monkeypatch.setattr(orchestration, "prepare_task", fail_prepare)

    with pytest.raises(RuntimeError, match="Injected prepare failure"):
        orchestration.hotel_booking_training_flow()

    records = [
        json.loads(line)
        for line in (tmp_path / "reports" / "prefect-failures.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(records) == 1
    assert records[0]["state"] == "Failed"
    assert "Injected prepare failure" in records[0]["message"]


def test_retry_task_records_second_attempt():
    @flow
    def retry_flow():
        return orchestration.check_mlflow_availability(
            simulate_transient_failure=True
        )

    result = retry_flow()

    assert result == {"available": True, "attempt": 2}
