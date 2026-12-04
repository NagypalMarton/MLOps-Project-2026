from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mlops_project.release_gate import require_go_verdict

ROOT = Path(__file__).resolve().parents[1]


def test_serving_image_gate_only_allows_a_pass(tmp_path):
    gate_path = tmp_path / "gate.json"
    gate_path.write_text('{"status":"fail"}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="REFUSING to build serving image"):
        require_go_verdict(gate_path)

    gate_path.write_text(
        '{"status":"pass","criteria_version":"hw2-r4-v1"}',
        encoding="utf-8",
    )
    assert require_go_verdict(gate_path)["status"] == "pass"


def test_prometheus_scrapes_the_compose_api_and_has_one_down_alert():
    config = yaml.safe_load(
        (ROOT / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
    )
    rule_file = yaml.safe_load(
        (ROOT / "prometheus" / "rules.yml").read_text(encoding="utf-8")
    )
    assert config["scrape_configs"][0]["static_configs"][0]["targets"] == [
        "prediction-api:8000"
    ]
    rules = rule_file["groups"][0]["rules"]
    assert len(rules) == 1
    assert rules[0]["alert"] == "HotelPredictionServiceDown"


def test_availability_error_budget_excludes_contract_rejections():
    slo = yaml.safe_load((ROOT / "slo.yaml").read_text(encoding="utf-8"))
    objective = slo["objectives"]["availability"]
    window_days = int(slo["window"].removesuffix("d"))
    budget_minutes = (
        window_days * 24 * 60 * (1 - objective["target"])
    )
    assert objective["http_422_is_valid"] is False
    assert budget_minutes == pytest.approx(432)
