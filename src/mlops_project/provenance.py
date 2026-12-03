from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import yaml

PARAMS_PATH = Path("params.yaml")


def build_training_record(
    params: dict[str, Any],
    git_status_output: str,
    scheduled: bool,
) -> dict[str, Any]:
    config_status = "committed" if not git_status_output.strip() else "uncommitted"
    if scheduled and config_status == "uncommitted":
        raise RuntimeError(
            "Scheduled training refused: params.yaml has staged or unstaged "
            "changes. Commit it with `git add params.yaml` and "
            "`git commit -m \"HW3 - R3: Record training parameters\"`, then "
            "retry the deployment. For an exploratory run, use "
            "`uv run python -m mlops_project.orchestration` without "
            "`--scheduled`."
        )
    return {
        "config_status": config_status,
        "scheduled": scheduled,
        "model_params": params.get("model", {}),
        "params": params,
    }


def read_training_record(scheduled: bool = False) -> dict[str, Any]:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--", str(PARAMS_PATH)],
        check=True,
        capture_output=True,
        text=True,
    )
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8")) or {}
    return build_training_record(params, result.stdout, scheduled)
