from __future__ import annotations

import json
from pathlib import Path


def require_go_verdict(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(
            f"REFUSING to build serving image: gate verdict is missing at {path}. "
            "Run `uv run dvc repro` and confirm the quality gate passes first."
        )
    verdict = json.loads(path.read_text(encoding="utf-8"))
    if verdict.get("status") != "pass":
        status = verdict.get("status", "missing")
        raise RuntimeError(
            f"REFUSING to build serving image: gate verdict is {status!r}, not GO. "
            "Fix the model or restore a passing model, then run `uv run dvc repro`."
        )
    return verdict


def main() -> None:
    try:
        verdict = require_go_verdict(Path("reports/gate.json"))
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    print(
        f"GO: serving image build permitted "
        f"(criteria_version={verdict['criteria_version']})."
    )


if __name__ == "__main__":
    main()
