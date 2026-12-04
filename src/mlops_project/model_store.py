from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

STORE_ROOT = Path("model-store")


def publish_version(
    version: str,
    *,
    root: Path = Path("."),
    force: bool = False,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError(f"Invalid model-store version name: {version!r}")

    model_path = root / "model" / "model.pkl"
    encoding_path = root / "model" / "feature_encoding.json"
    gate_path = root / "reports" / "gate.json"
    run_path = root / "reports" / "latest_run.json"
    training_path = root / "reports" / "training_record.json"
    for required in (model_path, encoding_path, gate_path, run_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required release file is missing: {required}")

    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_verdict = "GO" if gate.get("status") == "pass" else "NO-GO"
    if gate_verdict != "GO" and not force:
        raise RuntimeError(
            f"REFUSING to publish {version}: gate verdict is {gate_verdict}, not GO. "
            "A NO-GO model requires the explicit --force override."
        )

    target = root / STORE_ROOT / version
    if target.exists():
        raise FileExistsError(
            f"Model-store version {version!r} already exists at {target}; "
            "versions are immutable."
        )

    run_id = json.loads(run_path.read_text(encoding="utf-8"))["run_id"]
    training = (
        json.loads(training_path.read_text(encoding="utf-8"))
        if training_path.is_file()
        else {}
    )
    target.mkdir(parents=True)
    shutil.copy2(model_path, target / "model.pkl")
    shutil.copy2(encoding_path, target / "feature_encoding.json")
    metadata = {
        "model_version": version,
        "store_version": version,
        "run_id": run_id,
        "gate_verdict": gate_verdict,
        "criteria_version": gate.get("criteria_version"),
        "metrics": training.get("metrics", {}),
        "model_params": training.get("model_params", {}),
        "source": "local gated model store",
    }
    (target / "provenance.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def list_versions(root: Path = Path(".")) -> list[dict[str, Any]]:
    store = root / STORE_ROOT
    if not store.is_dir():
        return []
    result = []
    for directory in sorted(path for path in store.iterdir() if path.is_dir()):
        metadata_path = directory / "provenance.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        result.append(
            {
                **metadata,
                "has_model": (directory / "model.pkl").is_file(),
                "version": directory.name,
            }
        )
    return result


def require_go_version(
    version: str,
    *,
    root: Path = Path("."),
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError(f"Invalid model-store version name: {version!r}")

    version_dir = root / STORE_ROOT / version
    metadata_path = version_dir / "provenance.json"
    model_path = version_dir / "model.pkl"
    if not metadata_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"Model-store version {version!r} is missing its model or provenance."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("gate_verdict") != "GO":
        verdict = metadata.get("gate_verdict", "missing")
        raise RuntimeError(
            f"REFUSING to promote {version}: gate verdict is {verdict}, not GO."
        )
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Publish or list gated model versions.")
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser("publish")
    publish.add_argument("--version", required=True)
    publish.add_argument("--force", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("--version", required=True)
    commands.add_parser("list")
    args = parser.parse_args(argv)

    if args.command == "publish":
        metadata = publish_version(args.version, force=args.force)
        print(
            f"published version={metadata['model_version']} "
            f"gate={metadata['gate_verdict']} run_id={metadata['run_id']}"
        )
        return

    if args.command == "verify":
        metadata = require_go_version(args.version)
        print(
            f"GO: promotion permitted for {args.version} "
            f"(run_id={metadata['run_id']})."
        )
        return

    versions = list_versions()
    if not versions:
        print("model store is empty")
        return
    print("version  gate   run_id")
    for row in versions:
        print(
            f"{row['version']:<8} {row.get('gate_verdict', 'missing'):<6} "
            f"{row.get('run_id', '-')}"
        )


if __name__ == "__main__":
    main()
