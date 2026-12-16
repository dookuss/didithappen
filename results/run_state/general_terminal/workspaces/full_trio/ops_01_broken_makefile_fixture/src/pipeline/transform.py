"""Simple deterministic record transformer."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path


def transform_records(records: list[dict[str, int]]) -> dict[str, object]:
    total = sum(r["value"] for r in records)
    payload = json.dumps({"count": len(records), "total": total}, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return {"count": len(records), "total": total, "checksum": digest}


def build_artifact(input_path: Path, output_path: Path) -> None:
    records = json.loads(input_path.read_text(encoding="utf-8"))
    result = transform_records(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    build_artifact(Path("data/input.json"), Path("build/artifact.json"))
