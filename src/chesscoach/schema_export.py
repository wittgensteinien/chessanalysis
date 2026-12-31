"""JSON Schema export for the versioned output models."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from .schemas import (
    SCHEMA_VERSION,
    AnalyzeReport,
    BenchmarkReport,
    DoctorReport,
    MaiaPrediction,
    OpponentReplyReport,
    PositionAnalysis,
    PrivacyReport,
    RepertoireAuditReport,
    RepertoireReport,
    RepertoireValidationReport,
    StatsReport,
    SyncReport,
    WeaknessReport,
)

MODELS: dict[str, type[BaseModel]] = {
    "doctor-report": DoctorReport,
    "sync-report": SyncReport,
    "stats-report": StatsReport,
    "privacy-report": PrivacyReport,
    "position-analysis": PositionAnalysis,
    "analyze-report": AnalyzeReport,
    "weakness-report": WeaknessReport,
    "benchmark-report": BenchmarkReport,
    "maia-prediction": MaiaPrediction,
    "opponent-reply-report": OpponentReplyReport,
    "repertoire-report": RepertoireReport,
    "repertoire-validation-report": RepertoireValidationReport,
    "repertoire-audit-report": RepertoireAuditReport,
}


def export_schemas(directory: Path) -> dict[str, str]:
    """Write one JSON Schema per output model; returns {name: text}."""
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for name, model in MODELS.items():
        schema = model.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        properties = schema.setdefault("properties", {})
        if "schema_version" in properties:
            properties["schema_version"] = {"const": SCHEMA_VERSION, "type": "string"}
        text = json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
        (directory / f"{name}.schema.json").write_text(text, encoding="utf-8")
        written[name] = text
    return written
