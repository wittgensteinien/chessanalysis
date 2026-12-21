"""E2E check: committed JSON Schemas must match the Pydantic models.

Runs the schema export in a subprocess into a temp directory and diffs
against the committed schemas/ files (no in-process imports of the models,
so this stays an end-to-end check per project testing policy).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_committed_schemas_match_models(tmp_path: Path) -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        "from pathlib import Path; "
        "from chesscoach.schema_export import export_schemas; "
        f"export_schemas(Path({str(tmp_path)!r}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    committed = sorted((REPO_ROOT / "schemas").glob("*.schema.json"))
    regenerated = sorted(tmp_path.glob("*.schema.json"))
    assert [p.name for p in committed] == [p.name for p in regenerated], (
        "schema file set drifted — rerun `uv run python scripts/export_schemas.py`"
    )
    for old, new in zip(committed, regenerated, strict=True):
        assert old.read_text(encoding="utf-8") == new.read_text(encoding="utf-8"), (
            f"{old.name} drifted — rerun `uv run python scripts/export_schemas.py`"
        )
