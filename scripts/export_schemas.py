#!/usr/bin/env python3
"""Regenerate the committed JSON Schemas under schemas/.

Usage: uv run python scripts/export_schemas.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chesscoach.schema_export import export_schemas  # noqa: E402

if __name__ == "__main__":
    written = export_schemas(ROOT / "schemas")
    for name in written:
        print(f"wrote schemas/{name}.schema.json")
