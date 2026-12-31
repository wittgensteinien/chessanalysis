# JSON Schemas

Versioned JSON Schema documents (draft 2020-12) for every `--json` CLI
output. They are generated from the Pydantic models in
`src/chesscoach/schemas.py` — **do not edit them by hand**:

```sh
uv run python scripts/export_schemas.py
```

A test (`tests/e2e/test_schemas_e2e.py`) fails if the committed files drift
from the models.

## Versioning policy

Every output carries a `schema_version` field (pinned as a `const` in these
schemas). Bump `SCHEMA_VERSION` in `src/chesscoach/schemas.py` when the
shape changes:

- **major**: breaking change (removed/renamed field, changed semantics);
- **minor**: additive change (new optional field);
- **patch**: documentation-only change.

| File | Produced by |
|---|---|
| `doctor-report.schema.json` | `chesscoach doctor --json` |
| `sync-report.schema.json` | `chesscoach sync --json` |
| `stats-report.schema.json` | `chesscoach stats --json` |
| `privacy-report.schema.json` | `chesscoach privacy-check --json` |
| `position-analysis.schema.json` | `chesscoach position analyze --json` |
| `analyze-report.schema.json` | `chesscoach analyze --json` |
| `weakness-report.schema.json` | `chesscoach weaknesses --json` |
| `benchmark-report.schema.json` | `chesscoach engine benchmark --json` |
| `maia-prediction.schema.json` | `chesscoach position predict --json` |
| `opponent-reply-report.schema.json` | `chesscoach opponent --json` |
| `repertoire-report.schema.json` | `chesscoach repertoire generate --json` / `show --json` |
| `repertoire-validation-report.schema.json` | `chesscoach repertoire validate --json` |
| `repertoire-audit-report.schema.json` | `chesscoach repertoire audit --json` |
