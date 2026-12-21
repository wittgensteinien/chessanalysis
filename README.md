# chesscoach

Local-first, open-source, privacy-preserving chess coaching toolkit for
macOS (Apple Silicon). It analyses your historical games, computes
descriptive statistics, and identifies recurring
weaknesses and generates optimized opening repertoires in PGN format.

**No LLM dependency.** The core application never calls a language model.
Every analytical operation is exposed through a typed Python API, a CLI and
versioned JSON schemas, so an external coding agent can act as the
reasoning and pedagogical layer. The architecture keeps an optional LLM
integration possible later without changing the analysis pipeline.

## Requirements

- macOS on Apple Silicon (developed on M1 Pro, 32 GB)
- [`uv`](https://docs.astral.sh/uv/) (dependency and Python management)
- Python 3.12+ (uv installs the pinned version from `.python-version`)
- Stockfish via Homebrew: `brew install stockfish`
- Maia-3 weights (optional)

## Setup

```sh
uv sync                                    # installs Python 3.12 + dependencies
cp config.example.toml config.local.toml   # then edit config.local.toml
uv run chesscoach doctor                   # verify the environment
```

`config.local.toml` is **git-ignored** and holds all personal values
(usernames, rating, tokens, paths). Never commit it — `chesscoach
privacy-check` scans tracked files for its values.

## Usage

```sh
uv run chesscoach doctor                  # environment check
uv run chesscoach sync                    # incremental Chess.com import
uv run chesscoach sync --limit 3          # only the 3 most recent months
uv run chesscoach sync --from-month 2024-01 --to-month 2024-06
uv run chesscoach sync --time-class rapid --rated
uv run chesscoach stats                   # human-readable statistics
uv run chesscoach stats --json            # machine-readable (redacted)
uv run chesscoach stats --time-class blitz --color white
uv run chesscoach privacy-check           # audit tracked files for personal data
uv run chesscoach privacy-check --staged  # pre-commit mode
uv run chesscoach config show             # effective config, sensitive values masked
```

All commands support `--json` with a `schema_version` field; JSON output is
**redacted by default** (values from `config.local.toml` and local machine
identifiers are masked). Pass `--no-redact` for local, unmasked output.
JSON Schemas live in [`schemas/`](schemas/README.md).

Exit codes: `0` success · `1` check failed / privacy findings · `2` usage
or configuration error.

## Features

- **Ingestion** (`chesscoach.chesscom`): Chess.com Published Data API,
  sequential + throttled + retrying client (descriptive User-Agent
  required by their policy), monthly archives, incremental sync via a
  `sync_state` table, deduplication on `(site, external_id)`, raw JSON and
  PGN preserved verbatim, completed games only (PGN parsed and validated
  with python-chess; illegal or ongoing games are filtered), filters by
  month range, time class, rated/casual and game type. Graceful
  degradation: a failing month is reported, never silently substituted.
- **Persistence** (`chesscoach.db`): SQLite under the git-ignored `data/`
  directory (WAL mode), schema versioned in a `meta` table.
- **Statistics** (`chesscoach.stats`): win/draw/loss rates overall, by
  color, by time class (bullet/blitz/rapid/daily always separate), opening
  frequency **vs** opening performance (distinct lists, minimum sample for
  performance ranking), opponent-rating brackets, monthly rating
  evolution. Sample sizes always reported; no Elo-improvement claims.
- **Privacy** (`chesscoach.privacy`): `privacy-check` scans tracked and
  staged files for local-config values, machine identifiers, absolute home
  paths, non-allowlisted emails, private keys and forbidden files (local
  config, databases, logs, credentials, model weights, `data/`).

## Data and privacy model

| Path | Tracked? | Contents |
|---|---|---|
| `config.example.toml` | yes | fictional placeholders only |
| `config.local.toml` | **no** | your usernames, rating, tokens, paths |
| `data/` | **no** | SQLite DB, raw archives, caches, exports |
| `AGENTS.md` | local only | agent instructions (see `.git/info/exclude`) |

- `.gitignore` excludes local config, `data/`, databases, logs, credentials,
  model weights, downloaded/generated PGNs.
- `scripts/pre-commit` runs `privacy-check --staged`. Note: if
  `core.hooksPath` is set by an external identity config, Git ignores
  `.git/hooks` — run the check manually before committing in that case.
- JSON output is redacted by default; findings never print matched values.

## Testing

```sh
uv run ruff check . && uv run ruff format --check .
# live API tests (opt-in, uses your configured username, minimal requests):
CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration
```

JSON Schemas are regenerated with `uv run python scripts/export_schemas.py`.

## Project structure

```
src/chesscoach/
├── cli.py            # Typer CLI: doctor, sync, stats, privacy-check, config
├── config.py         # Pydantic config, TOML loading, redaction
├── db.py             # SQLite schema and sessions
├── models.py         # internal domain models
├── schemas.py        # versioned JSON output models
├── schema_export.py  # JSON Schema generation
├── stats.py          # descriptive statistics
├── privacy.py        # privacy audit
└── chesscom/
    ├── client.py     # Published Data API client (throttle, retries)
    └── ingest.py     # archives -> SQLite (dedup, incremental, filters)
```

## License

MIT — see [LICENSE](LICENSE).
