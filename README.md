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

# Engine analysis
uv run chesscoach engine benchmark --json          # tier timings on this machine
uv run chesscoach position analyze --fen "<FEN>" --tier standard --json
uv run chesscoach analyze --limit 10 --ply-limit 20 --tier auto
uv run chesscoach analyze --tier screening --json   # cheap full pass
uv run chesscoach weaknesses --json                 # recurring weakness report

# Human move prediction & opponent replies
uv run chesscoach position predict --fen "<FEN>" --elo 1500 --json   # Maia-3
uv run chesscoach opponent --fen "<FEN>" --elo 1500 --json           # maia + own history

# Repertoire generation
# Example repertoires below: the easy Scotch (White) and the easy Scandinavian
# (Black), two public courses by Blitzstream.
uv run chesscoach repertoire generate --name scotch --budget 50 --json
uv run chesscoach repertoire generate --root-fen "<FEN>" --budget 30 --depth 16
# Black repertoire: owner = side to move at the root (here Black after 1.e4)
uv run chesscoach repertoire generate --name scandinavian-black \
  --root-fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1" \
  --history-eco "B01" --history-time-class blitz --history-scan-games 800
uv run chesscoach repertoire validate --name scotch --json
uv run chesscoach repertoire export --name scotch --out data/repertoires/scotch.pgn
uv run chesscoach repertoire show --name scotch --json

# Local web UI — spaced-repetition training
uv run chesscoach serve --name scotch --open    # http://127.0.0.1:8765
uv run chesscoach serve --name scotch --port 9000
```

### Maia-3 setup (optional)

```sh
# Maia-3 in a dedicated venv (torch stays out of the core project):
uv venv data/maia3/venv --python 3.12
uv pip install --python data/maia3/venv/bin/python "git+https://github.com/CSSLab/maia3.git"
HF_HOME="$PWD/data/maia3/hf" data/maia3/venv/bin/maia3-cache --model maia3-79m
```

All of `data/` (venv, checkpoints, caches) is git-ignored. Maia-3 code is
AGPL-3.0 (CSSLab/maia3); model weights are governed by their HuggingFace
model card — we invoke the engine as an external subprocess and never
redistribute weights. Run commands from the repo root (relative paths in
config resolve from the current directory).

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
- **Engine analysis** (`chesscoach.engine`): Stockfish 19 via
  UCI (python-chess), three progressive tiers — screening (depth 13,
  MultiPV 1), standard (19/3), deep (22/5), all configurable. Evaluations
  normalized to White's perspective with mate scores kept separate from
  centipawns; the played move is always explicitly evaluated (position
  after the move analysed directly); cache keyed by FEN + engine version +
  parameters (+ history digest for repetition-sensitive positions);
  incremental per-game state; `auto` mode escalates screening → standard →
  deep only on detected losses. Measured on the target M1 Pro
  (4 threads, 256 MB hash): **~127 ms/position screening, ~5.6 s standard,
  ~25.8 s deep** — which is why deep is reserved for critical positions.
- **Weaknesses** (`chesscoach.weaknesses`): recurring
  early-game weaknesses by ECO (opening-phase average loss, sample sizes
  always shown), loss distribution by game phase, top individual losses
  with played move vs engine best move. Engine loss, empirical outcomes
  and (future) human probabilities are kept strictly separate.
- **Maia-3** (`chesscoach.maia`): human move prediction via
  the official `maia3-uci` engine (79M model on CPU, dedicated venv).
  Candidates ordered by policy probability with value-head WDL (predicted
  human game outcome, side-to-move perspective) — explicitly NOT an
  objective evaluation and never mixed with Stockfish scores. Absolute
  policy probabilities are not exposed by the UCI interface in this
  release (verified against the source); the ranking is. Cached by
  FEN+model+Elo+history digest; move history is preserved for inference
  (`--use-uci-history`).
- **Opponent replies** (`chesscoach.opponent`): combines
  Maia-3 candidates and personal history (moves played at the position in
  your own games — the reactions of your own opponents) — components
  always separate, plus a transparent configurable heuristic blend
  (`encounter_probability`, weights in `[opponent]`, defaults favor
  history) clearly labeled as prioritization heuristic, not a validated
  probability model.
- **Repertoire optimization** (`chesscoach.repertoire`):
  best-first expansion of a position graph from a root FEN under a
  configurable **learning budget** (maximum unique positions, 4-field FEN
  transposition-deduplicated). **Main-line priority**: main-line nodes get a
  frontier boost so the main line extends to `max_opening_depth_plies`
  BEFORE the budget is spent on breadth — the continuation after the key
  move is always covered (reach probabilities stored on nodes stay true;
  only expansion order is affected). The **repertoire owner is the side to
  move at the root FEN** (`player_color` in the report): White roots build
  White repertoires, Black roots build Black repertoires — evaluations are
  stored White POV (schema contract) and flipped to the owner's perspective
  for scoring, loss computations and validation. Player nodes: candidates =
  Stockfish MultiPV lines within `max_eval_loss_cp` of the best line ∪
  historically played moves (explicitly analysed when outside MultiPV),
  scored with a transparent configurable formula (evaluation + smoothed
  personal win rate + familiarity − complexity, weights in `[repertoire]`);
  the best becomes the main move, the rest are recorded as alternatives —
  so a nearly equivalent but familiar/simpler move can beat the engine's
  top choice. Opponent nodes: replies = Maia-3 rank-decay + personal
  history blend (same heuristic as `chesscoach opponent`), covered up to
  `min_opponent_coverage` within `max_replies_per_node`; uncovered replies
  are recorded with their probabilities. The history scan can be restricted
  per generation (`--history-eco` comma-separated prefixes,
  `--history-time-class`, `--history-scan-games`) and is always filtered to
  games the owner played as the repertoire color. Expansion uses the cheaper
  `expansion_tier`; the main line is re-checked at `validation_tier`
  (deep) when `validate_mainline_deep` is on. `repertoire validate`
  replays every stored move with python-chess (legality authoritative) and
  checks budget, coverage and eval tolerance **without new engine calls**;
  `repertoire export` writes a standards-compliant PGN (main line +
  variations, structured-data comments only — no fabricated strategy
  text, generic headers) suitable for ChessTempo/Chessbook, and re-parses
  it as a sanity check. Objective evaluation, human prediction, empirical
  outcomes and personal performance remain separate fields throughout; no
  Elo-improvement claims are made.

## Local web UI — spaced repetition

`chesscoach serve` starts a **loopback-only** web server (default
`127.0.0.1:8765`, no auth — do not expose it) to test the spaced-repetition
loop on a generated repertoire:

- Cards = the repertoire's White-to-move positions with a recommended main
  move; you **play the move on the board** (drag & drop or click-click).
  Illegal moves snap back without penalty; a legal but wrong move records a
  lapse. Candidate buttons remain available as an optional hint
  ("Afficher les choix").
- **Automatic advancement** (no "next" button): after a correct answer the
  line continues automatically to the next card of the line
  (`next_card` in the answer response). After a **wrong** answer, the
  repertoire move is **demonstrated on the board** (then the most likely
  opponent reply) and the line still continues from that expected move —
  the SRS picker only chooses the next card at the end of a line
  (due first, then new). The "Pourquoi" note stays visible until the next
  answer, so reading time is unlimited.
- **SM-2-lite schedule** (transparent, in `srs.py`): correct → 1 day, 3 days,
  then interval × ease (ease +0.1, max 3.0); wrong → relearn in 10 minutes
  (ease −0.2, min 1.3). State lives in the git-ignored SQLite DB
  (`srs_cards` table); "Réinitialiser" clears it.
- After a correct answer, the most likely opponent reply is auto-played on
  the board, and a **"Pourquoi" note** explains the move. Notes live in a
  LOCAL, git-ignored file `data/repertoires/<name>.notes.json`
  (position_key → text), written by the user or the external reasoning
  agent from the structured analysis — never fabricated by the application.
  Edits are picked up without restart (mtime check).
- **Move preferences**: `data/repertoires/<name>.prefs.json`
  (position_key → UCI or SAN) forces the main move at a player node during
  `repertoire generate` — e.g. to learn a public course line (easy Scotch)
  even when history/scoring would pick another move. The override is always
  recorded in the report notes and the move's `source` field ("preference"),
  and flagged if it exceeds `max_eval_loss_cp` — never silent.
- **Black repertoires** are trained the same way: the board orients to the
  owner's color, move input accepts the owner's moves only, and the card
  label reads "Aux Noirs" (owner color injected from `report.player_color`).
- JSON endpoints (`/api/state`, `/api/answer`, `/api/cards`, `/api/stats`,
  `/api/reset`) expose the whole loop for inspection; `/api/state` also
  serves the legal moves (python-chess authoritative) that feed the board
  validator.
- The board is **cm-chessboard 8.15.8** (MIT) with the Wikimedia/Cburnett
  SVG pieces (CC BY-SA 3.0), **vendored** under
  `src/chesscoach/web/vendor/` and served locally — the page makes **no
  external requests** (no CDN). See `web/vendor/THIRD_PARTY_NOTICES.md`.
  The NC-licensed Staunty sprite set is deliberately not vendored.
- No LLM, no analytics, no request logs.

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

## Testing policy

**No unit tests.** Type checking is mandatory (`mypy --strict` on `src/`
and `tests/`). Tests are end-to-end (real CLI in a subprocess) and, only
when necessary, live integration tests (real network / real engine) —
all opt-in for anything external:

```sh
uv run mypy                                   # type checking (required, strict)
uv run pytest                                 # offline E2E tests (subprocess CLI)
CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration   # live API + engine + full pipeline
uv run ruff check . && uv run ruff format --check .
uv run python scripts/export_schemas.py       # regenerate JSON Schemas
```

## Project structure

```
src/chesscoach/
├── cli.py            # Typer CLI: doctor, sync, stats, analyze, weaknesses,
│                     #   position analyze/predict, opponent, engine benchmark,
│                     #   repertoire generate/validate/export/show, privacy-check
├── config.py         # Pydantic config, TOML loading, redaction
├── db.py             # SQLite schema (games, sync_state, caches, repertoires)
├── models.py         # internal domain models
├── schemas.py        # versioned JSON output models
├── schema_export.py  # JSON Schema generation
├── stats.py          # descriptive statistics
├── weaknesses.py     # recurring weakness aggregation
├── opponent.py       # opponent reply estimation: maia + history
├── privacy.py        # privacy audit
├── engine/
│   ├── stockfish.py  # UCI wrapper: tiers, White-POV scores, mate separate, cache
│   └── analyzer.py    # move assessment, tier escalation, incremental pipeline, benchmark
├── maia/
│   └── client.py     # Maia-3 UCI subprocess: human move prediction, WDL, cache
├── repertoire/       # Repertoire optimization
│   ├── history.py    # one-pass own/opponent move stats per position
│   ├── scoring.py    # transparent candidate-move scoring formula
│   ├── generate.py   # best-first budget-constrained tree optimizer
│   ├── validate.py   # legality/budget/coverage/eval checks (no engine calls)
│   └── export.py     # PGN export via python-chess (+ re-parse sanity check)
├── srs.py            # SM-2-lite spaced-repetition scheduling (local UI)
├── server.py         # loopback-only web UI + JSON API (stdlib http.server)
├── web/vendor/       # vendored cm-chessboard (MIT) + Cburnett pieces (CC BY-SA 3.0)
└── chesscom/
    ├── client.py     # Published Data API client (throttle, retries)
    └── ingest.py     # archives -> SQLite (dedup, incremental, filters)
```

## License

MIT — see [LICENSE](LICENSE).
