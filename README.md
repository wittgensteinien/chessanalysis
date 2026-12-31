# chesscoach

Personalized opening repertoires built from your own online games and
adapted to your level — not generic opening theory.

chesscoach analyses your Chess.com history, finds the positions you actually
reach and recommends lines based on your results, your rating and your
opponents' tendencies. Train them with the local spaced-repetition UI or
export them as PGN for ChessTempo and Chessbook.

## How it works

1. **Import your games.** Retrieve your Chess.com history with incremental
   synchronization, deduplication and filters by date, time control and game
   type.
2. **Find what costs you points.** Compare your results by opening, color and
   opponent rating, then use Stockfish to identify recurring early-game
   weaknesses.
3. **Build your repertoire.** Combine objective evaluation, your own results,
   likely opponent replies and repertoire complexity under a configurable
   learning budget.
4. **Train and export.** Review the lines with local spaced repetition or
   export a validated PGN for ChessTempo and Chessbook.

Local-first, open-source and privacy-preserving on macOS (Apple Silicon).
No LLM is required.

## Requirements

- macOS on Apple Silicon
- [`uv`](https://docs.astral.sh/uv/) for dependency and Python management
- Python 3.12+ (uv installs the pinned version from `.python-version`)
- Stockfish via Homebrew for engine analysis: `brew install stockfish`
- Maia-3 weights, optional, for human move prediction

## Setup

```sh
uv sync                                    # installs Python 3.12 + dependencies
cp config.example.toml config.local.toml   # then edit config.local.toml
uv run chesscoach doctor                   # verify the environment
```

`config.local.toml` is **git-ignored** and holds all personal values:
usernames, rating, tokens, engine paths and analysis preferences. Never
commit it. `chesscoach privacy-check` scans tracked files for accidental
disclosure of local configuration values.

## Usage

```sh
# Environment, import and statistics
uv run chesscoach doctor
uv run chesscoach sync                    # incremental Chess.com import
uv run chesscoach sync --limit 3          # only the 3 most recent months
uv run chesscoach sync --from-month 2024-01 --to-month 2024-06
uv run chesscoach sync --time-class rapid --rated
uv run chesscoach stats
uv run chesscoach stats --json            # machine-readable, redacted
uv run chesscoach stats --time-class blitz --color white

# Engine analysis and recurring weaknesses
uv run chesscoach engine benchmark --json
uv run chesscoach position analyze --fen "<FEN>" --tier standard --json
uv run chesscoach analyze --limit 10 --ply-limit 20 --tier auto
uv run chesscoach analyze --tier screening --json
uv run chesscoach weaknesses --json

# Human move prediction and likely opponent replies
uv run chesscoach position predict --fen "<FEN>" --elo 1500 --json
uv run chesscoach opponent --fen "<FEN>" --elo 1500 --json

# Repertoire generation, validation, real-game audit and export
# Public course examples: Blitzstream's easy Scotch (White) and easy
# Scandinavian (Black).
uv run chesscoach repertoire generate --name scotch \
  --root-fen "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2" \
  --budget 60 --depth 16 --min-reach-probability 0.015 --reach-first --json
uv run chesscoach repertoire generate --name scandinavian-black \
  --root-fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1" \
  --history-eco "B01" --history-time-class blitz --history-scan-games 800
uv run chesscoach repertoire validate --name scotch --json
uv run chesscoach repertoire audit --name scotch --time-class blitz
uv run chesscoach repertoire audit --name scotch --json
uv run chesscoach repertoire export --name scotch --out data/repertoires/scotch.pgn
uv run chesscoach repertoire export --name scotch --out data/repertoires/scotch-notes.pgn --notes
uv run chesscoach repertoire show --name scotch --json

# Local spaced-repetition training
uv run chesscoach serve --name scotch --open    # http://127.0.0.1:8765
uv run chesscoach serve --name scotch --port 9000
uv run chesscoach serve --name scotch --focus-main-line

# Configuration and privacy
uv run chesscoach config show             # sensitive values masked
uv run chesscoach privacy-check
uv run chesscoach privacy-check --staged
```

`repertoire generate` supports per-run tuning via `--max-replies-per-node`,
`--min-reach-probability`, `--max-phase2-duration-seconds`,
`--reach-first/--no-reach-first`, `--min-history-cover` and
`--history-prior-strength`.

### Unified repertoire workflow

The recommended workflow works across both new openings (cold-start) and
established openings with rich game history:

1. **Reach-first expansion with Bayesian history shrinkage.** Opponent replies
   are selected by cumulative reach (`R_child >= min_reach_probability`,
   summing transpositions) rather than stopping at a fixed local coverage cap.
   Personal history weight scales smoothly with sample size
   (`w_hist * n / (n + k)`) so 1-game samples cannot distort Maia rankings.
   Use `min_reach_probability = 0.01–0.015` (depth 14–20) for broad early-game
   foundations, and lower it to `0.004–0.005` (depth 20–24) for deep
   sub-variation modules starting at move 6–8 where little personal history exists.
2. **Empirical floor.** Any opponent reply actually encountered repeatedly in
   your imported games (`min_history_count_to_cover`, default 3; or
   `min_loss_history_count`, default 2 when your score is below 50%) is
   guaranteed to be covered.
3. **Multi-variation theory skeleton (`<name>.source.pgn`).** Place an optional
   local PGN at `data/repertoires/<name>.source.pgn`. Player positions must
   have one unambiguous move (conflicting player moves are rejected), while
   opponent positions can declare **multiple variations** (`must_cover`): the
   first variation defines the primary main line (which must end at a player
   move), and every side variation is guaranteed to be covered even at low
   initial history.
4. **Tactical conversion guard.** Winning branches (`winning_threshold_cp`) do
   not stop mid-sacrifice or while the opponent still has forcing checks; they
   continue until material is settled.
5. **Audit against real games.** Run `uv run chesscoach repertoire audit --name <name>`
   after playing new games to compare model `InBook(4/8/12/16)` against
   empirical `InBook_history`, spot ultra-low-reach tunnels and list the top
   uncovered opponent exits ranked by losses.

`repertoire export` writes a clean training tree by default: covered replies
with a recommended response only. Use `--full` to include alternative moves and
uncovered leaves, or `--notes` to embed the local coaching notes in player-move
comments.

### Optional: Maia-3 setup

Maia-3 estimates moves a human is likely to play at a chosen rating. It is
not used as an objective evaluation engine.

```sh
# Dedicated venv: torch stays out of the core project.
uv venv data/maia3/venv --python 3.12
uv pip install --python data/maia3/venv/bin/python "git+https://github.com/CSSLab/maia3.git"
HF_HOME="$PWD/data/maia3/hf" data/maia3/venv/bin/maia3-cache --model maia3-79m
```

All of `data/` (venv, checkpoints and caches) is git-ignored. Maia-3 code is
AGPL-3.0; model weights are governed by their HuggingFace model card. The
application invokes the engine as an external subprocess and never
redistributes weights. Run commands from the repository root so relative
paths in the configuration resolve correctly.

All commands support `--json` with a `schema_version` field. JSON output is
**redacted by default**; pass `--no-redact` only for local, unmasked output.
JSON Schemas live in [`schemas/`](schemas/README.md).

Exit codes: `0` success · `1` check failed or privacy findings · `2` usage or
configuration error.

## Features

- **Game import.** Complete Chess.com history, incremental sync,
  deduplication, raw PGN/JSON preservation and filters by month, time class,
  rated/casual status and game type. Completed games only; a failing import
  is reported rather than silently replaced.
- **Useful statistics.** Win/draw/loss rates by color, time control, opening
  and opponent rating. Opening frequency is kept separate from opening
  performance, with sample sizes always visible.
- **Recurring weaknesses.** Progressive Stockfish analysis identifies
  opening-phase losses and compares the played move with stronger
  alternatives. Results are cached for incremental recomputation.
- **Realistic opponent replies.** Maia-3 human move prediction is combined
  with the reactions of your own opponents in your historical games. Human
  prediction, objective evaluation and empirical results remain separate.
- **Personalized repertoires.** Generate White or Black repertoires under a
  learning budget. Candidate moves consider engine evaluation, your historical
  performance, familiarity and complexity; transpositions are deduplicated.
  Validate every move with python-chess and export main lines plus variations
  as PGN.
- **Local training.** Play repertoire moves on a real chessboard with drag
  and drop or click-click, automatic line continuation, spaced-repetition
  scheduling, personal notes and explicit move preferences.
- **Privacy by default.** Games, databases, caches and generated repertoires
  live under the git-ignored `data/` directory. Personal configuration lives
  exclusively in `config.local.toml`.

## Local spaced-repetition training

`chesscoach serve` starts a **loopback-only** web server, by default on
`127.0.0.1:8765`. It has no authentication: do not expose it to a network.

- Play the recommended move directly on the board. Illegal moves snap back
  without penalty; a legal but wrong move records a lapse.
- After a correct answer, the most likely opponent reply is played and the
  line continues automatically. After a wrong answer, the expected move is
  demonstrated before the line continues.
- The transparent SM-2-lite schedule starts at 1 day, then 3 days, then uses
  interval × ease. A wrong answer schedules a relearn in 10 minutes.
- With `--focus-main-line`, new cards are served main line first, then the
  recommended responses to probable early deviations. Due cards keep their
  SM-2 order.
- Notes live in `data/repertoires/<name>.notes.json`; move preferences live in
  `data/repertoires/<name>.prefs.json`. Both are local and git-ignored.
- White and Black repertoires are supported, with automatic board orientation.
- The board and pieces are vendored locally. The page makes no external
  requests and uses no LLM, analytics or request logs.

## Data and privacy

| Path | Tracked? | Contents |
|---|---|---|
| `config.example.toml` | yes | fictional placeholders only |
| `config.local.toml` | **no** | your usernames, rating, tokens and paths |
| `data/` | **no** | games, SQLite DB, caches and generated repertoires |

`.gitignore` excludes local configuration, personal data, databases, logs,
credentials, model weights and downloaded or generated PGNs. JSON output is
redacted by default, and privacy findings never print matched values.

## Development

```sh
uv run mypy                                   # strict type checking
uv run pytest                                 # offline E2E tests
CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration   # live APIs/engines
uv run ruff check . && uv run ruff format --check .
uv run python scripts/export_schemas.py       # regenerate JSON Schemas
```

## License

MIT — see [LICENSE](LICENSE).
