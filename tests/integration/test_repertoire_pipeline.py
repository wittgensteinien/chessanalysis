"""Live integration test for the repertoire pipeline (opt-in).

Run with: CHESSCOACH_RUN_INTEGRATION=1 uv run pytest -m integration

The full CLI pipeline (generate -> validate -> export) runs in a subprocess
against a TEMP workspace holding a SYNTHETIC database (fictional players,
fictional ratings, fabricated Scotch games) and the REAL engines
(Stockfish + Maia-3) configured from the local machine. No personal data is
used or emitted; the real ./data database is never touched.

Skipped when engines are unavailable.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.pgn
import pytest

from chesscoach.config import load_config
from chesscoach.db import connect, init_db
from chesscoach.opponent import position_key

pytestmark = pytest.mark.integration

RUN_INTEGRATION = os.environ.get("CHESSCOACH_RUN_INTEGRATION") == "1"
REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

# Synthetic Scotch Game lines (SAN from the startpos).
# Fictional games only — no real player data.
_RAW_LINES: list[tuple[str, str, str]] = [
    # (moves as a SAN string, result, player_color) — fictional games only.
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3 Nge7", "1-0", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3 Nge7", "0-1", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3", "1/2-1/2", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2 Nd5 c4", "1-0", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2 Nd5 c4", "0-1", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 g6 Be3 Bg7 Nc3", "1-0", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 g6 Be3 Bg7 Nc3", "1/2-1/2", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Qh4 Nc3 Bb4 Be2", "0-1", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Qh4 Nc3 Bb4 Be2", "1-0", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Nb3", "1-0", "white"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Nb3", "0-1", "white"),
    # Player as Black in the Scotch (own replies feed the "own" map).
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3 Nge7", "0-1", "black"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5 Be3 Qf6 c3 Nge7", "1-0", "black"),
    ("e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5 Qe7 Qe2", "1/2-1/2", "black"),
]
LINES: list[tuple[list[str], str, str]] = [
    (moves.split(), result, color) for moves, result, color in _RAW_LINES
]


def _make_pgn(moves: list[str], result: str, player_color: str, index: int) -> str:
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "synthetic fixture"
    game.headers["Site"] = "synthetic"
    game.headers["Date"] = "2026.01.15"
    game.headers["Round"] = str(index)
    white = "synthetic_player" if player_color == "white" else "synthetic_opponent"
    black = "synthetic_opponent" if player_color == "white" else "synthetic_player"
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["Result"] = result
    game.headers["ECO"] = "C45"
    game.headers["Opening"] = "Scotch Game"
    game.headers["WhiteElo"] = "1500" if player_color == "white" else "1450"
    game.headers["BlackElo"] = "1450" if player_color == "white" else "1500"
    node: chess.pgn.GameNode = game
    for san in moves:
        move = board.parse_san(san)
        board.push(move)
        node = node.add_variation(move)
    out = io.StringIO()
    print(game, file=out)
    return out.getvalue()


def _build_synthetic_db(db_path: Path) -> None:
    conn = connect(db_path)
    init_db(conn)
    now = datetime.now(tz=UTC).isoformat()
    for index, (moves, result, player_color) in enumerate(LINES):
        pgn = _make_pgn(moves, result, player_color, index)
        if player_color == "white":
            player_result = {"1-0": "win", "0-1": "loss", "1/2-1/2": "draw"}[result]
            white_name, black_name = "synthetic_player", "synthetic_opponent"
            white_rating, black_rating = 1500, 1450
        else:
            player_result = {"1-0": "loss", "0-1": "win", "1/2-1/2": "draw"}[result]
            white_name, black_name = "synthetic_opponent", "synthetic_player"
            white_rating, black_rating = 1450, 1500
        conn.execute(
            "INSERT INTO games (site, external_id, url, played_at, year, month,"
            " time_class, time_control, rated, game_type, white_username,"
            " black_username, white_rating, black_rating, result, eco, opening,"
            " player_color, player_result, pgn, raw_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "synthetic",
                f"synthetic-{index}",
                "",
                f"2026-01-{10 + index % 20:02d}T18:00:00Z",
                2026,
                1,
                "blitz",
                "300",
                1,
                "chess",
                white_name,
                black_name,
                white_rating,
                black_rating,
                result,
                "C45",
                "Scotch Game",
                player_color,
                player_result,
                pgn,
                "{}",
                now,
            ),
        )
    conn.commit()
    conn.close()


def _write_config(workspace: Path, stockfish: str, maia_uci: str) -> None:
    (workspace / "config.local.toml").write_text(
        f"""[player]
chesscom_username = "synthetic_player"
rating = 1500

[paths]
data_dir = "data"

[engine]
stockfish_path = "{stockfish}"
threads = 4
hash_mb = 128
screening_depth = 10
screening_multipv = 1
standard_depth = 12
standard_multipv = 3
deep_depth = 14
deep_multipv = 3

[maia]
uci_path = "{maia_uci}"
model = "79m"
cache_dir = "{workspace}/hf-cache"
device = "cpu"
elo = 1600
multipv = 3
use_history = true
temperature = 0.0

[opponent]
weight_maia = 0.4
weight_history = 0.6

[repertoire]
learning_budget_positions = 16
max_opening_depth_plies = 6
min_opponent_coverage = 0.5
max_eval_loss_cp = 50
target_rating = 1600
target_time_control = "blitz"
weight_eval = 1.0
weight_history = 1.0
weight_familiarity = 0.5
weight_complexity = 0.3
history_time_class = "blitz"
history_eco = "C45"
history_min_opponent_rating = 0
history_max_opponent_rating = 9999
history_scan_games = 100
history_ply_limit = 20
expansion_tier = "screening"
validation_tier = "screening"
validate_mainline_deep = false
max_replies_per_node = 4
min_reply_probability = 0.01
root_fen = "{ROOT_FEN}"
""",
        encoding="utf-8",
    )


def run_cli(args: list[str], cwd: Path, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(cwd / "config.local.toml")
    return subprocess.run(
        [sys.executable, "-m", "chesscoach", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.mark.skipif(
    not RUN_INTEGRATION, reason="set CHESSCOACH_RUN_INTEGRATION=1 to run live tests"
)
def test_repertoire_pipeline_synthetic(tmp_path: Path) -> None:
    config, _ = load_config(REPO_ROOT / "config.local.toml")
    stockfish = config.engine.stockfish_path
    maia_uci = str((REPO_ROOT / config.maia.uci_path).resolve())
    if not Path(stockfish).exists():
        pytest.skip(f"stockfish not found at {stockfish}")
    if not Path(maia_uci).exists():
        pytest.skip(f"maia3-uci not found at {maia_uci}")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _build_synthetic_db(workspace / "data" / "chesscoach.db")
    _write_config(workspace, stockfish, maia_uci)
    # Local move preference (public course line): force Nf3 at the root.
    # The override must be visible in the report — never silent.
    prefs_dir = workspace / "data" / "repertoires"
    prefs_dir.mkdir(parents=True)
    root_key = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
    (prefs_dir / "synthetic.prefs.json").write_text(json.dumps({root_key: "Nf3"}), encoding="utf-8")

    # -- generate ---------------------------------------------------------------
    generated = run_cli(["repertoire", "generate", "--name", "synthetic", "--json"], workspace)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    report = json.loads(generated.stdout)
    assert report["schema_version"]
    assert report["total_positions"] >= 2
    assert report["trainable_positions"] <= 16
    assert report["nodes"]
    assert report["main_line_san"], "expected a non-empty main line"
    assert report["engine"]
    # No personal data: fictional usernames must not leak into the report.
    assert "synthetic_player" not in generated.stdout
    assert "synthetic_opponent" not in generated.stdout

    # History must actually contribute — guards against a wrong root FEN
    # (a root that never occurs in the scanned games would silently yield
    # hist_count=0 everywhere while the pipeline still "works").
    hist_counts = []
    for rep_node in report["nodes"]:
        for move in [
            rep_node.get("main_move"),
            *rep_node.get("alternatives", []),
            *rep_node.get("replies", []),
        ]:
            if move:
                hist_counts.append(move.get("hist_count", 0))
    assert any(count > 0 for count in hist_counts), (
        "no historical data matched any node — check the root FEN"
    )

    # -- preference override ---------------------------------------------------
    root_node = next(n for n in report["nodes"] if n["ply"] == 0)
    assert root_node["main_move"]["uci"] == "g1f3", "preference must force Nf3"
    assert root_node["main_move"]["source"] == "preference"
    assert any("preference override" in note for note in report["notes"]), (
        "the override must be recorded in the report notes — never silent"
    )

    # -- validate ---------------------------------------------------------------
    validated = run_cli(["repertoire", "validate", "--name", "synthetic", "--json"], workspace)
    assert validated.returncode == 0, validated.stdout + validated.stderr
    validation = json.loads(validated.stdout)
    assert validation["ok"] is True, validation["issues"]
    assert validation["positions_checked"] >= 2
    assert validation["moves_checked"] > 0
    assert validation["budget_ok"] is True

    # -- export -----------------------------------------------------------------
    out_pgn = workspace / "repertoire.pgn"
    exported = run_cli(
        [
            "repertoire",
            "export",
            "--name",
            "synthetic",
            "--out",
            str(out_pgn),
            "--full",
            "--json",
        ],
        workspace,
    )
    assert exported.returncode == 0, exported.stdout + exported.stderr
    assert out_pgn.exists()
    text = out_pgn.read_text(encoding="utf-8")
    # Generic headers only — no fictional usernames in the exported PGN.
    assert "synthetic_player" not in text
    assert "synthetic_opponent" not in text

    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors
    mainline = list(game.mainline_moves())
    assert len(mainline) >= 2, "expected at least one full move in the main line"
    # The verbose export retains alternative replies / candidates.
    node: chess.pgn.GameNode = game
    variation_count = 0
    while node.variations:
        variation_count += len(node.variations) - 1
        node = node.variations[0]
    assert variation_count >= 1, "expected at least one alternative variation"

    # -- PGN tree invariant: every covered reply has a player response ---------
    # Regression test: the export must never contain a covered opponent reply
    # ("reply" / "alt-reply") as a bare leaf variation — each must be followed
    # by at least one recommended player move ("main" / "alternative").
    def node_comment(n: chess.pgn.GameNode) -> str:
        comments: object = getattr(n, "comments", None)
        if isinstance(comments, list) and comments and isinstance(comments[0], str):
            return comments[0]
        c: object = getattr(n, "comment", "")
        return c if isinstance(c, str) else ""

    def walk(node: chess.pgn.GameNode) -> None:
        for child in node.variations:
            comment = node_comment(child)
            if comment.startswith("[reply |") or comment.startswith("[alt-reply |"):
                child_comments = [node_comment(c) for c in child.variations]
                has_player = any(
                    c.startswith("[main |") or c.startswith("[alternative |")
                    for c in child_comments
                )
                assert has_player, (
                    f"covered reply {child.move} ({comment}) has no subsequent "
                    f"player move — children: {child_comments}"
                )
            walk(child)

    walk(game)

    # -- report metrics ----------------------------------------------------------
    assert report["trainable_positions"] >= 1
    assert report["covered_replies"] >= 1
    # Depth-limit leaves are intentionally demoted and counted. Check the
    # accounting against the generation notes rather than requiring zero.
    demoted_notes = [note for note in report["notes"] if "demoted to uncovered" in note]
    assert report["incomplete_branches"] == len(demoted_notes)
    assert report["incomplete_branches"] >= 1
    # Maia heuristic sources must never be labelled as bare "maia".
    assert "src=maia " not in text and "src=maia]" not in text, (
        "bare 'src=maia' label found — heuristic misrepresented as prediction"
    )


@pytest.mark.skipif(
    not RUN_INTEGRATION, reason="set CHESSCOACH_RUN_INTEGRATION=1 to run live tests"
)
def test_theory_source_pipeline_synthetic(tmp_path: Path) -> None:
    """Theory overrides are forced and the main line stops at its boundary."""
    config, _ = load_config(REPO_ROOT / "config.local.toml")
    stockfish = config.engine.stockfish_path
    maia_uci = str((REPO_ROOT / config.maia.uci_path).resolve())
    if not Path(stockfish).exists():
        pytest.skip(f"stockfish not found at {stockfish}")
    if not Path(maia_uci).exists():
        pytest.skip(f"maia3-uci not found at {maia_uci}")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _build_synthetic_db(workspace / "data" / "chesscoach.db")
    _write_config(workspace, stockfish, maia_uci)
    repertoire_dir = workspace / "data" / "repertoires"
    repertoire_dir.mkdir(parents=True)

    def key_after(moves: list[str]) -> str:
        board = chess.Board(ROOT_FEN)
        for san in moves:
            board.push_san(san)
        return position_key(board)

    (repertoire_dir / "theory.source.pgn").write_text(
        f'''[Event "Synthetic theory"]
[SetUp "1"]
[FEN "{ROOT_FEN}"]
[Result "*"]

2.Nf3 Nc6 3.Bb5 *
''',
        encoding="utf-8",
    )
    generated = run_cli(["repertoire", "generate", "--name", "theory", "--json"], workspace)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    report = json.loads(generated.stdout)
    expected_line = ["Nf3", "Nc6", "Bb5"]
    assert report["main_line_san"] == expected_line

    root_node = next(node for node in report["nodes"] if node["ply"] == 0)
    assert root_node["main_move"]["uci"] == "g1f3"
    assert root_node["main_move"]["source"] == "theory"
    reply_node = next(
        node for node in report["nodes"] if node["position_key"] == key_after(["Nf3"])
    )
    assert reply_node["main_reply_uci"] == "b8c6"
    assert any(
        reply["uci"] == "b8c6" and "theory" in reply["source"] for reply in reply_node["replies"]
    )
    boundary = next(
        node for node in report["nodes"] if node["position_key"] == key_after(expected_line)
    )
    assert boundary["side_to_move"] == "black"
    assert boundary["replies"] == []
    assert boundary["main_reply_uci"] is None

    out_pgn = workspace / "theory.pgn"
    exported = run_cli(
        ["repertoire", "export", "--name", "theory", "--out", str(out_pgn), "--json"],
        workspace,
    )
    assert exported.returncode == 0, exported.stdout + exported.stderr
    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    board = game.board()
    exported_line: list[str] = []
    for move in game.mainline_moves():
        exported_line.append(board.san(move))
        board.push(move)
    assert exported_line == expected_line

    (repertoire_dir / "opponent-ending.source.pgn").write_text(
        f'''[Event "Synthetic opponent ending"]
[SetUp "1"]
[FEN "{ROOT_FEN}"]
[Result "*"]

2.Nf3 Nc6 3.Bb5 a6 *
''',
        encoding="utf-8",
    )
    opponent_ending = run_cli(
        ["repertoire", "generate", "--name", "opponent-ending", "--json"], workspace
    )
    assert opponent_ending.returncode == 2
    assert "ends after an opponent move" in opponent_ending.stdout + opponent_ending.stderr

    (repertoire_dir / "conflict.source.pgn").write_text(
        f'''[Event "Synthetic conflict"]
[SetUp "1"]
[FEN "{ROOT_FEN}"]
[Result "*"]

2.Nf3 (2.Nc3) 2...Nc6 *
''',
        encoding="utf-8",
    )
    conflict = run_cli(["repertoire", "generate", "--name", "conflict", "--json"], workspace)
    assert conflict.returncode == 2
    assert "conflicting theory" in conflict.stdout + conflict.stderr


@pytest.mark.skipif(
    not RUN_INTEGRATION, reason="set CHESSCOACH_RUN_INTEGRATION=1 to run live tests"
)
def test_winning_threshold_links_leaf_synthetic(tmp_path: Path) -> None:
    """A winning main move keeps a linked, explicitly finished child leaf."""
    config, _ = load_config(REPO_ROOT / "config.local.toml")
    stockfish = config.engine.stockfish_path
    maia_uci = str((REPO_ROOT / config.maia.uci_path).resolve())
    if not Path(stockfish).exists():
        pytest.skip(f"stockfish not found at {stockfish}")
    if not Path(maia_uci).exists():
        pytest.skip(f"maia3-uci not found at {maia_uci}")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _build_synthetic_db(workspace / "data" / "chesscoach.db")
    _write_config(workspace, stockfish, maia_uci)
    with (workspace / "config.local.toml").open("a", encoding="utf-8") as handle:
        handle.write("winning_threshold_cp = 1\n")

    generated = run_cli(["repertoire", "generate", "--name", "winning", "--json"], workspace)
    assert generated.returncode == 0, generated.stdout + generated.stderr
    report = json.loads(generated.stdout)
    assert any("winning threshold reached" in note for note in report["notes"])
    root_node = next(node for node in report["nodes"] if node["ply"] == 0)
    assert root_node["main_move"] is not None
    assert len(root_node["children"]) == 1
    child = next(
        node for node in report["nodes"] if node["position_key"] == root_node["children"][0]
    )
    assert child["expanded"] is True
    assert child["main_move"] is None
    assert child["replies"] == []

    validated = run_cli(["repertoire", "validate", "--name", "winning", "--json"], workspace)
    assert validated.returncode == 0, validated.stdout + validated.stderr
    validation = json.loads(validated.stdout)
    assert not any(issue["kind"] == "fen_mismatch" for issue in validation["issues"])
    assert validation["budget_ok"] is True

    out_pgn = workspace / "winning.pgn"
    exported = run_cli(
        ["repertoire", "export", "--name", "winning", "--out", str(out_pgn), "--json"],
        workspace,
    )
    assert exported.returncode == 0, exported.stdout + exported.stderr
    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors
    assert len(list(game.mainline_moves())) == 1
