"""E2E tests for the `repertoire` command group.

Offline only: engine paths point to nonexistent binaries so no real engine
is started. Live pipeline tests live in tests/integration/ (opt-in).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.e2e

ROOT_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"


def run_cli(args: list[str], cwd: Path, timeout: int = 120) -> subprocess.CompletedProcess[str]:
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


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Temp project dir: fictional config, no engines, empty data dir."""
    (tmp_path / "config.local.toml").write_text(
        '[player]\nchesscom_username = "e2e_player"\n\n'
        '[paths]\ndata_dir = "data"\n\n'
        '[engine]\nstockfish_path = "/nonexistent/stockfish"\n\n'
        '[maia]\nuci_path = "nonexistent/maia3-uci"\n',
        encoding="utf-8",
    )
    return tmp_path


def test_repertoire_help_lists_subcommands(workspace: Path) -> None:
    result = run_cli(["repertoire", "--help"], workspace)
    assert result.returncode == 0
    for command in ("generate", "validate", "export", "show", "audit"):
        assert command in result.stdout


def test_generate_requires_root_fen(workspace: Path) -> None:
    result = run_cli(["repertoire", "generate"], workspace)
    assert result.returncode == 2
    assert "root FEN required" in result.stdout + result.stderr


def test_generate_rejects_invalid_root_fen(workspace: Path) -> None:
    result = run_cli(["repertoire", "generate", "--root-fen", "not-a-fen"], workspace)
    assert result.returncode == 2
    assert "invalid root FEN" in result.stdout + result.stderr


def test_generate_without_stockfish_exits_2(workspace: Path) -> None:
    # Valid root, empty database, but the engine binary does not exist:
    # graceful, actionable error — no crash, no synthetic fallback.
    result = run_cli(
        ["repertoire", "generate", "--root-fen", ROOT_FEN, "--budget", "3"],
        workspace,
    )
    assert result.returncode == 2
    assert "Stockfish" in result.stdout + result.stderr


def test_validate_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(["repertoire", "validate", "--name", "nothing"], workspace)
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_export_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(
        ["repertoire", "export", "--name", "nothing", "--out", "out.pgn"],
        workspace,
    )
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_show_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(["repertoire", "show", "--name", "nothing"], workspace)
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_generate_json_error_is_redacted(workspace: Path) -> None:
    # Error output must not leak the configured (fictional) username.
    result = run_cli(["repertoire", "generate", "--root-fen", ROOT_FEN, "--json"], workspace)
    assert result.returncode == 2
    assert "e2e_player" not in result.stdout + result.stderr


def test_help_lists_repertoire_command(workspace: Path) -> None:
    result = run_cli(["--help"], workspace)
    assert result.returncode == 0
    assert "repertoire" in result.stdout
    payload_check = run_cli(["repertoire", "generate", "--help"], workspace)
    assert payload_check.returncode == 0
    assert "--budget" in payload_check.stdout
    assert "--root-fen" in payload_check.stdout


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--max-replies-per-node", "0", "max_replies_per_node must be >= 1"),
        ("--min-reach-probability", "0", "min_reach_probability must be in (0, 1]"),
        ("--min-reach-probability", "1.5", "min_reach_probability must be in (0, 1]"),
        (
            "--max-phase2-duration-seconds",
            "-1",
            "max_phase2_duration_seconds must be >= 0",
        ),
        ("--min-history-cover", "-1", "min_history_count_to_cover must be >= 0"),
        ("--history-prior-strength", "-1", "history_prior_strength must be >= 0"),
    ],
)
def test_generate_rejects_invalid_overrides(
    workspace: Path, option: str, value: str, message: str
) -> None:
    result = run_cli(
        ["repertoire", "generate", "--root-fen", ROOT_FEN, option, value],
        workspace,
    )
    assert result.returncode == 2
    assert message in result.stdout + result.stderr


def test_audit_missing_repertoire_exits_2(workspace: Path) -> None:
    result = run_cli(["repertoire", "audit", "--name", "nothing"], workspace)
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_audit_synthetic_repertoire_and_games_e2e(workspace: Path) -> None:
    """Offline E2E test of `repertoire audit --json` on synthetic data."""
    import json

    import chess

    from chesscoach.db import connect, init_db
    from chesscoach.opponent import position_key
    from chesscoach.schemas import RepertoireMove, RepertoireNode, RepertoireReport

    (workspace / "data").mkdir(exist_ok=True)
    db_path = workspace / "data" / "chesscoach.db"
    conn = connect(db_path)
    init_db(conn)

    # Synthetic 3-node repertoire after 1.e4 e5: 2.Nf3, covering only 2...Nc6 (p=0.7) -> 3.Bb5.
    b0 = chess.Board(ROOT_FEN)
    b1 = b0.copy()
    b1.push_san("Nf3")
    b2 = b1.copy()
    b2.push_san("Nc6")
    b3 = b2.copy()
    b3.push_san("Bb5")

    k0, k1, k2, k3 = position_key(b0), position_key(b1), position_key(b2), position_key(b3)
    report = RepertoireReport(
        generated_at="2026-01-01T00:00:00+00:00",
        name="audit-test",
        root_fen=ROOT_FEN,
        player_color="white",
        budget_positions=10,
        max_depth_plies=4,
        nodes=[
            RepertoireNode(
                position_key=k0,
                fen=b0.fen(),
                ply=0,
                side_to_move="white",
                priority=1.0,
                expanded=True,
                main_move=RepertoireMove(uci="g1f3", san="Nf3", probability=1.0, eval_cp=25),
                children=[k1],
            ),
            RepertoireNode(
                position_key=k1,
                fen=b1.fen(),
                ply=1,
                side_to_move="black",
                priority=1.0,
                expanded=True,
                replies=[RepertoireMove(uci="b8c6", san="Nc6", probability=0.7)],
                uncovered_replies=[RepertoireMove(uci="g8f6", san="Nf6", probability=0.3)],
                main_reply_uci="b8c6",
                coverage=0.7,
                children=[k2],
            ),
            RepertoireNode(
                position_key=k2,
                fen=b2.fen(),
                ply=2,
                side_to_move="white",
                priority=0.0005,
                expanded=True,
                main_move=RepertoireMove(
                    uci="f1b5", san="Bb5", probability=1.0, eval_cp=30, hist_count=0
                ),
                children=[k3],
            ),
            RepertoireNode(
                position_key=k3,
                fen=b3.fen(),
                ply=3,
                side_to_move="black",
                priority=0.0005,
                expanded=True,
            ),
        ],
        total_positions=4,
        trainable_positions=2,
        covered_replies=1,
        incomplete_branches=0,
        main_line_san=["Nf3", "Nc6", "Bb5"],
        engine="synthetic",
        maia_elo=1600,
    )
    conn.execute(
        "INSERT INTO repertoires (name, root_fen, budget_positions, max_depth_plies,"
        " payload, created_at) VALUES (?,?,?,?,?,?)",
        ("audit-test", ROOT_FEN, 10, 4, report.model_dump_json(), report.generated_at),
    )

    # Insert 2 synthetic games: one hitting uncovered 2...Nf6 (loss), one deviating 2.Nc3 (win).
    games = [
        ("g1", "1. e4 e5 2. Nf3 Nf6 3. Nxe5 d6 4. Nf3 Nxe4 *", "0-1", "loss"),
        ("g2", "1. e4 e5 2. Nc3 Nc6 3. Nf3 Nf6 *", "1-0", "win"),
    ]
    for gid, pgn_text, result, p_res in games:
        conn.execute(
            "INSERT INTO games (site, external_id, url, played_at, year, month,"
            " time_class, time_control, rated, game_type, white_username,"
            " black_username, white_rating, black_rating, result, eco, opening,"
            " player_color, player_result, pgn, raw_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "synthetic",
                gid,
                "",
                "2026-01-10T10:00:00Z",
                2026,
                1,
                "rapid",
                "600",
                1,
                "chess",
                "e2e_player",
                "opponent_x",
                1600,
                1600,
                result,
                "C42",
                "Petrov",
                "white",
                p_res,
                pgn_text,
                "{}",
                "2026-01-10T10:00:00Z",
            ),
        )
    conn.commit()
    conn.close()

    res = run_cli(["repertoire", "audit", "--name", "audit-test", "--json"], workspace)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "e2e_player" not in res.stdout
    assert "opponent_x" not in res.stdout
    payload = json.loads(res.stdout)
    assert payload["games_reaching_root"] == 2
    assert payload["exits_opponent_uncovered"] == 1
    assert payload["exits_player_deviated"] == 1
    assert payload["top_uncovered_exits"][0]["move_san"] == "Nf6"
    assert payload["top_uncovered_exits"][0]["losses"] == 1
    assert payload["top_player_deviations"][0]["played_san"] == "Nc3"
    assert len(payload["low_reach_cards"]) == 1
    assert payload["low_reach_cards"][0]["move_san"] == "Bb5"
