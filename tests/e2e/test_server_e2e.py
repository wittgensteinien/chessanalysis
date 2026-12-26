"""E2E tests for the local spaced-repetition web server (`chesscoach serve`).

The real server is spawned in a subprocess against a temp workspace holding
a synthetic repertoire (hand-crafted payload, fictional data, no engines).
HTTP flow is tested with real requests; the server is always terminated.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.e2e

ROOT_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
K0 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
K1 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -"
K2 = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -"
K3 = "rnbqk1nr/pppp1ppp/8/2b1p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -"
# Focus fixture: deeper main-line positions (ply 3-4).
K4 = "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq -"
K5 = "r1bqkb1r/pppp1ppp/2n2n2/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R w KQkq -"

# Black repertoire fixture: root after 1.e4 (Black to move = repertoire owner).
ROOT_FEN_B = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
K0B = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
K1B = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -"
K2B = "rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq -"
K3B = "rnbqkbnr/ppp1pppp/8/3p4/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -"


def _payload() -> str:
    """Minimal synthetic repertoire: root (White) -> replies -> 2 White nodes."""
    report = {
        "schema_version": "1.4.0",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "name": "test-rep",
        "root_fen": ROOT_FEN,
        "player_color": "white",
        "budget_positions": 4,
        "max_depth_plies": 4,
        "total_positions": 4,
        "main_line_san": ["Nf3", "Nc6", "d4"],
        "nodes": [
            {
                "position_key": K0,
                "fen": ROOT_FEN,
                "ply": 0,
                "side_to_move": "white",
                "priority": 1.0,
                "expanded": True,
                "main_move": {
                    "uci": "g1f3",
                    "san": "Nf3",
                    "probability": 1.0,
                    "eval_cp": 30,
                    "source": "stockfish",
                },
                "alternatives": [{"uci": "f1c4", "san": "Bc4", "eval_cp": 22}],
                "children": [K1],
            },
            {
                "position_key": K1,
                "fen": K1 + " 1 2",
                "ply": 1,
                "side_to_move": "black",
                "priority": 1.0,
                "expanded": True,
                "replies": [
                    {"uci": "b8c6", "san": "Nc6", "probability": 0.8, "source": "blend"},
                    {"uci": "f8c5", "san": "Bc5", "probability": 0.15, "source": "blend"},
                ],
                "coverage": 0.95,
                "children": [K2, K3],
            },
            {
                "position_key": K2,
                "fen": K2 + " 2 3",
                "ply": 2,
                "side_to_move": "white",
                "priority": 0.8,
                "expanded": True,
                "main_move": {"uci": "d2d4", "san": "d4", "eval_cp": 32},
                "children": [],
            },
            {
                "position_key": K3,
                "fen": K3 + " 2 3",
                "ply": 2,
                "side_to_move": "white",
                "priority": 0.15,
                "expanded": True,
                "main_move": {"uci": "d2d3", "san": "d3", "eval_cp": 25},
                "children": [],
            },
        ],
        "notes": [],
    }
    return json.dumps(report)


def _payload_black() -> str:
    """Synthetic BLACK repertoire: root after 1.e4 (Scandinavian), owner = Black."""
    report = {
        "schema_version": "1.4.0",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "name": "test-rep-black",
        "root_fen": ROOT_FEN_B,
        "player_color": "black",
        "budget_positions": 4,
        "max_depth_plies": 4,
        "total_positions": 4,
        "main_line_san": ["d5", "exd5", "Qxd5"],
        "nodes": [
            {
                "position_key": K0B,
                "fen": ROOT_FEN_B,
                "ply": 0,
                "side_to_move": "black",
                "priority": 1.0,
                "expanded": True,
                "main_move": {
                    "uci": "d7d5",
                    "san": "d5",
                    "probability": 1.0,
                    "eval_cp": 30,
                    "source": "stockfish",
                },
                "alternatives": [{"uci": "g8f6", "san": "Nf6", "eval_cp": 25}],
                "children": [K1B],
            },
            {
                "position_key": K1B,
                "fen": K1B + " 0 2",
                "ply": 1,
                "side_to_move": "white",
                "priority": 1.0,
                "expanded": True,
                "replies": [
                    {"uci": "e4d5", "san": "exd5", "probability": 0.7, "source": "blend"},
                    {"uci": "g1f3", "san": "Nf3", "probability": 0.2, "source": "blend"},
                ],
                "coverage": 0.9,
                "children": [K2B, K3B],
            },
            {
                "position_key": K2B,
                "fen": K2B + " 0 2",
                "ply": 2,
                "side_to_move": "black",
                "priority": 0.7,
                "expanded": True,
                "main_move": {"uci": "d8d5", "san": "Qxd5", "eval_cp": 28},
                "children": [],
            },
            {
                "position_key": K3B,
                "fen": K3B + " 1 2",
                "ply": 2,
                "side_to_move": "black",
                "priority": 0.2,
                "expanded": True,
                "main_move": {"uci": "b8c6", "san": "Nc6", "eval_cp": 20},
                "children": [],
            },
        ],
        "notes": [],
    }
    return json.dumps(report)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _check_payload_consistency() -> None:
    """Replay the payload moves with python-chess: keys must match the FENs.

    Guards against hand-edited FEN constants drifting from the move sequence.
    """
    import chess

    from chesscoach.opponent import position_key

    board = chess.Board(ROOT_FEN)
    assert position_key(board) == K0
    for uci, expected_key in [("g1f3", K1), ("b8c6", K2)]:
        board.push(chess.Move.from_uci(uci))
        assert position_key(board) == expected_key, f"after {uci}"
    board = chess.Board(ROOT_FEN)
    board.push(chess.Move.from_uci("g1f3"))
    board.push(chess.Move.from_uci("f8c5"))
    assert position_key(board) == K3


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "config.local.toml").write_text(
        '[player]\nchesscom_username = "e2e_player"\n\n[paths]\ndata_dir = "data"\n',
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    conn = sqlite3.connect(data_dir / "chesscoach.db")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS repertoires (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " name TEXT NOT NULL, root_fen TEXT NOT NULL, budget_positions INTEGER NOT NULL,"
        " max_depth_plies INTEGER NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS srs_cards (repertoire_name TEXT NOT NULL,"
        " position_key TEXT NOT NULL, ease REAL NOT NULL DEFAULT 2.5,"
        " interval_days REAL NOT NULL DEFAULT 0, due TEXT NOT NULL,"
        " reps INTEGER NOT NULL DEFAULT 0, lapses INTEGER NOT NULL DEFAULT 0,"
        " last_result TEXT, updated_at TEXT NOT NULL,"
        " PRIMARY KEY (repertoire_name, position_key))"
    )
    conn.execute(
        "INSERT INTO repertoires (name, root_fen, budget_positions, max_depth_plies,"
        " payload, created_at) VALUES (?,?,?,?,?,?)",
        ("test-rep", ROOT_FEN, 4, 4, _payload(), "2026-01-01T00:00:00+00:00"),
    )
    conn.execute(
        "INSERT INTO repertoires (name, root_fen, budget_positions, max_depth_plies,"
        " payload, created_at) VALUES (?,?,?,?,?,?)",
        ("test-rep-black", ROOT_FEN_B, 4, 4, _payload_black(), "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()
    # Local coaching notes (git-ignored in real usage): position_key -> text.
    notes_dir = data_dir / "repertoires"
    notes_dir.mkdir()
    (notes_dir / "test-rep.notes.json").write_text(
        json.dumps({K0: "Note de test : pourquoi Cf3."}),
        encoding="utf-8",
    )
    (notes_dir / "test-rep-black.notes.json").write_text(
        json.dumps({K0B: "Note de test noir : pourquoi d5."}),
        encoding="utf-8",
    )
    return tmp_path


def _start_server(
    workspace: Path, port: int, name: str = "test-rep", extra_args: list[str] | None = None
) -> subprocess.Popen[str]:
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(workspace / "config.local.toml")
    cmd = [sys.executable, "-m", "chesscoach", "serve", "--name", name, "--port", str(port)]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.Popen(
        cmd,
        cwd=workspace,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise AssertionError(f"server exited early ({proc.returncode}): {out}")
        try:
            httpx.get(base + "/api/repertoires", timeout=1.0)
            return proc
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.kill()
    raise AssertionError("server did not start within 20s")


def test_serve_unknown_repertoire_exits_2(workspace: Path) -> None:
    env = dict(os.environ)
    env["CHESSCOACH_CONFIG"] = str(workspace / "config.local.toml")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "chesscoach",
            "serve",
            "--name",
            "nope",
            "--port",
            str(_free_port()),
        ],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2
    assert "no stored repertoire" in result.stdout + result.stderr


def test_server_srs_flow(workspace: Path) -> None:
    _check_payload_consistency()
    port = _free_port()
    proc = _start_server(workspace, port)
    base = f"http://127.0.0.1:{port}"
    try:
        # -- page --------------------------------------------------------------
        page = httpx.get(base + "/", timeout=5)
        assert page.status_code == 200
        assert "chesscoach" in page.text
        # Local-first: the page must not reference any external resource.
        assert "https://" not in page.text
        assert "http://" not in page.text
        # Board move input is wired (drag & drop / click-click) and the page
        # uses template literals only: no backslash escapes at all (this
        # replaces the old raw-newline-in-JS-string regression class).
        assert "enableMoveInput" in page.text
        assert "legal_moves" in page.text
        assert chr(92) not in page.text
        # Regression: the validator must NOT return false on moveInputStarted
        # (cm-chessboard uses that return value to allow picking up a piece —
        # returning false there made pieces unclickable).
        assert "INPUT_EVENT_TYPE.moveInputStarted" in page.text
        # Repertoire owner color is injected into the page (orientation/input).
        assert "const PLAYER_COLOR = 'white' === 'black'" in page.text
        # No "next card" button: advancement is automatic.
        assert 'id="next"' not in page.text
        assert "ADVANCE_CORRECT_MS" in page.text

        # -- vendored board library (cm-chessboard), served locally --------------
        js = httpx.get(base + "/vendor/cm-chessboard/src/Chessboard.js", timeout=5)
        assert js.status_code == 200
        assert "javascript" in js.headers["content-type"]
        assert "class Chessboard" in js.text
        sprite = httpx.get(base + "/vendor/cm-chessboard/assets/pieces/standard.svg", timeout=5)
        assert sprite.status_code == 200
        assert "image/svg+xml" in sprite.headers["content-type"]
        css = httpx.get(base + "/vendor/cm-chessboard/assets/chessboard.css", timeout=5)
        assert css.status_code == 200
        # Every module of the import graph must be served (relative imports).
        for module in [
            "src/lib/Svg.js",
            "src/lib/Utils.js",
            "src/model/ChessboardState.js",
            "src/model/Extension.js",
            "src/model/Position.js",
            "src/view/ChessboardView.js",
            "src/view/PositionAnimationsQueue.js",
            "src/view/VisualMoveInput.js",
        ]:
            resp = httpx.get(base + "/vendor/cm-chessboard/" + module, timeout=5)
            assert resp.status_code == 200, module
        # Path traversal is rejected (raw socket: httpx normalizes ../ client-side).
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(
                b"GET /vendor/../config.local.toml HTTP/1.1\r\n"
                b"Host: localhost\r\nConnection: close\r\n\r\n"
            )
            raw = b""
            while chunk := sock.recv(4096):
                raw += chunk
        status_line = raw.split(b"\r\n", 1)[0]
        assert b" 404 " in status_line, status_line
        assert b"e2e_player" not in raw  # no file content leaked
        traversal_enc = httpx.get(base + "/vendor/%2e%2e/config.local.toml", timeout=5)
        assert traversal_enc.status_code == 404

        # -- repertoires list ----------------------------------------------------
        reps = httpx.get(base + "/api/repertoires", timeout=5).json()
        assert reps["repertoires"] == ["test-rep", "test-rep-black"]

        # -- first card: highest-priority new card (root) ------------------------
        state = httpx.get(base + "/api/state?name=test-rep", timeout=5).json()
        assert state["done"] is False
        assert state["player_color"] == "white"
        assert state["card"]["position_key"] == K0
        sans = {state["card"]["move_san"]} | {a["san"] for a in state["card"]["alternatives"]}
        assert sans == {"Nf3", "Bc4"}
        assert state["counts"] == {"due": 0, "new": 3, "total": 3}
        # Legal moves (python-chess authoritative) feed the board validator.
        assert "g1f3" in state["card"]["legal_moves"]
        assert "e2e4" not in state["card"]["legal_moves"]
        # Local coaching note is served with the card.
        assert state["card"]["note"] == "Note de test : pourquoi Cf3."

        # -- correct answer: SM-2-lite first interval = 1 day ---------------------
        answer = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep", "position_key": K0, "move": "g1f3"},
            timeout=5,
        ).json()
        assert answer["correct"] is True
        assert answer["played_san"] == "Nf3"
        assert answer["continuation_san"] == "Nc6"  # most likely reply auto-played
        assert answer["note"] == "Note de test : pourquoi Cf3."
        # Line continuation: the next trainable card is served directly.
        assert answer["next_card"] is not None
        assert answer["next_card"]["position_key"] == K2
        assert answer["next_card"]["move_san"] == "d4"
        assert "e2e4" not in answer["next_card"]["legal_moves"]
        assert answer["card"]["reps"] == 1
        assert answer["card"]["interval_days"] == 1.0
        assert answer["counts"]["new"] == 2

        # -- SAN input also accepted ------------------------------------------------
        answer_san = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep", "position_key": K2, "move": "d4"},
            timeout=5,
        ).json()
        assert answer_san["correct"] is True

        # -- wrong answer: lapse, relearn in 10 minutes ------------------------------
        wrong = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep", "position_key": K3, "move": "d2d4"},
            timeout=5,
        ).json()
        assert wrong["correct"] is False
        assert wrong["expected_san"] == "d3"
        assert wrong["card"]["lapses"] == 1
        assert wrong["card"]["interval_days"] == 0.0
        # Wrong answer: the expected move is demonstrated (expected_fen) and the
        # line continues from it. K3 has no children, so the line ends here.
        assert wrong["expected_fen"] is not None
        assert wrong["next_fen"] is None
        assert wrong["next_card"] is None

        # -- illegal move rejected -----------------------------------------------------
        illegal = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep", "position_key": K3, "move": "e2e4"},
            timeout=5,
        )
        assert illegal.status_code == 400

        # -- card states visible for SRS inspection --------------------------------------
        cards = httpx.get(base + "/api/cards?name=test-rep", timeout=5).json()["cards"]
        assert len(cards) == 3
        by_key = {c["position_key"]: c for c in cards}
        assert by_key[K0]["last_result"] == "correct"
        assert by_key[K3]["last_result"] == "wrong"
        assert by_key[K3]["ease"] < 2.5  # ease decreased on wrong answer

        # -- wrong answer at the root: line continues from the EXPECTED move ------
        # Playing the alternative Bc4 is wrong, but the server must serve the
        # continuation of the repertoire move Nf3 (not an unrelated SRS pick).
        wrong_root = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep", "position_key": K0, "move": "f1c4"},
            timeout=5,
        ).json()
        assert wrong_root["correct"] is False
        assert wrong_root["played_san"] == "Bc4"
        assert wrong_root["expected_san"] == "Nf3"
        assert wrong_root["expected_fen"] == K1 + " 1 2"
        assert wrong_root["continuation_san"] == "Nc6"
        assert wrong_root["next_fen"] == K2 + " 2 3"
        assert wrong_root["next_card"] is not None
        assert wrong_root["next_card"]["position_key"] == K2
        assert wrong_root["next_card"]["move_san"] == "d4"

        # -- unknown repertoire / missing name ---------------------------------------------
        assert httpx.get(base + "/api/state?name=nope", timeout=5).status_code == 404
        assert httpx.get(base + "/api/state", timeout=5).status_code == 400

        # -- reset ----------------------------------------------------------------------------
        reset = httpx.post(base + "/api/reset", json={"name": "test-rep"}, timeout=5).json()
        assert reset["reset"] == 3
        assert reset["counts"] == {"due": 0, "new": 3, "total": 3}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _check_black_payload_consistency() -> None:
    """Replay the black fixture moves: keys must match the FENs."""
    import chess

    from chesscoach.opponent import position_key

    board = chess.Board(ROOT_FEN_B)
    assert position_key(board) == K0B
    board.push(chess.Move.from_uci("d7d5"))
    assert position_key(board) == K1B
    board.push(chess.Move.from_uci("e4d5"))
    assert position_key(board) == K2B
    board = chess.Board(ROOT_FEN_B)
    board.push(chess.Move.from_uci("d7d5"))
    board.push(chess.Move.from_uci("g1f3"))
    assert position_key(board) == K3B


def test_server_black_repertoire_flow(workspace: Path) -> None:
    """A Black-owned repertoire: cards, page color, answer flow, continuation."""
    _check_black_payload_consistency()
    port = _free_port()
    proc = _start_server(workspace, port, name="test-rep-black")
    base = f"http://127.0.0.1:{port}"
    try:
        # -- page: owner color injected (orientation + input + label) ------------
        page = httpx.get(base + "/?name=test-rep-black", timeout=5)
        assert page.status_code == 200
        assert "const PLAYER_COLOR = 'black' === 'black'" in page.text
        assert "Aux Noirs" in page.text
        assert "https://" not in page.text

        # -- first card: the Black root node --------------------------------------
        state = httpx.get(base + "/api/state?name=test-rep-black", timeout=5).json()
        assert state["done"] is False
        assert state["player_color"] == "black"
        assert state["card"]["position_key"] == K0B
        assert state["card"]["move_san"] == "d5"
        assert "d7d5" in state["card"]["legal_moves"]
        assert state["card"]["note"] == "Note de test noir : pourquoi d5."
        assert state["counts"] == {"due": 0, "new": 3, "total": 3}

        # -- correct Black answer: opponent reply auto-played, line continues -----
        answer = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep-black", "position_key": K0B, "move": "d7d5"},
            timeout=5,
        ).json()
        assert answer["correct"] is True
        assert answer["played_san"] == "d5"
        assert answer["continuation_san"] == "exd5"  # most likely White reply
        assert answer["expected_fen"] == K1B + " 0 2"
        assert answer["next_fen"] == K2B + " 0 2"
        assert answer["next_card"] is not None
        assert answer["next_card"]["position_key"] == K2B
        assert answer["next_card"]["move_san"] == "Qxd5"
        assert answer["card"]["reps"] == 1

        # -- wrong Black answer: lapse, but the line still continues from d5 -----
        wrong = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep-black", "position_key": K0B, "move": "g8f6"},
            timeout=5,
        ).json()
        assert wrong["correct"] is False
        assert wrong["played_san"] == "Nf6"
        assert wrong["expected_san"] == "d5"
        assert wrong["card"]["lapses"] == 1
        assert wrong["expected_fen"] == K1B + " 0 2"
        assert wrong["next_card"] is not None
        assert wrong["next_card"]["position_key"] == K2B

        # -- illegal move rejected --------------------------------------------------
        illegal = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep-black", "position_key": K0B, "move": "e2e4"},
            timeout=5,
        )
        assert illegal.status_code == 400
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _payload_focus() -> str:
    """Synthetic repertoire where a deviation card OUTRANKS a deep main-line card
    by priority — the exact situation `--focus-main-line` must reorder.

    Main line: Nf3 Nc6 d4 Nf6 Nc3 (cards K0 ply0, K2 ply2, K5 ply4).
    Deviation: 1...Bc5 at the ply-1 opponent node -> response card K3 (ply2),
    priority 0.6 > K2's 0.3 and K5's 0.05.
    Default new-card order: K0, K3, K2, K5. Focus order: K0, K2, K5, K3.
    """
    report = {
        "schema_version": "1.4.0",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "name": "test-rep-focus",
        "root_fen": ROOT_FEN,
        "player_color": "white",
        "budget_positions": 6,
        "max_depth_plies": 4,
        "total_positions": 6,
        "main_line_san": ["Nf3", "Nc6", "d4", "Nf6", "Nc3"],
        "nodes": [
            {
                "position_key": K0,
                "fen": ROOT_FEN,
                "ply": 0,
                "side_to_move": "white",
                "priority": 1.0,
                "expanded": True,
                "main_move": {"uci": "g1f3", "san": "Nf3", "probability": 1.0, "eval_cp": 30},
                "children": [K1],
            },
            {
                "position_key": K1,
                "fen": K1 + " 1 2",
                "ply": 1,
                "side_to_move": "black",
                "priority": 1.0,
                "expanded": True,
                "replies": [
                    {"uci": "b8c6", "san": "Nc6", "probability": 0.8, "source": "blend"},
                    {"uci": "f8c5", "san": "Bc5", "probability": 0.2, "source": "blend"},
                ],
                "main_reply_uci": "b8c6",
                "coverage": 1.0,
                "children": [K2, K3],
            },
            {
                "position_key": K2,
                "fen": K2 + " 2 3",
                "ply": 2,
                "side_to_move": "white",
                "priority": 0.3,
                "expanded": True,
                "main_move": {"uci": "d2d4", "san": "d4", "eval_cp": 32},
                "children": [K4],
            },
            {
                "position_key": K3,
                "fen": K3 + " 2 3",
                "ply": 2,
                "side_to_move": "white",
                "priority": 0.6,
                "expanded": True,
                "main_move": {"uci": "d2d3", "san": "d3", "eval_cp": 25},
                "children": [],
            },
            {
                "position_key": K4,
                "fen": K4 + " 0 3",
                "ply": 3,
                "side_to_move": "black",
                "priority": 0.3,
                "expanded": True,
                "replies": [
                    {"uci": "g8f6", "san": "Nf6", "probability": 0.9, "source": "blend"},
                ],
                "main_reply_uci": "g8f6",
                "coverage": 0.9,
                "children": [K5],
            },
            {
                "position_key": K5,
                "fen": K5 + " 1 4",
                "ply": 4,
                "side_to_move": "white",
                "priority": 0.05,
                "expanded": True,
                "main_move": {"uci": "b1c3", "san": "Nc3", "eval_cp": 28},
                "children": [],
            },
        ],
        "notes": [],
    }
    return json.dumps(report)


def test_server_focus_main_line_order(workspace: Path) -> None:
    """`--focus-main-line`: NEW cards served main line first (ply order), then the
    recommended responses to probable early deviations, then the rest by priority.
    Without the flag the pure priority order applies."""
    # Kept out of the shared workspace fixture: test_server_srs_flow asserts the
    # exact repertoire list.
    conn = sqlite3.connect(workspace / "data" / "chesscoach.db")
    conn.execute(
        "INSERT INTO repertoires (name, root_fen, budget_positions, max_depth_plies,"
        " payload, created_at) VALUES (?,?,?,?,?,?)",
        ("test-rep-focus", ROOT_FEN, 6, 4, _payload_focus(), "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    def next_key(base: str) -> str:
        state = httpx.get(base + "/api/state?name=test-rep-focus", timeout=5).json()
        assert state["done"] is False, state
        key: object = state["card"]["position_key"]
        assert isinstance(key, str)
        return key

    def answer(base: str, key: str, move: str) -> None:
        r = httpx.post(
            base + "/api/answer",
            json={"name": "test-rep-focus", "position_key": key, "move": move},
            timeout=5,
        ).json()
        assert r["correct"] is True, r

    def stop(proc: subprocess.Popen[str]) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    # -- default: pure priority order (deviation K3 before main-line K2/K5) -----
    port = _free_port()
    proc = _start_server(workspace, port, name="test-rep-focus")
    base = f"http://127.0.0.1:{port}"
    try:
        assert next_key(base) == K0
        answer(base, K0, "g1f3")
        assert next_key(base) == K3  # 0.6 > 0.3: deviation outranks deep main line
        answer(base, K3, "d2d3")
        assert next_key(base) == K2
        answer(base, K2, "d2d4")
        assert next_key(base) == K5
    finally:
        stop(proc)

    # -- focus: main line first, then the probable early deviation --------------
    port2 = _free_port()
    proc2 = _start_server(workspace, port2, name="test-rep-focus", extra_args=["--focus-main-line"])
    base2 = f"http://127.0.0.1:{port2}"
    try:
        reset = httpx.post(base2 + "/api/reset", json={"name": "test-rep-focus"}, timeout=5).json()
        assert reset["reset"] == 3  # K0, K3, K2 answered in the default flow above
        assert next_key(base2) == K0
        answer(base2, K0, "g1f3")
        assert next_key(base2) == K2  # main line before the higher-priority deviation
        answer(base2, K2, "d2d4")
        assert next_key(base2) == K5  # deep main-line card still before the deviation
        answer(base2, K5, "b1c3")
        assert next_key(base2) == K3  # probable early deviation (1...Bc5) comes last
    finally:
        stop(proc2)
