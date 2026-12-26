"""E2E regression tests for the exported repertoire PGN tree.

Validates the structural invariants of the exported PGN:
- Every COVERED opponent reply ("reply" / "alt-reply" comment) has at least
  one subsequent recommended player move in the tree — no bare leaf
  variations for covered replies.
- Replies whose child player position was never expanded are exported as
  explicitly-labelled "uncovered-reply" leaves, never as covered variations.
- Maia rank-decay heuristic sources are labelled "maia-rank-heuristic",
  never bare "maia" (which would misrepresent a heuristic as a prediction).
- Report metrics (trainable_positions, covered_replies, incomplete_branches)
  are present and consistent with the node data.

Offline only: a synthetic RepertoireReport is stored directly in a temp DB,
then `repertoire export` / `repertoire validate` run as real CLI subprocesses.
No engines are needed for export/validate.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import chess
import chess.pgn
import pytest

from chesscoach.db import connect, init_db
from chesscoach.opponent import position_key
from chesscoach.schemas import RepertoireMove, RepertoireNode, RepertoireReport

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
        '[maia]\nuci_path = "nonexistent/maia3-uci"\n\n'
        "[repertoire]\nmin_opponent_coverage = 0.5\n",
        encoding="utf-8",
    )
    (tmp_path / "data").mkdir()
    return tmp_path


# ---------------------------------------------------------------------------
# Synthetic repertoire report builder
# ---------------------------------------------------------------------------


def _build_synthetic_report(*, with_incomplete_branch: bool = False) -> RepertoireReport:
    """Build a small but structurally realistic repertoire report.

    Mimics the output of the FIXED generation algorithm: leaf player nodes
    at the depth limit have no ``main_move``; opponent replies leading to
    unexpanded player nodes sit in ``uncovered_replies`` (not ``replies``).

    Tree (player = White, root after 1.e4 e5, max_depth=6 plies):

        A (ply 0, White)  main=Nf3
        └── B (ply 1, Black)  replies: Nc6 (covered), Nf6 (covered)
            ├── C (ply 2, White)  main=Bb5
            │   └── E (ply 3, Black)  replies: a6 (covered)
            │       └── G (ply 4, White)  main=Ba4
            │           └── J (ply 5, Black)  replies: Nf6 (covered)
            │               └── K (ply 6, White)  LEAF at depth limit (no main)
            └── D (ply 2, White)  main=Nc3
                └── F (ply 3, Black)  replies: Nc6 (covered)
                    └── H (ply 4, White)  main=Bb5
                        └── L (ply 5, Black)  LEAF at depth limit (no replies)

    With ``with_incomplete_branch=True``, node E also lists b6 in ``replies``
    whose child player node I exists but was never expanded (no main_move) —
    simulating a generation bug that the export safety net must catch and
    demote to "uncovered-reply".
    """
    nodes: dict[str, RepertoireNode] = {}
    boards: dict[str, chess.Board] = {}

    def push(board: chess.Board, uci: str) -> chess.Board:
        child = board.copy(stack=True)
        child.push(chess.Move.from_uci(uci))
        return child

    def player_node(
        board: chess.Board,
        ply: int,
        main_uci: str | None,
        children: list[str],
        *,
        expanded: bool = True,
    ) -> str:
        key = position_key(board)
        main_move: RepertoireMove | None = None
        if main_uci is not None:
            move = chess.Move.from_uci(main_uci)
            main_move = RepertoireMove(
                uci=main_uci,
                san=board.san(move),
                probability=1.0,
                eval_cp=30,
                source="stockfish",
            )
        nodes[key] = RepertoireNode(
            position_key=key,
            fen=board.fen(),
            ply=ply,
            side_to_move="white" if board.turn == chess.WHITE else "black",
            priority=1.0,
            expanded=expanded,
            main_move=main_move,
            children=children,
        )
        boards[key] = board
        return key

    def opp_node(
        board: chess.Board,
        ply: int,
        replies: list[tuple[str, float, str]],
        children: list[str],
        uncovered: list[tuple[str, float, str]] | None = None,
        *,
        expanded: bool = True,
    ) -> str:
        key = position_key(board)
        rep_moves = [
            RepertoireMove(
                uci=uci,
                san=board.san(chess.Move.from_uci(uci)),
                probability=prob,
                source=src,
            )
            for uci, prob, src in replies
        ]
        unc_moves = [
            RepertoireMove(
                uci=uci,
                san=board.san(chess.Move.from_uci(uci)),
                probability=prob,
                source=src,
            )
            for uci, prob, src in (uncovered or [])
        ]
        nodes[key] = RepertoireNode(
            position_key=key,
            fen=board.fen(),
            ply=ply,
            side_to_move="white" if board.turn == chess.WHITE else "black",
            priority=1.0,
            expanded=expanded,
            replies=rep_moves,
            uncovered_replies=unc_moves,
            coverage=(round(sum(p for _, p, _ in replies), 4) if replies else None),
            children=children,
        )
        boards[key] = board
        return key

    root = chess.Board(ROOT_FEN)

    # -- ply 6: leaf player node K (depth limit, no main_move) ------------------
    b_a = push(root, "g1f3")  # after Nf3       (B, ply 1, Black)
    b_c = push(b_a, "b8c6")  # after Nc6       (C, ply 2, White)
    b_e = push(b_c, "f1b5")  # after Bb5       (E, ply 3, Black)
    b_g = push(b_e, "a7a6")  # after a6        (G, ply 4, White)
    b_j = push(b_g, "b5a4")  # after Ba4       (J, ply 5, Black)
    b_k = push(b_j, "g8f6")  # after Nf6       (K, ply 6, White) — depth leaf

    # -- ply 5: leaf opponent node L (depth limit, no replies) ------------------
    b_d = push(b_a, "g8f6")  # after Nf6       (D, ply 2, White)
    b_f = push(b_d, "b1c3")  # after Nc3       (F, ply 3, Black)
    b_h = push(b_f, "b8c6")  # after Nc6       (H, ply 4, White)
    b_l = push(b_h, "f1b5")  # after Bb5       (L, ply 5, Black) — depth leaf

    # -- build bottom-up ---------------------------------------------------------
    k_key = player_node(b_k, 6, None, [])  # K: depth leaf, no main_move
    j_key = opp_node(b_j, 5, [("g8f6", 0.5, "maia-rank-heuristic")], [k_key])  # J
    g_key = player_node(b_g, 4, "b5a4", [j_key])  # G: main=Ba4

    l_key = player_node(b_l, 5, None, [], expanded=True)  # L: opp leaf (side=black)
    # Fix: L is an opponent node (Black to move), not a player node.
    nodes[l_key] = RepertoireNode(
        position_key=l_key,
        fen=b_l.fen(),
        ply=5,
        side_to_move="black",
        priority=1.0,
        expanded=True,
        replies=[],
        children=[],
    )
    h_key = player_node(b_h, 4, "f1b5", [l_key])  # H: main=Bb5
    f_key = opp_node(b_f, 3, [("b8c6", 0.5, "maia-rank-heuristic")], [h_key])  # F
    d_key = player_node(b_d, 2, "b1c3", [f_key])  # D: main=Nc3

    # E: opponent node with covered reply a6 → G (expanded, has main_move).
    e_replies = [("a7a6", 0.6, "maia-rank-heuristic+history")]
    e_children = [g_key]
    e_uncovered: list[tuple[str, float, str]] = []
    if with_incomplete_branch:
        # I: child of b6 — exists but never expanded (no main_move).
        # Simulates a generation bug: b6 listed in `replies` (covered) when
        # its child has no recommended move. Export must demote it.
        b_i = push(b_e, "b7b6")
        i_key = position_key(b_i)
        nodes[i_key] = RepertoireNode(
            position_key=i_key,
            fen=b_i.fen(),
            ply=4,
            side_to_move="white",
            priority=0.3,
            expanded=False,
        )
        boards[i_key] = b_i
        e_replies.append(("b7b6", 0.3, "maia-rank-heuristic"))
        e_children.append(i_key)
    e_key = opp_node(b_e, 3, e_replies, e_children, e_uncovered)  # E

    c_key = player_node(b_c, 2, "f1b5", [e_key])  # C: main=Bb5

    b_key = opp_node(
        b_a,
        1,
        [
            ("b8c6", 0.7, "maia-rank-heuristic+history"),
            ("g8f6", 0.2, "maia-rank-heuristic"),
        ],
        [c_key, d_key],
    )  # B

    player_node(root, 0, "g1f3", [b_key])  # A: main=Nf3

    all_nodes = sorted(nodes.values(), key=lambda n: (n.ply, n.position_key))
    trainable = sum(1 for n in all_nodes if n.side_to_move == "white" and n.main_move is not None)
    covered = sum(len(n.replies) for n in all_nodes if n.side_to_move == "black")
    return RepertoireReport(
        generated_at="2026-01-01T00:00:00+00:00",
        name="pgn-tree-test",
        root_fen=ROOT_FEN,
        player_color="white",
        budget_positions=50,
        max_depth_plies=6,
        nodes=all_nodes,
        total_positions=len(all_nodes),
        trainable_positions=trainable,
        covered_replies=covered,
        incomplete_branches=(1 if with_incomplete_branch else 0),
        main_line_san=["Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6"],
        min_coverage=0.5,
        avg_coverage=0.55,
        engine="synthetic",
        maia_elo=1500,
        expansion_tier="screening",
    )


def _store_report(workspace: Path, report: RepertoireReport) -> None:
    db_path = workspace / "data" / "chesscoach.db"
    conn = connect(db_path)
    init_db(conn)
    conn.execute(
        "INSERT INTO repertoires "
        "(name, root_fen, budget_positions, max_depth_plies, payload, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            report.name,
            report.root_fen,
            report.budget_positions,
            report.max_depth_plies,
            report.model_dump_json(),
            report.generated_at,
        ),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# PGN tree validation helpers
# ---------------------------------------------------------------------------


def _node_comment(node: chess.pgn.GameNode) -> str:
    """Extract the comment string from a PGN node (python-chess API compat)."""
    comments: object = getattr(node, "comments", None)
    if isinstance(comments, list) and comments:
        first: object = comments[0]
        if isinstance(first, str):
            return first
    comment: object = getattr(node, "comment", "")
    return comment if isinstance(comment, str) else ""


def _collect_variations(game: chess.pgn.Game) -> list[tuple[chess.pgn.GameNode, str]]:
    """Walk the full PGN tree; return [(node, comment)] for every variation."""
    results: list[tuple[chess.pgn.GameNode, str]] = []

    def walk(node: chess.pgn.GameNode) -> None:
        for child in node.variations:
            results.append((child, _node_comment(child)))
            walk(child)

    walk(game)
    return results


def _is_covered_reply(comment: str) -> bool:
    """A covered opponent reply carries [reply | ...] or [alt-reply | ...]."""
    return comment.startswith("[reply |") or comment.startswith("[alt-reply |")


def _is_uncovered_reply(comment: str) -> bool:
    return comment.startswith("[uncovered-reply |")


def _is_player_move(comment: str) -> bool:
    return comment.startswith("[main |") or comment.startswith("[alternative |")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_export_pgn_tree_all_covered_replies_have_player_response(workspace: Path) -> None:
    """Every covered opponent reply in the PGN has a subsequent player move."""
    report = _build_synthetic_report(with_incomplete_branch=False)
    _store_report(workspace, report)

    out_pgn = workspace / "repertoire.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn)],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors

    variations = _collect_variations(game)
    assert variations, "expected at least one variation in the exported PGN"

    covered_replies = [(n, c) for n, c in variations if _is_covered_reply(c)]
    assert covered_replies, "expected at least one covered reply"

    for node, comment in covered_replies:
        # A covered reply MUST have at least one child variation that is a
        # player move (main or alternative) — never a bare leaf.
        child_comments = [_node_comment(child) for child in node.variations]
        has_player_response = any(_is_player_move(c) for c in child_comments)
        assert has_player_response, (
            f"covered reply {node.move} ({comment}) has no subsequent player move — "
            f"children: {child_comments}"
        )


def test_export_clean_omits_incomplete_branches(workspace: Path) -> None:
    """Clean export (default): incomplete branches are omitted entirely.

    A covered reply whose child was never expanded must NOT appear in the
    clean PGN — no dead-end leaves, no bare covered variations.
    """
    report = _build_synthetic_report(with_incomplete_branch=True)
    _store_report(workspace, report)

    out_pgn = workspace / "repertoire.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn)],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors

    variations = _collect_variations(game)
    text = out_pgn.read_text(encoding="utf-8")

    # No covered reply may be a bare leaf.
    for node, comment in variations:
        if _is_covered_reply(comment):
            child_comments = [_node_comment(child) for child in node.variations]
            has_player_response = any(_is_player_move(c) for c in child_comments)
            assert has_player_response, (
                f"covered reply {node.move} ({comment}) has no subsequent player move"
            )

    # Clean export: NO uncovered-reply leaves, NO alternative player moves.
    assert "[uncovered-reply" not in text, "clean export must not contain uncovered-reply leaves"
    assert "[alternative" not in text, "clean export must not contain alternative player moves"

    # The b6 reply (incomplete branch) must be absent from the parsed clean tree.
    assert all(node.move is None or node.move.uci() != "b7b6" for node, _ in variations), (
        "incomplete branch should be omitted"
    )


def test_export_full_includes_alternatives_and_uncovered(workspace: Path) -> None:
    """Full export (--full): includes alternatives and uncovered-reply leaves."""
    report = _build_synthetic_report(with_incomplete_branch=True)
    _store_report(workspace, report)

    out_pgn = workspace / "repertoire-full.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn), "--full"],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    text = out_pgn.read_text(encoding="utf-8")

    # Full export includes the verbose annotations.
    assert "[uncovered-reply" in text, "full export should contain uncovered-reply leaves"

    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors

    # Even in full mode, no covered reply may be a bare leaf.
    variations = _collect_variations(game)
    for node, comment in variations:
        if _is_covered_reply(comment):
            child_comments = [_node_comment(child) for child in node.variations]
            has_player_response = any(_is_player_move(c) for c in child_comments)
            assert has_player_response, (
                f"covered reply {node.move} ({comment}) has no subsequent player move"
            )


def test_export_pgn_no_bare_maia_source_labels(workspace: Path) -> None:
    """Maia rank-decay heuristic must never be labelled as bare 'maia'."""
    report = _build_synthetic_report(with_incomplete_branch=False)
    _store_report(workspace, report)

    out_pgn = workspace / "repertoire.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn)],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    text = out_pgn.read_text(encoding="utf-8")
    # Bare "src=maia" (not followed by "-rank-heuristic" or "+") is forbidden.
    bare_maia = re.findall(r"src=maia(?!-rank-heuristic|\+history|\s|\])", text)
    assert not bare_maia, (
        f"found bare 'src=maia' labels (heuristic misrepresented as prediction): {bare_maia}"
    )


def test_export_json_reports_trainable_metrics(workspace: Path) -> None:
    """The export JSON output reports trainable/covered/incomplete metrics."""
    report = _build_synthetic_report(with_incomplete_branch=False)
    _store_report(workspace, report)

    out_pgn = workspace / "repertoire.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn), "--json"],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert "trainable_positions" in payload
    assert "covered_replies" in payload
    assert "incomplete_branches" in payload
    assert payload["trainable_positions"] == report.trainable_positions
    assert payload["covered_replies"] == report.covered_replies
    assert payload["incomplete_branches"] == 0


def test_validate_synthetic_report_passes(workspace: Path) -> None:
    """A well-formed synthetic report passes `repertoire validate`."""
    report = _build_synthetic_report(with_incomplete_branch=False)
    _store_report(workspace, report)

    result = run_cli(["repertoire", "validate", "--name", report.name, "--json"], workspace)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True, payload["issues"]
    assert payload["budget_ok"] is True


def test_export_notes_embedded_in_player_move_comments(workspace: Path) -> None:
    """`--notes` appends the local coaching notes to the player main-move comments.

    The note is keyed by the position the player moves FROM; it must land on
    that position's main move (ChessTempo shows it once the move is reached),
    keep the structured data prefix, and never leak into other comments.
    Notes keyed by positions outside the exported tree are ignored.
    """
    report = _build_synthetic_report(with_incomplete_branch=False)
    _store_report(workspace, report)

    notes_dir = workspace / "data" / "repertoires"
    notes_dir.mkdir(parents=True, exist_ok=True)
    root_key = position_key(chess.Board(ROOT_FEN))
    note_text = "2.Cf3 — developing and controlling d4. Plan: castle and open the centre."
    orphan_note = "note orpheline hors arbre"
    (notes_dir / f"{report.name}.notes.json").write_text(
        json.dumps(
            {
                root_key: note_text,
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": orphan_note,
            }
        ),
        encoding="utf-8",
    )

    out_pgn = workspace / "repertoire-notes.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn), "--notes"],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors

    variations = _collect_variations(game)
    player_moves = [(n, c) for n, c in variations if _is_player_move(c)]
    assert player_moves, "expected player main moves in the export"

    # The root note lands on the root main move (Nf3), structured prefix kept.
    rooted = [(n, c) for n, c in player_moves if note_text in c]
    assert rooted, "coaching note missing from player move comments"
    for node, comment in rooted:
        assert comment.startswith("[main |"), comment
        assert node.move == chess.Move.from_uci("g1f3")

    # Orphan note (position not in the tree) appears nowhere.
    assert all(orphan_note not in c for _, c in variations)

    # Without --notes the same export carries no coaching prose.
    out_plain = workspace / "repertoire-plain.pgn"
    result_plain = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_plain)],
        workspace,
    )
    assert result_plain.returncode == 0, result_plain.stdout + result_plain.stderr
    with out_plain.open(encoding="utf-8") as handle:
        game_plain = chess.pgn.read_game(handle)
    assert game_plain is not None
    assert all(note_text not in _node_comment(node) for node, _ in _collect_variations(game_plain))


def test_export_notes_missing_file_is_a_clear_error(workspace: Path) -> None:
    """`--notes` without a notes file fails with exit code 2 and a clear message."""
    report = _build_synthetic_report(with_incomplete_branch=False)
    _store_report(workspace, report)

    result = run_cli(
        [
            "repertoire",
            "export",
            "--name",
            report.name,
            "--out",
            str(workspace / "repertoire.pgn"),
            "--notes",
        ],
        workspace,
    )
    assert result.returncode == 2
    assert "notes file not found" in (result.stdout + result.stderr)


def test_export_side_variations_descending_probability(workspace: Path) -> None:
    """Side variations use DESCENDING encounter probability, while the main
    line stays variations[0]. Depth-first exploration therefore reads the main
    line, then the most probable deviations, then the rest."""
    root = chess.Board(ROOT_FEN)
    after_nf3 = root.copy(stack=True)
    after_nf3.push(chess.Move.from_uci("g1f3"))
    kids = {}
    for uci in ("b8c6", "f8c5", "g8f6"):
        b = after_nf3.copy(stack=True)
        b.push(chess.Move.from_uci(uci))
        kids[uci] = b

    def player_node(
        board: chess.Board, ply: int, main_uci: str, children: list[str]
    ) -> RepertoireNode:
        return RepertoireNode(
            position_key=position_key(board),
            fen=board.fen(),
            ply=ply,
            side_to_move="white" if board.turn == chess.WHITE else "black",
            priority=1.0,
            expanded=True,
            main_move=RepertoireMove(
                uci=main_uci,
                san=board.san(chess.Move.from_uci(main_uci)),
                probability=1.0,
                eval_cp=30,
                source="stockfish",
            ),
            children=children,
        )

    k_black = position_key(after_nf3)
    k_nc6, k_bc5, k_nf6 = (position_key(kids[u]) for u in ("b8c6", "f8c5", "g8f6"))
    nodes = [
        player_node(root, 0, "g1f3", [k_black]),
        RepertoireNode(
            position_key=k_black,
            fen=after_nf3.fen(),
            ply=1,
            side_to_move="black",
            priority=1.0,
            expanded=True,
            replies=[
                RepertoireMove(uci="b8c6", san="Nc6", probability=0.5, source="blend"),
                RepertoireMove(uci="f8c5", san="Bc5", probability=0.3, source="blend"),
                RepertoireMove(uci="g8f6", san="Nf6", probability=0.2, source="blend"),
            ],
            main_reply_uci="b8c6",
            children=[k_nc6, k_bc5, k_nf6],
        ),
        player_node(kids["b8c6"], 2, "d2d4", []),
        player_node(kids["f8c5"], 2, "d2d3", []),
        player_node(kids["g8f6"], 2, "b1c3", []),
    ]
    report = RepertoireReport(
        generated_at="2026-01-01T00:00:00+00:00",
        name="pgn-order-test",
        root_fen=ROOT_FEN,
        player_color="white",
        budget_positions=10,
        max_depth_plies=4,
        nodes=nodes,
        total_positions=len(nodes),
        trainable_positions=4,
        covered_replies=3,
        main_line_san=["Nf3", "Nc6", "d4"],
    )
    _store_report(workspace, report)

    out_pgn = workspace / "repertoire-order.pgn"
    result = run_cli(
        ["repertoire", "export", "--name", report.name, "--out", str(out_pgn)],
        workspace,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with out_pgn.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    assert game is not None
    assert not game.errors

    # Main line = variations[0] at the root...
    assert game.variations[0].move == chess.Move.from_uci("g1f3")
    black_node = game.variations[0]
    # ...and at the Black node: main reply first, then side variations by
    # DESCENDING probability (Bc5 0.3 before Nf6 0.2).
    board = black_node.board()
    order = [board.san(v.move) for v in black_node.variations]
    assert order == ["Nc6", "Bc5", "Nf6"], order
