"""Audit a stored repertoire against real imported games and model metrics.

No engine calls — runs directly on the stored repertoire report and the local
games table. Keeps model metrics (``InBook_model``) strictly separate from
empirical metrics (``InBook_history``), and emits aggregate chess statistics
only (never usernames or raw game records).
"""

from __future__ import annotations

import io
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.pgn

from ..config import AppConfig
from ..db import session
from ..opponent import position_key
from ..schemas import (
    AuditDeviationEntry,
    AuditExitEntry,
    InBookDepthMetric,
    LowReachCardEntry,
    RepertoireAuditReport,
    RepertoireNode,
    RepertoireReport,
)
from .validate import load_repertoire_report

AUDIT_DEPTHS: tuple[int, ...] = (4, 8, 12, 16)
LOW_REACH_THRESHOLD = 0.001
HIGH_REACH_LEAF_THRESHOLD = 0.02


def compute_inbook_model(
    report: RepertoireReport,
    depths: tuple[int, ...] = AUDIT_DEPTHS,
) -> dict[int, float]:
    """Compute exact memoized ``InBook_model(N)`` over the repertoire DAG.

    Preserves transposition paths via ``(position_key, remaining_plies)``
    memoization and guards against cycles.
    """
    nodes: dict[str, RepertoireNode] = {n.position_key: n for n in report.nodes}
    root_board = chess.Board(report.root_fen)
    root_key = position_key(root_board)
    player_str = report.player_color

    # Precompute child position key for each outgoing move once.
    player_child: dict[str, str | None] = {}
    opp_edges: dict[str, list[tuple[float, str]]] = {}
    for key, node in nodes.items():
        board = chess.Board(node.fen)
        if node.side_to_move == player_str:
            if node.main_move is None:
                player_child[key] = None
                continue
            try:
                move = chess.Move.from_uci(node.main_move.uci)
            except ValueError:
                player_child[key] = None
                continue
            if move not in board.legal_moves:
                player_child[key] = None
                continue
            child = board.copy(stack=False)
            child.push(move)
            ck = position_key(child)
            player_child[key] = ck if ck in nodes else None
        else:
            edges: list[tuple[float, str]] = []
            for reply in node.replies:
                p = reply.probability or 0.0
                if p <= 0.0:
                    continue
                try:
                    move = chess.Move.from_uci(reply.uci)
                except ValueError:
                    continue
                if move not in board.legal_moves:
                    continue
                child = board.copy(stack=False)
                child.push(move)
                ck = position_key(child)
                if ck in nodes:
                    edges.append((p, ck))
            opp_edges[key] = edges

    memo: dict[tuple[str, int], float] = {}

    def prob_in_book(key: str, remaining: int, stack: frozenset[str]) -> float:
        if remaining <= 0:
            return 1.0
        if key in stack:
            return 0.0
        cache_key = (key, remaining)
        cached = memo.get(cache_key)
        if cached is not None:
            return cached
        node = nodes.get(key)
        if node is None:
            return 0.0
        next_stack = stack | {key}
        if node.side_to_move == player_str:
            if node.main_move is None:
                val = 0.0
            elif remaining == 1:
                val = 1.0
            else:
                ck = player_child.get(key)
                val = prob_in_book(ck, remaining - 1, next_stack) if ck is not None else 0.0
        else:
            total = 0.0
            for p, ck in opp_edges.get(key, ()):
                total += p * prob_in_book(ck, remaining - 1, next_stack)
            val = min(1.0, total)
        memo[cache_key] = val
        return val

    if root_key not in nodes:
        return {d: 0.0 for d in depths}
    return {d: round(prob_in_book(root_key, d, frozenset()), 6) for d in depths}


def audit_repertoire(
    config: AppConfig,
    db_path: Path,
    name: str,
    *,
    time_class: str | None = None,
    min_opponent_rating: int | None = None,
    max_opponent_rating: int | None = None,
    scan_games: int | None = None,
    top_n: int = 15,
) -> RepertoireAuditReport:
    """Audit a stored repertoire against real imported games and model metrics."""
    report = load_repertoire_report(db_path, name)
    nodes: dict[str, RepertoireNode] = {n.position_key: n for n in report.nodes}
    root_board = chess.Board(report.root_fen)
    root_key = position_key(root_board)
    root_ply = (root_board.fullmove_number - 1) * 2 + (0 if root_board.turn == chess.WHITE else 1)
    player_str = report.player_color
    opp_str = "black" if player_str == "white" else "white"

    rep_cfg = config.repertoire
    if time_class is None:
        tc_filter: str | None = rep_cfg.history_time_class or rep_cfg.target_time_control or None
    elif time_class in ("", "any"):
        tc_filter = None
    else:
        tc_filter = time_class

    min_opp = (
        min_opponent_rating
        if min_opponent_rating is not None
        else rep_cfg.history_min_opponent_rating
    )
    max_opp = (
        max_opponent_rating
        if max_opponent_rating is not None
        else rep_cfg.history_max_opponent_rating
    )
    limit = scan_games if scan_games is not None else max(rep_cfg.history_scan_games, 1000)

    inbook_model = compute_inbook_model(report, AUDIT_DEPTHS)

    where = ["player_color = ?", "pgn IS NOT NULL"]
    params: list[object] = [player_str]
    if tc_filter:
        where.append("time_class = ?")
        params.append(tc_filter)
    params.append(limit)

    games_scanned = 0
    games_reaching_root = 0
    exits_opp = 0
    exits_own = 0
    stayed_full = 0

    global_inbook: dict[int, int] = dict.fromkeys(AUDIT_DEPTHS, 0)
    cond_inbook: dict[int, int] = dict.fromkeys(AUDIT_DEPTHS, 0)
    cond_total: dict[int, int] = dict.fromkeys(AUDIT_DEPTHS, 0)

    # (ply, context_san, move_san, pos_key, in_uncov) -> [games, wins, draws, losses]
    opp_exit_buckets: dict[tuple[int, str, str, str, bool], list[int]] = defaultdict(
        lambda: [0, 0, 0, 0]
    )
    # (ply, context_san, played_san, rec_san, pos_key) -> [games, wins, draws, losses]
    own_dev_buckets: dict[tuple[int, str, str, str, str], list[int]] = defaultdict(
        lambda: [0, 0, 0, 0]
    )

    with session(db_path) as conn:
        rows = conn.execute(
            "SELECT player_result, white_rating, black_rating, pgn FROM games"
            " WHERE " + " AND ".join(where) + " ORDER BY played_at DESC LIMIT ?",
            params,
        ).fetchall()

    rating_filter = (min_opp, max_opp) != (0, 9999)
    max_audit_depth = max(AUDIT_DEPTHS)

    for row in rows:
        games_scanned += 1
        if rating_filter:
            opp_rating = row["black_rating"] if player_str == "white" else row["white_rating"]
            if opp_rating is None or not (min_opp <= opp_rating <= max_opp):
                continue
        pgn_text = row["pgn"]
        if not pgn_text:
            continue
        try:
            game = chess.pgn.read_game(io.StringIO(pgn_text))
        except Exception:  # noqa: BLE001 - corrupt PGNs are skipped
            continue
        if game is None:
            continue
        moves = list(game.mainline_moves())
        if len(moves) <= root_ply:
            continue
        board = game.board()
        for mv in moves[:root_ply]:
            board.push(mv)
        if position_key(board) != root_key:
            continue

        games_reaching_root += 1
        res = row["player_result"]
        ri = 1 if res == "win" else (2 if res == "draw" else 3)

        cur_board = board.copy(stack=False)
        seq_san: list[str] = []
        exit_kind: str | None = None
        exit_ply = len(moves) - root_ply

        for idx, mv in enumerate(moves[root_ply : root_ply + max_audit_depth + 4]):
            san = cur_board.san(mv)
            pos_key = position_key(cur_board)
            node = nodes.get(pos_key)
            if node is None:
                exit_kind = "leaf"
                exit_ply = idx
                break
            if node.side_to_move == player_str:
                if node.main_move is None:
                    exit_kind = "leaf"
                    exit_ply = idx
                    break
                if node.main_move.uci != mv.uci():
                    exit_kind = "own"
                    exit_ply = idx
                    ctx = " ".join(seq_san[-4:])
                    bucket = own_dev_buckets[(idx, ctx, san, node.main_move.san, pos_key)]
                    bucket[0] += 1
                    bucket[ri] += 1
                    break
            else:
                covered = {r.uci for r in node.replies}
                if mv.uci() not in covered:
                    exit_kind = "opp"
                    exit_ply = idx
                    in_uncov = any(u.uci == mv.uci() for u in node.uncovered_replies)
                    ctx = " ".join(seq_san[-4:])
                    bucket = opp_exit_buckets[(idx, ctx, san, pos_key, in_uncov)]
                    bucket[0] += 1
                    bucket[ri] += 1
                    break
            seq_san.append(san)
            cur_board.push(mv)

        if exit_kind == "opp":
            exits_opp += 1
        elif exit_kind == "own":
            exits_own += 1
        else:
            stayed_full += 1

        game_plies_after_root = len(moves) - root_ply
        for d in AUDIT_DEPTHS:
            stayed_to_d = exit_ply >= d and game_plies_after_root >= d
            if stayed_to_d:
                global_inbook[d] += 1
                cond_inbook[d] += 1
                cond_total[d] += 1
            elif exit_kind == "opp" and exit_ply < d:
                # Player followed the book up to exit_ply; opponent left book.
                cond_total[d] += 1

    depth_metrics: list[InBookDepthMetric] = []
    for d in AUDIT_DEPTHS:
        g_rate = (
            round(global_inbook[d] / games_reaching_root, 4) if games_reaching_root > 0 else None
        )
        c_rate = round(cond_inbook[d] / cond_total[d], 4) if cond_total[d] > 0 else None
        depth_metrics.append(
            InBookDepthMetric(
                plies=d,
                inbook_model=inbook_model[d],
                history_global_count=global_inbook[d],
                history_global_rate=g_rate,
                history_conditional_count=cond_inbook[d],
                history_conditional_total=cond_total[d],
                history_conditional_rate=c_rate,
            )
        )

    top_uncovered = [
        AuditExitEntry(
            ply=ply,
            context_san=ctx,
            move_san=move_san,
            position_key=pos_key,
            games=vals[0],
            wins=vals[1],
            draws=vals[2],
            losses=vals[3],
            score_rate=round((vals[1] + 0.5 * vals[2]) / vals[0], 4),
            in_uncovered_replies=in_uncov,
        )
        for (ply, ctx, move_san, pos_key, in_uncov), vals in sorted(
            opp_exit_buckets.items(),
            key=lambda kv: (-kv[1][3], -kv[1][0], kv[0][0], kv[0][2]),
        )[:top_n]
    ]

    top_deviations = [
        AuditDeviationEntry(
            ply=ply,
            context_san=ctx,
            played_san=played_san,
            recommended_san=rec_san,
            position_key=pos_key,
            games=vals[0],
            wins=vals[1],
            draws=vals[2],
            losses=vals[3],
            score_rate=round((vals[1] + 0.5 * vals[2]) / vals[0], 4),
        )
        for (ply, ctx, played_san, rec_san, pos_key), vals in sorted(
            own_dev_buckets.items(),
            key=lambda kv: (-kv[1][0], -kv[1][3], kv[0][0], kv[0][2]),
        )[:top_n]
    ]

    low_reach_cards = [
        LowReachCardEntry(
            ply=n.ply,
            move_san=n.main_move.san,
            position_key=n.position_key,
            priority=n.priority,
            source=n.main_move.source,
        )
        for n in sorted(report.nodes, key=lambda x: (x.ply, x.position_key))
        if n.side_to_move == player_str
        and n.main_move is not None
        and n.priority < LOW_REACH_THRESHOLD
        and n.main_move.hist_count == 0
    ]

    high_reach_zero_leaves = sum(
        1
        for n in report.nodes
        if n.side_to_move == opp_str and not n.replies and n.priority >= HIGH_REACH_LEAF_THRESHOLD
    )

    notes = [
        "InBook_model and InBook_history are separate metrics: model reach uses "
        "stored heuristic probabilities, while history reflects real imported games.",
        f"filters: player={player_str} time_class={tc_filter or 'any'} "
        f"opponent_rating={min_opp}-{max_opp} limit={limit}",
    ]

    return RepertoireAuditReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        repertoire_name=name,
        player_color=player_str,
        trainable_positions=report.trainable_positions,
        total_positions=report.total_positions,
        covered_replies=report.covered_replies,
        incomplete_branches=report.incomplete_branches,
        time_class_filter=tc_filter,
        games_scanned=games_scanned,
        games_reaching_root=games_reaching_root,
        exits_opponent_uncovered=exits_opp,
        exits_player_deviated=exits_own,
        stayed_in_book=stayed_full,
        depths=depth_metrics,
        top_uncovered_exits=top_uncovered,
        top_player_deviations=top_deviations,
        low_reach_cards=low_reach_cards,
        high_reach_zero_coverage_leaves=high_reach_zero_leaves,
        notes=notes,
    )
