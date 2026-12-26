"""Local web server for spaced-repetition repertoire training.

Tests the spaced-repetition loop on a generated repertoire. **Local only**:
binds 127.0.0.1 by default, makes no external requests, uses no LLM, no
analytics, no CDN — the single page is vanilla JS with a vendored
cm-chessboard board. State lives in the git-ignored SQLite DB.

Do not expose this server on a non-loopback interface: it has no auth.
"""

from __future__ import annotations

import json
import sqlite3
import webbrowser
from collections.abc import Mapping
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import chess

from .config import AppConfig
from .db import session
from .opponent import position_key
from .repertoire.validate import load_repertoire_report
from .schemas import RepertoireReport
from .srs import (
    CardDef,
    all_states,
    build_cards,
    build_focus_rank,
    counts,
    pick_next_card,
    record_answer,
    reset_cards,
    utcnow,
)

MAX_BODY_BYTES = 16_384

VENDOR_DIR = Path(__file__).resolve().parent / "web" / "vendor"
VENDOR_CONTENT_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".md": "text/markdown; charset=utf-8",
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>chesscoach — répétition espacée (local)</title>
<link rel="stylesheet" href="/vendor/cm-chessboard/assets/chessboard.css">
<style>
 body { font-family: system-ui, sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem; }
 h1 { font-size: 1.3rem; } .stats { color: #555; font-size: .9rem; margin-bottom: 1rem; }
 #board { width: min(92vw, 460px); margin: 1rem 0; }
 button { font-size: 1rem; padding: .45rem 1rem; margin: .25rem; cursor: pointer; }
 #feedback { min-height: 3.5rem; margin: .75rem 0; font-size: 1rem; white-space: pre-line; }
 #note { display: none; background: #fff8e1; border-left: 4px solid #e0a800;
         padding: .6rem .8rem; margin: .75rem 0; font-size: .95rem; white-space: pre-line; }
 .ok { color: #157347; } .ko { color: #b02a37; } .muted { color: #777; }
 label { font-size: .9rem; color: #555; }
</style>
</head>
<body>
<h1>chesscoach — répétition espacée <span class="muted">(outil local de test)</span></h1>
<div class="stats" id="stats">chargement…</div>
<div id="board"></div>
<div id="feedback"></div>
<div id="note"></div>
<div>
 <button id="reset">Réinitialiser</button>
 <label><input type="checkbox" id="showChoices"> Afficher les choix (indices)</label>
</div>
<div id="candidates" style="display:none"></div>
<p class="muted" style="font-size:.8rem">Déplace une pièce (glisser-déposer
ou clic-clic) pour jouer ton coup. La carte suivante arrive automatiquement.
Programme SM-2-lite : correct → 1 j, 3 j, puis intervalle × ease (ease +0,1, max 3,0) ;
faux → révision dans 10 min (ease −0,2, min 1,3).
Plateau : cm-chessboard (MIT) + pièces Cburnett (CC BY-SA 3.0), vendorisés en local.
État : SQLite local uniquement. Aucun réseau, aucun LLM.</p>
<script type="module">
import {Chessboard, COLOR, FEN, INPUT_EVENT_TYPE} from '/vendor/cm-chessboard/src/Chessboard.js';

// Couleur du répertoire (injectée par le serveur depuis report.player_color).
const PLAYER_COLOR = '__PLAYER_COLOR__' === 'black' ? COLOR.black : COLOR.white;

const board = new Chessboard(document.getElementById('board'), {
  position: FEN.empty,
  orientation: PLAYER_COLOR,
  assetsUrl: '/vendor/cm-chessboard/assets/',
  responsive: true,
  style: {
    cssClass: 'green',
    showCoordinates: true,
    borderType: 'thin',
    pieces: {file: 'pieces/standard.svg', tileSize: 40},
    animationDuration: 250
  }
});

const ADVANCE_CORRECT_MS = 1400; // réponse adverse (~0,3 s) puis enchaîne vite
const ADVANCE_WRONG_MS = 2200;   // démo (~1,1 s) puis enchaîne ; la note reste lisible

let current = null;
let answering = false;
const name = new URLSearchParams(location.search).get('name') || '__NAME__';

async function api(path, body) {
  const opt = body ? {method:'POST', headers:{'Content-Type':'application/json'},
                      body:JSON.stringify(body)} : {};
  const resp = await fetch(path, opt);
  return {status: resp.status, data: await resp.json()};
}
function renderStats(c) {
  document.getElementById('stats').textContent =
    'répertoire : ' + name + ' · à réviser : ' + c.due
    + ' · nouvelles : ' + c.new + ' · total : ' + c.total;
}

// Validateur SYNCHRONE de cm-chessboard : on décide localement (coups légaux
// fournis par le serveur, python-chess fait autorité), puis on enregistre la
// réponse côté serveur en async. Seuls les coups du répertoire sont animés.
// IMPORTANT : la lib utilise la valeur de retour dès moveInputStarted —
// renvoyer false sur les autres événements empêche même de saisir une pièce.
board.enableMoveInput((event) => {
  if (event.type === INPUT_EVENT_TYPE.moveInputStarted) {
    return Boolean(current && !answering); // une carte active = on peut jouer
  }
  if (event.type !== INPUT_EVENT_TYPE.validateMoveInput) return true;
  if (!current || answering) return false;
  const prefix = event.squareFrom + event.squareTo;
  const uci = (current.legal_moves || []).find((m) => m.startsWith(prefix));
  if (!uci) return false; // coup illégal : la pièce revient, aucune pénalité
  // answer() met current à null de façon synchrone (corps d'async jusqu'au
  // premier await) : capturer le coup attendu AVANT l'appel, sinon TypeError,
  // la lib reste bloquée en drag et le ghost flotte au point de lâcher.
  const expected = current.move_uci;
  void answer(uci);
  return uci === expected;
}, PLAYER_COLOR);

function renderCard(card, counts) {
  current = card;
  answering = false;
  board.setPosition(card.fen, false);
  renderStats(counts);
  const fb = document.getElementById('feedback');
  fb.className = 'muted';
  fb.textContent = (PLAYER_COLOR === COLOR.black ? 'Aux Noirs' : 'Aux Blancs')
    + ' (ply ' + card.ply + '). '
    + 'Joue le coup du répertoire sur le plateau :';
  const box = document.getElementById('candidates');
  box.innerHTML = '';
  const moves = [ {uci: card.move_uci, san: card.move_san}, ...card.alternatives ];
  moves.sort(() => Math.random() - 0.5);
  for (const m of moves) {
    const b = document.createElement('button');
    b.textContent = m.san;
    b.onclick = () => answer(m.uci);
    box.appendChild(b);
  }
  toggleChoices();
}

async function loadState() {
  const {status, data} = await api('/api/state?name=' + encodeURIComponent(name));
  const fb = document.getElementById('feedback');
  if (status !== 200) { fb.className = 'ko'; fb.textContent = data.error || 'erreur'; return; }
  if (data.done) {
    fb.className = 'muted'; fb.textContent = 'Aucune carte dans ce répertoire.';
    document.getElementById('candidates').innerHTML = '';
    renderStats(data.counts);
    current = null;
    return;
  }
  renderCard(data.card, data.counts);
}

function toggleChoices() {
  const show = document.getElementById('showChoices').checked;
  document.getElementById('candidates').style.display = show ? 'block' : 'none';
}
document.getElementById('showChoices').onchange = toggleChoices;

async function answer(uci) {
  if (answering || !current) return;
  answering = true;
  const card = current;
  current = null; // verrouille le plateau pendant le feedback
  document.querySelectorAll('#candidates button').forEach((b) => (b.disabled = true));
  const {data} = await api('/api/answer',
    {name: name, position_key: card.position_key, move: uci});
  const fb = document.getElementById('feedback');
  if (data.correct) {
    fb.className = 'ok';
    fb.textContent = `✓ Correct : ${data.played_san}
${data.continuation_san ? 'Adversaire (coup le plus probable) : ' + data.continuation_san : ''}
Prochaine révision dans ${data.card.interval_days} jour(s) · ease ${data.card.ease}`;
    if (data.next_fen) { setTimeout(() => board.setPosition(data.next_fen, true), 300); }
  } else {
    fb.className = 'ko';
    fb.textContent = `✗ Faux. Le coup du répertoire était ${data.expected_san}
Révision dans 10 min · ease ${data.card.ease}
Démonstration sur le plateau, puis on continue la ligne.`;
    // Démonstration : le coup du répertoire est joué sur le plateau, puis la
    // réponse adverse la plus probable, avant d'enchaîner la ligne.
    if (data.expected_fen) { setTimeout(() => board.setPosition(data.expected_fen, true), 400); }
    if (data.next_fen) { setTimeout(() => board.setPosition(data.next_fen, true), 1100); }
  }
  // La note reste affichée jusqu'à la réponse suivante (temps de lecture libre).
  const noteText = data.note || card.note;
  const noteEl = document.getElementById('note');
  if (noteText) {
    noteEl.style.display = 'block';
    noteEl.textContent = 'Pourquoi : ' + noteText;
  }
  renderStats(data.counts);
  // Auto-avance : continuation de la ligne si elle existe, sinon pioche SRS.
  // Identique après une erreur : le serveur calcule la continuation depuis le
  // coup attendu, on enchaîne donc la ligne au lieu de changer de branche.
  setTimeout(() => {
    if (data.next_card) { renderCard(data.next_card, data.counts); }
    else { loadState(); }
  }, data.correct ? ADVANCE_CORRECT_MS : ADVANCE_WRONG_MS);
}

document.getElementById('reset').onclick = async () => {
  if (!confirm('Réinitialiser toute la progression de ' + name + ' ?')) return;
  await api('/api/reset', {name: name});
  loadState();
};
loadState();
</script>
</body>
</html>
"""


def _card_payload(card: CardDef, *, note: str | None, legal_moves: list[str]) -> dict[str, object]:
    return {
        "position_key": card.position_key,
        "fen": card.fen,
        "ply": card.ply,
        "priority": card.priority,
        "move_uci": card.move_uci,
        "move_san": card.move_san,
        "alternatives": [{"uci": u, "san": s} for u, s in card.alternatives],
        "note": note,
        "legal_moves": legal_moves,
    }


class _RepertoireCache:
    """Lazily loads and caches repertoire reports + cards from the DB.

    Coaching notes (the "pourquoi" of each move) live in a LOCAL, git-ignored
    JSON file next to the database: ``data/repertoires/<name>.notes.json``
    mapping position_key -> explanation text. They are written by the
    user or the external reasoning agent from the structured analysis —
    never fabricated by the application. The file is re-read when its mtime
    changes, so edits apply without restarting the server.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._cache: dict[str, tuple[RepertoireReport, list[CardDef]] | None] = {}
        self._notes_cache: dict[str, tuple[float, dict[str, str]]] = {}

    def get(self, name: str) -> tuple[RepertoireReport, list[CardDef]] | None:
        if name not in self._cache:
            try:
                report = load_repertoire_report(self._db_path, name)
            except ValueError:
                self._cache[name] = None
            else:
                self._cache[name] = (report, build_cards(report))
        return self._cache[name]

    def notes(self, name: str) -> dict[str, str]:
        path = self._db_path.parent / "repertoires" / f"{name}.notes.json"
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return {}
        cached = self._notes_cache.get(name)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        notes = (
            {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}
            if isinstance(raw, dict)
            else {}
        )
        self._notes_cache[name] = (mtime, notes)
        return notes

    def names(self) -> list[str]:
        with session(self._db_path) as conn:
            rows = conn.execute("SELECT DISTINCT name FROM repertoires ORDER BY name").fetchall()
        return [row["name"] for row in rows]


def _make_handler(db_path: Path, focus_main_line: bool = False) -> type[BaseHTTPRequestHandler]:
    cache = _RepertoireCache(db_path)
    focus_ranks: dict[str, dict[str, int]] = {}

    class Handler(BaseHTTPRequestHandler):
        server_version = "chesscoach-local/1.0"

        def log_message(self, fmt: str, *args: object) -> None:
            pass  # quiet: no request logs (privacy)

        # -- helpers ---------------------------------------------------------
        def _send_json(self, payload: Mapping[str, object], status: int = 200) -> None:
            body = json.dumps(dict(payload)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")  # toujours servir la page à jour
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, object] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length <= 0 or length > MAX_BODY_BYTES:
                return None
            raw = json.loads(self.rfile.read(length).decode("utf-8"))
            return raw if isinstance(raw, dict) else None

        def _query_name(self) -> str | None:
            query = parse_qs(urlparse(self.path).query)
            names = query.get("name", [])
            return names[0] if names and names[0] else None

        def _serve_vendor(self, path: str) -> None:
            """Serve vendored web assets (cm-chessboard) — local files only.

            Path traversal is rejected by resolving and checking containment.
            """
            relative = path[len("/vendor/") :]
            candidate = (VENDOR_DIR / relative).resolve()
            if not candidate.is_relative_to(VENDOR_DIR) or not candidate.is_file():
                self._send_json({"error": "not found"}, 404)
                return
            body = candidate.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                VENDOR_CONTENT_TYPES.get(candidate.suffix, "application/octet-stream"),
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        # -- routes ------------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            path = urlparse(self.path).path
            if path.startswith("/vendor/"):
                self._serve_vendor(path)
                return
            if path == "/":
                name = self._query_name() or ""
                color = "white"
                entry = cache.get(name) if name else None
                if entry is not None:
                    color = entry[0].player_color
                html = HTML_PAGE.replace("__NAME__", name).replace("__PLAYER_COLOR__", color)
                self._send_html(html)
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path == "/api/repertoires":
                self._send_json({"repertoires": cache.names()})
                return
            rep_name = self._query_name()
            if not rep_name:
                self._send_json({"error": "missing 'name' query parameter"}, 400)
                return
            entry = cache.get(rep_name)
            if entry is None:
                self._send_json({"error": f"unknown repertoire {rep_name!r}"}, 404)
                return
            report, cards = entry
            with session(db_path) as conn:
                now = utcnow()
                if path == "/api/state":
                    focus_rank = None
                    if focus_main_line:
                        if rep_name not in focus_ranks:
                            focus_ranks[rep_name] = build_focus_rank(report, cards)
                        focus_rank = focus_ranks[rep_name]
                    card = pick_next_card(conn, rep_name, cards, now, focus_rank=focus_rank)
                    if card is None:
                        self._send_json(
                            {
                                "done": True,
                                "player_color": report.player_color,
                                "counts": counts(conn, rep_name, cards, now),
                            }
                        )
                        return
                    board = chess.Board(card.fen)
                    self._send_json(
                        {
                            "done": False,
                            "player_color": report.player_color,
                            "card": _card_payload(
                                card,
                                note=cache.notes(rep_name).get(card.position_key),
                                legal_moves=[m.uci() for m in board.legal_moves],
                            ),
                            "counts": counts(conn, rep_name, cards, now),
                        }
                    )
                    return
                if path == "/api/stats":
                    self._send_json(counts(conn, rep_name, cards, now))
                    return
                if path == "/api/cards":
                    states = all_states(conn, rep_name)
                    by_key = {c.position_key: c for c in cards}
                    self._send_json(
                        {
                            "cards": [
                                {
                                    **state.to_dict(),
                                    "fen": by_key[key].fen if key in by_key else None,
                                    "move_san": (by_key[key].move_san if key in by_key else None),
                                }
                                for key, state in sorted(states.items())
                            ]
                        }
                    )
                    return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            path = urlparse(self.path).path
            body = self._read_json()
            if body is None:
                self._send_json({"error": "invalid JSON body"}, 400)
                return
            name = body.get("name")
            if not isinstance(name, str) or not name:
                self._send_json({"error": "missing 'name'"}, 400)
                return
            entry = cache.get(name)
            if entry is None:
                self._send_json({"error": f"unknown repertoire {name!r}"}, 404)
                return
            report, cards = entry
            with session(db_path) as conn:
                now = utcnow()
                if path == "/api/reset":
                    deleted = reset_cards(conn, name)
                    self._send_json({"reset": deleted, "counts": counts(conn, name, cards, now)})
                    return
                if path == "/api/answer":
                    self._answer(conn, name, report, cards, body, now)
                    return
            self._send_json({"error": "not found"}, 404)

        def _answer(
            self,
            conn: sqlite3.Connection,
            name: str,
            report: RepertoireReport,
            cards: list[CardDef],
            body: dict[str, object],
            now: datetime,
        ) -> None:
            key = body.get("position_key")
            move_raw = body.get("move")
            if not isinstance(key, str) or not isinstance(move_raw, str):
                self._send_json({"error": "missing 'position_key' or 'move'"}, 400)
                return
            nodes = {n.position_key: n for n in report.nodes}
            node = nodes.get(key)
            card = next((c for c in cards if c.position_key == key), None)
            if node is None or card is None or node.main_move is None:
                self._send_json({"error": "unknown or untrainable position"}, 404)
                return
            board = chess.Board(node.fen)
            # python-chess is authoritative: accept UCI or SAN, require legality.
            try:
                move = chess.Move.from_uci(move_raw)
            except ValueError:
                try:
                    move = board.parse_san(move_raw)
                except ValueError:
                    self._send_json({"error": f"illegal or unknown move {move_raw!r}"}, 400)
                    return
            if move not in board.legal_moves:
                self._send_json({"error": f"illegal move {move_raw!r} in this position"}, 400)
                return
            expected = node.main_move
            played_san = board.san(move)
            correct = move.uci() == expected.uci
            state = record_answer(conn, name, key, correct, now)

            # Continuation calculée depuis le coup ATTENDU, que la réponse soit
            # juste ou fausse : après une erreur, le client démontre le coup du
            # répertoire sur le plateau puis enchaîne la ligne (pas de pioche SRS).
            continuation_san: str | None = None
            expected_fen: str | None = None
            next_fen: str | None = None
            next_card: dict[str, object] | None = None
            if (expected_move := chess.Move.from_uci(expected.uci)) in board.legal_moves:
                board.push(expected_move)
                expected_fen = board.fen()
                child = nodes.get(position_key(board))
                if child is not None and child.replies:
                    best_reply = max(child.replies, key=lambda r: (r.probability or 0.0, r.uci))
                    reply_move = chess.Move.from_uci(best_reply.uci)
                    if reply_move in board.legal_moves:
                        continuation_san = board.san(reply_move)
                        board.push(reply_move)
                        next_fen = board.fen()
                        # Line continuation: the next trainable card, if any.
                        next_key = position_key(board)
                        next_card_def = next((c for c in cards if c.position_key == next_key), None)
                        if next_card_def is not None:
                            next_board = chess.Board(next_card_def.fen)
                            next_card = _card_payload(
                                next_card_def,
                                note=cache.notes(name).get(next_key),
                                legal_moves=[m.uci() for m in next_board.legal_moves],
                            )
            self._send_json(
                {
                    "correct": correct,
                    "played_san": played_san,
                    "expected_san": expected.san,
                    "expected_fen": expected_fen,
                    "continuation_san": continuation_san,
                    "next_fen": next_fen,
                    "next_card": next_card,
                    "note": cache.notes(name).get(key),
                    "card": state.to_dict(),
                    "counts": counts(conn, name, cards, now),
                }
            )

    return Handler


def serve_repertoire(
    config: AppConfig,
    db_path: Path,
    *,
    name: str,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    focus_main_line: bool = False,
) -> None:
    """Run the local training server (blocking; Ctrl+C to stop)."""
    del config  # reserved for future server config section
    # Fail fast with a clear error when the repertoire does not exist.
    report = load_repertoire_report(db_path, name)
    cards = build_cards(report)
    if not cards:
        raise ValueError(
            f"repertoire {name!r} has no trainable positions "
            f"({report.player_color}-to-move nodes with a main move)"
        )
    handler = _make_handler(db_path, focus_main_line=focus_main_line)
    try:
        httpd = ThreadingHTTPServer((host, port), handler)
    except OSError as exc:
        raise ValueError(f"cannot bind {host}:{port}: {exc}") from None
    url = f"http://{host}:{port}/?name={name}"
    print(f"chesscoach serve — repertoire {name!r}: {len(cards)} trainable cards")
    if focus_main_line:
        print("focus-main-line: new cards served main line first, then probable early deviations")
    print(f"LOCAL ONLY — {url}")
    print("no auth: do not expose on a non-loopback interface. Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    print("server stopped")
