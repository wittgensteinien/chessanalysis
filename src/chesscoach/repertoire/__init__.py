"""Repertoire optimization.

Public API:
    generate_repertoire(...) -> RepertoireReport
    validate_repertoire(...) -> RepertoireValidationReport
    export_pgn(report, out_path) -> Path
    load_notes_file(path) -> dict[str, str]
"""

from .export import export_pgn, load_notes_file
from .generate import generate_repertoire
from .validate import load_repertoire_report, validate_repertoire

__all__ = [
    "export_pgn",
    "generate_repertoire",
    "load_notes_file",
    "load_repertoire_report",
    "validate_repertoire",
]
