"""Repertoire optimization.

Public API:
    generate_repertoire(...) -> RepertoireReport
    validate_repertoire(...) -> RepertoireValidationReport
    export_pgn(report, out_path) -> Path
"""

from .export import export_pgn
from .generate import generate_repertoire
from .validate import load_repertoire_report, validate_repertoire

__all__ = [
    "export_pgn",
    "generate_repertoire",
    "load_repertoire_report",
    "validate_repertoire",
]
