"""Undo another test's sys.path changes for tests that import this service's modules.

tests/test_catalog_contract.py puts wisefood-data-api/src first on sys.path
and never takes it off. That repo has its own `backend` and `workers`
packages, so a later `import app` or `from backend import postgres` can load
the wrong service's code. Tests that import those modules call
``own_modules_first()`` before importing.
"""
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def own_modules_first() -> None:
    sys.path[:] = [p for p in sys.path if "wisefood-data-api" not in p]
    if SRC in sys.path:
        sys.path.remove(SRC)
    sys.path.insert(0, SRC)
    for name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None) or ""
        if "wisefood-data-api" in origin:
            del sys.modules[name]
