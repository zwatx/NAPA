"""The package's lazy exports and its type-checking imports name the same objects."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import napa_vision


def test_type_checking_imports_match_lazy_exports() -> None:
    tree = ast.parse(Path(napa_vision.__file__).read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING")
    imported = {
        alias.asname or alias.name: node.module
        for node in block.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert imported == napa_vision._EXPORT_MODULES


def test_every_lazy_export_resolves() -> None:
    for name, module in napa_vision._EXPORT_MODULES.items():
        assert getattr(napa_vision, name) is getattr(importlib.import_module(f"napa_vision.{module}"), name)
