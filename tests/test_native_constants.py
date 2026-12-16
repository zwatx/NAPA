"""The Python wrapper's copies of the C core's constants must equal the C definitions."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

import napa_vision.napa_detector as napa_detector
from napa_vision import NapaDetector

_NATIVE = Path(__file__).resolve().parents[1] / "src" / "napa_vision" / "_native"


@pytest.fixture(scope="module")
def c_constants() -> dict[str, int]:
    """Every integer ``#define NAPA_...`` in the core's header and source, with the parts napa_core.c includes."""

    constants: dict[str, int] = {}
    for path in (_NATIVE / "napa_core.h", _NATIVE / "napa_core.c", *sorted((_NATIVE / "core").glob("*.c"))):
        source = path.read_text(encoding="utf-8")
        for macro, value in re.findall(r"^#define (NAPA_\w+) (\d+)u?(?=\s|$)", source, re.MULTILINE):
            assert constants.setdefault(macro, int(value)) == int(value), f"{macro} has two different definitions"
    return constants


@pytest.mark.parametrize(
    ("copy", "macros"),
    [
        ("_MAX_SIDE", "NAPA_MAX_SIDE"),
        ("_MAX_THREADS", "NAPA_MAX_THREADS"),
        ("_BORDER_CELLS", "NAPA_BORDER_CELLS"),
        ("_OPTION_SOFT_DECODE", "NAPA_OPTION_SOFT_DECODE"),
        ("_OPTION_ALIGN_CORNERS", "NAPA_OPTION_ALIGN_CORNERS"),
        ("_OPTION_RECOVER_SMALL_TAGS", "NAPA_OPTION_RECOVER_SMALL_TAGS"),
        ("_OPTION_FIT_TAG_EDGES", "NAPA_OPTION_FIT_TAG_EDGES"),
        ("_MIN_WORK_BUDGET", "NAPA_MIN_WORK_BUDGET"),
        ("_MAX_WORK_BUDGET", "NAPA_MAX_WORK_BUDGET"),
        ("_GRAY_BGR_WEIGHTS", ("NAPA_GRAY_B", "NAPA_GRAY_G", "NAPA_GRAY_R")),
        ("_TAG_SHAPES", {"tall": "NAPA_TAG_SHAPE_TALL", "wide": "NAPA_TAG_SHAPE_WIDE"}),
        ("_LENS_MODELS", {"brown_conrady": "NAPA_LENS_BROWN_CONRADY", "fisheye": "NAPA_LENS_FISHEYE"}),
    ],
)
def test_python_copy_equals_the_c_definition(
    c_constants: dict[str, int], copy: str, macros: str | tuple | dict
) -> None:
    if isinstance(macros, dict):
        expected = {name: c_constants[macro] for name, macro in macros.items()}
    elif isinstance(macros, tuple):
        expected = tuple(c_constants[macro] for macro in macros)
    else:
        expected = c_constants[macros]
    assert getattr(napa_detector, copy) == expected


def test_default_min_border_cells_equals_the_c_default(c_constants: dict[str, int]) -> None:
    default = inspect.signature(NapaDetector).parameters["min_border_cells"].default
    assert default == c_constants["NAPA_DEFAULT_MIN_BORDER_CELLS"]
