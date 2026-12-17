"""Run the C core's fuzz target as a short random driver (tests/fuzz/napa_fuzz.c), with sanitizers when available."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SANITIZE = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer"]


@pytest.mark.parametrize("scalar", [False, True], ids=["native", "scalar"])
def test_fuzz_driver(tmp_path: Path, scalar: bool) -> None:
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("the fuzz driver requires a cc compiler")
    if not (ROOT / "src/napa_vision/_native/napa_core.c").is_file():
        pytest.skip("the fuzz driver requires a source checkout")
    executable = tmp_path / "napa_fuzz"
    sources = [str(ROOT / "tests/fuzz/napa_fuzz.c"), str(ROOT / "src/napa_vision/_native/napa_core.c")]
    command = [compiler, "-std=c99", "-g", "-O1", "-fno-wrapv", *(["-DNAPA_NO_SIMD"] if scalar else [])]
    # Sanitizers where the toolchain has them; a plain build still checks the API contract.
    built = subprocess.run([*command, *SANITIZE, *sources, "-lm", "-o", str(executable)], capture_output=True)
    if built.returncode != 0:
        subprocess.run([*command, *sources, "-lm", "-o", str(executable)], check=True, capture_output=True, text=True)
    result = subprocess.run(
        [str(executable), "150"],
        capture_output=True,
        text=True,
        env={"ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1", "UBSAN_OPTIONS": "print_stacktrace=1"},
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "150 random fuzz inputs passed" in result.stdout
    assert ", 0 detections" not in result.stdout  # drawn tags must reach decoding, not just the search
