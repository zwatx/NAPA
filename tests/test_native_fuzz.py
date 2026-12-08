"""Run the C core's fuzz target as a short random driver (tests/fuzz/napa_fuzz.c), with sanitizers when available."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import NATIVE_CFLAGS

ROOT = Path(__file__).resolve().parents[1]
SANITIZE = [
    "-fsanitize=address,undefined,float-cast-overflow",
    "-fno-sanitize-recover=undefined,float-cast-overflow",
    "-fno-omit-frame-pointer",
]
FUZZ_CFLAGS = (*(flag for flag in NATIVE_CFLAGS if flag != "-O2"), "-g", "-O1", "-UNDEBUG")


@pytest.fixture(scope="module")
def fuzz_toolchain(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, list[str], dict[str, Path]]:
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("the fuzz driver requires a cc compiler")
    core_source = ROOT / "src/napa_vision/_native/napa_core.c"
    if not core_source.is_file():
        pytest.skip("the fuzz driver requires a source checkout")
    work = tmp_path_factory.mktemp("fuzz-core")
    # Sanitizers where the toolchain has them (CI's native-sanitizers job always does); a plain build still checks
    # the API contract. A toolchain without them fails on a trivial program too, so the probe tells the two apart.
    probe = work / "probe.c"
    probe.write_text("int main(void) { return 0; }\n")
    sanitizers = subprocess.run([compiler, *SANITIZE, str(probe), "-o", str(work / "probe")], capture_output=True)
    flags = [*FUZZ_CFLAGS, *(SANITIZE if sanitizers.returncode == 0 else [])]
    objects: dict[str, Path] = {}
    for mode, extra in (("native", []), ("scalar", ["-DNAPA_NO_SIMD"])):
        obj = work / f"napa_core_{mode}.o"
        built = subprocess.run(
            [compiler, *flags, *extra, "-c", str(core_source), "-o", str(obj)],
            capture_output=True,
            text=True,
        )
        assert built.returncode == 0, built.stderr[-4000:]
        objects[mode] = obj
    return compiler, flags, objects


def _run_driver(
    tmp_path: Path,
    fuzz_toolchain: tuple[str, list[str], dict[str, Path]],
    mode: str,
    driver: str,
    args: list[str],
) -> str:
    compiler, flags, objects = fuzz_toolchain
    executable = tmp_path / f"{Path(driver).stem}_{mode}"
    built = subprocess.run(
        [compiler, *flags, str(ROOT / "tests" / driver), str(objects[mode]), "-lm", "-o", str(executable)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr[-4000:]
    leak_check = int(sys.platform != "darwin")
    options = {"ASAN_OPTIONS": f"detect_leaks={leak_check}:abort_on_error=1", "UBSAN_OPTIONS": "print_stacktrace=1"}
    result = subprocess.run([str(executable), *args], capture_output=True, text=True, env={**os.environ, **options})
    assert result.returncode == 0, result.stderr[-4000:]
    return result.stdout


def test_fuzz_driver_parity(tmp_path: Path, fuzz_toolchain: tuple[str, list[str], dict[str, Path]]) -> None:
    hashes: dict[str, str] = {}
    for mode in ("native", "scalar"):
        stdout = _run_driver(tmp_path, fuzz_toolchain, mode, "fuzz/napa_fuzz.c", ["150"])
        assert "150 random fuzz inputs passed" in stdout
        assert ", 0 detections" not in stdout  # drawn tags must reach decoding, not just the search
        match = re.search(r"\bhash ([0-9a-f]{16})\b", stdout)
        assert match is not None, stdout
        hashes[mode] = match.group(1)
    assert hashes["native"] == hashes["scalar"]


@pytest.mark.parametrize("mode", ["native", "scalar"])
def test_shadow_cache_transitions(
    tmp_path: Path, fuzz_toolchain: tuple[str, list[str], dict[str, Path]], mode: str
) -> None:
    stdout = _run_driver(tmp_path, fuzz_toolchain, mode, "native_shadow_cache.c", [])
    assert "shadow cache frame transitions passed" in stdout
