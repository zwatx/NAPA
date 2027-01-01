"""Compare optimized private C kernels to exact reference algorithms."""

import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import NATIVE_CFLAGS

EXPECTED_OUTPUT: dict[str, tuple[str, ...]] = {
    "native_speed_kernels.c": (
        "786612 independent scalar samples, 90 independent projected samples passed",
        "14700 independent floor cases, 23700 regional values;",
        "600 connectivity cases",
        "808 mapped rows match their table",
        "10000 profile/median/paired sampling cases passed",
        "40000 median network cases match the quickselect; 60000 expanded-index reads match a full scan",
    ),
    "native_curve_kernels.c": (
        "curved-edge numerical guard cases passed",
        "38400 balanced crossings match the plain Newton loop",
    ),
    "native_contact_kernels.c": ("pixel connectivity oracle cases passed",),
    "native_coverage_kernels.c": ("coverage cache exact-oracle cases passed",),
    "native_footprint_kernels.c": ("30000 independent convex footprint/query oracle cases passed",),
    "native_shape_storage.c": ("65 distinct shapes, capped prefixes, six allocation-failure/retry cases passed",),
    "native_run_kernels.c": ("459292 exact pixel-scan run oracle cases passed",),
    "native_border_batch.c": (
        "2560 sampler cases, 49408 scalar-oracle points, 152 family profiles, 5016 profile points passed",
        "24 border cells kept at the payload midpoint cutoff",
    ),
    "native_pool.c": (
        "2400 pool jobs at 1-8 threads, 16 thread settings, 800 contended jobs passed",
        "4032 banded labelling cases match the serial pass",
        "180 partial-start banded labelling cases match the serial pass",
    ),
    "native_band_kernels.c": (
        "20480 exact dark-bit cases, 13608 exact tile-extrema rows passed",
        "fused threshold levels match unfused runs, roots and next level",
        "tile rows paired from exact half-tile extrema, 84 half-tile levels match the definition",
        "301 hinted stride-2 gathers match the definition",
        "20000 box widenings match the definition",
        "20000 row-pair runs match their pixels",
        "30120 tone fits, blurs and sweeps match the one-fit definition",
        "40000 outline quads match the definition",
        "colour-to-gray pixels match exact Q15",
    ),
    "native_box_rake.c": ("6000 box_rake cases match the block-mean definition",),
    "native_extrema_cache.c": ("14 recovery cases at 1 and 4 threads match fresh thresholds, 24 saved levels reused",),
    "native_aligned_payload.c": ("aligned payload envelope passed",),
    "native_nearest_code.c": ("737973 reads match the nearest rotated code at max_bits 0-5",),
    "native_early_read.c": ("early reads at max_hamming 0 screen within each family's soft range plus 2",),
    "native_line_fit.c": ("TLS independent fallback",),
    "native_lens_estimate.c": ("shared lens estimate known-geometry cases passed",),
    "native_thin_border.c": ("thinnest border matches 6 closed-form shapes",),
    "native_portable_math.c": ("74 pinned portable math values, sweeps, tables and soft lead order passed",),
    "native_fine_search.c": (
        "240 fine-search atlases: 185 laid out (1092 windows, 56867 tiles match the whole frame), 50 over budget",
    ),
    "native_tag_edges.c": (
        "tag edge fit: 587 templates, 140001 normal, 9988 eight, 8352 response, 200000 power, 8000 tone, "
        "13200 blur light, 500 accumulate, 4000 sharpen, 8 settle, 4000 jacobian, 22000 normal, 2060 misfit, "
        "1400 support, 200 agreement, 200 located, 200 lens ray, 6064 guard, 9 eligibility, 456 read, 6627 row, "
        "3592 tile, 14646 chord, 50 probe, 28 degenerate, 1 soft, 18 bowed, 300 small sharp, 1160 gain search cases, "
        "recovery and gates passed",
    ),
}


def _shape_growth_input(tmp_path: Path, small: bool = False) -> Path:
    """65 disjoint thin tags force both deferred-output buffers beyond their initial 64 entries."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if small:
        # The first stride-three level is terminal; 65 tiny outlines grow its queue during replay setup.
        image = np.full((288, 324), 255, np.uint8)
        marker = cv2.aruco.generateImageMarker(dictionary, 424, 18)
        for i in range(65):
            row, col = divmod(i, 9)
            y, x = row * 36 + 9, col * 36 + 12
            image[y : y + 18, x : x + 18] = marker
        path = tmp_path / "small-growth.raw"
        image.tofile(path)
        return path
    tile = np.full((328, 88), 255, np.uint8)
    marker = cv2.aruco.generateImageMarker(dictionary, 137, 48, borderBits=1)
    tile[20:308, 20:68] = cv2.resize(marker, (48, 288), interpolation=cv2.INTER_NEAREST)
    matrix = cv2.getRotationMatrix2D((44, 164), 45, 1)
    matrix[:, 2] += [84, -36]
    tile = cv2.warpAffine(tile, matrix, (256, 256), flags=cv2.INTER_LINEAR, borderValue=255)
    image = np.full((2048, 2304), 255, np.uint8)
    for i in range(65):
        y, x = divmod(i, 9)
        image[y * 256 : (y + 1) * 256, x * 256 : (x + 1) * 256] = tile
    path = tmp_path / "shape-growth.raw"
    image.tofile(path)
    return path


KERNEL_SOURCES = (
    "native_speed_kernels.c",
    "native_curve_kernels.c",
    "native_contact_kernels.c",
    "native_coverage_kernels.c",
    "native_footprint_kernels.c",
    "native_shape_storage.c",
    "native_run_kernels.c",
    "native_small_outline.c",
    "native_borrowed_gray.c",
    "native_border_batch.c",
    "native_box_rake.c",
    "native_band_kernels.c",
    "native_pool.c",
    "native_extrema_cache.c",
    "native_nearest_code.c",
    "native_aligned_payload.c",
    "native_early_read.c",
    "native_line_fit.c",
    "native_lens_estimate.c",
    "native_thin_border.c",
    "native_portable_math.c",
    "native_fine_search.c",
    "native_tag_edges.c",
)


@pytest.mark.parametrize("scalar", [False, True], ids=["native", "scalar"])
@pytest.mark.parametrize("source_name", KERNEL_SOURCES)
def test_native_speed_kernels(tmp_path: Path, scalar: bool, source_name: str) -> None:
    _run_native_kernels(tmp_path, scalar, source_name)


@pytest.mark.skipif(
    platform.machine().lower() not in {"arm64", "aarch64"} or sys.platform == "linux",
    reason="forces the Linux AArch64 paths on another ARM64 host; Linux AArch64 runs them natively",
)
@pytest.mark.parametrize("source_name", KERNEL_SOURCES)
def test_native_kernels_on_linux_aarch64_paths(tmp_path: Path, source_name: str) -> None:
    # Apple Silicon builds leave out the paths tuned for Linux AArch64 (cursor row links, vector box widening, the
    # kept tile-row prefetch), so without this they would only ever run on a Linux ARM machine.
    _run_native_kernels(tmp_path, False, source_name, flags=("-DNAPA_LINUX_AARCH64=1",))


@pytest.mark.parametrize("scalar", [False, True], ids=["native", "scalar"])
def test_small_proposal_storage(tmp_path: Path, scalar: bool) -> None:
    _run_native_kernels(tmp_path, scalar, "native_shape_storage.c", small_storage=True)


def _run_native_kernels(
    tmp_path: Path, scalar: bool, source_name: str, small_storage: bool = False, flags: tuple[str, ...] = ()
) -> None:
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("standalone C kernel checks require a cc compiler")
    root = Path(__file__).resolve().parents[1]
    if not (root / "src/napa_vision/_native/napa_core.c").is_file():
        pytest.skip("private C kernel checks require a source checkout")
    executable = tmp_path / "kernels"
    command = [compiler, *NATIVE_CFLAGS, "-UNDEBUG", *flags]
    if scalar:
        command.append("-DNAPA_NO_SIMD")
    if source_name == "native_shape_storage.c":
        command.append(f"-DNAPA_SHAPE_GROWTH_INPUT={json.dumps(str(_shape_growth_input(tmp_path, small_storage)))}")
        if small_storage:
            command.append("-DNAPA_SMALL_STORAGE")
    command.extend([str(root / "tests" / source_name), "-lm", "-o", str(executable)])
    subprocess.run(command, check=True, capture_output=True, text=True)
    result = subprocess.run([str(executable)], check=True, capture_output=True, text=True)
    if source_name == "native_borrowed_gray.c":
        receipt = json.loads(result.stdout)
        assert receipt["status"] == "PASS"
        assert receipt["cases"] == 48
        assert receipt["guarded_inputs"] == (0 if sys.platform == "win32" else 12)
        assert receipt["pitched_cases"] == 144
        assert receipt["pitched_found"] > 0
        assert receipt["odd_fused_cases"] == 120
    elif source_name == "native_small_outline.c":
        receipt = json.loads(result.stdout)
        assert receipt["status"] == "PASS"
        assert receipt["cases"] == 13765
        assert receipt["accepted"] == 2352
        assert receipt["rejected_exact_restore"] == 11413
        assert receipt["wrong_order_exact_restore"] == 11280
        assert receipt["canary_checks"] == 110120
    else:
        for expected in EXPECTED_OUTPUT[source_name]:
            assert expected in result.stdout
