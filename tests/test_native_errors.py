"""Native callers get error statuses for invalid buffers and behavior-changing allocation failures."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from napa_vision import NapaDetector, napa_detector
from tests._helpers import encode_gamma, lattice_81_frame, long_streak_tag, scene, streaked_scene
from tests.conftest import NATIVE_CFLAGS
from tests.test_small_tag_regrowth import _blurred_small_tag


@pytest.mark.parametrize(
    "entry",
    ["napa_detect", "napa_detect_shadows", "napa_detect_shadows_configured", "napa_detect_soft", "napa_detect_options"],
)
@pytest.mark.parametrize("capacity", [-1, 0, 1])
@pytest.mark.parametrize("tagged", [False, True])
def test_native_null_output_is_valid_only_at_zero_capacity(entry, capacity, tagged):
    image = scene(42, 96)[0] if tagged else np.zeros((32, 32), np.uint8)
    detector = NapaDetector()
    extra = {
        "napa_detect": (),
        "napa_detect_shadows": (),
        "napa_detect_shadows_configured": (0,),
        "napa_detect_soft": (0, 0),
        "napa_detect_options": (0, 0, 0),
    }[entry]
    try:
        status = getattr(detector._library, entry)(
            detector._handle,
            image.ctypes.data,
            image.shape[1],
            image.shape[0],
            image.strides[0],
            ctypes.byref(detector._params),
            None,
            capacity,
            *extra,
        )
        assert status == (0 if capacity == 0 else -1)
    finally:
        detector.close()


@pytest.mark.parametrize(
    "entry",
    ["napa_detect", "napa_detect_shadows", "napa_detect_shadows_configured", "napa_detect_soft", "napa_detect_options"],
)
@pytest.mark.parametrize("dims", [(-10, -10, -10), (0, 0, 0), (0, 100, 0), (100, -5, 100), (-5, 100, 0)])
def test_native_rejects_non_positive_dimensions(entry, dims):
    image = np.zeros((32, 32), np.uint8)
    width, height, stride = dims
    detector = NapaDetector()
    extra = {
        "napa_detect": (),
        "napa_detect_shadows": (),
        "napa_detect_shadows_configured": (0,),
        "napa_detect_soft": (0, 0),
        "napa_detect_options": (0, 0, 0),
    }[entry]
    try:
        status = getattr(detector._library, entry)(
            detector._handle,
            image.ctypes.data,
            width,
            height,
            stride,
            ctypes.byref(detector._params),
            detector._results,
            len(detector._results),
            *extra,
        )
        assert status == -1
    finally:
        detector.close()


@pytest.mark.parametrize(
    "entry",
    ["napa_detect", "napa_detect_shadows", "napa_detect_shadows_configured", "napa_detect_soft", "napa_detect_options"],
)
@pytest.mark.parametrize("missing", ["detector", "params"])
def test_native_rejects_a_missing_detector_or_params(entry, missing):
    image = scene(42, 96)[0]
    detector = NapaDetector()
    extra = {
        "napa_detect": (),
        "napa_detect_shadows": (),
        "napa_detect_shadows_configured": (0,),
        "napa_detect_soft": (0, 0),
        "napa_detect_options": (0, 0, 0),
    }[entry]
    try:
        status = getattr(detector._library, entry)(
            None if missing == "detector" else detector._handle,
            image.ctypes.data,
            image.shape[1],
            image.shape[0],
            image.strides[0],
            None if missing == "params" else ctypes.byref(detector._params),
            detector._results,
            len(detector._results),
            *extra,
        )
        assert status == -1
    finally:
        detector.close()


@pytest.fixture(scope="module")
def fault_library(tmp_path_factory):
    compiler = shutil.which("cc")
    root = Path(__file__).resolve().parents[1]
    if compiler is None or not (root / "src/napa_vision/_native/napa_core.c").exists():
        pytest.skip("native fault injection requires a C compiler and source checkout")
    output = tmp_path_factory.mktemp("allocation-failures") / "core.so"
    subprocess.run(
        [
            compiler,
            *NATIVE_CFLAGS,
            "-shared",
            "-fPIC",
            str(root / "tests/native_allocation_failures.c"),
            "-lm",
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return output


@pytest.mark.parametrize(
    "case",
    [
        "gamma-initial",
        "gamma-resize",
        "regrow-stack",
        "regrow-marks",
        "tone-table",
        "tone-crop",
        "fallback-crop",
        "fallback-list",
        "placed-list",
    ],
)
@pytest.mark.parametrize(
    "entry_options",
    [{}, {"recover_shadows": True}, {"soft_decode": True}, {"align_corners": True}],
    ids=["ordinary", "shadows", "soft", "aligned"],
)
def test_behavior_allocations_fail_explicitly_and_can_retry(fault_library, monkeypatch, case, entry_options):
    monkeypatch.setenv("NAPA_CORE_LIBRARY", str(fault_library))
    napa_detector._library.cache_clear()
    try:
        library = napa_detector._library()
        library.napa_test_fail_allocation.argtypes = [ctypes.c_char_p, ctypes.c_int]
        library.napa_test_fail_allocation.restype = None
        library.napa_test_allocation_hits.restype = ctypes.c_int
        gamma = case.startswith("gamma")
        image = (
            streaked_scene(24 if case == "tone-table" else 80, 20, 0.9, 25, 2.2)[0]
            if gamma or case.startswith(("tone", "placed"))
            else _blurred_small_tag(7, 20, 25, 95)[0]
        )
        options = {"min_tag_px": 16, "camera_gamma": 2.2} if gamma else {"min_tag_px": 22, "regrow_small_tags": True}
        if case.startswith(("tone", "placed")):
            options = {"min_tag_px": 16}
        options.update(entry_options)
        if case.startswith("fallback"):
            image, options = long_streak_tag("tag36h11", 0, 110, 55, 162, 1.7)[0], {"min_tag_px": 16, **entry_options}
        if case == "gamma-resize":
            image = streaked_scene(110, 20, 0.9, 25, 2.2)[0]
        library.napa_test_fail_allocation(None, 0)
        fresh = NapaDetector(**options)
        try:
            expected = fresh.detect(image)
        finally:
            fresh.close()
        assert [o.tag_id for o in expected] == [
            0 if case.startswith("fallback") else 42 if gamma or case.startswith(("tone", "placed")) else 7
        ]
        detector = NapaDetector(**options)
        try:
            if case == "gamma-resize":
                assert detector.detect(streaked_scene(80, 20, 0.9, 25, 2.2)[0])
            if case == "fallback-list":
                # The same tag read without the fallback grows every other table first.
                assert detector.detect(long_streak_tag("tag36h11", 0, 110, 55, 162, 0.2)[0])
            if case == "placed-list":
                # The same frame without a corrected tag grows every other table first.
                assert library.napa_set_camera_gamma(detector._handle, 1.1) == 0
                assert detector.detect(image)
                assert library.napa_set_camera_gamma(detector._handle, 1.0) == 0
            stage = (
                b"refine_decoded_candidate"
                if gamma
                else b"tone_prepare"
                if case == "tone-table"
                else b"make_gamma_crop"
                if case in ("tone-crop", "fallback-crop")
                else b"grown"
                if case in ("placed-list", "fallback-list")
                else b"regrow_small"
            )
            library.napa_test_fail_allocation(stage, int(case == "regrow-marks"))
            status = detector._detect(
                detector._handle,
                image.ctypes.data,
                image.shape[1],
                image.shape[0],
                image.strides[0],
                ctypes.byref(detector._params),
                detector._results,
                len(detector._results),
                *detector._extra_args,
            )
            assert library.napa_test_allocation_hits() == 1
            assert status == -2
            with pytest.raises(MemoryError, match="status -2"):
                detector.detect(image)
            assert library.napa_test_allocation_hits() == 2
            library.napa_test_fail_allocation(None, 0)
            actual = detector.detect(image)
            assert [o.tag_id for o in actual] == [o.tag_id for o in expected]
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a.corners, b.corners)
        finally:
            library.napa_test_fail_allocation(None, 0)
            detector.close()
    finally:
        napa_detector._library.cache_clear()


def test_set_threads_fails_whole_and_leaves_the_detector_as_it_was(fault_library, monkeypatch):
    monkeypatch.setenv("NAPA_CORE_LIBRARY", str(fault_library))
    napa_detector._library.cache_clear()
    try:
        library = napa_detector._library()
        library.napa_test_fail_allocation.argtypes = [ctypes.c_char_p, ctypes.c_int]
        library.napa_test_fail_allocation.restype = None
        library.napa_test_allocation_hits.restype = ctypes.c_int
        image = scene(42, 96)[0]
        detector = NapaDetector()
        try:
            expected = detector.detect(image)
            library.napa_test_fail_allocation(b"new_workers", 1)
            assert library.napa_set_threads(detector._handle, 4) == -2
            # Still on one thread, so a second request tries again rather than finding four already set.
            assert library.napa_set_threads(detector._handle, 4) == -2
            assert library.napa_test_allocation_hits() == 2
            assert [o.tag_id for o in detector.detect(image)] == [o.tag_id for o in expected]
            library.napa_test_fail_allocation(None, 0)
            assert library.napa_set_threads(detector._handle, 4) == 0
            for a, b in zip(detector.detect(image), expected, strict=True):
                np.testing.assert_array_equal(a.corners, b.corners)
        finally:
            library.napa_test_fail_allocation(None, 0)
            detector.close()
    finally:
        napa_detector._library.cache_clear()


def test_sharp_small_tag_skips_tone_table(fault_library, monkeypatch):
    # A sharp small tag with slight side-width unevenness must stay on the fast edge_w exit
    # rather than promoting the widest side into tone_measure_tag / tone_prepare.
    monkeypatch.setenv("NAPA_CORE_LIBRARY", str(fault_library))
    napa_detector._library.cache_clear()
    try:
        library = napa_detector._library()
        library.napa_test_fail_allocation.argtypes = [ctypes.c_char_p, ctypes.c_int]
        library.napa_test_fail_allocation.restype = None
        library.napa_test_allocation_hits.restype = ctypes.c_int
        image = encode_gamma(scene(42, 18, angle_deg=21, size=(160, 160))[0] / 255.0, 1.0)
        detector = NapaDetector(min_tag_px=16)
        try:
            library.napa_test_fail_allocation(b"tone_prepare", 0)
            found = detector.detect(image)
            assert [o.tag_id for o in found] == [42]
            assert library.napa_test_allocation_hits() == 0
        finally:
            library.napa_test_fail_allocation(None, 0)
            detector.close()
    finally:
        napa_detector._library.cache_clear()


def test_lattice_recovery_allocations_stay_bounded_at_large_capacity(fault_library, monkeypatch):
    monkeypatch.setenv("NAPA_CORE_LIBRARY", str(fault_library))
    napa_detector._library.cache_clear()
    try:
        library = napa_detector._library()
        library.napa_test_cap_allocation.argtypes = [ctypes.c_size_t]
        library.napa_test_cap_allocation.restype = None
        library.napa_test_largest_allocation.restype = ctypes.c_size_t
        cap = 4 << 20
        detector = NapaDetector(min_tag_px=12, split_touching=False, max_detections=500_000)
        try:
            library.napa_test_cap_allocation(cap)
            found = detector.detect(lattice_81_frame())
            largest = library.napa_test_largest_allocation()
        finally:
            library.napa_test_cap_allocation(0)
            detector.close()
        assert {t.tag_id for t in found} == set(range(81))
        assert 0 < largest <= cap
    finally:
        napa_detector._library.cache_clear()
