"""Regression tests for pre-1.0.0 C core, Python API, and CLI hardening."""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import (
    ArtifactProvenance,
    CameraCalibration,
    CameraPoseSolver,
    FiducialImageObservation,
    NapaDetector,
    NativeLibraryError,
    ProvenanceKind,
    RollingShutter,
    SingleTagPoseObservation,
    SingleTagPoseSolver,
    StereoCalibration,
    TagAngleSolver,
    VisionProcessor,
    napa_detector,
    save_calibration_data,
    save_stereo_calibration,
)
from napa_vision.calibration import CalibrationError, _write_json_atomic
from napa_vision.compat import Detector as CompatDetector
from napa_vision.covariance import center_angle_covariances
from napa_vision.geometry import tag_homography, tag_object_points, transform_matrix
from napa_vision.tags import tag_image
from napa_vision.workflows import tag_main


def _calibration() -> CameraCalibration:
    return CameraCalibration(
        camera_matrix=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
        distortion_coefficients=np.zeros(5),
        image_size=(640, 480),
        provenance=ArtifactProvenance(ProvenanceKind.EXAMPLE, "hardening test"),
    )


def test_tag_homography_rejects_degenerate_and_nonconvex_corners() -> None:
    for bad in (
        np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
        np.array([[0.0, 0.0], [4.0, 4.0], [0.0, 4.0], [3.0, 0.0]]),
        np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 1.0], [0.0, 4.0]]),
    ):
        with pytest.raises(ValueError, match="quadrilateral"):
            tag_homography(bad)


def test_camera_pose_solver_rejects_duplicate_tag_ids_consistently() -> None:
    cal = _calibration()
    layout = {
        1: transform_matrix([2.0, 0.0, 1.0], [0.0, 0.0, math.pi]),
        2: transform_matrix([2.0, 0.5, 1.0], [0.0, 0.0, math.pi]),
    }
    obs_a = FiducialImageObservation(1, np.array([[100.0, 100.0], [160.0, 100.0], [160.0, 160.0], [100.0, 160.0]]))
    obs_b = FiducialImageObservation(1, np.array([[400.0, 200.0], [460.0, 200.0], [460.0, 260.0], [400.0, 260.0]]))
    obs_c = FiducialImageObservation(2, np.array([[380.0, 220.0], [440.0, 220.0], [440.0, 280.0], [380.0, 280.0]]))
    single = SingleTagPoseSolver().solve(obs_b, cal, 0.1651)
    assert single is not None
    solver = CameraPoseSolver()
    assert solver.solve([obs_a, obs_b], [single], cal, 0.1651, layout) is None
    assert solver.last_diagnostics is not None
    assert "duplicate" in (solver.last_diagnostics.rejection_reason or "")
    # Multi-tag path also excludes duplicated tag ID 1 rather than accepting and rejecting it simultaneously.
    single_c = SingleTagPoseSolver().solve(obs_c, cal, 0.1651)
    assert single_c is not None
    result = solver.solve([obs_a, obs_b, obs_c], [single, single_c], cal, 0.1651, layout)
    assert result is not None
    assert result.tag_ids == [2]
    assert solver.last_diagnostics is not None
    assert 1 not in solver.last_diagnostics.accepted_tag_ids
    assert "duplicate" in solver.last_diagnostics.rejected_tag_reasons[1]
    # A duplicate with bad corners still makes the ID ambiguous.
    bad_copy = FiducialImageObservation(1, np.full((4, 2), np.nan))
    result = solver.solve([bad_copy, obs_b, obs_c], [single, single_c], cal, 0.1651, layout)
    assert result is not None
    assert result.tag_ids == [2]
    assert "duplicate" in solver.last_diagnostics.rejected_tag_reasons[1]


@pytest.mark.parametrize(
    ("error_0", "distance"),
    [(math.nan, 2.0), (-0.1, 2.0), (0.5, math.nan), (0.5, -1.0)],
)
def test_camera_pose_solver_rejects_nonfinite_or_negative_single_metrics(error_0: float, distance: float) -> None:
    cal = _calibration()
    layout = {1: transform_matrix([2.0, 0.0, 1.0], [0.0, 0.0, math.pi])}
    obs = FiducialImageObservation(1, np.array([[280.0, 200.0], [360.0, 200.0], [360.0, 280.0], [280.0, 280.0]]))
    bad = SingleTagPoseObservation(
        tag_id=1,
        pose_0_rvec=np.zeros((3, 1)),
        pose_0_tvec=np.array([[0.0], [0.0], [2.0]]),
        error_0=error_0,
        pose_1_rvec=np.zeros((3, 1)),
        pose_1_tvec=np.array([[0.0], [0.0], [2.0]]),
        error_1=0.2,
        distance=distance,
    )
    solver = CameraPoseSolver()
    assert solver.solve([obs], [bad], cal, 0.1651, layout) is None


def test_camera_pose_solver_validates_tag_layout_rigidity() -> None:
    cal = _calibration()
    bad_layout = {1: np.full((4, 4), math.nan)}
    corners, _ = cv2.projectPoints(
        tag_object_points(0.1651),
        np.array([[0.1], [-0.1], [0.0]]),
        np.array([[0.0], [0.0], [2.0]]),
        cal.calibration_matrix,
        cal.distortion_coefficients,
    )
    obs = FiducialImageObservation(1, corners.reshape(4, 2))
    single = SingleTagPoseSolver().solve(obs, cal, 0.1651)
    assert single is not None
    with pytest.raises(ValueError, match="tag_layout"):
        CameraPoseSolver().solve([obs], [single], cal, 0.1651, bad_layout)


def test_camera_calibration_satisfies_camera_geometry_directly() -> None:
    cal = _calibration()
    rvec = np.array([[0.1], [-0.2], [0.05]])
    tvec = np.array([[0.2], [-0.1], [2.0]])
    corners, _ = cv2.projectPoints(
        tag_object_points(0.1651), rvec, tvec, cal.calibration_matrix, cal.distortion_coefficients
    )
    obs = FiducialImageObservation(1, corners.reshape(4, 2))
    single = SingleTagPoseSolver().solve(obs, cal, 0.1651)
    assert single is not None
    angles = TagAngleSolver().solve(obs, cal, single)
    assert angles.center_covariance is not None
    layout = {1: transform_matrix([3.0, 0.0, 1.0], [0.0, 0.0, math.pi])}
    pose = CameraPoseSolver().solve([obs], [single], cal, 0.1651, layout)
    assert pose is not None and pose.covariance_0 is not None


def test_rolling_shutter_copies_observation_corners() -> None:
    cal = _calibration()
    corners_t0, _ = cv2.projectPoints(
        tag_object_points(0.1651),
        np.zeros((3, 1)),
        np.array([[-0.1], [0.0], [1.5]]),
        cal.calibration_matrix,
        cal.distortion_coefficients,
    )
    corners_t0 = corners_t0.reshape(4, 2)
    corners_t1 = corners_t0 + np.array([20.0, 0.0])

    def run(mutate: bool) -> np.ndarray:
        c0 = corners_t0.copy()
        c1 = corners_t1.copy()

        class ScriptedDetector:
            def __init__(self) -> None:
                self.frames = [[FiducialImageObservation(1, c0)], [FiducialImageObservation(1, c1)]]
                self.index = 0

            def detect(self, _image: np.ndarray) -> list[FiducialImageObservation]:
                out = self.frames[self.index]
                self.index += 1
                return out

        processor = VisionProcessor(
            detector=ScriptedDetector(),
            calibration=cal,
            tag_size_m=0.1651,
            rolling_shutter=RollingShutter(readout_s=0.015),
        )
        frame = np.zeros((480, 640), dtype=np.uint8)
        first = processor.process(frame, timestamp=1.0)
        if mutate:
            first.image_observations[0].corners[:] = 0.0
        second = processor.process(frame, timestamp=1.02)
        assert second.uncorrected_tag_ids == ()
        assert len(second.single_tag_poses) == 1
        return second.single_tag_poses[0].pose_0_tvec

    np.testing.assert_array_equal(run(mutate=True), run(mutate=False))


def test_pose_difference_half_turn_works_without_opencv() -> None:
    code = (
        "import math, sys, numpy as np; sys.modules['cv2'] = None; "
        "from napa_vision.covariance import pose_difference; "
        "a = np.eye(4); "
        "b = np.diag([-1.0, -1.0, 1.0, 1.0]); "
        "diff = pose_difference(a, b); "
        "assert abs(np.linalg.norm(diff[3:]) - math.pi) < 1e-12, diff; "
        "assert abs(abs(diff[5]) - math.pi) < 1e-12, diff"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


def test_center_angle_covariances_isolates_singular_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    cal = _calibration()
    valid_angles = np.array(
        [
            [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]],
            [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]],
        ]
    )
    real_project = cv2.projectPoints

    def singular_second(points, rvec, tvec, k, d):
        projected, jac = real_project(points, rvec, tvec, k, d)
        jac = jac.copy()
        jac[8:16, 3:5] = 0.0
        return projected, jac

    monkeypatch.setattr(cv2, "projectPoints", singular_second)
    covs = center_angle_covariances(valid_angles, cal.camera_matrix, cal.distortion_coefficients, 0.5)
    assert np.all(np.isfinite(covs[0]))
    assert np.all(np.isnan(covs[1]))


def test_detector_and_compat_context_managers() -> None:
    with NapaDetector() as detector:
        assert detector.detect(np.full((64, 64), 255, dtype=np.uint8)) == []
    with pytest.raises(RuntimeError, match="close"):
        detector.detect(np.full((64, 64), 255, dtype=np.uint8))
    with CompatDetector("tag36h11") as compat:
        assert compat.detect(np.full((64, 64), 255, dtype=np.uint8)) == []
    with pytest.raises(RuntimeError, match="close"):
        compat.detect(np.full((64, 64), 255, dtype=np.uint8))


def test_missing_mandatory_symbol_raises_native_library_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyLib:
        pass

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: EmptyLib())
    with pytest.raises(NativeLibraryError, match="napa_destroy"):
        napa_detector._library.__wrapped__()


def test_napa_tag_rejects_huge_range_immediately(tmp_path, capsys) -> None:
    status = tag_main(["0-999999999", "--output", str(tmp_path)])
    assert status == 2
    assert "0..586" in capsys.readouterr().err
    status = tag_main(["999", "--output", str(tmp_path)])
    assert status == 2
    err = capsys.readouterr().err
    assert "got 999" in err and "999-999" not in err
    status = tag_main([*(["0-500"] * 20), "999", "--output", str(tmp_path)])
    assert status == 2
    assert "got 999" in capsys.readouterr().err


def test_border_bias_cells_rejects_degenerate_zero_side_quad() -> None:
    with NapaDetector() as detector:
        image = np.full((64, 64), 200, dtype=np.uint8)
        corners = (ctypes.c_double * 8)(10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0)
        bias = ctypes.c_double(42.0)
        edge = ctypes.c_double(42.0)
        status = detector._library.napa_border_bias_cells(
            detector._handle,
            image.ctypes.data,
            64,
            64,
            64,
            ctypes.byref(detector._params),
            corners,
            ctypes.byref(bias),
            ctypes.byref(edge),
        )
        assert status == 1
        assert bias.value == 42.0 and edge.value == 42.0


def _lattice_81_frame() -> np.ndarray:
    frame = np.full((300, 300), 255, dtype=np.uint8)
    pitch = 24
    for r in range(9):
        for c in range(9):
            tag = tag_image(r * 9 + c, cell_px=2, quiet_zone_cells=0)
            y0, x0 = 40 + r * pitch, 40 + c * pitch
            frame[y0 : y0 + tag.shape[0], x0 : x0 + tag.shape[1]] = tag
    frame[40 + 8 * pitch + 14 : 40 + 8 * pitch + 20, 40 + 8 * pitch + 14 : 40 + 8 * pitch + 22] = 0
    return frame


def test_lattice_recover_runs_with_large_max_out() -> None:
    frame = _lattice_81_frame()
    with NapaDetector(min_tag_px=16, split_touching=False, max_detections=128) as no_lattice:
        assert {t.tag_id for t in no_lattice.detect(frame)} == set(range(80))
    with NapaDetector(min_tag_px=12, split_touching=False, max_detections=500_000) as detector:
        found = detector.detect(frame)
        assert {t.tag_id for t in found} == set(range(81))


def test_lattice_recover_allocation_is_bounded_for_large_max_out(tmp_path: Path) -> None:
    compiler = shutil.which("cc")
    core_c = Path(__file__).resolve().parents[1] / "src/napa_vision/_native/napa_core.c"
    if compiler is None or not core_c.is_file():
        pytest.skip("native C allocation probe requires cc and a source checkout")
    frame = _lattice_81_frame()
    raw_path = tmp_path / "lattice81.raw"
    frame.tofile(raw_path)
    probe_c = tmp_path / "lattice_alloc_probe.c"
    probe_bin = tmp_path / "lattice_alloc_probe"
    probe_c.write_text(
        f"""
#include <stdio.h>
#include <stdlib.h>
static int cap_active = 0;
static size_t max_seen = 0;
static void *capped_malloc(size_t n) {{
    if (cap_active && n > max_seen) max_seen = n;
    if (cap_active && n > (4u << 20)) return NULL;
    return malloc(n);
}}
static void *capped_realloc(void *p, size_t n) {{
    if (cap_active && n > max_seen) max_seen = n;
    if (cap_active && n > (4u << 20)) return NULL;
    return realloc(p, n);
}}
#define malloc capped_malloc
#define realloc capped_realloc
#include "{core_c.as_posix()}"
#undef malloc
#undef realloc
int main(void) {{
    uint8_t img[300 * 300];
    FILE *f = fopen("{raw_path.as_posix()}", "rb");
    if (!f || fread(img, 1, sizeof img, f) != sizeof img) return 2;
    fclose(f);
    napa_detector *det = napa_create();
    if (!det) return 3;
    napa_params p = {{12, 3, 20, 22, 25, 0}};
    napa_detection *out = (napa_detection *)calloc(500000, sizeof *out);
    if (!out) return 4;
    cap_active = 1;
    int n = napa_detect(det, img, 300, 300, 300, &p, out, 500000);
    cap_active = 0;
    free(out);
    napa_destroy(det);
    return (n == 81 && max_seen < (4u << 20)) ? 0 : 5;
}}
""",
        encoding="utf-8",
    )
    cmd = [compiler, "-std=c99", "-O2", str(probe_c), "-lm", "-o", str(probe_bin)]
    if os.name != "nt":
        cmd.insert(-2, "-pthread")
    subprocess.run(cmd, check=True)
    subprocess.run([str(probe_bin)], check=True)


def test_atomic_calibration_write_preserves_symlink_permissions_and_cleans_temp(tmp_path: Path, monkeypatch) -> None:
    cal = _calibration()
    stereo = StereoCalibration(
        left=cal,
        right=cal,
        rig_to_left=np.eye(4),
        rig_to_right=transform_matrix([0.0, -0.1, 0.0], [0.0, 0.0, 0.0]),
        provenance=ArtifactProvenance(ProvenanceKind.EXAMPLE, "stereo test"),
    )
    for saver, obj, name in (
        (save_calibration_data, cal, "mono.json"),
        (save_stereo_calibration, stereo, "stereo.json"),
    ):
        real_target = tmp_path / f"real_{name}"
        real_target.write_text("{}", encoding="utf-8")
        if os.name != "nt":
            os.chmod(real_target, 0o644)
            link_path = tmp_path / f"link_{name}"
            link_path.symlink_to(real_target)
            saver(link_path, obj)
            assert link_path.is_symlink()
            assert link_path.resolve() == real_target.resolve()
            assert stat.S_IMODE(real_target.stat().st_mode) == 0o644
        else:
            saver(real_target, obj)
        assert json.loads(real_target.read_text(encoding="utf-8"))["provenance"]["source"]

    if os.name != "nt":
        # Overwriting a 0600 file must never create a broader temp file.
        secret_cal = tmp_path / "secret.json"
        secret_cal.write_text("{}", encoding="utf-8")
        os.chmod(secret_cal, 0o600)
        observed_modes: list[int] = []
        orig_open = os.open

        def spy_open(path, flags, mode=0o777, *args, **kwargs):
            if ".napa-" in str(path):
                observed_modes.append(mode)
            return orig_open(path, flags, mode, *args, **kwargs)

        monkeypatch.setattr(os, "open", spy_open)
        save_calibration_data(secret_cal, cal)
        monkeypatch.undo()
        assert observed_modes == [0o600]
        assert stat.S_IMODE(secret_cal.stat().st_mode) == 0o600

        # Non-regular destinations (FIFO), symlink loops, and read-only files must fail with CalibrationError.
        fifo = tmp_path / "pipe.json"
        os.mkfifo(fifo)
        with pytest.raises(CalibrationError):
            save_calibration_data(fifo, cal)
        assert stat.S_ISFIFO(os.lstat(fifo).st_mode)

        loop_link = tmp_path / "loop.json"
        loop_link.symlink_to(loop_link)
        with pytest.raises(CalibrationError):
            save_calibration_data(loop_link, cal)
        assert loop_link.is_symlink()

        # Dangling symlink traversing a nonexistent directory must not collapse ".." onto an existing file.
        unrelated = tmp_path / "unrelated.json"
        unrelated.write_text("KEEP", encoding="utf-8")
        tricky_link = tmp_path / "tricky.json"
        tricky_link.symlink_to("missing/../unrelated.json")
        with pytest.raises(CalibrationError):
            save_calibration_data(tricky_link, cal)
        assert unrelated.read_text(encoding="utf-8") == "KEEP"

        # A live-looking path through a regular file must follow the kernel, not lexical "..".
        present = tmp_path / "present.json"
        present.write_text("{}", encoding="utf-8")
        through_file = tmp_path / "through_file.json"
        through_file.symlink_to("present.json/../unrelated.json")
        with pytest.raises(CalibrationError):
            save_calibration_data(through_file, cal)
        assert unrelated.read_text(encoding="utf-8") == "KEEP"

        for suffix in ("/", "/."):
            slash_link = tmp_path / f"slash{len(suffix)}.json"
            slash_link.symlink_to(f"missing_dir{suffix}")
            with pytest.raises(CalibrationError):
                save_calibration_data(slash_link, cal)
            assert not (tmp_path / "missing_dir").exists()

        dangling = tmp_path / "dangling.json"
        dangling.symlink_to("created.json")
        save_calibration_data(dangling, cal)
        assert dangling.is_symlink()
        assert json.loads((tmp_path / "created.json").read_text(encoding="utf-8"))["provenance"]["source"]

        readonly = tmp_path / "readonly.json"
        readonly.write_text("{}", encoding="utf-8")
        os.chmod(readonly, 0o444)
        try:
            if os.geteuid() != 0:
                with pytest.raises(CalibrationError):
                    save_calibration_data(readonly, cal)
        finally:
            os.chmod(readonly, 0o644)

    # Non-OSError serialization failure (NaN) removes temporary file.
    bad_target = tmp_path / "nan.json"
    with pytest.raises(ValueError):
        _write_json_atomic(bad_target, {"x": float("nan")}, "calibration")
    assert list(tmp_path.glob(".napa-*.tmp")) == []

    # Long valid filenames (240 bytes) must not fail with ENAMETOOLONG.
    if os.name != "nt":
        long_path = tmp_path / ("a" * 235 + ".json")
        save_calibration_data(long_path, cal)
        assert long_path.is_file()

    # Unwritable parent (file where directory expected) raises CalibrationError.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(CalibrationError):
        save_calibration_data(blocker / "cal.json", cal)


def test_camera_pose_solver_rejects_negative_depth_and_overflow_single_tag_pose() -> None:
    cal = _calibration()
    layout = {1: transform_matrix([2.0, 0.0, 1.0], [0.0, 0.0, math.pi])}
    obs = FiducialImageObservation(1, np.array([[290.0, 270.0], [350.0, 270.0], [350.0, 210.0], [290.0, 210.0]]))
    solver = CameraPoseSolver()

    for bad_rvec, bad_tvec in (
        (np.zeros(3), np.array([0.0, 0.0, -1.5])),
        (np.array([1e200, 0.0, 0.0]), np.array([0.0, 0.0, 1.5])),
        (np.array([10**400, 0, 0], dtype=object), np.array([0.0, 0.0, 1.5])),
        (np.array([math.pi / 3.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.02])),
    ):
        bad_single = SingleTagPoseObservation(
            tag_id=1,
            pose_0_rvec=bad_rvec,
            pose_0_tvec=bad_tvec,
            error_0=0.1,
            pose_1_rvec=np.zeros(3),
            pose_1_tvec=np.array([0.0, 0.0, 1.5]),
            error_1=0.2,
            distance=1.5,
        )
        assert solver.solve([obs], [bad_single], cal, 0.1651, layout) is None
        assert solver.last_diagnostics is not None and solver.last_diagnostics.rejection_reason

    for kwargs in (
        {"error_0": 10**400},
        {"error_1": 10**400},
        {"distance": 10**400},
    ):
        bad_metric = SingleTagPoseObservation(
            tag_id=1,
            pose_0_rvec=np.zeros(3),
            pose_0_tvec=np.array([0.0, 0.0, 1.5]),
            error_0=kwargs.get("error_0", 0.1),
            pose_1_rvec=np.zeros(3),
            pose_1_tvec=np.array([0.0, 0.0, 1.5]),
            error_1=kwargs.get("error_1", 0.2),
            distance=kwargs.get("distance", 1.5),
        )
        assert solver.solve([obs], [bad_metric], cal, 0.1651, layout) is None
        assert solver.last_diagnostics is not None and solver.last_diagnostics.rejection_reason


def test_partial_work_budget_library_does_not_leak_attribute_error(monkeypatch) -> None:
    real_lib = napa_detector._library()

    class PartialBudgetLib:
        def __getattr__(self, name: str):
            if name == "napa_work_budget_cut":
                raise AttributeError(name)
            return getattr(real_lib, name)

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: PartialBudgetLib())
    napa_detector._library.cache_clear()
    try:
        lib = napa_detector._library()
        assert hasattr(lib, "napa_set_work_budget")
        assert not hasattr(lib, "napa_work_budget_cut")
        with pytest.raises(NativeLibraryError, match="work_budget"):
            NapaDetector(work_budget=128)
    finally:
        napa_detector._library.cache_clear()


def test_single_tag_solution_accepts_numpy_integral_indices() -> None:
    cal = _calibration()
    obs = FiducialImageObservation(1, np.array([[400.0, 200.0], [460.0, 200.0], [460.0, 260.0], [400.0, 260.0]]))
    single = SingleTagPoseSolver().solve(obs, cal, 0.1651)
    assert single is not None
    idx = np.argmin([single.error_0, single.error_1])
    assert isinstance(idx, np.integer)
    np.testing.assert_array_equal(single.camera_to_tag(idx).transform, single.camera_to_tag(int(idx)).transform)
    np.testing.assert_array_equal(single.camera_to_tag(np.int64(1)).transform, single.camera_to_tag(1).transform)
    with pytest.raises(ValueError, match="solution must be 0 or 1"):
        single.camera_to_tag(True)
    with pytest.raises(ValueError, match="solution must be 0 or 1"):
        single.camera_to_tag(0.0)


def test_compat_detector_rejects_reentry_after_close() -> None:
    detector = CompatDetector(families="tag36h11")
    detector.close()
    with pytest.raises(RuntimeError, match="closed|close"):
        with detector:
            pass
    with pytest.raises(RuntimeError, match="closed|close"):
        detector.detect(np.zeros((4, 4, 3), dtype=np.uint8))


def test_estimate_pose_example_marks_covariance_less_tags_unsolved(tmp_path: Path) -> None:
    cal = CameraCalibration(
        camera_matrix=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
        distortion_coefficients=np.zeros(5),
        image_size=(640, 480),
        rms_reprojection_error_px=0.2,
        views_used=20,
        provenance=ArtifactProvenance(ProvenanceKind.MEASURED, "measured bench"),
    )
    cal_path = tmp_path / "cal.json"
    save_calibration_data(cal_path, cal)
    tag = tag_image(7, cell_px=4)
    side = tag.shape[0]
    frame = np.full((480, 640), 255, dtype=np.uint8)
    y0, x0 = 240 - side // 2, 320 - side // 2
    frame[y0 : y0 + side, x0 : x0 + side] = tag
    img_path = tmp_path / "tag7.png"
    assert cv2.imwrite(str(img_path), frame)
    script = Path(__file__).resolve().parents[1] / "examples" / "python" / "estimate_pose.py"
    result = subprocess.run(
        [sys.executable, str(script), str(img_path), "--calibration", str(cal_path), "--tag-size-m", "0.00001"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout)
    assert payload["poses"] == []
    assert payload["unsolved_tag_ids"] == [7]
