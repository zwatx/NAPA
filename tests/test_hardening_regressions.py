"""Regression tests for pre-1.0.0 C core, Python API, and CLI hardening."""

from __future__ import annotations

import ctypes
import json
import math
import os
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


def test_tag_homography_rejects_three_collinear_corners() -> None:
    collinear = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="quadrilateral"):
        tag_homography(collinear)


def test_camera_pose_solver_rejects_duplicate_single_tag_ids() -> None:
    cal = _calibration()
    layout = {1: transform_matrix([2.0, 0.0, 1.0], [0.0, 0.0, math.pi])}
    obs_a = FiducialImageObservation(1, np.array([[100.0, 100.0], [160.0, 100.0], [160.0, 160.0], [100.0, 160.0]]))
    obs_b = FiducialImageObservation(1, np.array([[400.0, 200.0], [460.0, 200.0], [460.0, 260.0], [400.0, 260.0]]))
    single = SingleTagPoseSolver().solve(obs_b, cal, 0.1651)
    assert single is not None
    solver = CameraPoseSolver()
    assert solver.solve([obs_a, obs_b], [single], cal, 0.1651, layout) is None
    assert solver.last_diagnostics is not None
    assert "duplicate" in (solver.last_diagnostics.rejection_reason or "")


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


def test_lattice_recover_runs_with_large_max_out_without_oversized_allocation() -> None:
    # 2x2 grid of 16 px tags at 24 px pitch (normalized gap 1.5 < 1.8) with a corner blob
    # merging tag 3 so ordinary detection finds {0, 1, 2} and lattice recovery must run for 3.
    frame = np.full((240, 320), 255, dtype=np.uint8)
    pitch = 24
    for r in range(2):
        for c in range(2):
            tag = tag_image(r * 2 + c, cell_px=2, quiet_zone_cells=0)
            y0, x0 = 40 + r * pitch, 40 + c * pitch
            frame[y0 : y0 + tag.shape[0], x0 : x0 + tag.shape[1]] = tag
    frame[40 + pitch + 14 : 40 + pitch + 20, 40 + pitch + 14 : 40 + pitch + 22] = 0
    with NapaDetector(min_tag_px=16, split_touching=False) as no_lattice:
        assert {t.tag_id for t in no_lattice.detect(frame)} == {0, 1, 2}
    with NapaDetector(min_tag_px=12, split_touching=False, max_detections=500_000) as detector:
        found = detector.detect(frame)
        assert {t.tag_id for t in found} == {0, 1, 2, 3}


def test_atomic_calibration_write_preserves_symlink_permissions_and_cleans_temp(tmp_path: Path) -> None:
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

    # Non-OSError serialization failure (NaN) removes temporary file.
    bad_target = tmp_path / "nan.json"
    with pytest.raises(ValueError):
        _write_json_atomic(bad_target, {"x": float("nan")}, "calibration")
    assert list(tmp_path.glob(".nan.json.*.tmp")) == []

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

    neg_depth = SingleTagPoseObservation(
        tag_id=1,
        pose_0_rvec=np.zeros(3),
        pose_0_tvec=np.array([0.0, 0.0, -1.5]),
        error_0=0.1,
        pose_1_rvec=np.zeros(3),
        pose_1_tvec=np.array([0.0, 0.0, 1.5]),
        error_1=0.2,
        distance=1.5,
    )
    assert solver.solve([obs], [neg_depth], cal, 0.1651, layout) is None
    assert solver.last_diagnostics is not None and solver.last_diagnostics.rejection_reason

    huge_rvec = SingleTagPoseObservation(
        tag_id=1,
        pose_0_rvec=np.array([1e200, 0.0, 0.0]),
        pose_0_tvec=np.array([0.0, 0.0, 1.5]),
        error_0=0.1,
        pose_1_rvec=np.zeros(3),
        pose_1_tvec=np.array([0.0, 0.0, 1.5]),
        error_1=0.2,
        distance=1.5,
    )
    assert solver.solve([obs], [huge_rvec], cal, 0.1651, layout) is None
    assert solver.last_diagnostics is not None and solver.last_diagnostics.rejection_reason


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
