"""Regression tests for pre-1.0.0 C core, Python API, and CLI hardening."""

from __future__ import annotations

import ctypes
import math
import subprocess
import sys

import cv2
import numpy as np
import pytest

from napa_vision import (
    ArtifactProvenance,
    CalibrationError,
    CameraCalibration,
    CameraPoseSolver,
    CheckerboardSpec,
    FiducialImageObservation,
    NapaDetector,
    NativeLibraryError,
    ProvenanceKind,
    RollingShutter,
    SingleTagPoseObservation,
    SingleTagPoseSolver,
    TagAngleSolver,
    VisionProcessor,
    napa_detector,
)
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


def test_checkerboard_spec_requires_at_least_3x3() -> None:
    with pytest.raises(CalibrationError, match="3x3"):
        CheckerboardSpec(2, 5, 0.025)
    with pytest.raises(CalibrationError, match="3x3"):
        CheckerboardSpec(5, 2, 0.025)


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


def test_camera_gamma_crop_has_no_cross_frame_stale_pixels() -> None:
    tag = tag_image(7, cell_px=8)
    side = tag.shape[0]
    frame1 = np.full((320, 320), 255, dtype=np.uint8)
    frame1[30 : 30 + side, 30 : 30 + side] = tag
    frame2 = np.full((320, 320), 255, dtype=np.uint8)
    frame2[180 : 180 + side, 180 : 180 + side] = tag
    with NapaDetector(camera_gamma=2.2) as reused, NapaDetector(camera_gamma=2.2) as fresh:
        assert [t.tag_id for t in reused.detect(frame1)] == [7]
        found_reused = reused.detect(frame2)
        found_fresh = fresh.detect(frame2)
        assert [t.tag_id for t in found_reused] == [7]
        np.testing.assert_array_equal(found_reused[0].corners, found_fresh[0].corners)


def test_fisheye_horizontal_ray_near_180_degrees_stays_finite() -> None:
    # Fisheye lens where horizontal edge approaches theta ~ pi/2 (z[0] -> 1).
    camera_matrix = np.array([[220.0, 0.0, 320.0], [0.0, 220.0, 240.0], [0.0, 0.0, 1.0]])
    distortion = np.array([0.0, 0.0, 0.0, 0.0])
    tag = tag_image(3, cell_px=6)
    side = tag.shape[0]
    frame = np.full((480, 640), 255, dtype=np.uint8)
    frame[210 : 210 + side, 640 - side - 8 : 640 - 8] = tag
    with NapaDetector(camera=(camera_matrix, distortion, "fisheye")) as detector:
        found = detector.detect(frame)
        assert [t.tag_id for t in found] == [3]
        assert np.all(np.isfinite(found[0].corners))


def test_lattice_recover_handles_large_max_out_without_oversized_allocation() -> None:
    # A small 2x2 grid of tiny tags triggers lattice recovery; max_out=500_000 must not allocate ~94 MB eagerly.
    frame = np.full((240, 320), 255, dtype=np.uint8)
    pitch = 30
    for r in range(2):
        for c in range(2):
            tag = tag_image(r * 2 + c, cell_px=2, quiet_zone_cells=0)
            y0, x0 = 40 + r * pitch, 40 + c * pitch
            frame[y0 : y0 + tag.shape[0], x0 : x0 + tag.shape[1]] = tag
    with NapaDetector(min_tag_px=12, split_touching=True, max_detections=500_000) as detector:
        found = detector.detect(frame)
        assert {t.tag_id for t in found} == {0, 1, 2, 3}
