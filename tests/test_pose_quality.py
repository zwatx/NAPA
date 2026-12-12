from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import example_profile, project_field_tag

from napa_vision.geometry import (
    transform_matrix,
)
from napa_vision.solvers import CameraPoseSolver
from napa_vision.types import CameraPoseBounds, FiducialImageObservation


def _scene() -> tuple[object, np.ndarray, dict[int, np.ndarray], list[FiducialImageObservation]]:
    profile = example_profile()
    expected = transform_matrix([0.4, 1.0, 1.0], [0.0, 0.0, 0.0])
    layout = {
        1: transform_matrix([3.0, 0.25, 0.7], [0.0, 0.0, math.pi]),
        2: transform_matrix([3.0, 1.00, 1.4], [0.0, 0.0, math.pi]),
        3: transform_matrix([3.0, 1.75, 0.8], [0.0, 0.0, math.pi]),
        4: transform_matrix([3.0, 1.65, 1.5], [0.0, 0.0, math.pi]),
    }
    observations = [
        FiducialImageObservation(
            tag_id,
            project_field_tag(
                expected,
                field_to_tag,
                profile.tag_size_m,
                profile.camera.calibration_matrix,
                profile.camera.distortion_coefficients,
            ),
        )
        for tag_id, field_to_tag in layout.items()
    ]
    return profile, expected, layout, observations


def test_multi_tag_solver_rejects_corrupted_tag_and_recovers_pose() -> None:
    profile, expected, layout, observations = _scene()
    observations[-1].corners = observations[-1].corners + np.array([260.0, -180.0])
    bounds = CameraPoseBounds(
        field_length_m=16.54,
        field_width_m=8.21,
        field_margin_m=0.25,
        min_camera_height_m=0.2,
        max_camera_height_m=2.0,
    )
    solver = CameraPoseSolver(
        max_reprojection_error_px=2.0,
        max_tag_reprojection_error_px=3.0,
        bounds=bounds,
    )

    result = solver.solve(observations, [], profile.camera, profile.tag_size_m, layout)

    assert result is not None
    assert result.field_to_camera_1 is None
    assert result.tag_ids == [1, 2, 3]
    assert result.field_to_camera_0[:3, 3] == pytest.approx(expected[:3, 3], abs=0.02)
    assert result.error_0 < 0.1
    assert result.diagnostics is solver.last_diagnostics
    assert result.diagnostics is not None
    assert result.diagnostics.used_ransac
    assert 4 in result.diagnostics.rejected_tag_reasons
    assert result.diagnostics.per_tag_rms_reprojection_error_px[4] > 100.0


def test_multi_tag_solver_drops_a_misread_tag_whose_layout_is_behind_the_camera() -> None:
    profile, expected, layout, observations = _scene()
    # A misread ID: its corners sit in the image, but its layout pose is behind the camera.
    layout[9] = transform_matrix([-2.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    observations[-1] = FiducialImageObservation(9, observations[-1].corners + np.array([40.0, -30.0]))
    solver = CameraPoseSolver(max_reprojection_error_px=2.0, max_tag_reprojection_error_px=3.0)

    result = solver.solve(observations, [], profile.camera, profile.tag_size_m, layout)

    assert result is not None, solver.last_diagnostics.rejection_reason
    assert result.tag_ids == [1, 2, 3]
    assert result.field_to_camera_0[:3, 3] == pytest.approx(expected[:3, 3], abs=0.02)
    assert solver.last_diagnostics.rejected_tag_reasons[9] == "corners lie behind the camera"
    assert math.isinf(solver.last_diagnostics.per_tag_rms_reprojection_error_px[9])


def test_multi_tag_solver_names_a_tag_behind_the_camera_when_it_may_not_drop_it() -> None:
    profile, _, layout, observations = _scene()
    layout[9] = transform_matrix([-2.0, 1.0, 1.0], [0.0, 0.0, 0.0])
    observations[-1] = FiducialImageObservation(9, observations[-1].corners + np.array([40.0, -30.0]))
    solver = CameraPoseSolver(
        max_reprojection_error_px=2.0, max_tag_reprojection_error_px=3.0, max_outlier_iterations=0
    )

    assert solver.solve(observations, [], profile.camera, profile.tag_size_m, layout) is None
    assert solver.last_diagnostics.rejection_reason == "tag 9 has corners behind the camera"


def test_multi_tag_solver_reports_bounds_rejection() -> None:
    profile, _, layout, observations = _scene()
    solver = CameraPoseSolver(
        max_reprojection_error_px=2.0,
        bounds=CameraPoseBounds(max_camera_height_m=0.5),
    )

    result = solver.solve(observations[:3], [], profile.camera, profile.tag_size_m, layout)

    assert result is None
    assert solver.last_diagnostics.accepted_tag_ids == []
    assert solver.last_diagnostics.rejection_reason is not None
    assert "camera height" in solver.last_diagnostics.rejection_reason


def test_multi_tag_solver_explains_failure_when_two_tags_disagree() -> None:
    profile, _, layout, observations = _scene()
    observations[1].corners = observations[1].corners + np.array([180.0, 90.0])
    solver = CameraPoseSolver(max_reprojection_error_px=1.0, max_tag_reprojection_error_px=2.0)

    result = solver.solve(observations[:2], [], profile.camera, profile.tag_size_m, layout)

    assert result is None
    assert solver.last_diagnostics.rejection_reason is not None
    assert "reprojection error" in solver.last_diagnostics.rejection_reason
    assert solver.last_diagnostics.overall_rms_reprojection_error_px is not None


def test_two_tag_solver_does_not_repeat_identical_generic_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    profile, _, layout, observations = _scene()
    solver = CameraPoseSolver(max_reprojection_error_px=2.0)
    original = solver._generic_candidate
    calls = 0

    def counted_candidate(*args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray] | None:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(solver, "_generic_candidate", counted_candidate)

    result = solver.solve(observations[:2], [], profile.camera, profile.tag_size_m, layout)

    assert result is not None
    assert calls == 1


def test_clean_multi_tag_solver_skips_ransac(monkeypatch: pytest.MonkeyPatch) -> None:
    profile, _, layout, observations = _scene()
    solver = CameraPoseSolver(max_reprojection_error_px=2.0, max_tag_reprojection_error_px=3.0)

    def unexpected_ransac(*_args: object, **_kwargs: object) -> None:
        pytest.fail("clean generic pose should not invoke RANSAC")

    monkeypatch.setattr(solver, "_ransac_candidate", unexpected_ransac)

    result = solver.solve(observations, [], profile.camera, profile.tag_size_m, layout)

    assert result is not None
    assert not solver.last_diagnostics.used_ransac


def test_field_corner_cache_refreshes_after_layout_mutation() -> None:
    profile, _, layout, observations = _scene()
    solver = CameraPoseSolver()
    original_points, _ = solver._multi_points(observations[:2], profile.tag_size_m, layout)

    layout[1][1, 3] += 0.25
    updated_points, _ = solver._multi_points(observations[:2], profile.tag_size_m, layout)

    assert not np.array_equal(updated_points[:4], original_points[:4])
    assert np.array_equal(updated_points[4:], original_points[4:])


@pytest.mark.parametrize("corners", [np.full((4, 2), np.nan), np.zeros((3, 2))], ids=["nonfinite", "wrong-shape"])
def test_camera_pose_diagnoses_invalid_unique_tag_corners(corners):
    profile, expected, layout, observations = _scene()
    invalid_id = observations[-1].tag_id
    observations[-1].corners = corners
    solver = CameraPoseSolver()
    result = solver.solve(observations, [], profile.camera, profile.tag_size_m, layout)
    assert result is not None
    assert invalid_id not in result.tag_ids
    assert result.field_to_camera_0 == pytest.approx(expected, abs=1e-6)
    assert solver.last_diagnostics.rejected_tag_reasons[invalid_id] == "corners must be a finite 4x2 array"
