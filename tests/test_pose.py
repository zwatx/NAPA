"""Pose solvers and coordinate conventions, on exact synthetic projections and real detections."""

from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import example_profile, project_field_tag

from napa_vision import (
    CameraPoseSolver,
    NapaDetector,
    SingleTagPoseObservation,
    SingleTagPoseSolver,
    TagAngleSolver,
    _pose_core,
    geometry,
    solvers,
)
from napa_vision.calibration import undistorted_corner_angles
from napa_vision.geometry import (
    opencv_translation_to_wpilib,
    tag_object_points,
    transform_matrix,
    transform_points,
    wpilib_points_to_opencv,
)
from napa_vision.types import CameraPoseBounds, FiducialImageObservation
from tests._helpers import example_calibration


def test_rejected_two_tag_pose_does_not_require_opencv(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = example_profile()
    observations = [FiducialImageObservation(tag_id, np.zeros((4, 2))) for tag_id in (1, 2)]
    layout = {1: np.eye(4), 2: np.eye(4)}

    def no_opencv():
        pytest.fail("RANSAC cannot run with two tags")

    monkeypatch.setattr(solvers, "_import_cv2", no_opencv)
    solver = CameraPoseSolver()
    assert solver.solve(observations, [], profile.camera, profile.tag_size_m, layout) is None
    assert solver.last_diagnostics.rejection_reason == "could not solve a physically valid multi-tag pose"


@pytest.mark.parametrize("shape", [(1, 1, 4), (1, 2, 2)])
def test_pose_camera_accepts_a_row_of_multichannel_distortion_coefficients(shape: tuple[int, ...]) -> None:
    profile = example_profile()
    matrix = profile.camera.calibration_matrix
    distortion = np.array([-0.15, 0.03, 0.002, -0.003])
    points = tag_object_points(profile.tag_size_m)
    corners, _ = cv2.projectPoints(points, np.array([0.2, 0.3, 0.4]), np.array([0.1, 0.1, 2.0]), matrix, distortion)
    observation = FiducialImageObservation(7, corners.reshape(4, 2))
    camera = SimpleNamespace(calibration_matrix=matrix, distortion_coefficients=distortion)
    solver = SingleTagPoseSolver()
    flat = solver.solve(observation, camera, profile.tag_size_m)
    camera.distortion_coefficients = distortion.reshape(shape)
    channels = solver.solve(observation, camera, profile.tag_size_m)
    assert flat is not None and channels is not None
    np.testing.assert_array_equal(channels.pose_0_tvec, flat.pose_0_tvec)
    np.testing.assert_array_equal(channels.covariance_0, flat.covariance_0)


@pytest.mark.parametrize("count", [0, 1, 4, 64])
def test_transform_points_matches_homogeneous_coordinates(count: int) -> None:
    rng = np.random.default_rng(12)
    points = rng.normal(size=(count, 6)).astype(np.float32)[:, ::2]
    transform = transform_matrix([1.2, -3.0, 2.1], [0.1, -0.6, 1.3])
    before = points.copy()
    homogeneous = np.column_stack((points, np.ones(count)))

    transformed = transform_points(transform, points)

    np.testing.assert_allclose(transformed, (transform @ homogeneous.T).T[:, :3], rtol=1e-14, atol=1e-14)
    assert transformed.shape == (count, 3)
    assert transformed.dtype == np.float64
    np.testing.assert_array_equal(points, before)
    assert not np.shares_memory(transformed, points)
    assert not np.shares_memory(transformed, transform)


@pytest.mark.parametrize(
    "constant",
    [geometry.WPILIB_TO_OPENCV_ROTATION, geometry.OPENCV_TO_WPILIB_ROTATION, geometry.OPENCV_TO_WPILIB_BASIS],
)
def test_basis_constants_are_read_only(constant: np.ndarray) -> None:
    with pytest.raises(ValueError, match="read-only"):
        constant[0, 0] = 1.0


def test_single_tag_pose_returns_ippe_solutions_and_distance() -> None:
    profile = example_profile()
    rvec = np.array([[0.2], [-0.3], [0.4]])
    tvec = np.array([[0.3], [-0.2], [2.0]])
    corners, _ = cv2.projectPoints(
        tag_object_points(profile.tag_size_m),
        rvec,
        tvec,
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners.reshape(4, 2))
    result = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert result is not None
    assert result.pose_1_tvec is not None
    # Exact projections: the best candidate is the true pose to rounding (measured ~1e-14).
    np.testing.assert_allclose(result.pose_0_tvec, tvec, atol=1e-9)
    np.testing.assert_allclose(cv2.Rodrigues(result.pose_0_rvec)[0], cv2.Rodrigues(rvec)[0], atol=1e-9)
    assert result.error_0 < 1e-9
    assert result.distance == pytest.approx(float(np.linalg.norm(tvec)), abs=1e-9)


def test_single_tag_pose_rejects_nonsensical_corners() -> None:
    profile = example_profile()
    corners = np.array([[0.0, 0.0], [1200.0, 20.0], [30.0, 700.0], [1100.0, 650.0]])
    observation = FiducialImageObservation(1, corners)
    assert (
        SingleTagPoseSolver(max_reprojection_error_px=2.0).solve(observation, profile.camera, profile.tag_size_m)
        is None
    )


def _distorted_camera() -> SimpleNamespace:
    return SimpleNamespace(
        calibration_matrix=example_profile().camera.calibration_matrix,
        distortion_coefficients=np.array([-0.2, 0.05, 0.001, -0.001, 0.0]),
    )


def test_tag_angle_solver_uses_normalized_coordinates_and_wpilib_translation() -> None:
    profile = example_profile()
    camera = _distorted_camera()
    object_points = tag_object_points(profile.tag_size_m)
    tvec = np.array([[0.6], [0.3], [1.5]])
    corners, _ = cv2.projectPoints(
        object_points, np.zeros((3, 1)), tvec, camera.calibration_matrix, camera.distortion_coefficients
    )
    observation = FiducialImageObservation(1, corners.reshape(4, 2))
    single = SingleTagPoseSolver().solve(observation, camera, profile.tag_size_m)
    assert single is not None
    angles = TagAngleSolver().solve(observation, camera, single)

    # Angles of the corners in OpenCV camera axes, so +ty points down. Five undistortion iterations leave ~1e-7 rad.
    camera_points = object_points + tvec.reshape(3)
    expected = np.arctan(camera_points[:, :2] / camera_points[:, 2:])
    np.testing.assert_allclose(angles.corner_angles, expected, atol=1e-6)
    assert angles.center_tx == pytest.approx(float(expected[:, 0].mean()), abs=1e-6)
    assert angles.center_ty == pytest.approx(float(expected[:, 1].mean()), abs=1e-6)
    assert angles.center_ty > 0.0
    # WPILib camera axes: forward, left, up.
    assert angles.camera_to_tag_translation == pytest.approx([1.5, -0.6, -0.3], abs=1e-6)


def test_tag_angle_solver_batches_corner_undistortion(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = example_profile()
    camera = _distorted_camera()
    observations = []
    for tag_id, x in ((1, -0.4), (2, 0.5)):
        corners, _ = cv2.projectPoints(
            tag_object_points(profile.tag_size_m),
            np.zeros((3, 1)),
            np.array([[x], [0.2], [2.0]]),
            camera.calibration_matrix,
            camera.distortion_coefficients,
        )
        observations.append(FiducialImageObservation(tag_id, corners.reshape(4, 2)))
    singles = [SingleTagPoseSolver().solve(observation, camera, profile.tag_size_m) for observation in observations]
    assert all(single is not None for single in singles)
    one_by_one = [
        TagAngleSolver().solve(observation, camera, single)  # type: ignore[arg-type]
        for observation, single in zip(observations, singles, strict=True)
    ]
    calls = 0
    original = _pose_core.tag_angles

    def counted(*args: bytes) -> tuple[np.ndarray, np.ndarray]:
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(_pose_core, "tag_angles", counted)

    results = TagAngleSolver().solve_many(observations, camera, singles)  # type: ignore[arg-type]

    assert [result.tag_id for result in results] == [1, 2]
    assert calls == 1
    for batched, single in zip(results, one_by_one, strict=True):
        np.testing.assert_allclose(batched.corner_angles, single.corner_angles, rtol=0.0, atol=1e-12)


def test_tag_angle_solver_rejects_mismatched_pose_pair() -> None:
    profile = example_profile()
    corners, _ = cv2.projectPoints(
        tag_object_points(profile.tag_size_m),
        np.zeros((3, 1), dtype=np.float64),
        np.array([[0.0], [0.0], [2.0]], dtype=np.float64),
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners.reshape(4, 2))
    single = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert single is not None
    single.tag_id = 2

    with pytest.raises(ValueError, match="paired single_tag_pose tag_id"):
        TagAngleSolver().solve_many([observation], profile.camera, [single])


def test_calibration_angle_helper_removes_lens_distortion() -> None:
    camera = _distorted_camera()
    points = np.array([[0.4, 0.3, 1.0], [-0.5, 0.2, 1.5], [0.1, -0.35, 1.2], [-0.3, -0.25, 0.9]])
    corners, _ = cv2.projectPoints(
        points, np.zeros(3), np.zeros(3), camera.calibration_matrix, camera.distortion_coefficients
    )
    angles = undistorted_corner_angles(corners.reshape(4, 2), camera.calibration_matrix, camera.distortion_coefficients)
    pinhole = undistorted_corner_angles(corners.reshape(4, 2), camera.calibration_matrix, np.zeros(5))

    expected = np.arctan(points[:, :2] / points[:, 2:])
    np.testing.assert_allclose(angles, expected, atol=1e-6)  # five undistortion iterations leave ~1e-7 rad
    assert np.abs(pinhole - expected).max() > 0.01  # the distortion is large enough to matter


def test_coordinate_basis_conversion() -> None:
    point = np.array([1.0, 2.0, 3.0])
    opencv = wpilib_points_to_opencv(point)[0]
    assert opencv == pytest.approx([-2.0, -3.0, 1.0])
    assert opencv_translation_to_wpilib(opencv) == pytest.approx(point)


@pytest.mark.parametrize(
    "axis, angle",
    [
        ([0.3, -0.2, 0.5], 0.6),  # positive trace
        ([1.0, 0.3, -0.2], 2.8),  # near half turns, each about a different dominant axis
        ([0.2, 1.0, 0.4], 2.8),
        ([-0.3, 0.2, 1.0], 2.8),
        ([0.0, 0.0, 1.0], math.pi),
    ],
)
def test_quaternion_reproduces_the_rotation(axis: list[float], angle: float) -> None:
    rotation_vector = np.asarray(axis) / np.linalg.norm(axis) * angle
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rotation_vector)[0]

    w, x, y, z = geometry.rotation_matrix_to_quaternion_wxyz(transform)

    # The unit quaternion's rotation matrix, written out independently of the conversion.
    rebuilt = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    assert math.hypot(w, x, y, z) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(rebuilt, transform[:3, :3], atol=1e-12)


def test_single_known_tag_preserves_two_global_camera_poses() -> None:
    profile = example_profile()
    # An oblique view, so the two planar candidates are different poses.
    expected = transform_matrix([0.2, -0.5, 1.0], [0.05, -0.08, 0.25])
    layout = {1: transform_matrix([2.2, 0.1, 1.1], [0.0, 0.0, math.pi + 0.2])}
    corners = project_field_tag(
        expected,
        layout[1],
        profile.tag_size_m,
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners)
    single = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert single is not None
    result = CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, layout)
    assert result is not None
    assert result.field_to_camera_1 is not None
    np.testing.assert_allclose(result.field_to_camera_0, expected, atol=1e-9)
    relative = result.field_to_camera_0[:3, :3].T @ result.field_to_camera_1[:3, :3]
    assert math.degrees(math.acos((np.trace(relative) - 1.0) / 2.0)) > 5.0  # measured 11.8 degrees


def test_multi_tag_solver_recovers_wpilib_field_to_camera_pose() -> None:
    profile = example_profile()
    expected = transform_matrix([0.1, -0.2, 1.0], [0.04, -0.06, 0.12])
    layout = {
        1: transform_matrix([2.0, -0.5, 1.0], [0.0, 0.0, math.pi]),
        2: transform_matrix([2.0, 0.5, 1.0], [0.0, 0.0, math.pi]),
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
    result = CameraPoseSolver().solve(observations, [], profile.camera, profile.tag_size_m, layout)
    assert result is not None
    assert result.field_to_camera_1 is None
    assert set(result.tag_ids) == {1, 2}
    # Exact projections; the iterative solve stops near 1e-12 m and 1e-10 px.
    np.testing.assert_allclose(result.field_to_camera_0, expected, atol=1e-6)
    assert result.error_0 < 1e-6


def test_official_artwork_orientation_recovers_real_detector_multi_tag_pose() -> None:
    profile = example_profile()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((720, 1280), 255, dtype=np.uint8)
    for tag_id, left in ((1, 783), (2, 423)):
        generated = cv2.aruco.generateImageMarker(dictionary, tag_id, 74, borderBits=1)
        official_orientation = cv2.rotate(generated, cv2.ROTATE_180)
        image[323:397, left : left + 74] = official_orientation

    observations = NapaDetector().detect(image)
    layout = {
        1: transform_matrix([2.0, -0.4, 1.0], [0.0, 0.0, math.pi]),
        2: transform_matrix([2.0, 0.4, 1.0], [0.0, 0.0, math.pi]),
    }
    result = CameraPoseSolver().solve(observations, [], profile.camera, profile.tag_size_m, layout)
    assert result is not None
    assert sorted(result.tag_ids) == [1, 2]
    assert result.field_to_camera_0[:3, 3] == pytest.approx([0.0, 0.0, 1.0], abs=0.005)
    assert result.error_0 < 1.0


def test_single_tag_camera_pose_keeps_both_ippe_candidates_and_suppresses_a_bad_one() -> None:
    profile = example_profile()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    generated = cv2.aruco.generateImageMarker(dictionary, 1, 74, borderBits=1)
    image = np.full((720, 1280), 255, dtype=np.uint8)
    image[323:397, 603:677] = cv2.rotate(generated, cv2.ROTATE_180)
    observation = NapaDetector().detect(image)[0]
    single = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert single is not None and single.pose_1_rvec is not None
    layout = {1: transform_matrix([2.0, 0.0, 1.0], [0.0, 0.0, math.pi])}

    # A fronto-parallel tag is ambiguous: when both candidates fit, both are reported. (Which one
    # fits better is decided by sub-pixel noise here, so the errors are set explicitly.)
    single.error_1 = 0.5
    result = CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, layout)
    assert result is not None and result.field_to_camera_1 is not None
    assert result.field_to_camera_0[:3, 3] == pytest.approx([0.0, 0.0, 1.0], abs=0.02)

    # A poorly fitting mirror candidate only makes the pose less ambiguous; a poorly fitting best
    # candidate suppresses the single-tag camera pose.
    single.error_1 = profile.max_reprojection_error_px + 1.0
    result = CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, layout)
    assert result is not None and result.error_1 == single.error_1
    single.error_0 = profile.max_reprojection_error_px + 0.5
    assert CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, layout) is None
    angle = TagAngleSolver().solve(observation, profile.camera, single)
    assert angle.tag_id == 1


def _single_tag_scene(
    field_to_camera: np.ndarray, field_to_tag: np.ndarray
) -> tuple[object, FiducialImageObservation, object]:
    profile = example_profile()
    corners = project_field_tag(
        field_to_camera,
        field_to_tag,
        profile.tag_size_m,
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners)
    single = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert single is not None and single.error_1 is not None
    return profile, observation, single


def test_single_tag_camera_pose_accepts_a_close_oblique_tag_with_a_poor_mirror() -> None:
    expected = transform_matrix([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    field_to_tag = transform_matrix([0.5, 0.0, 1.0], [0.0, 0.0, math.pi + math.radians(20.0)])
    profile, observation, single = _single_tag_scene(expected, field_to_tag)
    assert single.error_0 < 0.01 and single.error_1 > profile.max_reprojection_error_px

    result = CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, {1: field_to_tag})

    assert result is not None
    assert result.field_to_camera_0[:3, 3] == pytest.approx(expected[:3, 3], abs=1e-6)
    assert result.error_1 == single.error_1
    assert result.ambiguity is not None and result.ambiguity < 0.01


def test_single_tag_camera_pose_ignores_bounds_on_the_mirror_candidate() -> None:
    expected = transform_matrix([14.54, 1.0, 1.0], [0.0, 0.0, 0.0])
    field_to_tag = transform_matrix([16.54, 1.0, 1.0], [0.0, 0.0, math.pi + math.radians(40.0)])
    profile, observation, single = _single_tag_scene(expected, field_to_tag)
    bounds = CameraPoseBounds(field_length_m=16.54, field_width_m=8.21)
    solver = CameraPoseSolver(bounds=bounds)

    result = solver.solve([observation], [single], profile.camera, profile.tag_size_m, {1: field_to_tag})

    assert result is not None, solver.last_diagnostics.rejection_reason
    assert result.field_to_camera_0[:3, 3] == pytest.approx(expected[:3, 3], abs=1e-6)
    assert result.field_to_camera_1 is not None
    assert bounds.rejection_reason(result.field_to_camera_1[:3, 3]) is not None


def test_single_tag_camera_pose_applies_bounds_to_the_best_candidate() -> None:
    expected = transform_matrix([14.54, 1.0, 1.0], [0.0, 0.0, 0.0])
    field_to_tag = transform_matrix([16.54, 1.0, 1.0], [0.0, 0.0, math.pi + math.radians(40.0)])
    profile, observation, single = _single_tag_scene(expected, field_to_tag)
    solver = CameraPoseSolver(bounds=CameraPoseBounds(max_camera_height_m=0.5))

    assert solver.solve([observation], [single], profile.camera, profile.tag_size_m, {1: field_to_tag}) is None
    assert solver.last_diagnostics.rejection_reason is not None
    assert "candidate 0" in solver.last_diagnostics.rejection_reason


def test_single_tag_camera_pose_keeps_its_covariance_when_the_mirror_has_none() -> None:
    # Under this lens the mirror of a very close, steep tag is so far off that its corners no longer constrain it.
    profile = example_profile()
    profile.camera.distortion_coefficients = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])
    expected = transform_matrix([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    field_to_tag = transform_matrix([0.2, 0.0, 1.0], [0.0, 0.0, math.pi + math.radians(80.0)])
    corners = project_field_tag(
        expected,
        field_to_tag,
        profile.tag_size_m,
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners)
    single = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert single is not None and single.error_0 < 0.05 and single.error_1 > 1e6

    result = CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, {1: field_to_tag})

    assert result is not None
    assert result.covariance_1 is None
    assert np.all(np.isfinite(result.field_to_camera(0).covariance))
    with pytest.raises(ValueError):
        result.field_to_camera(1)


def test_single_tag_camera_pose_keeps_its_covariance_when_mirror_jacobian_is_non_finite() -> None:
    from napa_vision.types import SingleTagPoseObservation

    profile = example_profile()
    # Rational denominator 1 + k4 * r^2 vanishes at r = 2, producing a non-finite mirror Jacobian.
    profile.camera.distortion_coefficients = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.25, 0.0, 0.0])
    expected = transform_matrix([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    field_to_tag = transform_matrix([1.0, 0.0, 1.0], [0.0, 0.0, math.pi + math.radians(20.0)])
    corners = project_field_tag(
        expected,
        field_to_tag,
        profile.tag_size_m,
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners)
    base = SingleTagPoseSolver().solve(observation, profile.camera, profile.tag_size_m)
    assert base is not None
    half = profile.tag_size_m / 2.0
    single = SingleTagPoseObservation(
        tag_id=1,
        pose_0_rvec=base.pose_0_rvec,
        pose_0_tvec=base.pose_0_tvec,
        error_0=base.error_0,
        pose_1_rvec=np.zeros((3, 1)),
        pose_1_tvec=np.array([[2.0 - half], [half], [1.0]]),
        error_1=1e8,
        distance=base.distance,
    )

    result = CameraPoseSolver().solve([observation], [single], profile.camera, profile.tag_size_m, {1: field_to_tag})

    assert result is not None
    assert result.covariance_1 is None
    assert np.all(np.isfinite(result.field_to_camera(0).covariance))
    with pytest.raises(ValueError):
        result.field_to_camera(1)


@pytest.mark.parametrize("limit", [float("nan"), 0.0, -1.0, -float("inf"), True])
def test_single_tag_solver_rejects_invalid_error_limits(limit: float) -> None:
    with pytest.raises(ValueError, match="max_reprojection_error_px"):
        SingleTagPoseSolver(max_reprojection_error_px=limit)


def test_single_tag_solver_allows_an_unlimited_seed_search() -> None:
    # Stereo seeds both planar alternatives before applying its joint acceptance gate.
    assert SingleTagPoseSolver(max_reprojection_error_px=math.inf).max_reprojection_error_px == math.inf


@pytest.mark.parametrize("name", ["max_reprojection_error_px", "max_tag_reprojection_error_px"])
@pytest.mark.parametrize("limit", [True, np.bool_(True), "5"])
def test_camera_pose_solver_rejects_a_non_numeric_error_limit(name: str, limit: object) -> None:
    with pytest.raises(ValueError, match=name):
        CameraPoseSolver(**{name: limit})


@pytest.mark.parametrize("size", [0.0, -0.1651, math.nan, math.inf, True])
def test_pose_solvers_reject_an_invalid_tag_size(size: float) -> None:
    profile = example_profile()
    corners = project_field_tag(
        transform_matrix([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        transform_matrix([2.0, 0.0, 1.0], [0.0, 0.0, math.pi]),
        profile.tag_size_m,
        profile.camera.calibration_matrix,
        profile.camera.distortion_coefficients,
    )
    observation = FiducialImageObservation(1, corners)
    with pytest.raises(ValueError, match="tag_size_m"):
        SingleTagPoseSolver().solve(observation, profile.camera, size)
    with pytest.raises(ValueError, match="tag_size_m"):
        CameraPoseSolver().solve([observation], [], profile.camera, size, {})
    with pytest.raises(ValueError, match="tag_size_m"):
        SingleTagPoseSolver().solve_many([], profile.camera, size)
    with pytest.raises(ValueError, match="tag_size_m"):
        tag_object_points(size)


def test_tag_object_points_checks_true_after_one_is_cached() -> None:
    tag_object_points(1.0)  # True == 1.0, so an untyped cache would answer True from this entry
    with pytest.raises(ValueError, match="tag_size_m"):
        tag_object_points(True)


@pytest.mark.parametrize("name", ["max_outlier_iterations", "ransac_iterations"])
@pytest.mark.parametrize("value", [0.5, 1.0, float("nan"), float("inf"), True])
def test_camera_pose_solver_requires_integer_iteration_counts(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        CameraPoseSolver(**{name: value})


@pytest.mark.parametrize(
    "name,value", [("max_outlier_iterations", 0), ("max_outlier_iterations", 2), ("ransac_iterations", 50)]
)
def test_camera_pose_solver_accepts_python_integer_counts(name, value):
    assert getattr(CameraPoseSolver(**{name: value}), name) == value


@pytest.mark.parametrize("name", ["max_outlier_iterations", "ransac_iterations"])
@pytest.mark.parametrize("value", [np.int32(2), np.int64(50)])
def test_camera_pose_solver_requires_python_integer_counts(name, value):
    with pytest.raises(ValueError, match=name):
        CameraPoseSolver(**{name: value})


def test_camera_pose_solver_rejects_duplicate_tag_ids_consistently() -> None:
    cal = example_calibration()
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
    cal = example_calibration()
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
    cal = example_calibration()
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


def test_camera_pose_solver_rejects_negative_depth_and_overflow_single_tag_pose() -> None:
    cal = example_calibration()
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


def test_single_tag_solution_accepts_numpy_integral_indices() -> None:
    cal = example_calibration()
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


def test_camera_calibration_satisfies_camera_geometry_directly() -> None:
    cal = example_calibration()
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
