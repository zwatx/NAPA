"""The native pose arithmetic against OpenCV and NumPy."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from napa_vision import CameraPoseSolver, FiducialImageObservation, SingleTagPoseSolver, _pose_core, napa_detector
from napa_vision.covariance import (
    _rotation_matrices,
    camera_pose_covariance,
    likelihood_weights,
    mirror_path_pose,
    pose_difference,
    reprojection_covariances,
    solution_pairs,
)
from napa_vision.geometry import WPILIB_TO_OPENCV_ROTATION, tag_object_points
from napa_vision.solvers import _tag_corners

SIZE = 0.1651
MATRIX = np.array([[910.0, 0.0, 641.3], [0.0, 905.0, 402.7], [0.0, 0.0, 1.0]])
LENSES = {
    "none": np.zeros(4),
    "brown": np.array([-0.28, 0.07, 1e-3, -2e-3, 0.01]),
    "rational": np.array([0.2, -0.1, 1e-3, 5e-4, 0.01, 0.3, -0.05, 0.02]),
    "prism": np.array([-0.1, 0.02, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 1e-3, -1e-3, 2e-3, 1e-3]),
    "tilted": np.array([-0.1, 0.02, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 1e-3, -1e-3, 2e-3, 1e-3, 0.03, -0.05]),
}


def _views(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Tags in front of the camera, from head-on to nearly edge-on: rotation vectors and translations."""

    random = np.random.default_rng(5)
    facing = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0]
    vectors, positions = [], []
    for index in range(count):
        tilt, around = math.radians(89.0 * (index / count) ** 0.5), random.uniform(0.0, math.tau)
        turned = cv2.Rodrigues(tilt * np.array([math.cos(around), math.sin(around), 0.0]))[0]
        rolled = cv2.Rodrigues(np.array([0.0, 0.0, random.uniform(-3.0, 3.0)]))[0]
        vectors.append(cv2.Rodrigues(turned @ rolled @ facing)[0].ravel())
        depth = random.uniform(0.5, 8.0)
        positions.append([random.uniform(-0.4, 0.4) * depth, random.uniform(-0.3, 0.3) * depth, depth])
    return np.array(vectors), np.array(positions)


@pytest.mark.parametrize("lens", LENSES)
def test_tag_poses_match_opencv(lens: str) -> None:
    random, points = np.random.default_rng(6), tag_object_points(SIZE)
    vectors, positions = _views(60)
    corners = np.array(
        [
            cv2.projectPoints(points, vector, position, MATRIX, LENSES[lens])[0].reshape(4, 2)
            for vector, position in zip(vectors, positions, strict=True)
        ]
    ) + random.normal(scale=0.2, size=(60, 4, 2))
    camera = _pose_core.packed_camera(MATRIX, LENSES[lens])
    poses, transforms, solutions = _pose_core.square_poses(corners, SIZE, camera, math.inf)
    assert solutions.count(2) > 50
    for seen, pose, transform, count in zip(corners, poses, transforms, solutions, strict=True):
        found = cv2.solvePnPGeneric(points, seen, MATRIX, LENSES[lens], flags=cv2.SOLVEPNP_IPPE_SQUARE)
        ahead = [
            (cv2.Rodrigues(rvec)[0], tvec, error)
            for rvec, tvec, error in zip(*found[1:], strict=True)
            if min((points @ cv2.Rodrigues(rvec)[0].T + tvec.T)[:, 2]) > 0.0
        ]
        assert count == len(ahead)
        for solution, (rotation, tvec, error) in enumerate(ahead):
            np.testing.assert_allclose(transform[solution, :3, :3], rotation, atol=1e-6)
            np.testing.assert_allclose(_rotation_matrices(pose[solution, :3])[0], rotation, atol=1e-6)
            np.testing.assert_allclose(pose[solution, 3:6], tvec.ravel(), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(transform[solution, :3, 3], pose[solution, 3:6], rtol=0.0)
            assert pose[solution, 6] == pytest.approx(math.sqrt(2.0) * error.item(), abs=1e-6)


@pytest.mark.parametrize("lens", LENSES)
@pytest.mark.parametrize("axes", [None, WPILIB_TO_OPENCV_ROTATION])
def test_covariances_match_differences_of_opencv_projections(lens: str, axes: np.ndarray | None) -> None:
    points = tag_object_points(SIZE)
    axes_or_none, turn = axes, np.eye(3) if axes is None else axes
    vectors, positions = _views(8)

    def projected(pose: np.ndarray) -> np.ndarray:
        seen = (points @ pose[:3, :3].T + pose[:3, 3]) @ turn.T
        return cv2.projectPoints(seen, np.zeros(3), np.zeros(3), MATRIX, LENSES[lens])[0].ravel()

    for vector, position in zip(vectors, positions, strict=True):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = turn.T @ cv2.Rodrigues(vector)[0], turn.T @ position
        jacobian = np.empty((8, 6))
        for axis in range(6):
            ends = []
            for step in (1e-5, -1e-5):
                moved, delta = pose.copy(), np.zeros(6)
                delta[axis] = step
                moved[:3, :3] = _rotation_matrices(delta[3:])[0] @ pose[:3, :3]
                moved[:3, 3] += delta[:3]
                ends.append(projected(moved))
            jacobian[:, axis] = (ends[0] - ends[1]) / 2e-5
        expected = 0.25 * np.linalg.inv(jacobian.T @ jacobian)
        (covariance,) = reprojection_covariances(
            pose, points, MATRIX, LENSES[lens], 0.5, opencv_from_camera=axes_or_none
        )
        assert covariance is not None
        scale = np.sqrt(np.diag(expected))
        np.testing.assert_allclose(covariance / np.outer(scale, scale), expected / np.outer(scale, scale), atol=1e-4)


def test_a_covariance_exists_when_the_corners_constrain_every_direction() -> None:
    points, defined = tag_object_points(SIZE), []
    for distance in np.geomspace(1.0, 1e5, 60):
        pose = np.eye(4)
        pose[:3, :3], pose[2, 3] = cv2.Rodrigues(np.array([0.7, 0.2, 0.0]))[0], distance
        _, jacobian = cv2.projectPoints(points, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3], MATRIX, np.zeros(4))
        x, y, z = (points @ pose[:3, :3].T).T
        by_point = jacobian[:, 3:6].reshape(4, 2, 3)
        by_turn = np.cross(np.stack((x, y, z), axis=1)[:, None], by_point)
        eigenvalues = np.linalg.eigvalsh((full := np.concatenate((by_point, by_turn), 2).reshape(8, 6)).T @ full)
        ratio = eigenvalues[0] / eigenvalues[-1]
        (covariance,) = reprojection_covariances(pose, points, MATRIX, np.zeros(4), 1.0)
        if not 0.9e-12 < ratio < 1.1e-12:
            assert (covariance is not None) == (ratio > 1e-12), distance
            defined.append(covariance is not None)
    assert {True, False} == set(defined)


@pytest.mark.parametrize("lens", LENSES)
def test_the_mirror_of_a_wall_and_its_errors_match_opencv(lens: str) -> None:
    random = np.random.default_rng(7)
    camera = _pose_core.packed_camera(MATRIX, LENSES[lens])
    for vector, position in zip(*_views(30), strict=True):
        if position[2] < 1.0:
            continue
        centres = np.column_stack((random.uniform(-0.3, 0.3, (3, 2)), np.zeros(3)))
        points = (tag_object_points(SIZE) + centres[:, None]).reshape(-1, 3)
        points -= points.mean(axis=0)
        seen = cv2.projectPoints(points, vector, position, MATRIX, LENSES[lens])[0].reshape(-1, 2)
        seen += random.normal(scale=0.1, size=seen.shape)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(vector)[0], position
        residuals = cv2.projectPoints(points, vector, position, MATRIX, LENSES[lens])[0].reshape(-1, 2) - seen
        np.testing.assert_allclose(
            _pose_core.tag_errors(pose, points, seen, camera),
            (residuals**2).sum(axis=1).reshape(3, 4).mean(axis=1),
            rtol=1e-9,
        )
        # The plane's own axes, turned within it and moved off its centroid, must not matter.
        axes = cv2.Rodrigues(np.array([0.0, 0.0, 0.8]))[0]
        offset = np.array([1.0, -2.0, 0.5])
        mirror = _pose_core.mirrored_pose(pose, points @ axes + offset, points, axes, offset, seen, camera)
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, seen, MATRIX, LENSES[lens], flags=cv2.SOLVEPNP_IPPE)
        candidates = [
            (rotation @ axes, tvec.ravel() - rotation @ axes @ offset)
            for rotation, tvec in ((cv2.Rodrigues(rvec)[0], tvec) for rvec, tvec in zip(rvecs, tvecs, strict=True))
            if min((points @ rotation.T + tvec.T)[:, 2]) > 0.0
        ]
        if not candidates:
            assert mirror is None
            continue
        rotation, translation = min(candidates, key=lambda candidate: np.sum(candidate[0] * pose[:3, :3]))
        np.testing.assert_allclose(mirror[:3, :3], rotation, atol=1e-6)
        np.testing.assert_allclose(mirror[:3, 3], translation, atol=1e-6)


def test_a_corner_behind_the_camera_has_an_infinite_error() -> None:
    points = np.concatenate((tag_object_points(SIZE), tag_object_points(SIZE) - [0.0, 0.0, 3.0]))
    pose = np.eye(4)
    pose[2, 3] = 2.0
    errors = _pose_core.tag_errors(pose, points, np.zeros((8, 2)), _pose_core.packed_camera(MATRIX, None))
    assert np.isfinite(errors[0]) and errors[1] == math.inf


def test_rotation_vectors_stay_exact_near_a_half_turn() -> None:
    points, camera = tag_object_points(SIZE), _pose_core.packed_camera(MATRIX, np.zeros(4))
    for short in (0.0, 1e-9, 1e-5, 1e-2):
        vector = (math.pi - short) * np.array([1.0, 0.0, 0.0])
        vector[1] = 0.3 * short
        corners = cv2.projectPoints(points, vector, np.array([0.2, 0.1, 2.0]), MATRIX, None)[0].reshape(1, 4, 2)
        poses, transforms, _ = _pose_core.square_poses(corners, SIZE, camera, math.inf)
        again = np.eye(4)
        again[:3, :3] = _rotation_matrices(poses[0, 0, :3])[0]
        again[:3, 3] = transforms[0, 0, :3, 3]
        np.testing.assert_allclose(pose_difference(transforms[0, 0], again), np.zeros(6), atol=1e-14)
        assert np.linalg.norm(poses[0, 0, :3]) <= math.pi + 1e-15


def test_one_bad_tag_does_not_affect_the_others() -> None:
    points, (vectors, positions) = tag_object_points(SIZE), _views(6)
    camera = SimpleNamespace(calibration_matrix=MATRIX, distortion_coefficients=LENSES["brown"])
    good = [
        cv2.projectPoints(points, vector, position, MATRIX, LENSES["brown"])[0].reshape(4, 2)
        for vector, position in zip(vectors, positions, strict=True)
    ]
    mirrored, flat = good[1][[3, 2, 1, 0]], np.tile(good[2][:1], (4, 1))
    nan, huge = good[0].copy(), good[0].copy()
    nan[2, 1], huge[1, 0] = math.nan, 1e300
    for bad in (good[0][:3], good[0].reshape(4, 1, 2), nan, huge, flat, np.zeros((0, 2)), mirrored[:0]):
        observations = [FiducialImageObservation(index, corners) for index, corners in enumerate([*good, bad])]
        *poses, refused = SingleTagPoseSolver().solve_many(observations, camera, SIZE)
        assert refused is None
        alone = [SingleTagPoseSolver().solve(observation, camera, SIZE) for observation in observations[:6]]
        for pose, expected in zip(poses, alone, strict=True):
            np.testing.assert_array_equal(pose.pose_0_rvec, expected.pose_0_rvec)
            np.testing.assert_array_equal(pose.covariance_1, expected.covariance_1)
    with pytest.raises((TypeError, ValueError)):
        _tag_corners([FiducialImageObservation(0, good[0]), FiducialImageObservation(1, [["a", "b"]] * 4)])


@pytest.mark.parametrize(
    ("matrix", "lens"), [(np.eye(4), np.zeros(5)), (MATRIX, np.zeros(3)), (MATRIX, np.zeros((2, 2)))]
)
def test_a_camera_opencv_refuses_has_no_poses_and_keeps_its_error(matrix: np.ndarray, lens: np.ndarray) -> None:
    corners = cv2.projectPoints(tag_object_points(SIZE), np.zeros(3), np.array([0.0, 0.0, 2.0]), MATRIX, None)[0]
    camera = SimpleNamespace(calibration_matrix=matrix, distortion_coefficients=lens)
    assert SingleTagPoseSolver().solve(FiducialImageObservation(0, corners[:, 0]), camera, SIZE) is None
    with pytest.raises((cv2.error, ValueError)):
        reprojection_covariances(np.eye(4), tag_object_points(SIZE), matrix, lens, 1.0)


def test_a_lens_that_folds_back_on_itself_matches_opencv() -> None:
    points, folding = tag_object_points(SIZE), np.array([-0.5, 0.0, 0.0, 0.0])
    position = np.array([1.5, 0.3, 1.0])
    corners = cv2.projectPoints(points, np.array([2.8, 0.3, 0.1]), position, MATRIX, None)[0].reshape(4, 2)
    # Past the fold OpenCV gives up and returns the distorted point.
    given_up = cv2.undistortPoints(corners[:, None], MATRIX, folding).reshape(4, 2)
    np.testing.assert_allclose(given_up, (corners - MATRIX[:2, 2]) / MATRIX[[0, 1], [0, 1]], rtol=1e-12)
    poses, _, (count,) = _pose_core.square_poses(
        corners[None], SIZE, _pose_core.packed_camera(MATRIX, folding), math.inf
    )
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, corners, MATRIX, folding, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    assert count == len(tvecs) == 2
    for pose, rvec, tvec in zip(poses[0], rvecs, tvecs, strict=True):
        np.testing.assert_allclose(pose[:6], np.concatenate((rvec, tvec)).ravel(), atol=1e-6)


@pytest.mark.parametrize("tempering", [1.0, 2.0, 3.5])
def test_two_solutions_are_weighted_by_their_tempered_likelihoods(tempering: float) -> None:
    points, camera = tag_object_points(SIZE), _pose_core.packed_camera(MATRIX, None)
    corners = cv2.projectPoints(points, np.array([2.7, 0.2, 0.1]), np.array([0.2, 0.1, 4.0]), MATRIX, None)[0]
    vectors, transforms, solutions = _pose_core.square_poses(corners.reshape(1, 4, 2), SIZE, camera, math.inf)
    costs = 4.0 * vectors[0, :, 6] ** 2
    parts, defined = _pose_core.pair_mixtures(
        transforms, solutions, points, corners.reshape(1, 4, 2), camera, 0.5, tempering, 0.1
    )
    assert defined == [2] and 0.05 < parts.weights[0, 1] < 0.45
    np.testing.assert_allclose(parts.weights[0], likelihood_weights(costs, 0.5, tempering), rtol=1e-9)


def _malformed() -> dict[str, tuple]:
    """Calls with one array of the wrong shape or length, which C would read past the end of."""

    camera, points, pixels = _pose_core.packed_camera(MATRIX, None), np.ones((16, 3)), np.ones((16, 2))
    lens, eye, pair, seen = np.zeros(4), np.eye(4), np.tile(np.eye(4), (1, 2, 1, 1)), np.ones((1, 16, 2))
    wall = (eye, points, points, np.eye(3), np.zeros(3), pixels, camera)
    calls = {
        "covariance points": (reprojection_covariances, eye, np.zeros((4, 2)), MATRIX, lens, 1.0),
        "covariance flat points": (reprojection_covariances, eye, np.zeros(3), MATRIX, lens, 1.0),
        "camera covariance pose": (camera_pose_covariance, np.eye(3), points, MATRIX, lens),
        "path pose": (mirror_path_pose, np.eye(3), None, points, None, MATRIX, lens, 1.0),
        "path mirror": (mirror_path_pose, eye, np.eye(3), points, pixels, MATRIX, lens, 1.0),
        "path pixels": (mirror_path_pose, eye, eye, points, pixels[:1], MATRIX, lens, 1.0),
        "path without pixels": (mirror_path_pose, eye, eye, points, None, MATRIX, lens, 1.0),
        "pair transforms": (solution_pairs, eye[None], [2], points, seen, camera, 1.0),
        "pair solutions": (solution_pairs, pair, [], points, seen, camera, 1.0),
        "pair points": (solution_pairs, pair, [2], points[:, :2], seen, camera, 1.0),
        "pair pixels": (solution_pairs, pair, [2], points, seen[:, :4], camera, 1.0),
        "pair camera": (solution_pairs, pair, [2], points, seen, camera[:5], 1.0),
        "square corners": (_pose_core.square_poses, np.ones((1, 3, 2)), SIZE, camera, 1.0),
        "square camera": (_pose_core.square_poses, np.ones((1, 4, 2)), SIZE, camera[:5], 1.0),
        "error pose": (_pose_core.tag_errors, np.eye(3), points, pixels, camera),
        "error points": (_pose_core.tag_errors, eye, points[:15], pixels[:15], camera),
        "error pixels": (_pose_core.tag_errors, eye, points, pixels[:1], camera),
        "error camera": (_pose_core.tag_errors, eye, points, pixels, camera[:5]),
        "too few mirror points": (
            _pose_core.mirrored_pose,
            eye,
            points[:3],
            points[:3],
            *wall[3:5],
            pixels[:3],
            camera,
        ),
    }
    for index, values in enumerate(wall):
        calls[f"mirror input {index}"] = (_pose_core.mirrored_pose, *wall[:index], values[:-1], *wall[index + 1 :])
    return calls


@pytest.mark.parametrize("name", _malformed())
def test_arrays_of_the_wrong_shape_are_refused(name: str) -> None:
    function, *arguments = _malformed()[name]
    with pytest.raises(ValueError):
        function(*arguments)


def test_axes_of_the_wrong_shape_are_refused() -> None:
    with pytest.raises(ValueError, match=r"opencv_from_camera must have shape \(3, 3\), not \(2, 2\)"):
        reprojection_covariances(np.eye(4), np.ones((4, 3)), MATRIX, np.zeros(4), 1.0, opencv_from_camera=np.eye(2))


def test_no_points_or_no_targets_give_no_covariances() -> None:
    camera, lens, none = _pose_core.packed_camera(MATRIX, None), np.zeros(4), np.empty((0, 3))
    assert camera_pose_covariance(np.eye(4), none, MATRIX, lens) is None
    assert reprojection_covariances(np.eye(4), none, MATRIX, lens, 1.0) == [None]
    assert mirror_path_pose(np.eye(4), np.eye(4), none, np.empty((0, 2)), MATRIX, lens, 1.0) is None
    pair = np.tile(np.eye(4), (1, 2, 1, 1))
    assert solution_pairs(pair, [2], none, np.empty((1, 0, 2)), camera, 1.0) == [(None, None)]
    assert solution_pairs(pair[:0], [], np.ones((4, 3)), np.empty((0, 4, 2)), camera, 1.0) == []
    assert _pose_core.square_poses(np.empty((0, 4, 2)), SIZE, camera, math.inf)[2] == []
    assert len(_pose_core.tag_errors(np.eye(4), none, np.empty((0, 2)), camera)) == 0


@pytest.mark.parametrize("layout", ["read-only", "strided", "Fortran order", "big-endian"])
def test_arrays_of_any_layout_are_accepted(layout: str) -> None:
    def laid_out(array: np.ndarray) -> np.ndarray:
        if layout == "strided":
            return np.repeat(array, 2, axis=-1)[..., ::2]
        array = array.astype(">f8") if layout == "big-endian" else np.array(array, order="F")
        array.setflags(write=layout != "read-only")
        return array

    points, camera = tag_object_points(SIZE), _pose_core.packed_camera(MATRIX, LENSES["brown"])
    corners = np.array(
        [
            cv2.projectPoints(points, vector, position, MATRIX, LENSES["brown"])[0].reshape(4, 2)
            for vector, position in zip(*_views(3), strict=True)
        ]
    )
    expected = _pose_core.square_poses(corners, SIZE, camera, math.inf)
    given = _pose_core.square_poses(laid_out(corners), SIZE, laid_out(camera), math.inf)
    for array, other in zip(given, expected, strict=True):
        np.testing.assert_array_equal(array, other)
    pairs = solution_pairs(*expected[1:], points, corners, camera, 1.0)
    others = solution_pairs(
        laid_out(expected[1]), expected[2], laid_out(points), laid_out(corners), laid_out(camera), 1.0
    )
    for pair, other in zip(pairs, others, strict=True):
        np.testing.assert_array_equal(pair[0].covariance, other[0].covariance)


@pytest.mark.parametrize("focal", [1e-82, 1.0, 1e85])
def test_an_unconstrained_pose_has_no_covariance_at_any_scale(focal: float) -> None:
    turned = cv2.Rodrigues(np.array([0.0, 0.0, math.pi / 4.0]))[0]
    line = np.array([[-1.0, 1e-7, 1.0], [1.0, 1e-7, 1.0], [1.0, -1e-7, 1.0], [-1.0, -1e-7, 1.0]]) @ turned.T
    square = np.array([[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
    matrix = np.diag([focal, focal, 1.0])
    assert reprojection_covariances(np.eye(4), line, matrix, np.zeros(4), 1.0) == [None]
    assert reprojection_covariances(np.eye(4), square, matrix, np.zeros(4), 1.0)[0] is not None


def test_the_mirror_of_a_vanishing_wall_is_a_rotation_or_none() -> None:
    random, camera = np.random.default_rng(1), _pose_core.packed_camera(MATRIX, None)
    found = []
    for size in np.geomspace(1e-160, 1.0, 400):
        points = tag_object_points(1.0) * size
        pixels = random.uniform(50.0, 600.0, (4, 2))
        mirror = _pose_core.mirrored_pose(np.eye(4), points, points, np.eye(3), np.zeros(3), pixels, camera)
        found.append(mirror is not None)
        if mirror is not None:
            np.testing.assert_allclose(mirror[:3, :3] @ mirror[:3, :3].T, np.eye(3), atol=1e-6)
    assert {True, False} == set(found)


def test_noise_without_a_finite_covariance_is_refused() -> None:
    points = tag_object_points(SIZE) + [0.0, 0.0, 1.0]
    for noise in (math.nan, math.inf, 1e200):
        with pytest.raises(ValueError, match="finite"):
            reprojection_covariances(np.eye(4), points, MATRIX, np.zeros(4), noise)


def test_an_older_native_library_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(napa_detector, "_library", lambda: SimpleNamespace())
    _pose_core._library.cache_clear()
    try:
        with pytest.raises(napa_detector.NativeLibraryError, match="rebuild napa-vision"):
            _pose_core.square_poses(np.zeros((1, 4, 2)), SIZE, np.zeros(18), math.inf)
    finally:
        _pose_core._library.cache_clear()
    assert CameraPoseSolver().solve([], [], SimpleNamespace(), SIZE, {}) is None
