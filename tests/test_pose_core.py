"""The native pose arithmetic against OpenCV and NumPy."""

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from napa_vision import (
    CameraPoseSolver,
    FiducialImageObservation,
    SingleTagPoseSolver,
    TagAngleSolver,
    _pose_core,
    napa_detector,
)
from napa_vision.covariance import (
    _rotation_matrices,
    camera_pose_covariance,
    center_angle_covariances,
    likelihood_weights,
    mirror_path_pose,
    pose_difference,
    reprojection_covariances,
    solution_pairs,
)
from napa_vision.geometry import (
    WPILIB_TO_OPENCV_ROTATION,
    invert_transform,
    opencv_pose_to_wpilib_transform,
    tag_object_points,
    transform_matrix,
    wpilib_points_to_opencv,
)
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


def _raw(values: np.ndarray) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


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
    poses, fits, transforms = _pose_core.square_poses(_raw(corners), 60, SIZE, camera, math.inf)
    assert np.count_nonzero(fits[:, 2] == 2) > 50
    for seen, pose, transform, (*errors, count, distance) in zip(corners, poses, transforms, fits, strict=True):
        found = cv2.solvePnPGeneric(points, seen, MATRIX, LENSES[lens], flags=cv2.SOLVEPNP_IPPE_SQUARE)
        ahead = [
            (cv2.Rodrigues(rvec)[0], tvec, error)
            for rvec, tvec, error in zip(*found[1:], strict=True)
            if min((points @ cv2.Rodrigues(rvec)[0].T + tvec.T)[:, 2]) > 0.0
        ]
        assert count == len(ahead)
        for solution, (rotation, tvec, error) in enumerate(ahead):
            np.testing.assert_allclose(transform[solution, :3, :3], rotation, atol=1e-6)
            np.testing.assert_allclose(_rotation_matrices(pose[solution, 0].ravel())[0], rotation, atol=1e-6)
            np.testing.assert_allclose(pose[solution, 1], tvec, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(transform[solution, :3, 3:], pose[solution, 1], rtol=0.0)
            assert errors[solution] == pytest.approx(math.sqrt(2.0) * error.item(), abs=1e-6)
        if count:
            assert distance == pytest.approx(np.linalg.norm(pose[0, 1]), rel=1e-15)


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
@pytest.mark.parametrize("count", [3, 16, 64])
def test_the_mirror_of_a_wall_and_its_errors_match_opencv(lens: str, count: int) -> None:
    random = np.random.default_rng(7)
    camera = _pose_core.packed_camera(MATRIX, LENSES[lens])
    for vector, position in zip(*_views(30), strict=True):
        if position[2] < 1.0:
            continue
        centres = np.column_stack((random.uniform(-0.3, 0.3, (count, 2)), np.zeros(count)))
        flat = (tag_object_points(SIZE) + centres[:, None]).reshape(-1, 3)
        flat -= flat.mean(axis=0)
        seen = cv2.projectPoints(flat, vector, position, MATRIX, LENSES[lens])[0].reshape(-1, 2)
        seen += random.normal(scale=0.1, size=seen.shape)
        # The wall can stand anywhere and face any way.
        axes, offset = cv2.Rodrigues(random.normal(size=3))[0], np.array([1.0, -2.0, 0.5])
        points = flat @ axes + offset
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(vector)[0] @ axes
        pose[:3, 3] = position - pose[:3, :3] @ offset
        residuals = cv2.projectPoints(flat, vector, position, MATRIX, LENSES[lens])[0].reshape(-1, 2) - seen
        fit = _pose_core.camera_pose(_raw(points), _raw(seen), camera, pose)
        np.testing.assert_allclose(fit.tag_errors, (residuals**2).sum(axis=1).reshape(count, 4).mean(axis=1), rtol=1e-9)
        np.testing.assert_array_equal(fit.camera_from_points, pose)
        mirror = _pose_core.mirrored_pose(_raw(pose), _raw(points), _raw(seen), camera)
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(flat, seen, MATRIX, LENSES[lens], flags=cv2.SOLVEPNP_IPPE)
        candidates = [
            (rotation @ axes, tvec.ravel() - rotation @ axes @ offset)
            for rotation, tvec in ((cv2.Rodrigues(rvec)[0], tvec) for rvec, tvec in zip(rvecs, tvecs, strict=True))
            if min((flat @ rotation.T + tvec.T)[:, 2]) > 0.0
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
    fit = _pose_core.camera_pose(_raw(points), bytes(128), _pose_core.packed_camera(MATRIX, None), pose)
    assert np.isfinite(fit.tag_errors[0]) and fit.tag_errors[1] == math.inf
    assert fit.mean_distance == pytest.approx(1.5)


def _field(count: int, *, wall: bool, tilt: float = 0.0) -> np.ndarray:
    """Tags' corners ``(count, 4, 3)`` in OpenCV's axes, about 4 m ahead: on one wall or each on its own."""

    random, tags = np.random.default_rng(count), []
    facing = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0]
    for _ in range(count):
        turn = np.zeros(3) if wall else random.uniform(-0.6, 0.6, 3)
        centre = [*random.uniform(-1.2, 1.2, 2), 0.0 if wall else random.uniform(-0.7, 0.7)]
        tags.append(tag_object_points(SIZE) @ (cv2.Rodrigues(turn)[0] @ facing).T + centre)
    return np.array(tags) @ cv2.Rodrigues(np.array([0.0, tilt, 0.0]))[0].T + [0.1, -0.2, 4.0]


def _object_space_cost(rotation: np.ndarray, translation: np.ndarray, points: np.ndarray, rays: np.ndarray) -> float:
    """What SQPnP minimizes."""

    x, y, z = (points @ rotation.T + translation.ravel()).T
    return float(np.sum((rays[:, 0] * z - x) ** 2 + (rays[:, 1] * z - y) ** 2))


@pytest.mark.parametrize("lens", LENSES)
@pytest.mark.parametrize("wall", [False, True])
@pytest.mark.parametrize("count", [2, 3, 8, 16, 17, 65])
def test_the_camera_pose_from_several_tags_is_the_least_cost_one(lens: str, wall: bool, count: int) -> None:
    random, camera = np.random.default_rng(count), _pose_core.packed_camera(MATRIX, LENSES[lens])
    for tilt, noise in ((0.0, 0.1), (0.5, 0.1), (-1.1, 0.1), (0.5, 3.0)):
        points = _field(count, wall=wall, tilt=tilt).reshape(-1, 3)
        seen = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, LENSES[lens])[0].reshape(-1, 2)
        seen += random.normal(scale=noise, size=seen.shape)
        rays = cv2.undistortPoints(seen[:, None], MATRIX, LENSES[lens]).reshape(-1, 2)
        fit = _pose_core.camera_pose(_raw(points), _raw(seen), camera)
        assert fit is not None
        rotation, translation = fit.camera_from_points[:3, :3], fit.camera_from_points[:3, 3]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) > 0.0
        _, rvec, tvec = cv2.solvePnP(points, seen, MATRIX, LENSES[lens], flags=cv2.SOLVEPNP_SQPNP)
        turn = cv2.Rodrigues(rvec)[0]
        cost, other = (_object_space_cost(*pose, points, rays) for pose in ((rotation, translation), (turn, tvec)))
        assert cost <= other * (1.0 + 1e-9)
        if other <= cost * (1.0 + 1e-9):
            np.testing.assert_allclose(rotation, turn, atol=1e-5)
            np.testing.assert_allclose(translation, tvec.ravel(), atol=1e-5)
        depths = np.linalg.norm((points @ rotation.T + translation).reshape(-1, 4, 3).mean(axis=1), axis=1)
        assert fit.mean_distance == pytest.approx(depths.mean(), rel=1e-12)
        projected = cv2.projectPoints(points, cv2.Rodrigues(rotation)[0], translation, MATRIX, LENSES[lens])[0]
        errors = np.sum((projected.reshape(-1, 2) - seen) ** 2, axis=1).reshape(-1, 4).mean(axis=1)
        np.testing.assert_allclose(fit.tag_errors, errors, rtol=1e-6)


def test_a_distant_wall_is_solved_on_its_better_side() -> None:
    # Two poses fit such a wall nearly as well, and a single tag's own pose often starts on the worse side.
    random, camera, lens = np.random.default_rng(11), _pose_core.packed_camera(MATRIX, None), np.zeros(4)
    for _ in range(300):
        count = int(random.integers(2, 7))
        centres = np.column_stack((random.uniform(-1.0, 1.0, (count, 2)), np.zeros(count)))
        points = (tag_object_points(SIZE) + centres[:, None]).reshape(-1, 3)
        tilt, around = math.radians(random.uniform(2.0, 40.0)), random.uniform(0.0, math.tau)
        turn = cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0]
        turn = cv2.Rodrigues(tilt * np.array([math.cos(around), math.sin(around), 0.0]))[0] @ turn
        seen = cv2.projectPoints(
            points, cv2.Rodrigues(turn)[0], np.array([0.0, 0.0, random.uniform(8.0, 20.0)]), MATRIX, None
        )[0].reshape(-1, 2)
        seen += random.normal(scale=0.5, size=seen.shape)
        rays = cv2.undistortPoints(seen[:, None], MATRIX, lens).reshape(-1, 2)
        fit = _pose_core.camera_pose(_raw(points), _raw(seen), camera)
        _, rvec, tvec = cv2.solvePnP(points, seen, MATRIX, lens, flags=cv2.SOLVEPNP_SQPNP)
        cost = _object_space_cost(fit.camera_from_points[:3, :3], fit.camera_from_points[:3, 3], points, rays)
        assert cost <= _object_space_cost(cv2.Rodrigues(rvec)[0], tvec, points, rays) * (1.0 + 1e-9)


def _seen_wall(random: np.random.Generator, count: int, depth: float, tilt: float) -> tuple[np.ndarray, np.ndarray]:
    """A wall of ``(N, 4, 3)`` tag corners in its own frame, and where the camera sees them."""

    centres = np.column_stack((random.uniform(-0.35, 0.35, (count, 2)) * depth, np.zeros(count)))
    around, points = random.uniform(0.0, math.tau), tag_object_points(SIZE) + centres[:, None]
    turn = cv2.Rodrigues(tilt * np.array([math.cos(around), math.sin(around), 0.0]))[0] @ np.diag([1.0, -1.0, -1.0])
    seen = cv2.projectPoints(points.reshape(-1, 3), cv2.Rodrigues(turn)[0], np.array([0, 0, depth]), MATRIX, None)[0]
    return points, seen.reshape(count, 4, 2)


def _assert_least_cost(points: np.ndarray, seen: np.ndarray) -> None:
    """No turn or shift of the pose lowers its cost to first order, nor does OpenCV's pose have a lower one."""

    points, seen = points.reshape(-1, 3), seen.reshape(-1, 2)
    rays = (seen - MATRIX[:2, 2]) / MATRIX.diagonal()[:2]
    solved, rvec, tvec = cv2.solvePnP(points, seen, MATRIX, None, flags=cv2.SOLVEPNP_SQPNP)
    turn = cv2.Rodrigues(rvec)[0]
    if not solved or min(points @ turn[2] + tvec[2]) <= 0.0:
        return
    fit = _pose_core.camera_pose(_raw(points), _raw(seen), _pose_core.packed_camera(MATRIX, None))
    assert fit is not None
    pose = fit.camera_from_points
    assert min(points @ pose[2, :3] + pose[2, 3]) > 0.0
    cost = _object_space_cost(pose[:3, :3], pose[:3, 3], points, rays)
    assert cost <= _object_space_cost(turn, tvec, points, rays) * (1.0 + 1e-9) + 1e-20
    for step in np.eye(6) * 1e-5:
        ahead, back = (
            _object_space_cost(cv2.Rodrigues(way[:3])[0] @ pose[:3, :3], pose[:3, 3] + way[3:], points, rays)
            for way in (step, -step)
        )
        assert abs(ahead - back) / 2e-5 < 1e-8


def _wall_with_a_bad_tag(seed: int) -> tuple[np.ndarray, np.ndarray]:
    random = np.random.default_rng(seed)
    points, seen = _seen_wall(random, int(random.integers(3, 7)), random.uniform(1.0, 8.0), random.uniform(0.0, 1.2))
    if seed % 2:
        seen[0] += random.uniform(-200.0, 200.0, 2)
    else:
        points[0] += random.normal(scale=0.4, size=3)
    return points, seen


# No pose fits well with a bad tag. In the first two a start settles behind the camera, and the best pose is its twin in
# front. In the others only the mirror of the first result leads there.
@pytest.mark.parametrize("seed", [102, 3192, 1011, 1400])
def test_a_bad_tag_does_not_hide_the_least_cost_pose(seed: int) -> None:
    _assert_least_cost(*_wall_with_a_bad_tag(seed))


def test_the_pose_of_least_cost_tells_the_bad_tag_from_the_good_ones() -> None:
    points, seen = _wall_with_a_bad_tag(3782)
    layout = {
        index: transform_matrix(own.mean(axis=0) @ WPILIB_TO_OPENCV_ROTATION, np.zeros(3))
        for index, own in enumerate(points)
    }
    camera = SimpleNamespace(calibration_matrix=MATRIX, distortion_coefficients=None)
    observations = [FiducialImageObservation(index, own) for index, own in enumerate(seen)]
    found = CameraPoseSolver().solve(observations, [], camera, SIZE, layout)
    assert found is not None and found.tag_ids == [1, 2]


def test_tags_after_the_sixteenth_are_used_when_the_first_give_no_start() -> None:
    points = _field(20, wall=False).reshape(-1, 3)
    seen = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, None)[0].reshape(-1, 2)
    seen[:64] = MATRIX[:2, 2]
    fit = _pose_core.camera_pose(_raw(points), _raw(seen), _pose_core.packed_camera(MATRIX, None))
    assert fit is not None


def test_more_starts_are_tried_while_no_pose_has_every_corner_in_front() -> None:
    # Each tag is taken for another, and what the first five starts lead to has corners behind the camera.
    points, order = _field(7, wall=False).reshape(-1, 3), [3, 5, 4, 6, 0, 1, 2]
    seen = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, None)[0].reshape(7, 4, 2)[order]
    fit = _pose_core.camera_pose(_raw(points), _raw(seen), _pose_core.packed_camera(MATRIX, None))
    assert fit is not None
    assert min(points @ fit.camera_from_points[2, :3] + fit.camera_from_points[2, 3]) > 0.0


def test_a_wall_that_fits_two_mirrored_poses_alike_is_solved_to_the_end() -> None:
    # Head-on, between the two, the cost curves down one way: without its full curvature the solver stops short, as
    # OpenCV's does.
    random = np.random.default_rng(0)
    for _ in range(200):
        points, _ = _seen_wall(random, int(random.integers(2, 6)), 1.0, 0.0)
        points[..., :2] *= 3.0
        depth, tilt = random.uniform(2.0, 15.0), random.uniform(0.05, 1.1)
        views = [
            cv2.projectPoints(
                points.reshape(-1, 3),
                cv2.Rodrigues(cv2.Rodrigues(np.array([0.0, side, 0.0]))[0] @ np.diag([1.0, -1.0, -1.0]))[0],
                np.array([0.0, 0.0, depth]),
                MATRIX,
                None,
            )[0]
            for side in (tilt, -tilt)
        ]
        _assert_least_cost(points, (views[0] + views[1]) / 2.0)


@pytest.mark.parametrize("skewed", [1e-9, 1e-6, 1e-4, 1e-3])
def test_map_tags_slightly_off_square_keep_the_least_cost_pose(skewed: float) -> None:
    # Starts from the tags' own edges, which are then not quite at right angles, must still end as true rotations.
    random, camera = np.random.default_rng(3), _pose_core.packed_camera(MATRIX, LENSES["none"])
    for wall in (False, True):
        points = _field(4, wall=wall, tilt=0.4)
        points += skewed * random.normal(size=points.shape)
        points = points.reshape(-1, 3)
        seen = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, LENSES["none"])[0].reshape(-1, 2)
        fit = _pose_core.camera_pose(_raw(points), _raw(seen), camera)
        np.testing.assert_allclose(fit.camera_from_points, np.eye(4), atol=1e-9)


def test_several_tags_without_a_pose_give_none() -> None:
    camera, seen = _pose_core.packed_camera(MATRIX, None), np.tile([[600.0, 400.0]], (8, 1))
    points = _field(2, wall=False).reshape(-1, 3)
    corners = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, None)[0].reshape(-1, 2)
    nan, infinite, huge = corners.copy(), points.copy(), points * 1e200
    nan[3, 1], infinite[5, 0] = math.nan, math.inf
    for given, pixels in ((points, seen), (points, nan), (infinite, corners), (huge, corners), (points * 0.0, corners)):
        assert _pose_core.camera_pose(_raw(given), _raw(pixels), camera) is None
    behind = points.copy()
    behind[:4, 2] -= 8.0  # seen where it would be through the back of the camera
    corners = cv2.projectPoints(behind, np.zeros(3), np.zeros(3), MATRIX, None)[0]
    fit = _pose_core.camera_pose(_raw(behind), _raw(corners), camera)
    assert fit is None or np.all(behind @ fit.camera_from_points[2, :3] + fit.camera_from_points[2, 3] > 0.0)


def test_the_camera_seen_from_one_tag_matches_the_geometry_functions() -> None:
    vectors, positions = _views(20)
    field_to_tag = transform_matrix([3.0, -1.0, 0.7], [0.1, -0.2, 2.5])
    for first, second in zip(range(20), range(1, 21), strict=True):
        second %= 20
        given = np.concatenate([vectors[first], positions[first], vectors[second], positions[second]])
        poses, status = _pose_core.camera_from_tag(_raw(given), SIZE, _raw(field_to_tag))
        assert status == 1
        for pose, index in zip(poses, (first, second), strict=True):
            expected = field_to_tag @ invert_transform(
                opencv_pose_to_wpilib_transform(vectors[index], positions[index])
            )
            np.testing.assert_allclose(pose, expected, atol=1e-12)
    given[5] = -1.0
    assert _pose_core.camera_from_tag(_raw(given), SIZE, _raw(field_to_tag))[1] == 0
    given[5] = math.nan
    assert _pose_core.camera_from_tag(_raw(given), SIZE, _raw(field_to_tag))[1] == 0


@pytest.mark.parametrize("lens", LENSES)
def test_tag_angles_and_their_covariances_match_opencv(lens: str) -> None:
    vectors, positions = _views(12)
    corners = np.array(
        [
            cv2.projectPoints(tag_object_points(SIZE), vector, position, MATRIX, LENSES[lens])[0].reshape(4, 2)
            for vector, position in zip(vectors, positions, strict=True)
        ]
    )
    camera = SimpleNamespace(calibration_matrix=MATRIX, distortion_coefficients=LENSES[lens])
    observations = [FiducialImageObservation(index, own) for index, own in enumerate(corners)]
    singles = SingleTagPoseSolver().solve_many(observations, camera, SIZE)

    def angles(pixels: np.ndarray) -> np.ndarray:
        return np.arctan(cv2.undistortPoints(pixels.reshape(-1, 1, 2), MATRIX, LENSES[lens])).reshape(-1, 4, 2)

    results = TagAngleSolver(corner_noise_px=0.5).solve_many(observations, camera, singles)
    step = 1e-3
    for own, result, expected in zip(corners, results, angles(corners), strict=True):
        np.testing.assert_allclose(result.corner_angles, expected, atol=1e-9)
        np.testing.assert_allclose([result.center_tx, result.center_ty], expected.mean(axis=0), atol=1e-9)
        moved = own + step * np.eye(8).reshape(8, 4, 2)
        back = own - step * np.eye(8).reshape(8, 4, 2)
        jacobian = (angles(moved) - angles(back)).mean(axis=1) / (2.0 * step)
        np.testing.assert_allclose(result.center_covariance, 0.25 * jacobian.T @ jacobian, rtol=2e-3, atol=1e-11)


def test_a_tag_without_an_angle_covariance_does_not_affect_the_others() -> None:
    angles = np.tile([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]], (3, 1, 1))
    angles[1, 2, 0] = math.nan
    first, second, third = center_angle_covariances(angles, MATRIX, LENSES["brown"], 0.5)
    assert np.isfinite(first).all() and np.isnan(second).all()
    np.testing.assert_array_equal(first, third)
    assert np.isnan(center_angle_covariances(angles[:1], np.diag([0.0, 900.0, 1.0]), np.zeros(4), 0.5)).all()


def test_angle_covariances_that_are_not_finite_or_defined_are_nan() -> None:
    angles, camera = np.zeros((1, 4, 2)), _pose_core.packed_camera(MATRIX, None)
    assert np.isnan(_pose_core.tag_angle_covariances(_raw(angles), camera, 1e300)).all()
    for focal in (0.0, 1e-7):  # the pixels say nothing, or next to nothing, about the angles
        flat = _pose_core.packed_camera(np.diag([focal, focal, 1.0]), None)
        assert np.isnan(_pose_core.tag_angle_covariances(_raw(angles), flat, 1.0)).all()
    for noise in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="invalid pose input"):
            _pose_core.tag_angle_covariances(_raw(angles), camera, noise)


def test_rotation_vectors_stay_exact_near_a_half_turn() -> None:
    points, camera = tag_object_points(SIZE), _pose_core.packed_camera(MATRIX, np.zeros(4))
    for short in (0.0, 1e-9, 1e-5, 1e-2):
        vector = (math.pi - short) * np.array([1.0, 0.0, 0.0])
        vector[1] = 0.3 * short
        corners = cv2.projectPoints(points, vector, np.array([0.2, 0.1, 2.0]), MATRIX, None)[0]
        poses, _, transforms = _pose_core.square_poses(_raw(corners), 1, SIZE, camera, math.inf)
        again = np.eye(4)
        again[:3, :3] = _rotation_matrices(poses[0, 0, 0].ravel())[0]
        again[:3, 3] = transforms[0, 0, :3, 3]
        np.testing.assert_allclose(pose_difference(transforms[0, 0], again), np.zeros(6), atol=1e-14)
        assert np.linalg.norm(poses[0, 0, 0]) <= math.pi + 1e-15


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


def test_coefficients_are_accepted_in_the_shapes_opencv_accepts() -> None:
    lens, pixel = LENSES["brown"], np.array([[[300.0, 200.0]]])
    for shape in ((5,), (5, 1), (1, 5), (5, 1, 1), (1, 5, 1), (1, 1, 5), (5, 1, 1, 1), (1, 1, 1, 5)):
        try:
            cv2.undistortPoints(pixel, MATRIX, lens.reshape(shape))
            accepted = True
        except cv2.error:
            accepted = False
        assert (_pose_core.packed_camera(MATRIX, lens.reshape(shape)) is not None) == accepted, shape


def test_a_bad_camera_matrix_is_named_when_the_covariance_is_read_without_a_lens() -> None:
    corners = cv2.projectPoints(tag_object_points(SIZE), np.zeros(3), np.array([0.0, 0.0, 2.0]), MATRIX, None)[0]
    seen = [FiducialImageObservation(0, corners[:, 0])]
    camera = SimpleNamespace(calibration_matrix=MATRIX, distortion_coefficients=None)
    singles = SingleTagPoseSolver().solve_many(seen, camera, SIZE)
    camera.calibration_matrix = np.eye(2)
    pose = CameraPoseSolver().solve(seen, singles, camera, SIZE, {0: np.eye(4)})
    with pytest.raises(cv2.error) as raised:
        _ = pose.covariance_0
    assert "distCoeffs" not in str(raised.value)


def test_a_given_pose_that_is_not_finite_has_no_fit() -> None:
    camera, pose = _pose_core.packed_camera(MATRIX, None), np.eye(4)
    points = _field(2, wall=False).reshape(-1, 3)
    pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), MATRIX, None)[0].reshape(-1, 2)
    assert _pose_core.camera_pose(_raw(points), _raw(pixels), camera, pose) is not None
    for values in (pose, points, pixels):
        for value in (math.nan, math.inf):
            kept, values[1, 1] = values[1, 1], value
            assert _pose_core.camera_pose(_raw(points), _raw(pixels), camera, pose) is None
            values[1, 1] = kept


def test_a_lens_that_folds_back_on_itself_matches_opencv() -> None:
    points, folding = tag_object_points(SIZE), np.array([-0.5, 0.0, 0.0, 0.0])
    position = np.array([1.5, 0.3, 1.0])
    corners = cv2.projectPoints(points, np.array([2.8, 0.3, 0.1]), position, MATRIX, None)[0].reshape(4, 2)
    # Past the fold OpenCV gives up and returns the distorted point.
    given_up = cv2.undistortPoints(corners[:, None], MATRIX, folding).reshape(4, 2)
    np.testing.assert_allclose(given_up, (corners - MATRIX[:2, 2]) / MATRIX[[0, 1], [0, 1]], rtol=1e-12)
    poses, ((_, _, count, _),), _ = _pose_core.square_poses(
        _raw(corners), 1, SIZE, _pose_core.packed_camera(MATRIX, folding), math.inf
    )
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(points, corners, MATRIX, folding, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    assert count == len(tvecs) == 2
    for pose, rvec, tvec in zip(poses[0], rvecs, tvecs, strict=True):
        np.testing.assert_allclose(pose, [rvec, tvec], atol=1e-6)


@pytest.mark.parametrize("tempering", [1.0, 2.0, 3.5])
def test_two_solutions_are_weighted_by_their_tempered_likelihoods(tempering: float) -> None:
    points, camera = tag_object_points(SIZE), _pose_core.packed_camera(MATRIX, None)
    corners = cv2.projectPoints(points, np.array([2.7, 0.2, 0.1]), np.array([0.2, 0.1, 4.0]), MATRIX, None)[0]
    _, fits, transforms = _pose_core.square_poses(_raw(corners), 1, SIZE, camera, math.inf)
    costs = 4.0 * fits[0, :2] ** 2
    parts, defined = _pose_core.pair_mixtures(
        _raw(transforms), [2], _raw(points), _raw(corners), camera, 0.5, tempering, 0.1
    )
    assert defined == [2] and 0.05 < parts.weights[0, 1] < 0.45
    np.testing.assert_allclose(parts.weights[0], likelihood_weights(costs, 0.5, tempering), rtol=1e-9)


def _malformed() -> dict[str, tuple]:
    """Calls with one array of the wrong shape or length, which C would read past the end of."""

    camera, points, pixels = _pose_core.packed_camera(MATRIX, None), np.ones((16, 3)), np.ones((16, 2))
    lens, eye = np.zeros(4), np.eye(4)
    path = (_raw(eye), _raw(eye), _raw(points), _raw(pixels), camera, 1.0, 2.0, 0.1)
    calls = {
        "covariance points": (reprojection_covariances, eye, np.zeros((4, 2)), MATRIX, lens, 1.0),
        "covariance flat points": (reprojection_covariances, eye, np.zeros(3), MATRIX, lens, 1.0),
        "camera covariance pose": (camera_pose_covariance, np.eye(3), points, MATRIX, lens),
        "path pose": (mirror_path_pose, np.eye(3), None, points, None, MATRIX, lens, 1.0),
        "path mirror": (mirror_path_pose, eye, np.eye(3), points, pixels, MATRIX, lens, 1.0),
        "path pixels": (mirror_path_pose, eye, eye, points, pixels[:1], MATRIX, lens, 1.0),
        "path without pixels": (mirror_path_pose, eye, eye, points, None, MATRIX, lens, 1.0),
        "pair solutions": (solution_pairs, bytes(256), [], _raw(points), _raw(pixels), camera, 1.0),
        "angles": (center_angle_covariances, np.ones((3, 2)), MATRIX, lens, 1.0),
        "no tags": (_pose_core.camera_pose, b"", b"", camera),
        "flat given pose": (_pose_core.camera_pose, _raw(points), _raw(pixels), camera, np.eye(4).reshape(2, 8)),
        "part of a step": (lambda *given: _pose_core.path_mixture(*given, steps=bytes(10)), *path),
        "part of a tag": (_pose_core.camera_pose, _raw(points[:15]), _raw(pixels[:15]), camera),
        "too few mirror points": (_pose_core.mirrored_pose, _raw(eye), _raw(points[:3]), _raw(pixels[:3]), camera),
    }
    # Each native call with each of its arrays a value short.
    native = {
        _pose_core.square_poses: (_raw(pixels), 4, SIZE, camera, 1.0),
        _pose_core.camera_from_tag: (bytes(96), SIZE, _raw(eye)),
        _pose_core.camera_pose: (_raw(points), _raw(pixels), camera),
        _pose_core.pair_mixtures: (bytes(256), [2], _raw(points), _raw(pixels), camera, 1.0, 2.0, 0.1),
        _pose_core.path_mixture: path,
        _pose_core.mirrored_pose: (_raw(eye), _raw(points), _raw(pixels), camera),
        _pose_core.tag_angles: (_raw(pixels), camera),
        _pose_core.tag_angle_covariances: (_raw(pixels), camera, 1.0),
    }
    for function, arguments in native.items():
        for index, values in enumerate(arguments):
            if isinstance(values, bytes):
                short = (*arguments[:index], values[:-8], *arguments[index + 1 :])
                calls[f"{function.__name__} {index}"] = (function, *short)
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
    (pair,) = solution_pairs(_raw([np.eye(4)] * 2), [2], b"", b"", camera, 1.0)
    assert pair.covariances == (None, None)
    assert solution_pairs(b"", [], _raw(np.ones((4, 3))), b"", camera, 1.0) == []
    assert len(_pose_core.square_poses(b"", 0, SIZE, camera, math.inf)[1]) == 0
    assert len(_pose_core.tag_angles(b"", camera)[0]) == 0
    assert center_angle_covariances(np.empty((0, 4, 2)), MATRIX, lens, 1.0).shape == (0, 2, 2)


@pytest.mark.parametrize("layout", ["read-only", "strided", "Fortran order", "big-endian"])
def test_arrays_of_any_layout_are_accepted(layout: str) -> None:
    def laid_out(array: np.ndarray) -> np.ndarray:
        if layout == "strided":
            return np.repeat(array, 2, axis=-1)[..., ::2]
        array = array.astype(">f8") if layout == "big-endian" else np.array(array, order="F")
        array.setflags(write=layout != "read-only")
        return array

    def results(change) -> list[np.ndarray]:
        camera = SimpleNamespace(calibration_matrix=change(MATRIX), distortion_coefficients=change(LENSES["brown"]))
        observations = [FiducialImageObservation(index, change(own)) for index, own in enumerate(corners)]
        tags = {index: change(tag) for index, tag in enumerate(layout)}
        singles = SingleTagPoseSolver().solve_many(observations, camera, SIZE)
        solved = [CameraPoseSolver(100.0).solve(observations[:seen], singles, camera, SIZE, tags) for seen in (1, 3)]
        lens = camera.calibration_matrix, camera.distortion_coefficients
        path = mirror_path_pose(change(poses[0]), change(poses[1]), change(points), change(corners[0]), *lens, 1.0)
        (alone,) = reprojection_covariances(change(poses[0]), change(points), *lens, 1.0)
        angles = TagAngleSolver().solve_many(observations, camera, singles)
        return [
            *(array for single in singles for array in (single.pose_0_rvec, single.pose_1_tvec, single.covariance_1)),
            *(array for pose in solved for array in (pose.field_to_camera_0, pose.covariance_0)),
            *(array for angle in angles for array in (angle.corner_angles, angle.center_covariance)),
            path.covariance,
            alone,
        ]

    points, lens = tag_object_points(SIZE), LENSES["brown"]
    layout = [transform_matrix([3.0, y, 1.0], [0.0, 0.1 * y, math.pi]) for y in (-0.5, 0.0, 0.5)]
    from_field = invert_transform(transform_matrix([0.4, 0.2, 0.8], [0.0, 0.0, 0.1]))
    corners = []
    for tag in layout:
        seen = wpilib_points_to_opencv(
            (np.column_stack((np.zeros(4), -points[:, 0], points[:, 1])) @ tag[:3, :3].T + tag[:3, 3])
            @ from_field[:3, :3].T
            + from_field[:3, 3]
        )
        corners.append(cv2.projectPoints(seen, np.zeros(3), np.zeros(3), MATRIX, lens)[0].reshape(4, 2))
    poses = _pose_core.square_poses(_raw(corners[0]), 1, SIZE, _pose_core.packed_camera(MATRIX, lens), math.inf)[2][0]
    for given, expected in zip(results(laid_out), results(np.array), strict=True):
        np.testing.assert_array_equal(given, expected)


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
        mirror = _pose_core.mirrored_pose(_raw(np.eye(4)), _raw(points), _raw(pixels), camera)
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
            _pose_core.square_poses(bytes(64), 1, SIZE, bytes(152), math.inf)
    finally:
        _pose_core._library.cache_clear()
    assert CameraPoseSolver().solve([], [], SimpleNamespace(), SIZE, {}) is None


def test_older_python_refuses_this_library() -> None:
    """It checks only that each function it calls is there, and would call this one without the camera."""

    assert not hasattr(napa_detector._library(), "napa_pose_from_tag")


@pytest.mark.parametrize("camera_bytes", [None, 144, 160])
def test_a_library_with_another_camera_layout_is_refused(
    monkeypatch: pytest.MonkeyPatch, camera_bytes: int | None
) -> None:
    """It has every function, but would read the camera and the arguments after it wrongly."""

    current = napa_detector._library()

    class OtherLayout:
        def __getattr__(self, name: str) -> object:
            if name == "napa_pose_camera_size":
                if camera_bytes is None:
                    raise AttributeError(name)
                return lambda: camera_bytes
            return getattr(current, name)

    monkeypatch.setattr(napa_detector, "_library", lambda: OtherLayout())
    _pose_core._library.cache_clear()
    try:
        with pytest.raises(napa_detector.NativeLibraryError, match="rebuild napa-vision"):
            _pose_core.square_poses(bytes(64), 1, SIZE, bytes(152), math.inf)
    finally:
        _pose_core._library.cache_clear()
