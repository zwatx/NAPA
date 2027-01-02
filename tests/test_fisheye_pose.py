"""Poses through a fisheye lens that sees past 90 degrees, as each half of a dual fisheye camera does."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from napa_vision import (
    ArtifactProvenance,
    CalibrationError,
    CameraCalibration,
    NapaDetector,
    ProvenanceKind,
    StereoCalibration,
    VisionProcessor,
    _pose_core,
)
from napa_vision.calibration import load_calibration_data, save_calibration_data
from napa_vision.covariance import camera_pose_covariance, reprojection_covariances
from napa_vision.geometry import OPENCV_TO_WPILIB_BASIS, tag_field_corners, tag_object_points
from napa_vision.processing import estimate_rolling_shutter
from napa_vision.solvers import CameraPoseSolver, SingleTagPoseSolver, TagAngleSolver
from napa_vision.types import FiducialImageObservation
from tests._helpers import DICTIONARY

SIZE, TILE = 0.2, 1000
K = np.array([[235.0, 0.0, 499.5], [0.0, 236.0, 498.0], [0.0, 0.0, 1.0]])
LENS = np.array([0.03, -0.012, 0.004, -0.0011])  # turns back at 111.1 degrees
REACH = 111.1
CAMERA = SimpleNamespace(calibration_matrix=K, distortion_coefficients=LENS, lens_model="fisheye")
STEEP = np.array([0.075, -0.0196, 0.0061, -0.0019])  # one half of a 360 camera: turns back near 105 degrees


def _calibration(**changes) -> CameraCalibration:
    given = {
        "camera_matrix": K,
        "distortion_coefficients": LENS,
        "image_size": (TILE, TILE),
        "provenance": ArtifactProvenance(ProvenanceKind.EXAMPLE, "synthetic fisheye"),
        "lens_model": "fisheye",
    }
    return CameraCalibration(**{**given, **changes})


def _seen(points: np.ndarray, lens: np.ndarray = LENS) -> np.ndarray:
    """Kannala-Brandt written out, as cv2.fisheye.projectPoints folds points past 90 degrees back in front."""

    angle = np.arctan2(np.hypot(points[:, 0], points[:, 1]), points[:, 2])
    bent = angle * (1 + angle**2 * np.polyval(lens[::-1], angle**2))
    around = np.arctan2(points[:, 1], points[:, 0])
    return np.column_stack([K[0, 0] * bent * np.cos(around), K[1, 1] * bent * np.sin(around)]) + K[:2, 2]


def _facing(angle: float, around: float, distance: float, tilt: np.ndarray) -> np.ndarray:
    """A tag's pose in the camera: seen this many degrees off axis, turned by a rotation vector."""

    a, b = np.radians([angle, around])
    ahead = np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)])
    right = np.cross([0.0, 1.0, 0.0], ahead)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(ahead, right), ahead]) @ cv2.Rodrigues(np.asarray(tilt, float))[0]
    pose[:3, :3] = pose[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = distance * ahead
    return pose


def _through(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]


def _observation(corners: np.ndarray, tag_id: int = 7) -> FiducialImageObservation:
    return FiducialImageObservation(tag_id=tag_id, corners=corners)


def _angle(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(cv2.Rodrigues(first.T @ second)[0]))


@pytest.mark.parametrize("angle", [0.0, 30.0, 60.0, 80.0, 89.0, 90.0, 91.0, 100.0])
@pytest.mark.parametrize("around", [0.0, 70.0, 135.0, 260.0])
def test_a_tag_is_placed_where_it_is_at_every_angle(angle: float, around: float) -> None:
    truth = _facing(angle, around, 0.9, [0.5, -0.3, 0.4])
    points = _through(truth, tag_object_points(SIZE))
    if angle == 90.0:
        assert points[:, 2].min() < 0 < points[:, 2].max()
    found = SingleTagPoseSolver().solve(_observation(_seen(points)), CAMERA, SIZE)
    assert found.error_0 < 1e-6 < found.error_1
    np.testing.assert_allclose(found.pose_0_tvec.ravel(), truth[:3, 3], atol=1e-7)
    assert _angle(cv2.Rodrigues(found.pose_0_rvec)[0], truth[:3, :3]) < 1e-6
    assert found.distance == pytest.approx(0.9)
    # Its second pose is another low point: as near and on the same side.
    assert np.linalg.norm(found.pose_1_tvec.ravel() - truth[:3, 3]) < 0.1


def test_near_the_centre_poses_match_opencv() -> None:
    random = np.random.default_rng(4)
    for _ in range(20):
        truth = _facing(random.uniform(0, 50), random.uniform(0, 360), 1.2, random.normal(0, 0.4, 3))
        corners = _seen(_through(truth, tag_object_points(SIZE))) + random.normal(0, 0.1, (4, 2))
        found = SingleTagPoseSolver(math.inf).solve(_observation(corners), CAMERA, SIZE)
        flat = cv2.fisheye.undistortPoints(corners.reshape(-1, 1, 2), K, LENS)
        _, _, translations, _ = cv2.solvePnPGeneric(
            tag_object_points(SIZE), flat, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        # Not the same minimum: theirs is on the plane z = 1, NAPA's on one facing the tag.
        assert min(np.linalg.norm(t - found.pose_0_tvec) for t in translations) < 0.02


def test_a_tag_with_a_corner_out_of_sight_has_no_pose() -> None:
    edge = K[0, 2] + K[0, 0] * 1.9391 * (1 + 1.9391**2 * np.polyval(LENS[::-1], 1.9391**2))
    past = np.array([[edge - 60, 480], [edge + 20, 480], [edge + 20, 540], [edge - 60, 540]])
    solver = SingleTagPoseSolver(math.inf)
    assert solver.solve(_observation(past), CAMERA, SIZE) is None
    assert solver.solve(_observation(past - [60, 0]), CAMERA, SIZE) is not None
    beyond = np.array([[0.1, 0.0, math.cos(math.radians(REACH + 2))]])
    beyond[0, 0] = math.sin(math.radians(REACH + 2))
    fit = _pose_core.camera_pose(
        np.tile(beyond, (4, 1)).tobytes(), bytes(64), _pose_core.packed_camera(K, LENS, "fisheye"), np.eye(4)
    )
    assert math.isinf(fit.tag_errors[0])


def test_every_angle_up_to_the_turning_point_has_its_direction() -> None:
    """Newton's steps from a strong polynomial's own value start past its turning point."""

    strong = np.array([0.12, -0.02, -0.002, 0.0])
    angles = np.linspace(0, np.pi, 20001)
    slope = 1 + angles**2 * (3 * strong[0] + angles**2 * (5 * strong[1] + angles**2 * 7 * strong[2]))
    last = angles[np.argmax(slope <= 0)]
    assert last * (1 + last**2 * np.polyval(strong[::-1], last**2)) > last
    camera = _pose_core.packed_camera(K, strong, "fisheye")
    for angle in np.linspace(0.05, last - 0.06, 40):
        pose = _facing(math.degrees(angle), 30.0, 3.0, [0.4, 0.2, 0.1])
        points = _through(pose, tag_object_points(SIZE))
        fits, transforms = _pose_core.square_poses(_seen(points, strong).tobytes(), 1, SIZE, camera, 5.0)[1:]
        assert fits[0, 2] > 0, math.degrees(angle)
        np.testing.assert_allclose(transforms[0, 0], pose, atol=1e-5)


@pytest.mark.parametrize(
    "lens, turn, below, past",
    [
        ([4.0, -6.6166, 2.6544, 0.0], 45.84, 41.0, 85.0),
        ([-2 / 3, 1 / 5 - 1e-5, 0.0, 0.0], 57.09, 54.0, 62.0),  # turns back for only 0.4 degrees
    ],
)
def test_nothing_is_seen_past_the_first_turn_of_a_lens_that_rises_again(
    lens: list[float], turn: float, below: float, past: float
) -> None:
    bends = np.array(lens)
    camera = SimpleNamespace(calibration_matrix=K, distortion_coefficients=bends, lens_model="fisheye")
    angles = np.radians(np.linspace(0, 90, 90001))
    radius = angles * (1 + angles**2 * np.polyval(bends[::-1], angles**2))
    first = np.argmax(np.diff(radius) < 0)
    assert math.degrees(angles[first]) == pytest.approx(turn, abs=0.01)
    assert radius[-1] > radius[first]
    small = tag_object_points(SIZE / 4)
    truth = _facing(below, 30.0, 2.0, [0.3, 0.2, 0.1])
    found = SingleTagPoseSolver().solve(_observation(_seen(_through(truth, small), bends)), camera, SIZE / 4)
    np.testing.assert_allclose(found.pose_0_tvec.ravel(), truth[:3, 3], atol=1e-5)
    corners = _seen(_through(_facing(past, 30.0, 2.0, [0.3, 0.2, 0.1]), small), bends)
    assert np.hypot(*((corners - K[:2, 2]) / K[[0, 1], [0, 1]]).T).min() > radius[first]
    assert SingleTagPoseSolver(math.inf).solve(_observation(corners), camera, SIZE / 4) is None


def test_a_tag_centred_behind_the_camera_has_no_pose() -> None:
    """Its corners are all in sight, 102 degrees off the axis, but no lens sees its centre, 180 degrees off it."""

    behind = np.eye(4)
    behind[:3, 3] = [0.0, 0.0, -0.03]
    corners = _seen(_through(behind, tag_object_points(SIZE)))
    found = SingleTagPoseSolver(math.inf).solve(_observation(corners), CAMERA, SIZE)
    assert found is None or found.pose_0_tvec[2, 0] > 0


def _outside(truth: np.ndarray, found: np.ndarray, covariance: np.ndarray) -> bool:
    """Whether the true pose is outside the 95% range the covariance states."""

    turn = cv2.Rodrigues(truth[:3, :3] @ found[:3, :3].T)[0].ravel()
    miss = np.concatenate([truth[:3, 3] - found[:3, 3], turn])
    return float(miss @ np.linalg.solve(covariance, miss)) > 12.592  # chi-square, 6 degrees of freedom


@pytest.mark.parametrize("angle", [30.0, 75.0, 90.0, 101.0])
def test_a_tags_stated_uncertainty_holds_to_the_rim(angle: float) -> None:
    random, noise, outside = np.random.default_rng(5), 0.01, 0
    camera = SimpleNamespace(calibration_matrix=K, distortion_coefficients=STEEP, lens_model="fisheye")
    solver = SingleTagPoseSolver(corner_noise_px=noise)
    for around in np.linspace(0, 360, 400):
        truth = _facing(angle, around, 2.0, [0.1, 0.1, 0.3])
        clean = _seen(_through(truth, tag_object_points(SIZE)), STEEP)
        found = solver.solve(_observation(clean + random.normal(0, noise, (4, 2))), camera, SIZE)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(found.pose_0_rvec)[0], found.pose_0_tvec.ravel()
        outside += _outside(truth, pose, found.covariance_0)
    assert outside <= 20  # 5%, and fewer in practice as covariances carry some slack


def test_several_tags_stated_uncertainty_holds_at_the_rim() -> None:
    random, noise, outside = np.random.default_rng(6), 0.05, 0
    camera = SimpleNamespace(calibration_matrix=K, distortion_coefficients=STEEP, lens_model="fisheye")
    layout, clean = {}, {}
    for tag_id, heading in enumerate([-100.0, -95.0, 95.0, 100.0]):
        h = math.radians(heading)
        layout[tag_id] = np.eye(4)
        layout[tag_id][:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, h + math.pi + 0.3]))[0]
        layout[tag_id][:3, 3] = [2.5 * math.cos(h), 2.5 * math.sin(h), 0.1 * tag_id]
        points = tag_field_corners(layout[tag_id], SIZE) @ OPENCV_TO_WPILIB_BASIS[:3, :3]
        clean[tag_id] = _seen(points, STEEP)
    solver = CameraPoseSolver(corner_noise_px=noise)
    for _ in range(300):
        seen = [_observation(c + random.normal(0, noise, (4, 2)), i) for i, c in clean.items()]
        found = solver.solve(seen, [], camera, SIZE, layout)
        assert found.tag_ids == list(layout)
        outside += _outside(np.eye(4), found.field_to_camera_0, found.covariance_0)
    assert outside <= 15


def _room() -> dict[int, np.ndarray]:
    """Tags on a room's walls, facing in, in the field's axes."""

    layout = {}
    for tag_id, heading in enumerate([0.0, 50.0, 95.0, 150.0, 210.0, 265.0, 310.0]):
        h = math.radians(heading)
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, h + math.pi]))[0]
        pose[:3, 3] = [2 * math.cos(h), 2 * math.sin(h), 0.3 * (tag_id % 3) - 0.3]
        layout[tag_id] = pose
    return layout


def _view(layout: dict[int, np.ndarray], field_to_camera: np.ndarray, size: float = SIZE) -> dict[int, np.ndarray]:
    """The corners of the layout's tags wholly within 104 degrees of the camera's axis."""

    seen = {}
    for tag_id, field_to_tag in layout.items():
        points = _through(np.linalg.inv(field_to_camera), tag_field_corners(field_to_tag, size))
        points = points @ OPENCV_TO_WPILIB_BASIS[:3, :3]
        if np.all(points[:, 2] > math.cos(math.radians(104)) * np.linalg.norm(points, axis=1)):
            seen[tag_id] = _seen(points)
    return seen


def _standing(yaw: float, pitch: float = 0.1, at: tuple[float, float, float] = (0.2, -0.3, 0.1)) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0] @ cv2.Rodrigues(np.array([0.0, pitch, 0.0]))[0]
    pose[:3, 3] = at
    return pose


@pytest.mark.parametrize("yaw", np.linspace(0, 6, 9))
def test_tags_all_around_place_the_camera(yaw: float) -> None:
    layout, truth = _room(), _standing(yaw)
    seen = _view(layout, truth)
    assert len(seen) >= 3
    solver = CameraPoseSolver()
    found = solver.solve([_observation(c, i) for i, c in seen.items()], [], CAMERA, SIZE, layout)
    assert found.tag_ids == list(seen)
    np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-6)
    assert found.error_0 < 1e-5
    assert np.all(np.linalg.eigvalsh(found.covariance_0) > 0)


def test_tags_only_behind_the_image_plane_place_the_camera() -> None:
    """Every tag past 90 degrees: z < 0 is in front of this camera."""

    truth = _standing(0.0, 0.0, (0.0, 0.0, 0.0))
    layout = {}
    for tag_id, heading in enumerate([97.0, -97.0]):
        h = math.radians(heading)
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, h + math.pi + 0.3]))[0]
        pose[:3, 3] = [1.5 * math.cos(h), 1.5 * math.sin(h), 0.1]
        layout[tag_id] = pose
    seen = _view(layout, truth)
    assert len(seen) == 2
    observations = [_observation(c, i) for i, c in seen.items()]
    found = CameraPoseSolver().solve(observations, [], CAMERA, SIZE, layout)
    np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-6)
    alone = observations[:1]
    singles = SingleTagPoseSolver().solve_many(alone, CAMERA, SIZE)
    found = CameraPoseSolver().solve(alone, singles, CAMERA, SIZE, layout)
    np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-6)


def test_a_tag_out_of_sight_leaves_the_others_their_pose() -> None:
    layout, truth = _room(), _standing(0.0)
    seen = _view(layout, truth)
    solver = CameraPoseSolver()
    first = next(iter(seen))
    seen[first] = seen[first] + 5000
    found = solver.solve([_observation(c, i) for i, c in seen.items()], [], CAMERA, SIZE, layout)
    np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-6)
    assert first not in found.tag_ids
    assert "fisheye" in solver.last_diagnostics.rejected_tag_reasons[first]
    gone = [_observation(c + 5000, i) for i, c in seen.items()]
    assert solver.solve(gone, [], CAMERA, SIZE, layout) is None
    assert "fisheye" in solver.last_diagnostics.rejection_reason
    assert "OpenCV" not in solver.last_diagnostics.rejection_reason


def test_a_misread_tag_is_removed() -> None:
    layout, truth = _room(), _standing(0.4)
    seen = _view(layout, truth)
    wrong = list(seen)[1]
    seen[wrong] = seen[wrong] + [25.0, -15.0]
    found = CameraPoseSolver().solve([_observation(c, i) for i, c in seen.items()], [], CAMERA, SIZE, layout)
    assert wrong not in found.tag_ids
    np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-6)


@pytest.mark.parametrize("yaw", np.linspace(0, 6, 9))
@pytest.mark.parametrize("fault", ["moved", "another tag's place"])
def test_a_badly_wrong_tag_is_removed(yaw: float, fault: str) -> None:
    layout, truth = _room(), _standing(yaw)
    clean = _view(layout, truth)
    for wrong in clean:
        seen = dict(clean)
        other = next(tag_id for tag_id in clean if tag_id != wrong)
        seen[wrong] = clean[wrong] + [250.0, 0.0] if fault == "moved" else clean[other] + 1.0
        solver = CameraPoseSolver()
        found = solver.solve([_observation(c, i) for i, c in seen.items()], [], CAMERA, SIZE, layout)
        assert found is not None, (wrong, solver.last_diagnostics.rejection_reason)
        assert found.tag_ids == [tag_id for tag_id in seen if tag_id != wrong]
        np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-5)
        assert wrong in solver.last_diagnostics.rejected_tag_reasons


@pytest.mark.parametrize("wrong", [0, 1, 2])
@pytest.mark.parametrize("shift", [(30.0, 0.0), (0.0, 30.0), (-30.0, 0.0), (0.0, -30.0)])
def test_a_moderately_wrong_tag_among_three_is_removed(wrong: int, shift: tuple[float, float]) -> None:
    """A pose between all three can keep each one's error under the limit, hundreds of millimetres off."""

    layout, truth = _room(), _standing(0.0)
    clean = _view(layout, truth)
    seen = {tag_id: clean[tag_id] + (shift if tag_id == wrong else 0.0) for tag_id in (0, 1, 2)}
    solver = CameraPoseSolver()
    found = solver.solve([_observation(c, i) for i, c in seen.items()], [], CAMERA, SIZE, layout)
    assert found.tag_ids == [tag_id for tag_id in seen if tag_id != wrong]
    np.testing.assert_allclose(found.field_to_camera_0, truth, atol=1e-5)
    assert wrong in solver.last_diagnostics.rejected_tag_reasons


@pytest.mark.parametrize("noise", [0.3, 1.0])
def test_noise_does_not_cost_good_tags(noise: float) -> None:
    random, layout, lost = np.random.default_rng(8), _room(), 0
    views = [_view(layout, _standing(yaw)) for yaw in np.linspace(0, 6, 9)]
    for clean in views * 20:
        three = sorted(random.choice(list(clean), 3, replace=False))
        seen = [_observation(clean[i] + random.normal(0, noise, (4, 2)), int(i)) for i in three]
        found = CameraPoseSolver().solve(seen, [], CAMERA, SIZE, layout)
        lost += found.tag_ids != three
    assert lost <= 2  # of 180


@pytest.mark.parametrize("angle", [20.0, 75.0, 90.0, 99.0])
def test_covariances_match_the_scatter_of_noisy_poses(angle: float) -> None:
    random, noise = np.random.default_rng(int(angle)), 0.1
    truth = _facing(angle, 200.0, 0.7, [0.7, 0.5, 0.2])
    clean = _seen(_through(truth, tag_object_points(SIZE)))
    poses = SingleTagPoseSolver(math.inf, corner_noise_px=noise).solve_many(
        [_observation(clean + random.normal(0, noise, (4, 2))) for _ in range(3000)], CAMERA, SIZE
    )
    found = np.cov(np.array([pose.pose_0_tvec.ravel() for pose in poses]).T)
    covariance = reprojection_covariances(truth, tag_object_points(SIZE), K, LENS, noise, lens_model="fisheye")[0]
    spread = np.linalg.eigvals(np.linalg.solve(covariance[:3, :3], found)).real
    assert np.all((spread > 0.85) & (spread < 1.2)), spread
    own = SingleTagPoseSolver(corner_noise_px=noise).solve(_observation(clean), CAMERA, SIZE)
    assert np.all(np.linalg.eigvalsh(own.covariance_0) > 0)


def test_the_public_covariance_takes_the_lens_model() -> None:
    layout, truth = _room(), _standing(1.0)
    seen = _view(layout, truth)
    points = np.concatenate([tag_field_corners(layout[i], SIZE) for i in seen])
    found = CameraPoseSolver().solve([_observation(c, i) for i, c in seen.items()], [], CAMERA, SIZE, layout)
    own = camera_pose_covariance(truth, points, K, LENS, lens_model="fisheye")
    np.testing.assert_allclose(own.covariance, found.covariance_0, rtol=1e-3, atol=1e-12)
    with pytest.raises(ValueError, match="lens_model"):
        camera_pose_covariance(truth, points, K, LENS, lens_model="kannala")


def test_tag_angles_are_unknown_from_90_degrees_on() -> None:
    def solve(angle: float):
        seen = _observation(_seen(_through(_facing(angle, 0.0, 1.0, [0.2, 0.3, 0.0]), tag_object_points(SIZE))))
        single = SingleTagPoseSolver().solve(seen, CAMERA, SIZE)
        return TagAngleSolver().solve(seen, CAMERA, single)

    inside = solve(60.0)
    assert np.isfinite(inside.corner_angles).all() and inside.center_covariance is not None
    assert inside.center_tx == pytest.approx(math.radians(60), abs=0.02)
    past = solve(97.0)
    assert np.isnan(past.corner_angles).all() and math.isnan(past.center_tx)
    assert past.center_covariance is None
    np.testing.assert_allclose(past.camera_to_tag_translation[0], math.cos(math.radians(97)), atol=1e-6)


def test_a_corner_at_exactly_90_degrees_has_no_angles() -> None:
    """Rounding can put it a hair to either side."""

    camera = _pose_core.packed_camera(K, LENS, "fisheye")
    around = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    corners = _seen(np.column_stack([np.cos(around), np.sin(around), np.zeros(400)]))
    angles, centres = _pose_core.tag_angles(corners.tobytes(), camera)
    assert np.isnan(angles).all() and np.isnan(centres).all()
    inside = np.column_stack([np.cos(around), np.sin(around), np.full(400, 1e-6)])
    assert np.isfinite(_pose_core.tag_angles(_seen(inside).tobytes(), camera)[0]).all()


def test_calibration_files_keep_the_lens_model(tmp_path: Path) -> None:
    path = tmp_path / "fisheye.json"
    save_calibration_data(path, _calibration())
    assert json.loads(path.read_text())["lens_model"] == "fisheye"
    loaded = load_calibration_data(path)
    assert loaded.lens_model == "fisheye"
    np.testing.assert_array_equal(loaded.distortion_coefficients, LENS)
    save_calibration_data(path, _calibration(lens_model="brown_conrady"))
    assert "lens_model" not in json.loads(path.read_text())
    with pytest.warns(UserWarning, match="lens_model"):
        assert load_calibration_data(path).lens_model == "brown_conrady"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"lens_model": "kb4"}, "lens_model"),
        ({"lens_model": None}, "lens_model"),
        ({"lens_model": ["fisheye"]}, "lens_model"),
        ({"distortion_coefficients": np.zeros(5)}, "4 finite"),
        ({"distortion_coefficients": np.array([0.1, 0.0, np.nan, 0.0])}, "4 finite"),
        ({"camera_matrix": K + np.array([[0, 0.5, 0], [0, 0, 0], [0, 0, 0]])}, "skew"),
    ],
)
def test_bad_fisheye_calibrations_are_refused(tmp_path: Path, changes: dict, message: str) -> None:
    with pytest.raises(CalibrationError, match=message):
        _calibration(**changes)
    path = tmp_path / "bad.json"
    save_calibration_data(path, _calibration())
    data = json.loads(path.read_text())
    data.update({key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in changes.items()})
    path.write_text(json.dumps(data))
    with pytest.raises(CalibrationError, match=message):
        load_calibration_data(path)


def _saved_without_model(path: Path, **changes) -> Path:
    save_calibration_data(path, _calibration(**changes))
    data = json.loads(path.read_text())
    data.pop("lens_model", None)
    path.write_text(json.dumps(data))
    return path


def test_a_fisheye_file_without_its_model_warns(tmp_path: Path) -> None:
    path = _saved_without_model(tmp_path / "wide.json")
    with pytest.warns(UserWarning, match='"lens_model": "fisheye"') as caught:
        assert load_calibration_data(path).lens_model == "brown_conrady"
    assert caught[0].filename == __file__


@pytest.mark.parametrize("quiet", ["named fisheye", "named standard", "five numbers", "ordinary width", "no size"])
def test_other_files_load_without_a_warning(tmp_path: Path, quiet: str) -> None:
    path = tmp_path / "camera.json"
    if quiet == "five numbers":
        _saved_without_model(path, distortion_coefficients=np.zeros(5), lens_model="brown_conrady")
    elif quiet == "ordinary width":
        _saved_without_model(path, camera_matrix=K * [[2.0, 1, 1], [1, 2.0, 1], [1, 1, 1]])
    else:
        data = json.loads(_saved_without_model(path).read_text())
        if quiet == "no size":
            del data["image_size"]
        else:
            data["lens_model"] = "fisheye" if quiet == "named fisheye" else "brown_conrady"
        path.write_text(json.dumps(data))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_calibration_data(path)


def test_what_cannot_use_a_fisheye_says_so() -> None:
    with pytest.raises(CalibrationError, match="fisheye"):
        StereoCalibration(
            left=_calibration(),
            right=_calibration(),
            rig_to_left=np.eye(4),
            rig_to_right=np.eye(4),
            provenance=ArtifactProvenance(ProvenanceKind.EXAMPLE, "synthetic fisheye"),
        )
    with pytest.raises(ValueError, match="fisheye"):
        estimate_rolling_shutter([], calibration=_calibration(), tag_size_m=SIZE)


@pytest.mark.parametrize(
    "matrix, lens",
    [
        (K[:2], LENS),
        (K, np.zeros(5)),
        (K, LENS.reshape(2, 2)),
        (K, np.array([0.1, math.nan, 0.0, 0.0])),
        (K, np.array([0.1, 0.0, math.inf, 0.0])),
        (K * [[math.nan, 1, 1], [1, 1, 1], [1, 1, 1]], LENS),
        (K * [[-1, 1, 1], [1, 1, 1], [1, 1, 1]], LENS),
        (K + [[0, 0.5, 0], [0, 0, 0], [0, 0, 0]], LENS),
        (K + [[0, 0, 0], [0, 0, 0], [0.1, 0, 0]], LENS),
    ],
)
def test_a_bad_fisheye_camera_is_refused(matrix: np.ndarray, lens: np.ndarray) -> None:
    with pytest.raises(ValueError, match="fisheye"):
        _pose_core.packed_camera(matrix, lens, "fisheye")


def test_the_detector_refuses_a_fisheye_with_skew() -> None:
    skewed = K + [[0, 0.5, 0], [0, 0, 0], [0, 0, 0]]
    with pytest.raises(ValueError, match="skew"):
        NapaDetector(camera=(skewed, LENS, "fisheye"))
    NapaDetector(camera=(skewed, LENS)).close()


def _render(poses: dict[int, np.ndarray]) -> np.ndarray:
    """Tags seen by the whole lens, 3x3 samples a pixel, each sent along its own ray to the tags' planes."""

    grid = (np.arange(3 * TILE) + 0.5) / 3 - 0.5
    u, v = np.meshgrid((grid - K[0, 2]) / K[0, 0], (grid - K[1, 2]) / K[1, 1])
    bent, angles = np.hypot(u, v), np.linspace(0, math.radians(REACH - 1), 4000)
    angle = np.interp(bent, angles * (1 + angles**2 * np.polyval(LENS[::-1], angles**2)), angles, right=np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        across = np.where(bent > 0, np.sin(angle) / bent, 1.0)
    rays = np.stack([u * across, v * across, np.cos(angle)], -1)
    light = np.full(u.shape, 110.0)
    for tag_id, pose in poses.items():
        art = np.full((400, 400), 235, np.uint8)
        art[40:360, 40:360] = np.maximum(cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 320, borderBits=1), 20)
        ray = rays @ pose[:3, :3]
        camera = -pose[:3, :3].T @ pose[:3, 3]
        with np.errstate(invalid="ignore", divide="ignore"):
            far = -camera[2] / ray[..., 2]
            x, y = camera[0] + far * ray[..., 0], camera[1] + far * ray[..., 1]
            column, row = (0.5 + x / SIZE * 0.8) * 400, (0.5 - y / SIZE * 0.8) * 400
            on = (far > 0) & (column >= 0) & (column < 400) & (row >= 0) & (row < 400)
        light[on] = art[row[on].astype(int), column[on].astype(int)]
    return np.rint(light.reshape(TILE, 3, TILE, 3).mean((1, 3))).astype(np.uint8)


@pytest.mark.parametrize("fit_tag_edges", [False, True])
def test_a_rendered_frame_gives_poses_past_90_degrees(fit_tag_edges: bool) -> None:
    truth = {
        3: _facing(5.0, 20.0, 0.6, [0.4, 0.3, 0.1]),
        11: _facing(78.0, 180.0, 0.6, [0.3, -0.3, 0.1]),  # bowed by more than half a cell
        19: _facing(90.0, 0.0, 1.0, [0.3, 0.4, 0.1]),
        42: _facing(95.0, 90.0, 1.3, [-0.3, 0.3, 0.1]),
    }
    calibration = _calibration()
    with NapaDetector(camera=calibration, min_tag_px=16, fit_tag_edges=fit_tag_edges) as detector:
        processor = VisionProcessor(detector=detector, calibration=calibration, tag_size_m=SIZE)
        result = processor.process(_render(truth), timestamp=0.0)
    found = {pose.tag_id: pose for pose in result.single_tag_poses}
    assert set(found) == set(truth)
    for tag_id, pose in truth.items():
        miss = np.linalg.norm(found[tag_id].pose_0_tvec.ravel() - pose[:3, 3])
        assert miss < 0.01, (tag_id, miss)
        assert _angle(cv2.Rodrigues(found[tag_id].pose_0_rvec)[0], pose[:3, :3]) < math.radians(3), tag_id


def test_bowed_tags_keep_their_corner_order() -> None:
    """Each is bowed by more than half a cell, and turned in its plane by another quarter."""

    truth = {}
    for turn, tag_id in enumerate([3, 11, 19, 42]):
        truth[tag_id] = _facing(78.0, 90.0 * turn + 20.0, 0.6, [0.3, -0.3, 0.1])
        truth[tag_id][:3, :3] = truth[tag_id][:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, turn * math.pi / 2]))[0]
    with NapaDetector(camera=_calibration(), min_tag_px=16) as detector:
        found = {tag.tag_id: tag.corners for tag in detector.detect(_render(truth))}
    assert set(found) == set(truth)
    for tag_id, pose in truth.items():
        np.testing.assert_allclose(found[tag_id], _seen(_through(pose, tag_object_points(SIZE))), atol=1.5)
