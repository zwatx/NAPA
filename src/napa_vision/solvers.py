from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache, partial
from numbers import Real
from typing import Any, NamedTuple, Protocol

import numpy as np

from . import _import_cv2, _pose_core
from .covariance import (
    DEFAULT_CORNER_NOISE_PX,
    Distributions,
    _mirror_path,
    _packed_camera,
    solution_pairs,
    validate_corner_noise,
)
from .geometry import (
    WPILIB_TO_OPENCV_ROTATION,
    _check_tag_size,
    _rebased_to_wpilib,
    _rigid_transform,
    rvec_tvec_to_transform,
    tag_field_corners,
    tag_object_points,
    wpilib_points_to_opencv,
)
from .types import (
    CameraPoseBounds,
    CameraPoseObservation,
    FiducialImageObservation,
    PoseSolveDiagnostics,
    SingleTagPoseObservation,
    TagAngleObservation,
)

_OPENCV_FROM_WPILIB = WPILIB_TO_OPENCV_ROTATION.tobytes()
_NO_CORNERS = np.full(8, np.nan).tobytes()


class CameraGeometry(Protocol):
    """The image geometry solvers need, independent of capture configuration.

    A camera may also have a ``lens_model``, as ``CameraCalibration`` does; without one it is ``"brown_conrady"``.
    """

    @property
    def calibration_matrix(self) -> np.ndarray: ...

    @property
    def distortion_coefficients(self) -> np.ndarray: ...


def _lens_model(camera: object) -> str:
    return getattr(camera, "lens_model", "brown_conrady")


def _packed(camera: CameraGeometry) -> bytes | None:
    return _pose_core.packed_camera(camera.calibration_matrix, camera.distortion_coefficients, _lens_model(camera))


class _FieldTag(NamedTuple):
    """A layout tag's checked transform and its corners in the field, in WPILib's axes and in OpenCV's, as bytes."""

    field_to_tag: bytes
    corners: bytes
    opencv_corners: bytes


@lru_cache(maxsize=1024, typed=True)
def _checked_field_tag(layout: bytes, shape: tuple[int, ...], tag_size_m: float, tag_id: int) -> _FieldTag:
    field_to_tag = _rigid_transform(np.frombuffer(layout).reshape(shape), f"tag_layout[{tag_id}]")
    corners = tag_field_corners(field_to_tag, tag_size_m)
    return _FieldTag(field_to_tag.tobytes(), corners.tobytes(), wpilib_points_to_opencv(corners).tobytes())


def _field_tag(tag_layout: dict[int, np.ndarray], tag_id: int, tag_size_m: float) -> _FieldTag:
    """A tag from the layout, cached by the transform's bytes, so a layout edited in place is read afresh."""

    transform = np.asarray(tag_layout[tag_id], dtype=np.float64)
    return _checked_field_tag(transform.tobytes(), transform.shape, tag_size_m, tag_id)


class _SingleTagCovariances:
    """Covariances of every tag from one ``solve_many`` call, computed together the first time any is read."""

    def __init__(self, transforms: np.ndarray, *inputs: Any) -> None:
        self._inputs: tuple | None = (transforms, *inputs)  # as solution_pairs takes them, but for the array
        self._results: list[Distributions] = []

    def __call__(self, index: int) -> Distributions:
        # Read the inputs once: another thread may consume them meanwhile. Results are published before inputs clear.
        inputs = self._inputs
        if inputs is not None:
            transforms, *others = inputs
            self._results = solution_pairs(transforms.tobytes(), *others)
            self._inputs = None
        return self._results[index]


class _CenterAngleCovariances:
    """Centre-angle covariances of every tag from one ``TagAngleSolver.solve_many`` call, computed on first read."""

    def __init__(self, *inputs: Any) -> None:
        self._inputs: tuple | None = inputs  # as _pose_core.tag_angle_covariances takes them
        self._results = np.empty((0, 2, 2))

    def __call__(self, index: int) -> np.ndarray | None:
        inputs = self._inputs
        if inputs is not None:
            results = _pose_core.tag_angle_covariances(*inputs)
            results.setflags(write=False)
            self._results = results
            self._inputs = None
        result = self._results[index]
        return result if _all_finite(result) else None


def _single_tag_camera_distributions(
    field_to_cameras: bytes, field_corners: bytes, corners: bytes, camera: bytes, corner_noise_px: float
) -> Distributions:
    """The camera's two poses in the field, each covering the other; solutions are inverted exactly before mixing."""

    (pair,) = solution_pairs(
        field_to_cameras,
        [2],
        field_corners,
        corners,
        camera,
        corner_noise_px,
        inverse=True,
        opencv_from_camera=_OPENCV_FROM_WPILIB,
    )
    return pair


def _multi_tag_distributions(
    tags: Sequence[_FieldTag], corners: bytes, camera_from_points: np.ndarray, camera: bytes, corner_noise_px: float
) -> Distributions:
    """The camera's pose in the field, following the error surface toward a planar target's mirror solution."""

    points = b"".join([tag.opencv_corners for tag in tags])
    mirror = _pose_core.mirrored_pose(camera_from_points.tobytes(), points, corners, camera)
    return _mirror_path(
        _rebased_to_wpilib(camera_from_points).tobytes(),
        None if mirror is None else _rebased_to_wpilib(mirror).tobytes(),
        b"".join([tag.corners for tag in tags]),
        corners,
        camera,
        corner_noise_px,
        opencv_from_camera=_OPENCV_FROM_WPILIB,
        inverse=True,
    )


def _all_finite(array: np.ndarray) -> bool:
    """``np.isfinite(array).all()``, several times faster for the few numbers of one tag or vector."""

    return all(map(math.isfinite, np.asarray(array).ravel().tolist()))


def _tag_corners(observations: Sequence[FiducialImageObservation]) -> bytes:
    """The tags' corners, with NaN for a tag whose corners are not 4x2."""

    corners = [np.asarray(observation.corners, dtype=np.float64) for observation in observations]
    return b"".join([own.tobytes() if own.shape == (4, 2) else _NO_CORNERS for own in corners])


def _rms(mean_squares: Sequence[float]) -> tuple[list[float], float]:
    """Each tag's RMS corner error and all of theirs, from each one's mean square."""

    return [math.sqrt(value) for value in mean_squares], math.sqrt(sum(mean_squares) / len(mean_squares))


class SingleTagPoseSolver:
    """Solve each tag's two planar (IPPE) poses, with covariances for ``corner_noise_px`` of corner noise.

    The error limit must be positive; infinity disables the cutoff.
    """

    def __init__(
        self, max_reprojection_error_px: float = 5.0, *, corner_noise_px: float = DEFAULT_CORNER_NOISE_PX
    ) -> None:
        if (
            isinstance(max_reprojection_error_px, bool)
            or not isinstance(max_reprojection_error_px, Real)
            or math.isnan(max_reprojection_error_px)
            or max_reprojection_error_px <= 0.0
        ):
            raise ValueError("max_reprojection_error_px must be greater than zero and not NaN")
        self.max_reprojection_error_px = max_reprojection_error_px
        self.corner_noise_px = validate_corner_noise(corner_noise_px)

    def solve(
        self,
        observation: FiducialImageObservation,
        camera: CameraGeometry,
        tag_size_m: float,
    ) -> SingleTagPoseObservation | None:
        """Return the tag's pose, or ``None`` when no solution is in front of the camera within the error limit."""

        return self.solve_many([observation], camera, tag_size_m)[0]

    def solve_many(
        self,
        observations: Sequence[FiducialImageObservation],
        camera: CameraGeometry,
        tag_size_m: float,
    ) -> list[SingleTagPoseObservation | None]:
        """Solve every tag. Results match ``observations`` by index.

        Covariances are deferred: the first one read computes every tag's in one batch.
        """

        object_points = tag_object_points(tag_size_m)
        if not observations:
            return []
        corners = _tag_corners(observations)
        packed = _packed(camera)
        if packed is None:
            return [None] * len(observations)
        poses, fits, transforms = _pose_core.square_poses(
            corners, len(observations), tag_size_m, packed, self.max_reprojection_error_px
        )
        fits, solved = fits.tolist(), poses.tobytes()
        covariances = _SingleTagCovariances(
            transforms, [int(fit[2]) for fit in fits], object_points.tobytes(), corners, packed, self.corner_noise_px
        )
        results: list[SingleTagPoseObservation | None] = []
        for index, (observation, (error_0, error_1, count, distance)) in enumerate(
            zip(observations, fits, strict=True)
        ):
            if count == 0:
                results.append(None)
                continue
            both, start = count == 2, 96 * index  # a tag has two poses of six numbers
            results.append(
                SingleTagPoseObservation(
                    tag_id=observation.tag_id,
                    pose_0_rvec=poses[index, 0, 0],
                    pose_0_tvec=poses[index, 0, 1],
                    error_0=error_0,
                    pose_1_rvec=poses[index, 1, 0] if both else None,
                    pose_1_tvec=poses[index, 1, 1] if both else None,
                    error_1=error_1 if both else None,
                    distance=distance,
                    _source=partial(covariances, index),
                    _solved=(solved[start : start + 48], solved[start + 48 : start + 96] if both else None),
                )
            )
        return results


class CameraPoseSolver:
    """Estimate a WPILib field pose with tag-level quality diagnostics."""

    def __init__(
        self,
        max_reprojection_error_px: float = 5.0,
        *,
        max_tag_reprojection_error_px: float | None = None,
        bounds: CameraPoseBounds | None = None,
        max_outlier_iterations: int = 8,
        ransac_iterations: int = 100,
        corner_noise_px: float = DEFAULT_CORNER_NOISE_PX,
    ) -> None:
        if (
            isinstance(max_reprojection_error_px, bool)
            or not isinstance(max_reprojection_error_px, Real)
            or not np.isfinite(max_reprojection_error_px)
            or max_reprojection_error_px <= 0.0
        ):
            raise ValueError("max_reprojection_error_px must be finite and greater than zero")
        tag_limit = (
            max_reprojection_error_px if max_tag_reprojection_error_px is None else max_tag_reprojection_error_px
        )
        if (
            isinstance(tag_limit, bool)
            or not isinstance(tag_limit, Real)
            or not np.isfinite(tag_limit)
            or tag_limit <= 0.0
        ):
            raise ValueError("max_tag_reprojection_error_px must be finite and greater than zero")
        if (
            isinstance(max_outlier_iterations, bool)
            or not isinstance(max_outlier_iterations, int)
            or max_outlier_iterations < 0
        ):
            raise ValueError("max_outlier_iterations must be a non-negative integer")
        if isinstance(ransac_iterations, bool) or not isinstance(ransac_iterations, int) or ransac_iterations < 1:
            raise ValueError("ransac_iterations must be a positive integer")
        self.max_reprojection_error_px = float(max_reprojection_error_px)
        self.max_tag_reprojection_error_px = float(tag_limit)
        self.bounds = bounds
        self.max_outlier_iterations = max_outlier_iterations
        self.ransac_iterations = ransac_iterations
        self.corner_noise_px = validate_corner_noise(corner_noise_px)
        self.last_diagnostics = PoseSolveDiagnostics()

    def solve(
        self,
        observations: Sequence[FiducialImageObservation],
        single_tag_poses: Sequence[SingleTagPoseObservation],
        camera: CameraGeometry,
        tag_size_m: float,
        tag_layout: dict[int, np.ndarray],
    ) -> CameraPoseObservation | None:
        _check_tag_size(tag_size_m)
        attempted = [observation.tag_id for observation in observations]
        diagnostics = PoseSolveDiagnostics(attempted_tag_ids=attempted)
        self.last_diagnostics = diagnostics
        repeated, duplicates = len(set(attempted)) < len(attempted), False
        known: dict[int, bytes] = {}  # each tag's corners
        for observation in observations:
            tag_id = observation.tag_id
            if tag_id not in tag_layout:
                diagnostics.rejected_tag_reasons[tag_id] = "tag is not present in the field layout"
                continue
            if repeated and attempted.count(tag_id) > 1:
                diagnostics.rejected_tag_reasons[tag_id] = "ambiguous duplicate tag ID"
                duplicates = True
                continue
            try:
                corners = np.asarray(observation.corners, dtype=np.float64)
            except (TypeError, ValueError):
                diagnostics.rejected_tag_reasons[tag_id] = "corners must contain finite numbers"
                continue
            if corners.shape != (4, 2) or not _all_finite(corners):
                diagnostics.rejected_tag_reasons[tag_id] = "corners must be a finite 4x2 array"
                continue
            known[tag_id] = corners.tobytes()
        if known and _lens_model(camera) == "fisheye":  # one pixel without a direction would leave no pose for any tag
            corners = b"".join(known.values())
            _, fits, _ = _pose_core.square_poses(corners, len(known), tag_size_m, _packed(camera), math.inf)
            for tag_id, count in zip(list(known), fits[:, 2], strict=True):
                if count == 0:
                    diagnostics.rejected_tag_reasons[tag_id] = "corners have no pose through the fisheye lens"
                    del known[tag_id]
            if not known:
                diagnostics.rejection_reason = "no observed tag has a pose through the fisheye lens"
                return None
        if not known:
            diagnostics.rejection_reason = (
                "ambiguous duplicate tag ID in observations"
                if duplicates
                else "no unique observed tags are present in the field layout"
            )
            return None
        if len(known) == 1:
            ((tag_id, corners),) = known.items()
            matching = [pose for pose in single_tag_poses if pose.tag_id == tag_id]
            if len(matching) > 1:
                diagnostics.rejection_reason = "ambiguous duplicate single-tag pose"
                return None
            single = matching[0] if matching else None
            return self._solve_single(tag_id, corners, single, camera, tag_size_m, tag_layout, diagnostics)
        return self._solve_multi(known, camera, tag_size_m, tag_layout, diagnostics)

    def _solve_single(
        self,
        tag_id: int,
        corners: bytes,
        single: SingleTagPoseObservation | None,
        camera: CameraGeometry,
        tag_size_m: float,
        tag_layout: dict[int, np.ndarray],
        diagnostics: PoseSolveDiagnostics,
    ) -> CameraPoseObservation | None:
        if single is None:
            diagnostics.rejection_reason = "single-tag IPPE solution is unavailable"
            return None
        if single.pose_1_rvec is None or single.pose_1_tvec is None or single.error_1 is None:
            diagnostics.rejection_reason = "single-tag pose does not contain both ambiguity candidates"
            return None
        try:
            given = (single.pose_0_rvec, single.pose_0_tvec, single.pose_1_rvec, single.pose_1_tvec)
            vectors = [np.asarray(vector, dtype=np.float64).reshape(3).tobytes() for vector in given]
            error_0 = float(single.error_0)
            error_1 = float(single.error_1)
            distance = float(single.distance)
        except (TypeError, ValueError, OverflowError):
            diagnostics.rejection_reason = "single-tag pose contains invalid vectors or metrics"
            return None
        field_tag = _field_tag(tag_layout, tag_id, tag_size_m)
        packed = _packed(camera)
        field_to_cameras, status = _pose_core.camera_from_tag(
            b"".join(vectors), tag_size_m, field_tag.field_to_tag, packed
        )
        if status == 0 or not (0.0 <= error_0 < math.inf and 0.0 <= error_1 < math.inf and 0.0 <= distance < math.inf):
            diagnostics.rejection_reason = "single-tag pose contains non-finite or invalid metrics"
            return None
        diagnostics.per_tag_rms_reprojection_error_px[tag_id] = error_0
        diagnostics.overall_rms_reprojection_error_px = error_0
        if error_0 > self.max_reprojection_error_px:
            diagnostics.rejection_reason = (
                f"single-tag reprojection error {error_0:.3f}px exceeds the "
                f"{self.max_reprojection_error_px:.3f}px reprojection limit"
            )
            return None
        if status < 0:
            diagnostics.rejection_reason = "single-tag pose produced non-finite camera transform"
            return None
        if self.bounds is not None:
            rejection_reason = self.bounds.rejection_reason(field_to_cameras[0, :3, 3])
            if rejection_reason is not None:
                diagnostics.rejection_reason = f"single-tag candidate 0: {rejection_reason}"
                return None
        diagnostics.accepted_tag_ids = [tag_id]
        diagnostics.iterations = 1
        if packed is None:  # the pose stands, and reading its covariance raises OpenCV's error
            lens = camera.distortion_coefficients
            source = partial(
                _packed_camera, np.array(camera.calibration_matrix), None if lens is None else np.array(lens)
            )
        solved = field_to_cameras.tobytes()
        if packed is not None:
            source = partial(
                _single_tag_camera_distributions, solved, field_tag.corners, corners, packed, self.corner_noise_px
            )
        return CameraPoseObservation(
            tag_ids=[tag_id],
            field_to_camera_0=field_to_cameras[0],
            error_0=error_0,
            field_to_camera_1=field_to_cameras[1],
            error_1=error_1,
            average_tag_distance=distance,
            confidence=1.0 / (1.0 + error_0 + 0.1 * distance),
            diagnostics=diagnostics,
            _source=source,
            _solved=(solved[:128], solved[128:]),
        )

    @staticmethod
    def _fisheye_fit(points: bytes, corners: bytes, packed: bytes) -> _pose_core.CameraFit | None:
        """The pose most tags agree on, in place of OpenCV's search, which cannot look past 90 degrees.

        Each tag's own pose is judged by the error of the median tag, which a badly wrong tag cannot spoil. The half
        that fits the best one is then solved together.
        """

        count = len(corners) // 64
        half = count // 2 + 1
        if count < 3:
            return None

        def joint_fit(chosen: Sequence[int]) -> _pose_core.CameraFit | None:
            own = _pose_core.camera_pose(
                b"".join([points[96 * index : 96 * index + 96] for index in chosen]),
                b"".join([corners[64 * index : 64 * index + 64] for index in chosen]),
                packed,
            )
            return None if own is None else _pose_core.camera_pose(points, corners, packed, own.camera_from_points)

        fits = [fit for index in range(count) if (fit := joint_fit([index])) is not None]
        if not fits:
            return None
        best = min(fits, key=lambda fit: sorted(fit.tag_errors)[half - 1])
        nearest = sorted(range(count), key=best.tag_errors.__getitem__)[:half]
        return joint_fit(sorted(nearest)) or best

    def _ransac_fit(
        self, points: bytes, corners: bytes, camera: CameraGeometry, packed: bytes
    ) -> _pose_core.CameraFit | None:
        cv2 = _import_cv2()
        object_points = np.frombuffer(points).reshape(-1, 3)
        if len(object_points) < 12:
            return None
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points,
                np.frombuffer(corners).reshape(-1, 2),
                camera.calibration_matrix,
                camera.distortion_coefficients,
                iterationsCount=self.ransac_iterations,
                reprojectionError=self.max_tag_reprojection_error_px,
                confidence=0.99,
                flags=cv2.SOLVEPNP_EPNP,
            )
        except cv2.error:
            return None
        if not ok or rvec is None or tvec is None or inliers is None:
            return None
        inliers = np.asarray(inliers).reshape(-1)
        if np.count_nonzero(np.bincount(inliers // 4) >= 3) < 2 or not (_all_finite(rvec) and _all_finite(tvec)):
            return None
        camera_from_points = rvec_tvec_to_transform(rvec, tvec)
        if not (object_points[inliers] @ camera_from_points[2, :3] + camera_from_points[2, 3] > 0.0).all():
            return None
        return _pose_core.camera_pose(points, corners, packed, camera_from_points)

    def _most_tags_disagree(self, joint: _pose_core.CameraFit, majority: _pose_core.CameraFit) -> bool:
        """Whether a pose within the limits only spreads a wrong tag's error over the others.

        Then most tags fit their own pose at least twice as well, and a tag left out of it is over the limit.
        """

        nearest = sorted(majority.tag_errors)
        most = nearest[: len(nearest) // 2 + 1]
        over = math.sqrt(nearest[-1]) > self.max_tag_reprojection_error_px
        return over and 2.0 * _rms(most)[1] < _rms(joint.tag_errors)[1]

    def _within_limits(self, tag_errors: Sequence[float], error: float) -> bool:
        return max(tag_errors) <= self.max_tag_reprojection_error_px and error <= self.max_reprojection_error_px

    def _solve_multi(
        self,
        known: dict[int, bytes],
        camera: CameraGeometry,
        tag_size_m: float,
        tag_layout: dict[int, np.ndarray],
        diagnostics: PoseSolveDiagnostics,
    ) -> CameraPoseObservation | None:
        active = known.copy()
        packed = _packed(camera)
        fisheye = _lens_model(camera) == "fisheye"
        outlier_iterations = 0
        while len(active) >= 2:
            diagnostics.iterations += 1
            tags = [_field_tag(tag_layout, tag_id, tag_size_m) for tag_id in active]
            points, corners = b"".join([tag.opencv_corners for tag in tags]), b"".join(active.values())

            fit = None if packed is None else _pose_core.camera_pose(points, corners, packed)
            if packed is not None and (fit is None or not self._within_limits(*_rms(fit.tag_errors))):
                if fisheye:
                    robust = self._fisheye_fit(points, corners, packed)
                else:
                    robust = self._ransac_fit(points, corners, camera, packed)
                if robust is not None:
                    diagnostics.used_ransac = not fisheye
                    fit = robust
            elif fisheye and len(active) >= 3 and _rms(fit.tag_errors)[1] > self.corner_noise_px:
                majority = self._fisheye_fit(points, corners, packed)
                if majority is not None and self._most_tags_disagree(fit, majority):
                    fit = majority
            if fit is None:
                diagnostics.rejection_reason = (
                    "no pose puts every tag where the fisheye lens sees it"
                    if fisheye
                    else "OpenCV could not produce a physically valid multi-tag pose"
                )
                return None
            tag_errors, error = _rms(fit.tag_errors)
            per_tag = dict(zip(active, tag_errors, strict=True))
            diagnostics.per_tag_rms_reprojection_error_px.update(per_tag)
            diagnostics.overall_rms_reprojection_error_px = error
            if self._within_limits(tag_errors, error):
                if self.bounds is not None:
                    rejection_reason = self.bounds.rejection_reason(fit.field_to_camera[:3, 3])
                    if rejection_reason is not None:
                        diagnostics.rejection_reason = rejection_reason
                        return None
                diagnostics.accepted_tag_ids = list(active)
                return CameraPoseObservation(
                    tag_ids=list(active),
                    field_to_camera_0=fit.field_to_camera,
                    error_0=error,
                    field_to_camera_1=None,
                    error_1=None,
                    average_tag_distance=fit.mean_distance,
                    confidence=1.0 / (1.0 + error + 0.1 * fit.mean_distance),
                    diagnostics=diagnostics,
                    _source=partial(
                        _multi_tag_distributions, tags, corners, fit.camera_from_points, packed, self.corner_noise_px
                    ),
                    _solved=(fit.field_to_camera.tobytes(), None),
                )

            worst_tag_id, worst_error = max(per_tag.items(), key=lambda item: item[1])
            behind = math.isinf(worst_error)
            if len(active) <= 2 or outlier_iterations >= self.max_outlier_iterations:
                diagnostics.rejection_reason = (
                    f"tag {worst_tag_id} has corners behind the camera"
                    if behind
                    else f"multi-tag reprojection error is {error:.3f}px overall; worst tag {worst_tag_id} "
                    f"is {worst_error:.3f}px"
                )
                return None
            if behind:
                reason = "corners lie behind the camera"
            elif worst_error > self.max_tag_reprojection_error_px:
                reason = (
                    f"reprojection residual {worst_error:.3f}px exceeded {self.max_tag_reprojection_error_px:.3f}px"
                )
            else:
                reason = (
                    f"highest tag residual {worst_error:.3f}px removed because overall residual "
                    f"{error:.3f}px exceeded {self.max_reprojection_error_px:.3f}px"
                )
            diagnostics.rejected_tag_reasons[worst_tag_id] = reason
            del active[worst_tag_id]
            outlier_iterations += 1

        diagnostics.rejection_reason = "fewer than two inlier tags remain"
        return None


class TagAngleSolver:
    """Per-tag viewing angles, with the centre angles' covariance for ``corner_noise_px`` of corner noise."""

    def __init__(self, *, corner_noise_px: float = DEFAULT_CORNER_NOISE_PX) -> None:
        self.corner_noise_px = validate_corner_noise(corner_noise_px)

    def solve(
        self,
        observation: FiducialImageObservation,
        camera: CameraGeometry,
        single_tag_pose: SingleTagPoseObservation,
    ) -> TagAngleObservation:
        return self.solve_many([observation], camera, [single_tag_pose])[0]

    def solve_many(
        self,
        observations: Sequence[FiducialImageObservation],
        camera: CameraGeometry,
        single_tag_poses: Sequence[SingleTagPoseObservation],
    ) -> list[TagAngleObservation]:
        """Build tag-angle observations with one undistortion call."""

        if len(observations) != len(single_tag_poses):
            raise ValueError("observations and single_tag_poses must have the same length")
        if any(
            observation.tag_id != single.tag_id
            for observation, single in zip(observations, single_tag_poses, strict=True)
        ):
            raise ValueError("each observation must match the paired single_tag_pose tag_id")
        if not observations:
            return []
        corners = [np.asarray(observation.corners, dtype=np.float64).reshape(4, 2) for observation in observations]
        packed = _packed_camera(camera.calibration_matrix, camera.distortion_coefficients, _lens_model(camera))
        corner_angles, centers = _pose_core.tag_angles(b"".join([own.tobytes() for own in corners]), packed)
        positions = [np.asarray(pose.pose_0_tvec, dtype=np.float64).reshape(3).tolist() for pose in single_tag_poses]
        # As opencv_translation_to_wpilib, for all at once; taking from 0.0 leaves no negative zeros.
        translations = np.array([(z + 0.0, 0.0 - x, 0.0 - y) for x, y, z in positions])
        covariances = _CenterAngleCovariances(corner_angles.tobytes(), packed, self.corner_noise_px)
        return [
            TagAngleObservation(
                tag_id=observation.tag_id,
                corner_angles=corner_angles[index],
                center_tx=center_tx,
                center_ty=center_ty,
                distance=single.distance,
                camera_to_tag_translation=translations[index],
                _center_source=partial(covariances, index),
            )
            for index, (observation, single, (center_tx, center_ty)) in enumerate(
                zip(observations, single_tag_poses, centers.tolist(), strict=True)
            )
        ]
