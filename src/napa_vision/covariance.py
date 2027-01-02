"""Pose uncertainty for Kalman filters, linearized from corner reprojection.

A pose's 6x6 covariance is ordered ``[x, y, z, rx, ry, rz]``, as in ROS ``PoseWithCovariance``: the error in
translation, in the parent frame, then a small rotation about the parent frame's axes, applied on the left of the
estimated rotation (``R_true = exp([r]x) @ R``). Covariances come from the Gauss-Newton approximation
``sigma^2 (J^T J)^-1``, where ``J`` is the Jacobian of the projected tag corners with respect to the pose and
``sigma`` is the per-axis corner noise in pixels. A planar target's pose can also be a weighted set of solutions
(``mixture_pose``), and every reported covariance has its correlations capped (``cap_correlations``); docs/api.md
explains why.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import NamedTuple

import numpy as np

from . import _import_cv2, _pose_core
from .geometry import WPILIB_TO_OPENCV_ROTATION, invert_transform

DEFAULT_CORNER_NOISE_PX = 1.0
CORRELATION_SLACK = 0.1
LIKELIHOOD_TEMPERING = 2.0
MIRROR_PATH_TEMPERING = 1.0
MIRROR_PATH_STEPS = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
MIRROR_SKIP_SIGMAS = 30.0
MIRROR_SKIP_SSR = 100.0

_MIRROR_PATH = np.array(sorted(MIRROR_PATH_STEPS, key=lambda step: step != 0.0)).tobytes()  # the pose's own first

Component = tuple[np.ndarray, np.ndarray, float]


_GENERATORS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)


def _skew(vectors: np.ndarray) -> np.ndarray:
    """The cross-product matrices ``[v]x`` of a 3-vector or a stack of them."""

    vectors = np.asarray(vectors, dtype=np.float64)
    return (vectors @ _GENERATORS).reshape(*vectors.shape[:-1], 3, 3)


def _block_diagonal(rotation: np.ndarray) -> np.ndarray:
    out = np.zeros((6, 6), dtype=np.float64)
    out[:3, :3] = rotation
    out[3:, 3:] = rotation
    return out


def _propagate(jacobian: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """``J C J^T``, symmetrized; either argument may be a stack."""

    out = jacobian @ covariance @ np.swapaxes(jacobian, -1, -2)
    return (out + np.swapaxes(out, -1, -2)) / 2.0


def cap_correlations(covariance: np.ndarray | None) -> np.ndarray | None:
    """Add ``CORRELATION_SLACK`` of each variance to the diagonal of a reported covariance (or a stack of them)."""

    if covariance is None:
        return None
    out = np.array(covariance, dtype=np.float64)
    diagonal = np.arange(out.shape[-1])
    out[..., diagonal, diagonal] *= 1.0 + CORRELATION_SLACK
    return out


def _invert_transforms(transforms: np.ndarray) -> np.ndarray:
    """``invert_transform`` of a stack of rigid transforms."""

    rotations_t = np.swapaxes(transforms[..., :3, :3], -1, -2)
    out = np.zeros_like(transforms)
    out[..., :3, :3] = rotations_t
    out[..., :3, 3] = -(rotations_t @ transforms[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def _frozen(array: np.ndarray) -> np.ndarray:
    out = np.array(array, dtype=np.float64)
    out.setflags(write=False)
    return out


def _checked_transform(value: np.ndarray, name: str) -> np.ndarray:
    transform = np.array(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError(f"{name} must be a finite 4x4 transform")
    return transform


def validate_corner_noise(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError("corner_noise_px must be finite and greater than zero")
    return float(value)


def _rotation_vectors(rotations: np.ndarray) -> np.ndarray:
    """Rotation vectors of stacked rotation matrices, accurate for tiny angles (OpenCV's ``Rodrigues`` zeroes them)."""

    rotations = np.asarray(rotations, dtype=np.float64)
    shape = rotations.shape[:-2]
    rotations = rotations.reshape(-1, 3, 3)
    sine_axis = 0.5 * rotations.reshape(-1, 9) @ _GENERATORS.T
    sine = np.sqrt(np.einsum("mi,mi->m", sine_axis, sine_axis))
    cosine = np.clip((np.trace(rotations, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    positive = sine > 0.0
    vectors = sine_axis * np.where(positive, np.arctan2(sine, cosine) / np.where(positive, sine, 1.0), 1.0)[:, None]
    for index in np.flatnonzero((cosine < 0.0) & (sine < 1e-6)):
        rotation = rotations[index]
        symmetric = 0.5 * (rotation + rotation.T) - cosine[index] * np.eye(3)
        column = symmetric[:, int(np.argmax(np.diag(symmetric)))]
        norm = float(np.linalg.norm(column))
        if norm > 0.0:
            axis = column / norm
            if float(np.dot(axis, sine_axis[index])) < 0.0:
                axis = -axis
            vectors[index] = axis * math.atan2(float(sine[index]), float(cosine[index]))
    return vectors.reshape(*shape, 3)


def _rotation_matrices(vectors: np.ndarray) -> np.ndarray:
    """``exp([v]x)`` for each row of an ``(N, 3)`` array, by Rodrigues' formula with stable small-angle terms."""

    vectors = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    angles = np.sqrt((vectors * vectors).sum(axis=1))
    small = angles < 1e-4
    any_small = small.any()
    safe = np.where(small, 1.0, angles) if any_small else angles
    first = np.sin(safe) / safe
    second = (1.0 - np.cos(safe)) / (safe * safe)
    if any_small:
        first = np.where(small, 1.0 - angles**2 / 6.0, first)
        second = np.where(small, 0.5 - angles**2 / 24.0, second)
    skew = _skew(vectors)
    return np.eye(3) + first[:, None, None] * skew + second[:, None, None] * skew @ skew


def pose_difference(transform: np.ndarray, other: np.ndarray) -> np.ndarray:
    """``other``'s offset from ``transform`` in the covariance convention: ``[dt, r]`` with ``R_other = exp(r) R``.

    Either argument may be a stack of transforms; the result broadcasts like them.
    """

    transform, other = np.asarray(transform, dtype=np.float64), np.asarray(other, dtype=np.float64)
    rotation = _rotation_vectors(other[..., :3, :3] @ np.swapaxes(transform[..., :3, :3], -1, -2))
    return np.concatenate((other[..., :3, 3] - transform[..., :3, 3], rotation), axis=-1)


def _perturb(transform: np.ndarray, delta: np.ndarray) -> np.ndarray:
    out = transform.copy()
    out[:3, :3] = _rotation_matrices(delta[3:])[0] @ transform[:3, :3]
    out[:3, 3] += delta[:3]
    return out


@dataclass(frozen=True, slots=True)
class Pose2dWithCovariance:
    """A planar pose ``(x, y, yaw)`` and its 3x3 covariance, in metres and radians."""

    x: float
    y: float
    yaw: float
    covariance: np.ndarray

    def __post_init__(self) -> None:
        for value, name in ((self.x, "x"), (self.y, "y"), (self.yaw, "yaw")):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        covariance = np.array(self.covariance, dtype=np.float64)
        if covariance.shape != (3, 3) or not np.all(np.isfinite(covariance)):
            raise ValueError("covariance must be a finite 3x3 array")
        covariance.setflags(write=False)
        object.__setattr__(self, "covariance", covariance)

    def __reduce__(self) -> tuple:
        return Pose2dWithCovariance, (self.x, self.y, self.yaw, np.array(self.covariance))

    def std_devs(self) -> np.ndarray:
        """Standard deviations of ``(x, y, yaw)``, with x and y along the parent frame's axes."""

        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))

    def local_std_devs(self) -> np.ndarray:
        """Standard deviations along the pose's own heading (forward, left) and of yaw.

        Pass these to WPILib's ``addVisionMeasurement``: its estimators apply vision standard deviations to the twist
        from the estimated pose, which is in the robot's frame, not the field's.
        """

        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        rotation = np.array([[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]])
        return np.sqrt(np.clip(np.diag(rotation @ self.covariance @ rotation.T), 0.0, None))


def _inverse_jacobians(poses: np.ndarray) -> np.ndarray:
    """Jacobians of each inverted pose's error with respect to the pose's error, for a stack of poses."""

    rotations_t = np.swapaxes(poses[:, :3, :3], -1, -2)
    out = np.zeros((len(poses), 6, 6), dtype=np.float64)
    out[:, :3, :3] = out[:, 3:, 3:] = -rotations_t
    out[:, :3, 3:] = -rotations_t @ _skew(poses[:, :3, 3])
    return out


def _planar(transforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(x, y, yaw)`` of a stack of poses and the Jacobians of those with respect to each pose's error."""

    heading = transforms[:, :3, 0]
    planar = heading[:, 0] * heading[:, 0] + heading[:, 1] * heading[:, 1]
    if np.any(planar < 1e-12):
        raise ValueError("yaw is undefined: the pose's +X axis is vertical")
    jacobians = np.zeros((len(transforms), 3, 6), dtype=np.float64)
    jacobians[:, 0, 0] = jacobians[:, 1, 1] = 1.0
    jacobians[:, 2, 3:] = (
        np.stack((-heading[:, 0] * heading[:, 2], -heading[:, 1] * heading[:, 2], planar), axis=1) / planar[:, None]
    )
    values = np.stack((transforms[:, 0, 3], transforms[:, 1, 3], np.arctan2(heading[:, 1], heading[:, 0])), axis=1)
    return values, jacobians


class _Components(NamedTuple):
    """The weighted solutions a pose was summarized from, stacked: ``(M, 4, 4)``, ``(M, 6, 6)`` and ``(M,)``."""

    transforms: np.ndarray
    covariances: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True, slots=True)
class PoseWithCovariance:
    """A 4x4 pose of a child frame in a parent frame, with the 6x6 covariance of its error.

    See the module docstring for the covariance's order and convention. The transforms passed to ``transform_by``
    and ``relative_to`` are treated as exact.

    A pose from a planar target can carry the weighted solutions it was summarized from. Then every operation moves
    each solution exactly and recomputes the spread between them, rather than linearizing a spread that may span tens
    of degrees. Otherwise operations propagate the covariance to first order. Both arrays are read-only copies.
    """

    transform: np.ndarray
    covariance: np.ndarray
    _components: _Components | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        transform = _checked_transform(self.transform, "transform")
        covariance = np.array(self.covariance, dtype=np.float64)
        if covariance.shape != (6, 6) or not np.all(np.isfinite(covariance)):
            raise ValueError("covariance must be a finite 6x6 array")
        transform.setflags(write=False)
        covariance.setflags(write=False)
        object.__setattr__(self, "transform", transform)
        object.__setattr__(self, "covariance", covariance)

    def __reduce__(self) -> tuple:
        components = None if self._components is None else tuple(np.array(part) for part in self._components)
        return _restored_pose, (np.array(self.transform), np.array(self.covariance), components)

    @property
    def translation(self) -> np.ndarray:
        return self.transform[:3, 3].copy()

    @property
    def rotation(self) -> np.ndarray:
        return self.transform[:3, :3].copy()

    def std_devs(self) -> np.ndarray:
        """Standard deviations of ``[x, y, z, rx, ry, rz]``."""

        return np.sqrt(np.clip(np.diag(self.covariance), 0.0, None))

    def _map(
        self, transform_fn: Callable[[np.ndarray], np.ndarray], jacobian_fn: Callable[[np.ndarray], np.ndarray]
    ) -> PoseWithCovariance:
        """Apply an exact map of poses and its error Jacobian, both taking a stack of transforms."""

        if self._components is None:
            transform = self.transform[None]
            return PoseWithCovariance(
                transform_fn(transform)[0], _propagate(jacobian_fn(transform), self.covariance[None])[0]
            )
        transforms, covariances, weights = self._components
        return _mixtures(
            transform_fn(transforms)[None], _propagate(jacobian_fn(transforms), covariances)[None], weights[None]
        )[0]

    def transform_by(self, transform: np.ndarray) -> PoseWithCovariance:
        """Return ``self.transform @ transform``, as WPILib's ``Pose3d.transformBy``.

        Use it to move to a rigidly attached frame: ``field_to_camera.transform_by(camera_to_robot)`` is the robot's
        pose in the field.
        """

        offset = _checked_transform(transform, "transform")

        def jacobian(poses: np.ndarray) -> np.ndarray:
            out = np.broadcast_to(np.eye(6), (len(poses), 6, 6)).copy()
            out[:, :3, 3:] = -_skew(poses[:, :3, :3] @ offset[:3, 3])
            return out

        return self._map(lambda poses: poses @ offset, jacobian)

    def relative_to(self, origin: np.ndarray) -> PoseWithCovariance:
        """Return this pose in ``origin``'s frame, ``inverse(origin) @ self.transform``, as ``Pose3d.relativeTo``.

        ``origin`` is the new frame's pose in the current parent frame, for example the red alliance's origin in
        the blue-origin field frame.
        """

        new_from_parent = invert_transform(_checked_transform(origin, "origin"))
        jacobian = _block_diagonal(new_from_parent[:3, :3])
        return self._map(lambda poses: new_from_parent @ poses, lambda poses: jacobian)

    def inverse(self) -> PoseWithCovariance:
        """Return the parent's pose in the child frame, with the covariance expressed in the child frame."""

        return self._map(_invert_transforms, _inverse_jacobians)

    def rebased(self, new_from_old: np.ndarray) -> PoseWithCovariance:
        """The same pose with both frames' axes rotated by ``new_from_old`` (3x3), e.g. from OpenCV to WPILib axes."""

        basis = np.eye(4)
        basis[:3, :3] = new_from_old
        jacobian = _block_diagonal(np.asarray(new_from_old, dtype=np.float64))
        return self._map(lambda poses: basis @ poses @ basis.T, lambda poses: jacobian)

    def to_pose2d(self) -> Pose2dWithCovariance:
        """Project onto the parent's X/Y plane: ``(x, y, yaw)`` with yaw counter-clockwise about +Z.

        Yaw is the heading of the child's +X axis. Raises ``ValueError`` when that axis points straight up or down.
        """

        (value,), (jacobian,) = _planar(self.transform[None])
        if self._components is None:
            covariance = _propagate(jacobian, self.covariance)
        else:
            transforms, covariances, weights = self._components
            values, jacobians = _planar(transforms)
            offsets = values - value
            offsets[:, 2] = (offsets[:, 2] + math.pi) % math.tau - math.pi
            spread = _propagate(jacobians, covariances) + offsets[:, :, None] * offsets[:, None, :]
            covariance = cap_correlations(np.tensordot(weights, spread, axes=1))
        return Pose2dWithCovariance(float(value[0]), float(value[1]), float(value[2]), covariance)


def _restored_pose(
    transform: np.ndarray, covariance: np.ndarray, components: tuple[np.ndarray, ...] | None
) -> PoseWithCovariance:
    pose = PoseWithCovariance(transform, covariance)
    if components is not None:
        object.__setattr__(pose, "_components", _Components(*(_frozen(part) for part in components)))
    return pose


def likelihood_weights(
    squared_residuals_px2: Sequence[float], corner_noise_px: float, tempering: float = LIKELIHOOD_TEMPERING
) -> np.ndarray:
    """Normalized, tempered corner likelihoods ``exp(-SSR / (2 T sigma^2))`` of competing solutions (the last axis)."""

    ssr = np.asarray(squared_residuals_px2, dtype=np.float64)
    log_weights = -(ssr - ssr.min(axis=-1, keepdims=True)) / (2.0 * tempering * corner_noise_px * corner_noise_px)
    weights = np.exp(log_weights)
    return weights / weights.sum(axis=-1, keepdims=True)


def _mixtures(transforms: np.ndarray, covariances: np.ndarray, weights: np.ndarray) -> list[PoseWithCovariance]:
    """``mixture_pose`` of each row of stacked components: ``(N, M, 4, 4)``, ``(N, M, 6, 6)`` and ``(N, M)``."""

    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum(axis=1, keepdims=True)
    covariance = np.einsum("nm,nmij->nij", weights, covariances)
    if transforms.shape[1] > 1:
        offsets = pose_difference(transforms[:, :1], transforms[:, 1:])
        covariance += np.swapaxes(offsets * weights[:, 1:, None], 1, 2) @ offsets
    if not np.isfinite(covariance).all() or not np.isfinite(transforms).all():
        raise ValueError("covariance must be a finite 6x6 array")
    np.einsum("nii->ni", covariance)[...] *= 1.0 + CORRELATION_SLACK  # as cap_correlations, in place
    covariance.setflags(write=False)
    transforms, covariances, weights = _frozen(transforms), _frozen(covariances), _frozen(weights)
    return [
        _summarized(_Components(*parts), summary)
        for *parts, summary in zip(transforms, covariances, weights, covariance, strict=True)
    ]


def _summarized(components: _Components, covariance: np.ndarray) -> PoseWithCovariance:
    """The pose of read-only components whose mixture has this read-only covariance, both already checked."""

    pose = object.__new__(PoseWithCovariance)
    object.__setattr__(pose, "transform", components.transforms[0])
    object.__setattr__(pose, "covariance", covariance)
    object.__setattr__(pose, "_components", components)
    return pose


class Distributions:
    """A target's two solutions, each a mixture that also covers the other, or ``None`` for one without a covariance.

    ``covariances`` has both. The poses are made when asked for: their parts are views of the arrays given, read-only.
    """

    __slots__ = ("_components", "covariances")

    def __init__(
        self, covariances: tuple[np.ndarray | None, np.ndarray | None] = (None, None), *components: np.ndarray
    ) -> None:
        for array in (*covariances, *components):
            if array is not None:
                array.setflags(write=False)
        self.covariances = covariances
        self._components = components  # of the first solution: the second's are the same in reverse

    def pose(self, solution: int) -> PoseWithCovariance:
        step = -1 if solution else 1
        return _summarized(_Components(*[part[::step] for part in self._components]), self.covariances[solution])

    def __reduce__(self) -> tuple:
        return Distributions, (self.covariances, *self._components)  # NumPy unpickles arrays writeable


def mixture_pose(components: Sequence[Component]) -> PoseWithCovariance:
    """A pose summarizing weighted solutions: the first solution's transform, with the mixture's spread about it.

    Each component is a solution's transform, its own (linearized) covariance, and its weight. The reported
    covariance is the mixture's second moment about the first solution, with correlations capped. A single
    component is a plain linearized pose; carrying it as a component makes every operation cap correlations once,
    in the destination frame, instead of propagating a cap applied in another frame.
    """

    transforms, covariances, weights = zip(*components, strict=True)
    return _mixtures(
        np.asarray(transforms, dtype=np.float64)[None],
        np.asarray(covariances, dtype=np.float64)[None],
        np.asarray(weights, dtype=np.float64)[None],
    )[0]


def _projection_terms(
    rotated: np.ndarray,
    camera_points: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    opencv_from_camera: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Projected pixels ``(M, K, 2)`` and their Jacobian ``(M, 2K, 6)``, from ``_camera_points``."""

    count = len(rotated)
    projected, jacobian = _import_cv2().projectPoints(
        camera_points.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), camera_matrix, distortion_coefficients
    )
    stacked = np.empty((count, rotated.shape[1], 2, 6))
    pixel_from_point = stacked[..., :3]
    pixel_from_point[...] = jacobian[:, 3:6].reshape(count, -1, 2, 3)
    if opencv_from_camera is not None:
        pixel_from_point[...] = pixel_from_point @ np.asarray(opencv_from_camera, dtype=np.float64)
    x, y, z = (rotated[..., None, axis] for axis in range(3))
    a, b, c = (pixel_from_point[..., axis] for axis in range(3))
    stacked[..., 3], stacked[..., 4], stacked[..., 5] = y * c - z * b, z * a - x * c, x * b - y * a
    return projected.reshape(count, -1, 2), stacked.reshape(count, -1, 6)


def _covariances_from_jacobians(jacobians: np.ndarray, corner_noise_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Stacked covariances and whether each is defined (the corners constrain all six degrees of freedom)."""

    finite = np.isfinite(jacobians).all(axis=(1, 2))
    if not finite.all():
        jacobians = np.where(finite[:, None, None], jacobians, 0.0)
    information = jacobians.transpose(0, 2, 1) @ jacobians
    finite &= np.isfinite(information).all(axis=(1, 2))
    if not finite.all():
        information = np.where(finite[:, None, None], information, np.eye(6))
    eigenvalues, eigenvectors = np.linalg.eigh(information)
    valid = finite & (eigenvalues[:, 0] > 1e-12 * eigenvalues[:, -1])
    if not valid.all():
        eigenvalues = np.where(valid[:, None], eigenvalues, 1.0)
    scale = corner_noise_px * corner_noise_px / eigenvalues
    return (eigenvectors * scale[:, None, :]) @ eigenvectors.transpose(0, 2, 1), valid


def reprojection_covariances(
    camera_from_points: np.ndarray,
    points: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    corner_noise_px: float,
    *,
    opencv_from_camera: np.ndarray | None = None,
    lens_model: str = "brown_conrady",
) -> list[np.ndarray | None]:
    """Linearized covariances of poses that map ``points`` into the camera frame, one per pose.

    ``camera_from_points`` is ``(M, 4, 4)`` and ``points`` is ``(K, 3)``, shared by every pose, or ``(M, K, 3)``.
    The camera frame is OpenCV's unless ``opencv_from_camera`` rotates it there. Each covariance is in the camera
    frame; it is ``None`` where the corners don't constrain all six degrees of freedom. Raises ``ValueError`` when the
    noise makes one that is not finite.
    """

    poses = np.asarray(camera_from_points, dtype=np.float64).reshape(-1, 4, 4)
    points = np.asarray(points, dtype=np.float64)
    camera = _packed_camera(camera_matrix, distortion_coefficients, lens_model)
    axes = None if opencv_from_camera is None else _pose_core.numbers("opencv_from_camera", opencv_from_camera, 3, 3)
    fits = [
        _pose_core.path_mixture(
            pose.tobytes(),
            None,
            _pose_core.numbers("points", own, len(own), 3),
            None,
            camera,
            corner_noise_px,
            1.0,
            0.0,
            opencv_from_camera=axes,
        )
        for pose, own in zip(poses, np.broadcast_to(points, (len(poses), *points.shape[-2:])), strict=True)
    ]
    return [None if fit is None else fit.covariances[0] for fit in fits]


def _packed_camera(
    camera_matrix: np.ndarray, distortion_coefficients: np.ndarray | None, lens_model: str = "brown_conrady"
) -> bytes:
    """``_pose_core.packed_camera``, or the error OpenCV gives for a camera it refuses."""

    camera = _pose_core.packed_camera(camera_matrix, distortion_coefficients, lens_model)
    if camera is None:
        _import_cv2().projectPoints(
            np.ones((1, 1, 3)), np.zeros(3), np.zeros(3), camera_matrix, distortion_coefficients
        )
        raise ValueError("the camera matrix must be 3x3 with 4, 5, 8, 12 or 14 distortion coefficients in a row")
    return camera


def solution_pairs(
    transforms: bytes,
    solutions: Sequence[int],
    points: bytes,
    image_points: bytes,
    camera: bytes,
    corner_noise_px: float,
    *,
    inverse: bool = False,
    opencv_from_camera: bytes | None = None,
) -> list[Distributions]:
    """Each planar target's two solutions as poses whose covariances also cover the other, or ``None`` without one.

    Takes ``(N, 2, 4, 4)`` transforms, of which each target's first ``solutions`` are used, the targets' shared
    ``(K, 3)`` points and ``(N, K, 2)`` image points, all as ``_pose_core.numbers``, and a packed camera. With
    ``inverse``, the transforms are the camera's poses in the points' frame, and the solutions are inverted exactly
    before mixing.

    Solutions are weighted by ``likelihood_weights``. A clearly worse alternative adds nothing; an equally good one adds
    the full spread, which also covers the linearization's failure when the target is seen nearly head-on. When only the
    first solution's covariance is defined, it stands alone.
    """

    (poses, covariances, weights, summaries), defined = _pose_core.pair_mixtures(
        transforms,
        solutions,
        points,
        image_points,
        camera,
        corner_noise_px,
        LIKELIHOOD_TEMPERING,
        CORRELATION_SLACK,
        inverse=inverse,
        opencv_from_camera=opencv_from_camera,
    )
    return [
        Distributions(
            (summaries[index, 0], summaries[index, 1] if count == 2 else None),
            poses[index, :count],
            covariances[index, :count],
            weights[index, :count],
        )
        if count
        else Distributions()
        for index, count in enumerate(defined)
    ]


def _mirror_path(
    camera_from_points: bytes,
    mirror: bytes | None,
    points: bytes,
    image_points: bytes | None,
    camera: bytes,
    corner_noise_px: float,
    *,
    opencv_from_camera: bytes | None = None,
    iterations: int = 3,
    inverse: bool = False,
) -> Distributions:
    """``mirror_path_pose`` of ``_pose_core.numbers`` and a packed camera, as a target's only solution."""

    parts = _pose_core.path_mixture(
        camera_from_points,
        mirror,
        points,
        image_points,
        camera,
        corner_noise_px,
        MIRROR_PATH_TEMPERING,
        CORRELATION_SLACK,
        steps=_MIRROR_PATH,
        skip_sigmas=MIRROR_SKIP_SIGMAS,
        skip_ssr=MIRROR_SKIP_SSR,
        iterations=iterations,
        inverse=inverse,
        opencv_from_camera=opencv_from_camera,
    )
    return Distributions() if parts is None else Distributions((parts.summaries, None), *parts[:3])


def mirror_path_pose(
    camera_from_points: np.ndarray,
    mirror: np.ndarray | None,
    points: np.ndarray,
    image_points: np.ndarray | None,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    corner_noise_px: float,
    *,
    opencv_from_camera: np.ndarray | None = None,
    iterations: int = 3,
    inverse: bool = False,
    lens_model: str = "brown_conrady",
) -> PoseWithCovariance | None:
    """A planar target's pose, with a covariance that follows its error surface toward the mirror solution.

    Steps along the rotation from the solved pose to ``mirror`` (``MIRROR_PATH_STEPS``), re-solving the other five
    degrees of freedom against the true points at each step, and weights each step by its corner likelihood. That
    covers both a separate mirror minimum and the long, flat valley a target has when seen nearly head-on, which a
    single unrefined mirror candidate misjudges. Without a ``mirror`` the pose stands alone, and the image points may
    be ``None``. With ``inverse``, the result is the camera's pose in the points' frame, each step inverted exactly.
    Returns ``None`` when the covariance is undefined.
    """

    numbers, count = _pose_core.numbers, len(points)
    distributions = _mirror_path(
        numbers("camera_from_points", camera_from_points, 4, 4),
        None if mirror is None else numbers("mirror", mirror, 4, 4),
        numbers("points", points, count, 3),
        None if image_points is None else numbers("image_points", image_points, count, 2),
        _packed_camera(camera_matrix, distortion_coefficients, lens_model),
        corner_noise_px,
        opencv_from_camera=None
        if opencv_from_camera is None
        else numbers("opencv_from_camera", opencv_from_camera, 3, 3),
        iterations=iterations,
        inverse=inverse,
    )
    return None if distributions.covariances[0] is None else distributions.pose(0)


def center_angle_covariances(
    corner_angles: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    corner_noise_px: float,
    *,
    lens_model: str = "brown_conrady",
) -> np.ndarray:
    """2x2 covariances of tags' mean corner angles, from ``(T, 4, 2)`` undistorted corner angles in radians."""

    angles = np.asarray(corner_angles, dtype=np.float64).reshape(-1, 4, 2)
    return _pose_core.tag_angle_covariances(
        angles.tobytes(), _packed_camera(camera_matrix, distortion_coefficients, lens_model), corner_noise_px
    )


def camera_pose_covariance(
    field_to_camera: np.ndarray,
    field_points: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    corner_noise_px: float = DEFAULT_CORNER_NOISE_PX,
    *,
    lens_model: str = "brown_conrady",
) -> PoseWithCovariance | None:
    """Covariance of a camera pose estimated from the image corners of ``field_points``.

    Uses Napa's pose conventions: ``field_to_camera`` is the camera's 4x4 pose in the field, with WPILib camera axes
    (+X forward, +Y left, +Z up), and ``field_points`` is ``(K, 3)`` in the field frame, for example from
    ``geometry.tag_field_corners``. Pass a calibration's ``lens_model`` along with its coefficients. Returns ``None``
    when the points don't constrain all six degrees of freedom.
    """

    return mirror_path_pose(
        invert_transform(_checked_transform(field_to_camera, "field_to_camera")),
        None,
        np.asarray(field_points, dtype=np.float64).reshape(-1, 3),
        None,
        camera_matrix,
        distortion_coefficients,
        validate_corner_noise(corner_noise_px),
        opencv_from_camera=WPILIB_TO_OPENCV_ROTATION,
        inverse=True,
        lens_model=lens_model,
    )
