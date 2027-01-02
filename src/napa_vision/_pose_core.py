"""The native pose arithmetic (``_native/core/pose.c`` and ``pose_several.c``) behind ``solvers`` and ``covariance``.

Numbers go in as the ``bytes`` of float64 arrays in C order, from ``numbers``: a snapshot that C reads without a copy,
and that can be kept, hashed and pickled. Each function checks their sizes. Results come back as new arrays.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from .geometry import _canonical_pinhole

_COEFFICIENT_COUNTS = (0, 4, 5, 8, 12, 14)
# C reads these bytes as doubles: CPython aligns a bytes object to 8 or more, and its data starts a multiple of 8 in.
_IN = ctypes.c_char_p
_OUT = ctypes.POINTER(ctypes.c_double)
_INT, _DOUBLE = ctypes.c_int, ctypes.c_double
_SIGNATURES = {
    "napa_pose_squares": [_IN, _INT, _DOUBLE, _IN, _DOUBLE, _OUT],
    "napa_camera_from_tag": [_IN, _DOUBLE, _IN, _IN, _OUT],
    "napa_pose_camera": [_IN, _IN, _INT, _IN, _INT, _OUT],
    "napa_pose_pairs": [_IN, ctypes.POINTER(_INT), _INT, _INT, _IN, _IN, _IN, _INT, _IN, *[_DOUBLE] * 3, *[_OUT] * 3],
    "napa_pose_path": [_IN, _IN, _INT, _IN, _IN, _IN, _INT, _IN, *[_DOUBLE] * 5, _IN, _INT, _INT, *[_OUT] * 4],
    "napa_pose_mirror": [_IN, _IN, _IN, _INT, _IN, _OUT],
    "napa_tag_angles": [_IN, _INT, _IN, _OUT],
    "napa_tag_angle_covariances": [_IN, _INT, _IN, _DOUBLE, _OUT],
}
_SQUARE = 48  # NAPA_POSE_SQUARE
# Bytes of a camera (NAPA_POSE_CAMERA), a pixel, a tag's four, a point, a 3x3 matrix and a 4x4 one.
_CAMERA, _PIXEL, _CORNERS, _POINT, _AXES, _POSE = 152, 16, 64, 24, 72, 128

_FISHEYE = np.float64(1.0).tobytes()  # a packed camera's last number, 0 for the standard model


@cache
def _library() -> ctypes.CDLL:
    from . import napa_detector  # imports this package's types, which import this module

    library = napa_detector._library()
    # An older library has the other names too, but takes a smaller camera and fewer arguments.
    size = getattr(library, "napa_pose_camera_size", None)
    if size is None or size() != _CAMERA or not all(hasattr(library, name) for name in _SIGNATURES):
        raise napa_detector.NativeLibraryError("poses require an updated native library; rebuild napa-vision")
    for name, argument_types in _SIGNATURES.items():
        function = getattr(library, name)
        function.argtypes, function.restype = argument_types, _INT
    return library


def numbers(name: str, values: np.ndarray, *shape: int) -> bytes:
    """An array of this shape as C reads it, whatever its type, layout and flags."""

    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, not {array.shape}")
    return array.tobytes()


def _written(array: np.ndarray) -> ctypes.c_double | None:
    """A new float64 array as an argument for C to write to, several times faster than ``array.ctypes``."""

    return _DOUBLE.from_buffer(array) if array.size else None


def _require(sizes_match: bool) -> None:
    if not sizes_match:
        raise ValueError("pose inputs have the wrong number of values")


def packed_camera(
    camera_matrix: np.ndarray, distortion_coefficients: np.ndarray | None, lens_model: str = "brown_conrady"
) -> bytes | None:
    """A camera as the native functions take it, or ``None`` for shapes OpenCV refuses.

    As in OpenCV's pose functions, the matrix's skew is not used. A fisheye camera, which OpenCV's do not take, raises
    ``ValueError`` unless it is as ``CameraCalibration`` wants it.
    """

    matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(() if distortion_coefficients is None else distortion_coefficients, dtype=np.float64)
    if lens_model == "fisheye":
        return _packed_fisheye(matrix.tobytes(), matrix.shape, distortion.tobytes(), distortion.shape)
    if lens_model != "brown_conrady":
        raise ValueError('lens_model must be "brown_conrady" or "fisheye"')
    return _packed(matrix.tobytes(), matrix.shape, distortion.tobytes(), distortion.shape)


@lru_cache(maxsize=64)
def _packed(matrix: bytes, matrix_shape: tuple[int, ...], distortion: bytes, shape: tuple[int, ...]) -> bytes | None:
    size = len(distortion) // 8
    if matrix_shape != (3, 3) or size not in _COEFFICIENT_COUNTS:
        return None
    if size and (len(shape) > 3 or size != max(shape[:2])):  # OpenCV takes a third dimension as channels
        return None
    given = np.frombuffer(matrix)
    return given[[0, 4, 2, 5]].tobytes() + distortion + bytes(8 * (15 - size))


@lru_cache(maxsize=64)
def _packed_fisheye(matrix: bytes, matrix_shape: tuple[int, ...], distortion: bytes, shape: tuple[int, ...]) -> bytes:
    if matrix_shape != (3, 3) or shape not in {(4,), (4, 1), (1, 4)}:
        raise ValueError("a fisheye camera needs a 3x3 matrix and 4 distortion coefficients")
    given, bends = np.frombuffer(matrix).reshape(3, 3), np.frombuffer(distortion)
    if not (np.isfinite(given).all() and np.isfinite(bends).all()):
        raise ValueError("a fisheye camera's matrix and distortion coefficients must be finite")
    if not (_canonical_pinhole(given) and given[0, 0] > 0.0 and given[1, 1] > 0.0 and given[0, 1] == 0.0):
        raise ValueError("a fisheye camera needs a pinhole matrix with positive focal lengths and no skew")
    return given.ravel()[[0, 4, 2, 5]].tobytes() + distortion + bytes(80) + _FISHEYE


def square_poses(
    corners: bytes, count: int, tag_size_m: float, camera: bytes, max_error_px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each tag's two IPPE poses, from its four corners' pixels.

    Returns three views of one array: the poses' ``(N, 2, 2, 3, 1)`` rotation vectors and translations; each tag's two
    RMS corner errors, how many poses it has and its distance in the first, ``(N, 4)``; and both poses as transforms,
    ``(N, 2, 4, 4)``.
    """

    _require(len(corners) == count * _CORNERS and len(camera) == _CAMERA)
    out = np.empty((count, _SQUARE))
    _check(_library().napa_pose_squares(corners, count, tag_size_m, camera, max_error_px, _written(out)))
    return out[:, :12].reshape(count, 2, 2, 3, 1), out[:, 12:16], out[:, 16:].reshape(count, 2, 4, 4)


def camera_from_tag(
    vectors: bytes, tag_size_m: float, field_to_tag: bytes, camera: bytes | None = None
) -> tuple[np.ndarray, int]:
    """The camera's two poses in the field, ``(2, 4, 4)``, from a tag's two rotation vectors and translations.

    The status is 1, 0 for a pose that is not finite or has the tag behind the camera, or -2 for a result not finite. A
    fisheye ``camera`` also sees tags past 90 degrees.
    """

    _require(len(vectors) == 4 * _POINT and len(field_to_tag) == _POSE and (camera is None or len(camera) == _CAMERA))
    poses = np.empty((2, 4, 4))
    return poses, _library().napa_camera_from_tag(vectors, tag_size_m, camera, field_to_tag, _written(poses))


class CameraFit(NamedTuple):
    """A camera pose from several tags."""

    camera_from_points: np.ndarray  # OpenCV's axes on both sides
    field_to_camera: np.ndarray  # WPILib's
    mean_distance: float
    tag_errors: list[float]  # each tag's mean squared corner error in px^2, infinite with a corner behind the camera


def camera_pose(points: bytes, pixels: bytes, camera: bytes, given: np.ndarray | None = None) -> CameraFit | None:
    """The best pose for tags' corners in the field, in OpenCV's axes, or the fit of a ``given`` ``camera_from_points``.

    ``None`` when no pose has every corner in front of the camera, or a given one is not finite.
    """

    tags = len(pixels) // _CORNERS
    _require(
        tags > 0
        and len(pixels) == tags * _CORNERS
        and len(points) == 4 * tags * _POINT
        and len(camera) == _CAMERA
        and (given is None or given.shape == (4, 4))
    )
    out = np.empty(33 + tags)
    if given is not None:
        out[:16] = given.ravel()
    if _library().napa_pose_camera(points, pixels, tags, camera, given is None, _written(out)) != 1:
        return None
    distance, *errors = out[32:].tolist()
    return CameraFit(out[:16].reshape(4, 4), out[16:32].reshape(4, 4), distance, errors)


class Mixtures(NamedTuple):
    """Weighted parts of poses, and the covariance of each whole about its first part."""

    transforms: np.ndarray
    covariances: np.ndarray
    weights: np.ndarray
    summaries: np.ndarray


def pair_mixtures(
    transforms: bytes,
    solutions: Sequence[int],
    points: bytes,
    pixels: bytes,
    camera: bytes,
    corner_noise_px: float,
    tempering: float,
    slack: float,
    *,
    inverse: bool = False,
    opencv_from_camera: bytes | None = None,
) -> tuple[Mixtures, list[int]]:
    """Both solutions, ``(N, 2, 4, 4)``, of planar targets as mixtures of the two, and how many have a covariance.

    ``pixels`` has each target's in turn and ``points`` are shared. With ``inverse``, the transforms and results are the
    camera's poses in the points' frame rather than the reverse.
    """

    count, points_each = len(solutions), len(points) // _POINT
    _require(
        len(transforms) == 2 * count * _POSE
        and len(points) == points_each * _POINT
        and len(pixels) == count * points_each * _PIXEL
        and len(camera) == _CAMERA
        and (opencv_from_camera is None or len(opencv_from_camera) == _AXES)
    )
    covariances, weights, summaries = np.empty((count, 2, 6, 6)), np.empty((count, 2)), np.empty((count, 2, 6, 6))
    defined = (_INT * count)(*solutions)
    status = _library().napa_pose_pairs(
        transforms,
        defined,
        count,
        inverse,
        opencv_from_camera,
        points,
        pixels,
        points_each,
        camera,
        corner_noise_px,
        tempering,
        slack,
        _written(covariances),
        _written(weights),
        _written(summaries),
    )
    _check(status)
    return Mixtures(np.frombuffer(transforms).reshape(count, 2, 4, 4), covariances, weights, summaries), defined[:]


def path_mixture(
    camera_from_points: bytes,
    mirror: bytes | None,
    points: bytes,
    pixels: bytes | None,
    camera: bytes,
    corner_noise_px: float,
    tempering: float,
    slack: float,
    *,
    steps: bytes = bytes(8),
    skip_sigmas: float = 0.0,
    skip_ssr: float = 0.0,
    iterations: int = 0,
    inverse: bool = False,
    opencv_from_camera: bytes | None = None,
) -> Mixtures | None:
    """A pose as the mixture of the ``steps`` toward ``mirror``, or of itself alone without one; ``None`` if undefined.

    The result has one pose: arrays ``(M, 4, 4)``, ``(M, 6, 6)``, ``(M,)`` and ``(6, 6)``.
    """

    count, size = len(points) // _POINT, len(steps) // 8
    _require(
        len(camera_from_points) == _POSE
        and (mirror is None or len(mirror) == _POSE)
        and len(points) == count * _POINT
        and (pixels is None or len(pixels) == count * _PIXEL)
        and len(camera) == _CAMERA
        and (opencv_from_camera is None or len(opencv_from_camera) == _AXES)
        and len(steps) == size * 8
    )
    result = Mixtures(np.empty((size, 4, 4)), np.empty((size, 6, 6)), np.empty(size), np.empty((6, 6)))
    status = _library().napa_pose_path(
        camera_from_points,
        mirror,
        inverse,
        opencv_from_camera,
        points,
        pixels,
        count,
        camera,
        corner_noise_px,
        tempering,
        slack,
        skip_sigmas,
        skip_ssr,
        steps,
        size,
        iterations,
        *map(_written, result),
    )
    _check(status)
    if status == 0:
        return None
    return Mixtures(result.transforms[:status], result.covariances[:status], result.weights[:status], result.summaries)


def mirrored_pose(camera_from_points: bytes, points: bytes, pixels: bytes, camera: bytes) -> np.ndarray | None:
    """The mirror solution of a (nearly) planar target's pose, in OpenCV's camera axes, or ``None`` without one.

    Tags on one wall form one plane, which has the same two-fold ambiguity as a single tag. IPPE on the flattened points
    gives both candidates, and the one farther from the solved pose is returned. It is only a rough guide to where the
    mirror lies: ``path_mixture`` re-solves the path toward it against the true points.
    """

    count = len(points) // _POINT
    _require(
        len(camera_from_points) == _POSE
        and len(points) == count * _POINT
        and len(pixels) == count * _PIXEL
        and len(camera) == _CAMERA
    )
    mirror = np.empty((4, 4))
    status = _library().napa_pose_mirror(camera_from_points, points, pixels, count, camera, _written(mirror))
    _check(status)
    return mirror if status else None


def tag_angles(pixels: bytes, camera: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Viewing angles of each tag's corners, ``(N, 4, 2)``, and their means, ``(N, 2)``; NaN from 90 degrees on."""

    count = len(pixels) // _CORNERS
    _require(len(pixels) == count * _CORNERS and len(camera) == _CAMERA)
    out = np.empty((count, 10))
    _check(_library().napa_tag_angles(pixels, count, camera, _written(out)))
    return out[:, :8].reshape(count, 4, 2), out[:, 8:]


def tag_angle_covariances(corner_angles: bytes, camera: bytes, corner_noise_px: float) -> np.ndarray:
    """Covariances ``(N, 2, 2)`` of tags' mean corner angles; NaN for a tag without one."""

    count = len(corner_angles) // _CORNERS
    _require(len(corner_angles) == count * _CORNERS and len(camera) == _CAMERA)
    out = np.empty((count, 2, 2))
    _check(_library().napa_tag_angle_covariances(corner_angles, count, camera, corner_noise_px, _written(out)))
    return out


def _check(status: int) -> None:
    if status == -2:
        raise ValueError("covariance must be a finite 6x6 array")
    if status < 0:
        raise ValueError("invalid pose input")
