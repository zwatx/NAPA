"""The native pose arithmetic (``_native/core/pose.c``) behind ``solvers`` and ``covariance``."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from functools import cache
from typing import NamedTuple

import numpy as np

_COEFFICIENT_COUNTS = (0, 4, 5, 8, 12, 14)
_INPUT = ctypes.c_char_p  # float64 numbers as the bytes from _numbers
_OUTPUT = ctypes.POINTER(ctypes.c_double)
_SIGNATURES = {
    "napa_pose_squares": [_INPUT, ctypes.c_int, ctypes.c_double, _INPUT, ctypes.c_double]
    + [_OUTPUT, _OUTPUT, ctypes.POINTER(ctypes.c_int)],
    "napa_pose_pairs": [_INPUT, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    + [_INPUT, _INPUT, _INPUT, ctypes.c_int, _INPUT]
    + [ctypes.c_double] * 3
    + [_OUTPUT] * 3,
    "napa_pose_path": [_INPUT, _INPUT, ctypes.c_int, _INPUT, _INPUT, _INPUT, ctypes.c_int, _INPUT]
    + [ctypes.c_double] * 5
    + [_INPUT, ctypes.c_int, ctypes.c_int]
    + [_OUTPUT] * 4,
    "napa_pose_mirror": [*[_INPUT] * 6, ctypes.c_int, _INPUT, _OUTPUT],
    "napa_pose_errors": [_INPUT, _INPUT, _INPUT, ctypes.c_int, _INPUT, _OUTPUT],
}


@cache
def _library() -> ctypes.CDLL:
    from . import napa_detector  # imports this package's types, which import this module

    library = napa_detector._library()
    for name, argument_types in _SIGNATURES.items():
        if not hasattr(library, name):
            raise napa_detector.NativeLibraryError("poses require an updated native library; rebuild napa-vision")
        function = getattr(library, name)
        function.argtypes, function.restype = argument_types, ctypes.c_int
    return library


def _numbers(name: str, values: np.ndarray, *shape: int) -> bytes:
    """A snapshot of an array of this shape as C reads it: float64 in C order, whatever the array's layout and flags."""

    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, not {array.shape}")
    return array.tobytes()


def _written(array: np.ndarray) -> ctypes.c_double | None:
    """A new float64 array as an argument for C to write to, several times faster than ``array.ctypes``."""

    return ctypes.c_double.from_buffer(array) if array.size else None


def packed_camera(camera_matrix: np.ndarray, distortion_coefficients: np.ndarray | None) -> np.ndarray | None:
    """A snapshot of a camera as the native functions take it, or ``None`` for shapes OpenCV refuses.

    As in OpenCV's pose functions, the matrix's skew is not used.
    """

    matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(() if distortion_coefficients is None else distortion_coefficients, dtype=np.float64)
    size = distortion.size
    if matrix.shape != (3, 3) or size not in _COEFFICIENT_COUNTS or (size and size != max(distortion.shape)):
        return None
    packed = np.zeros(18)
    packed[:4] = matrix.item(0), matrix.item(4), matrix.item(2), matrix.item(5)
    packed[4 : 4 + size] = distortion.ravel()
    return packed


def square_poses(
    corners: np.ndarray, tag_size_m: float, camera: np.ndarray, max_error_px: float
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Each tag's two IPPE poses from ``(N, 4, 2)`` float64 corners, and how many of them it has.

    The poses are ``(N, 2, 7)`` rotation vectors, translations and RMS corner errors, and ``(N, 2, 4, 4)`` transforms.
    """

    count = len(corners)
    inputs = _numbers("corners", corners, count, 4, 2), _numbers("camera", camera, 18)
    vectors, transforms, solutions = np.empty((count, 2, 7)), np.empty((count, 2, 4, 4)), (ctypes.c_int * count)()
    status = _library().napa_pose_squares(
        inputs[0],
        count,
        tag_size_m,
        inputs[1],
        max_error_px,
        _written(vectors),
        _written(transforms),
        solutions,
    )
    _check(status)
    return vectors, transforms, solutions[:]


class Mixtures(NamedTuple):
    """Weighted parts of poses, and the covariance of each whole about its first part."""

    transforms: np.ndarray
    covariances: np.ndarray
    weights: np.ndarray
    summaries: np.ndarray


def pair_mixtures(
    transforms: np.ndarray,
    solutions: Sequence[int],
    points: np.ndarray,
    pixels: np.ndarray,
    camera: np.ndarray,
    corner_noise_px: float,
    tempering: float,
    slack: float,
    *,
    inverse: bool = False,
    opencv_from_camera: np.ndarray | None = None,
) -> tuple[Mixtures, list[int]]:
    """Both solutions of ``(N, 2, 4, 4)`` planar targets as mixtures of the two, and how many have a covariance.

    ``pixels`` is ``(N, K, 2)`` and ``points`` ``(K, 3)``. With ``inverse``, the transforms and results are the camera's
    poses in the points' frame rather than the reverse.
    """

    count, size = len(transforms), len(points)
    if len(solutions) != count:
        raise ValueError(f"solutions must have one entry for each of {count} transforms, not {len(solutions)}")
    poses = _numbers("transforms", transforms, count, 2, 4, 4)
    result = Mixtures(
        np.frombuffer(poses).reshape(count, 2, 4, 4),
        np.empty((count, 2, 6, 6)),
        np.empty((count, 2)),
        np.empty((count, 2, 6, 6)),
    )
    defined = (ctypes.c_int * count)(*solutions)
    status = _library().napa_pose_pairs(
        poses,
        defined,
        count,
        inverse,
        None if opencv_from_camera is None else _numbers("opencv_from_camera", opencv_from_camera, 3, 3),
        _numbers("points", points, size, 3),
        _numbers("pixels", pixels, count, size, 2),
        size,
        _numbers("camera", camera, 18),
        corner_noise_px,
        tempering,
        slack,
        *map(_written, result[1:]),
    )
    _check(status)
    return result, defined[:]


def path_mixture(
    camera_from_points: np.ndarray,
    mirror: np.ndarray | None,
    points: np.ndarray,
    pixels: np.ndarray | None,
    camera: np.ndarray,
    corner_noise_px: float,
    tempering: float,
    slack: float,
    *,
    steps: Sequence[float] = (0.0,),
    skip_sigmas: float = 0.0,
    skip_ssr: float = 0.0,
    iterations: int = 0,
    inverse: bool = False,
    opencv_from_camera: np.ndarray | None = None,
) -> Mixtures | None:
    """A pose as the mixture of the steps toward ``mirror``, or of itself alone without one; ``None`` if undefined.

    The result has one pose: arrays ``(M, 4, 4)``, ``(M, 6, 6)``, ``(M,)`` and ``(6, 6)``.
    """

    count, size = len(points), len(steps)
    result = Mixtures(np.empty((size, 4, 4)), np.empty((size, 6, 6)), np.empty(size), np.empty((6, 6)))
    status = _library().napa_pose_path(
        _numbers("camera_from_points", camera_from_points, 4, 4),
        None if mirror is None else _numbers("mirror", mirror, 4, 4),
        inverse,
        None if opencv_from_camera is None else _numbers("opencv_from_camera", opencv_from_camera, 3, 3),
        _numbers("points", points, count, 3),
        None if pixels is None else _numbers("pixels", pixels, count, 2),
        count,
        _numbers("camera", camera, 18),
        corner_noise_px,
        tempering,
        slack,
        skip_sigmas,
        skip_ssr,
        _numbers("steps", steps, size),
        size,
        iterations,
        *map(_written, result),
    )
    _check(status)
    if status == 0:
        return None
    return Mixtures(result.transforms[:status], result.covariances[:status], result.weights[:status], result.summaries)


def mirrored_pose(
    camera_from_points: np.ndarray,
    points: np.ndarray,
    plane_points: np.ndarray,
    plane_axes: np.ndarray,
    centroid: np.ndarray,
    pixels: np.ndarray,
    camera: np.ndarray,
) -> np.ndarray | None:
    """The pose of a plane's points, in OpenCV's camera axes, that mirrors the given one, or ``None`` without one."""

    mirror, count = np.empty((4, 4)), len(points)
    status = _library().napa_pose_mirror(
        _numbers("camera_from_points", camera_from_points, 4, 4),
        _numbers("points", points, count, 3),
        _numbers("plane_points", plane_points, count, 3),
        _numbers("plane_axes", plane_axes, 3, 3),
        _numbers("centroid", centroid, 3),
        _numbers("pixels", pixels, count, 2),
        count,
        _numbers("camera", camera, 18),
        _written(mirror),
    )
    _check(status)
    return mirror if status else None


def tag_errors(
    camera_from_points: np.ndarray, points: np.ndarray, pixels: np.ndarray, camera: np.ndarray
) -> np.ndarray:
    """Each tag's mean squared corner error in px^2, from four points each; infinite with a corner behind the camera."""

    count = len(points) // 4
    errors = np.empty(count)
    status = _library().napa_pose_errors(
        _numbers("camera_from_points", camera_from_points, 4, 4),
        _numbers("points", points, 4 * count, 3),
        _numbers("pixels", pixels, 4 * count, 2),
        count,
        _numbers("camera", camera, 18),
        _written(errors),
    )
    _check(status)
    return errors


def _check(status: int) -> None:
    if status == -2:
        raise ValueError("covariance must be a finite 6x6 array")
    if status < 0:
        raise ValueError("invalid pose input")
