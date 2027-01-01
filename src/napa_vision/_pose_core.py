"""The native pose arithmetic (``_native/core/pose.c``) behind ``solvers`` and ``covariance``."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from functools import cache
from typing import NamedTuple

import numpy as np

_COEFFICIENT_COUNTS = (0, 4, 5, 8, 12, 14)
_DOUBLES = ctypes.POINTER(ctypes.c_double)
_SIGNATURES = {
    "napa_pose_squares": [_DOUBLES, ctypes.c_int, ctypes.c_double, _DOUBLES, ctypes.c_double]
    + [_DOUBLES, _DOUBLES, ctypes.POINTER(ctypes.c_int)],
    "napa_pose_pairs": [_DOUBLES, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    + [_DOUBLES, _DOUBLES, _DOUBLES, ctypes.c_int, _DOUBLES]
    + [ctypes.c_double] * 3
    + [_DOUBLES] * 3,
    "napa_pose_path": [_DOUBLES, _DOUBLES, ctypes.c_int, _DOUBLES, _DOUBLES, _DOUBLES, ctypes.c_int, _DOUBLES]
    + [ctypes.c_double] * 5
    + [_DOUBLES, ctypes.c_int, ctypes.c_int]
    + [_DOUBLES] * 4,
    "napa_pose_mirror": [*[_DOUBLES] * 6, ctypes.c_int, _DOUBLES, _DOUBLES],
    "napa_pose_errors": [_DOUBLES, _DOUBLES, _DOUBLES, ctypes.c_int, _DOUBLES, _DOUBLES],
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


def _doubles(array: np.ndarray | None) -> ctypes.c_double | None:
    """A C-ordered, writeable float64 array as a pointer argument; it is several times faster than ``array.ctypes``."""

    return None if array is None else ctypes.c_double.from_buffer(array)


def _copied(values: np.ndarray) -> np.ndarray:
    return np.array(values, dtype=np.float64, order="C")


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
    vectors, transforms, solutions = np.empty((count, 2, 7)), np.empty((count, 2, 4, 4)), (ctypes.c_int * count)()
    status = _library().napa_pose_squares(
        _doubles(corners),
        count,
        tag_size_m,
        _doubles(camera),
        max_error_px,
        _doubles(vectors),
        _doubles(transforms),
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

    count = len(transforms)
    result = Mixtures(_copied(transforms), np.empty((count, 2, 6, 6)), np.empty((count, 2)), np.empty((count, 2, 6, 6)))
    defined = (ctypes.c_int * count)(*solutions)
    status = _library().napa_pose_pairs(
        _doubles(result.transforms),
        defined,
        count,
        inverse,
        None if opencv_from_camera is None else _doubles(_copied(opencv_from_camera)),
        _doubles(_copied(points)),
        _doubles(_copied(pixels)),
        len(points),
        _doubles(camera),
        corner_noise_px,
        tempering,
        slack,
        *map(_doubles, result[1:]),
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

    size = len(steps)
    result = Mixtures(np.empty((size, 4, 4)), np.empty((size, 6, 6)), np.empty(size), np.empty((6, 6)))
    status = _library().napa_pose_path(
        _doubles(_copied(camera_from_points)),
        None if mirror is None else _doubles(_copied(mirror)),
        inverse,
        None if opencv_from_camera is None else _doubles(_copied(opencv_from_camera)),
        _doubles(_copied(points)),
        None if pixels is None else _doubles(_copied(pixels)),
        len(points),
        _doubles(camera),
        corner_noise_px,
        tempering,
        slack,
        skip_sigmas,
        skip_ssr,
        (ctypes.c_double * size)(*steps),
        size,
        iterations,
        *map(_doubles, result),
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

    mirror = np.empty((4, 4))
    inputs = (camera_from_points, points, plane_points, plane_axes, centroid, pixels)
    status = _library().napa_pose_mirror(
        *[_doubles(_copied(values)) for values in inputs], len(points), _doubles(camera), _doubles(mirror)
    )
    _check(status)
    return mirror if status else None


def tag_errors(
    camera_from_points: np.ndarray, points: np.ndarray, pixels: np.ndarray, camera: np.ndarray
) -> np.ndarray:
    """Each tag's mean squared corner error in px^2, from four points each; infinite with a corner behind the camera."""

    errors = np.empty(len(points) // 4)
    inputs = (camera_from_points, points, pixels)
    status = _library().napa_pose_errors(
        *[_doubles(_copied(values)) for values in inputs], len(errors), _doubles(camera), _doubles(errors)
    )
    _check(status)
    return errors


def _check(status: int) -> None:
    if status == -2:
        raise ValueError("covariance must be a finite 6x6 array")
    if status < 0:
        raise ValueError("invalid pose input")
