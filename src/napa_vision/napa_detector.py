"""Napa's AprilTag detector, loaded from the bundled C library with ctypes."""

from __future__ import annotations

import ctypes
import os
import warnings
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import _canonical_pinhole
from .types import FiducialImageObservation

_LIBRARY_ENV = "NAPA_CORE_LIBRARY"
_LIBRARY_PATTERNS = ("_napa_core*.so", "_napa_core*.pyd")
_MAX_STRIDE = (1 << 31) - 1  # native row strides are signed C ints
# Copies of the C core's constants. tests/test_native_constants.py compares them with the C definitions.
_MAX_SIDE = 30000
_MAX_THREADS = 16
_BORDER_CELLS = 28
_TAG_SHAPES = {"tall": 1, "wide": 2}
_OPTION_SOFT_DECODE = 1
_OPTION_ALIGN_CORNERS = 2
_OPTION_RECOVER_SMALL_TAGS = 4
_OPTION_FIT_TAG_EDGES = 8
_LENS_MODELS = {"brown_conrady": 1, "fisheye": 2}
_MIN_WORK_BUDGET = 16
_MAX_WORK_BUDGET = 65535
_GRAY_BGR_WEIGHTS = (3735, 19235, 9798)


def _search_stride(min_tag_px: int, width: int) -> int:
    """The finest level's sampling step for a family ``width`` cells across: ``base`` in core/detect_pass.c."""
    return max(1, min_tag_px * 3 // (4 * width))


def _min_tag_px_band(stride: int, width: int) -> tuple[int, int]:
    """The first and last ``min_tag_px`` whose ``_search_stride`` is ``stride``."""
    return (4 * width * stride + 2) // 3, (4 * width * (stride + 1) - 1) // 3


def _lens_arguments(camera: Any) -> tuple[int, Any, Any, int]:
    """napa_set_lens arguments for ``camera``: a calibration, or (camera_matrix, distortion[, "fisheye"])."""

    if hasattr(camera, "camera_matrix") and hasattr(camera, "distortion_coefficients"):
        matrix, distortion, model = camera.camera_matrix, camera.distortion_coefficients, "brown_conrady"
    elif isinstance(camera, tuple) and len(camera) in (2, 3):
        matrix, distortion = camera[:2]
        model = camera[2] if len(camera) == 3 else "brown_conrady"
    else:
        raise ValueError(
            "camera must be None, a CameraCalibration, or (camera_matrix, distortion_coefficients[, model])"
        )
    if model not in _LENS_MODELS:
        raise ValueError('camera model must be "brown_conrady" or "fisheye"')
    try:
        matrix = np.asarray(matrix, dtype=np.float64)
        distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError("camera matrix and distortion coefficients must contain numbers") from exc
    if (
        matrix.shape != (3, 3)
        or not np.all(np.isfinite(matrix))
        or not _canonical_pinhole(matrix)
        or matrix[0, 0] <= 0.0
        or matrix[1, 1] <= 0.0
    ):
        raise ValueError("camera matrix must be a finite 3x3 pinhole matrix with positive focal lengths")
    counts = (4,) if model == "fisheye" else (4, 5, 8, 12, 14)
    if len(distortion) not in counts or not np.all(np.isfinite(distortion)):
        raise ValueError(f"camera {model} distortion must be {' or '.join(map(str, counts))} finite values")
    if len(distortion) == 14 and np.any(distortion[12:] != 0.0):
        raise ValueError("camera tilted-sensor terms (tau_x, tau_y) are not supported; they must be 0")
    if np.any(np.abs(distortion) > 1e6):
        raise ValueError("camera distortion coefficients must be at most 1e6 in magnitude")
    intrinsics = (ctypes.c_double * 5)(matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], matrix[0, 1])
    coefficients = (ctypes.c_double * len(distortion))(*distortion.tolist())
    return _LENS_MODELS[model], intrinsics, coefficients, len(distortion)


class _Params(ctypes.Structure):
    _fields_ = [
        ("min_tag_px", ctypes.c_int),
        ("max_hamming", ctypes.c_int),
        ("min_contrast", ctypes.c_int),
        ("min_border_cells", ctypes.c_int),
        ("sharpening_x100", ctypes.c_int),
        ("split_touching", ctypes.c_int),
    ]


class _Detection(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("hamming", ctypes.c_int),
        ("decision_margin", ctypes.c_float),
        ("corners", ctypes.c_double * 8),
    ]


class _FamilyLayout(ctypes.Structure):
    _fields_ = [
        ("ncodes", ctypes.c_int),
        ("nbits", ctypes.c_int),
        ("width", ctypes.c_int),
        ("total_width", ctypes.c_int),
        ("reversed", ctypes.c_int),
        ("min_distance", ctypes.c_int),
        ("max_hamming", ctypes.c_int),
        ("recommended_hamming", ctypes.c_int),
        ("x", ctypes.c_int8 * 64),
        ("y", ctypes.c_int8 * 64),
    ]


class NativeLibraryError(RuntimeError):
    """Raised when the compiled Napa core library is unavailable."""


def _accepted(status: int, setting: str) -> None:
    """Raise unless a native call that takes values Python has already validated returned 0."""

    if status != 0:
        raise NativeLibraryError(f"the native library rejected {setting} (status {status}); rebuild napa-vision")


@cache
def _library() -> ctypes.CDLL:
    override = os.environ.get(_LIBRARY_ENV)
    native_dir = Path(__file__).resolve().parent / "_native"
    if override:
        # An explicit override is used or fails loudly; falling back would hide a broken build.
        candidates = [Path(override)]
    else:
        candidates = [path for pattern in _LIBRARY_PATTERNS for path in sorted(native_dir.glob(pattern))]
    errors: list[str] = []
    for candidate in candidates:
        try:
            library = ctypes.CDLL(str(candidate))
            if hasattr(library, "napa_params_size"):
                library.napa_params_size.restype = ctypes.c_int
                library.napa_params_size.argtypes = []
            library.napa_destroy.restype = None
            library.napa_destroy.argtypes = [ctypes.c_void_p]
            library.napa_create_family.restype = ctypes.c_void_p
            library.napa_create_family.argtypes = [ctypes.c_char_p]
            library.napa_family_count.restype = ctypes.c_int
            library.napa_family_count.argtypes = []
            library.napa_family_name.restype = ctypes.c_char_p
            library.napa_family_name.argtypes = [ctypes.c_int]
            library.napa_family_info.restype = ctypes.c_int
            library.napa_family_info.argtypes = [ctypes.c_char_p, ctypes.POINTER(_FamilyLayout)]
            library.napa_family_code.restype = ctypes.c_int
            library.napa_family_code.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
            library.napa_detect.restype = ctypes.c_int
            library.napa_detect.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(_Params),
                ctypes.POINTER(_Detection),
                ctypes.c_int,
            ]
        except (OSError, AttributeError) as exc:
            errors.append(f"{candidate}: {exc}")
            continue
        if hasattr(library, "napa_detect_shadows"):
            library.napa_detect_shadows.restype = ctypes.c_int
            library.napa_detect_shadows.argtypes = library.napa_detect.argtypes
        if hasattr(library, "napa_detect_shadows_configured"):
            library.napa_detect_shadows_configured.restype = ctypes.c_int
            library.napa_detect_shadows_configured.argtypes = [*library.napa_detect.argtypes, ctypes.c_int]
        if hasattr(library, "napa_detect_soft"):
            library.napa_detect_soft.restype = ctypes.c_int
            library.napa_detect_soft.argtypes = [*library.napa_detect.argtypes, ctypes.c_int, ctypes.c_int]
        if hasattr(library, "napa_set_camera_gamma"):
            library.napa_set_camera_gamma.restype = ctypes.c_int
            library.napa_set_camera_gamma.argtypes = [ctypes.c_void_p, ctypes.c_double]
        if hasattr(library, "napa_gray_from_pixels"):
            library.napa_gray_from_pixels.restype = ctypes.c_int
            library.napa_gray_from_pixels.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
        if hasattr(library, "napa_set_threads"):
            library.napa_set_threads.restype = ctypes.c_int
            library.napa_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(library, "napa_set_lens"):
            library.napa_set_lens.restype = ctypes.c_int
            library.napa_set_lens.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int,
            ]
        if hasattr(library, "napa_set_tag_shape"):
            library.napa_set_tag_shape.restype = ctypes.c_int
            library.napa_set_tag_shape.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(library, "napa_set_fast_lens_guide"):
            library.napa_set_fast_lens_guide.restype = ctypes.c_int
            library.napa_set_fast_lens_guide.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(library, "napa_set_regrow_small_tags"):
            library.napa_set_regrow_small_tags.restype = ctypes.c_int
            library.napa_set_regrow_small_tags.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(library, "napa_set_work_budget") and hasattr(library, "napa_work_budget_cut"):
            library.napa_set_work_budget.restype = ctypes.c_int
            library.napa_set_work_budget.argtypes = [ctypes.c_void_p, ctypes.c_int]
            library.napa_work_budget_cut.restype = ctypes.c_int
            library.napa_work_budget_cut.argtypes = [ctypes.c_void_p]
        if hasattr(library, "napa_set_fine_search"):
            library.napa_set_fine_search.restype = ctypes.c_int
            library.napa_set_fine_search.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(library, "napa_border_bias_cells"):
            library.napa_border_bias_cells.restype = ctypes.c_int
            library.napa_border_bias_cells.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(_Params),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
        if hasattr(library, "napa_detect_options"):
            library.napa_detect_options.restype = ctypes.c_int
            library.napa_detect_options.argtypes = [
                *library.napa_detect.argtypes,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
        if hasattr(library, "napa_corner_noise"):
            library.napa_corner_noise.restype = ctypes.c_int
            library.napa_corner_noise.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        return library
    detail = "; ".join(errors) if errors else f"no compiled library in {native_dir}"
    raise NativeLibraryError(
        f"The Napa core library is unavailable ({detail}). Reinstall napa-vision with a C compiler "
        f"available, or set {_LIBRARY_ENV} to a built library."
    )


def families() -> tuple[str, ...]:
    """The tag families Napa detects, tag36h11 (the default) first."""

    library = _library()
    return tuple(library.napa_family_name(index).decode() for index in range(library.napa_family_count()))


def native_available() -> bool:
    """Return whether the compiled Napa core can be loaded on this platform."""

    try:
        _library()
    except NativeLibraryError:
        return False
    return True


class NapaDetector:
    """Sparse-sampling AprilTag detector implemented in portable C, for one tag family.

    ``family`` is any of ``families()``; the default, tag36h11, is the FRC family. The detector samples
    one pixel every three quarters of a cell in each direction, so every border crossing of a tag at
    least ``min_tag_px`` pixels wide contains a sample from the border's dark core, even with mild blur.
    ``min_tag_px`` is the side of the square whose corners are reported (the tag size for poses). Smaller
    tags may be missed. Corners are fitted at full resolution and returned in OpenCV's AprilTag corner
    order, in pixel-centre coordinates. The default is 22; increasing it trades small-tag sensitivity for speed.
    Blurred and motion-streaked tag36h11 tags are corrected automatically; see ``camera_gamma`` below.

    ``split_touching`` finds tags whose border touches another dark shape at a corner, as in AprilGrid calibration
    boards and tags set in a checkerboard: such a tag and its neighbours form one blob, which isn't tag-shaped. The
    extra tags come after the others, which are unchanged. The default, ``"auto"``, splits only frames where a tag
    it finds has dark squares off its corners, and runs board-lattice recovery (for missing tags up to 256 px on regular
    grids, on eligible eight-cell families without ``tag_shape`` or ``camera_gamma``) whenever at least three decoded
    tags form a regular pitch. A board whose tags all merge, so that none is found, isn't split. ``True`` splits every
    frame, finding those boards and tags touching other dark shapes too, at a cost on every frame; see the detection
    guide. ``False`` turns splitting off, and board-lattice recovery off from ``min_tag_px=16`` up; below 16 it still
    runs for eligible configurations up to a 24 px tag side.

    ``recover_shadows=True`` (experimental, off by default) adds a lower-threshold proposal pass for tags whose
    border merges into a dim background, as in shade or against a bright window. Ordinary results stay first,
    exactly as they are without recovery. Additions require zero corrected bits. Short-code families with high
    chance-match rates skip recovery. Expect extra full-frame work, incomplete shadow recovery, and no guarantee
    against false positives. ``shadow_min_tag_px`` optionally raises the recovery-only sampling minimum (from
    ``min_tag_px`` through 30000) to trade sensitivity for speed; ``None`` keeps the full sensitivity. A cheap coarse
    pass for larger tags is ``recover_shadows=True, shadow_min_tag_px=64``. Recovered outputs need not be a nested
    subset.

    ``soft_decode=True`` (experimental, tag36h11 only, off by default) adds tiny tags, about 8 to 19 pixels across,
    whose bits can't be read one by one, by comparing the whole tag with every code. They follow the ordinary
    results, which are unchanged apart from corners: below ``min_tag_px=16`` a soft read of a tag the ordinary pass
    read without refined corners moves that result's corners onto its own. Soft reads have ``soft_decoded=True`` and
    ``hamming=None``. Structured non-tags can pass, so treat them as weaker evidence; see the detection guide. It only
    helps at about ``min_tag_px=16``, apart from tags with a flat patch blocking part of the payload, which it can
    also read at any size.

    ``align_corners=True`` (experimental, tag36h11 only, off by default) moves the corners of blurred tags onto
    their own picture after decoding. It mainly helps motion blur, costs time on every blurred tag, and has no check
    on a real camera; see the detection guide.

    ``fit_tag_edges=True`` (experimental, tag36h11 only, off by default) re-fits each decoded tag's corners after
    ordinary refinement: to all its outer and interior cell edges, with blur and shift estimates per tag axis and
    one clipped-white estimate, or, when the edges are wide, the cells are small (under 4 pixels) or the white margin
    is cluttered, to the tag's whole picture with a blur and tone model. It keeps the ordinary corners for tags
    touching the frame, uncertain reads, reads made only after assuming a gamma, cells under 1.5 pixels and side
    edges over 3 cells wide, and whenever each fit tried fails its checks: a corner moved too far for the edges' blur
    (at most 1 pixel by the edge fit, 1.5 by the whole-tag fit), sides or interior lines left unexplained, bowed or
    unsupported, or too few edge points. With ``camera`` the edge fit runs in the lens' undistorted plane; leave the
    option off with an uncalibrated distorting lens. It never changes which tags are found or their IDs. Every
    eligible tag pays, fitted or refused: about 0.2 ms per tag on a Raspberry Pi 5. See the detection
    guide's Tag edge fit section.

    It also reports how well each tag's corners are known, in ``FiducialImageObservation.corner_noise_px``.

    ``camera_gamma`` (experimental, tag36h11 only, unset by default) is the gamma of a camera that outputs
    gamma-encoded video, such as most USB and sRGB cameras. Corners are then refined in linear light, which removes
    most of the error blur causes on those cameras. Leave it unset for a linear machine-vision camera, where a value
    makes corners worse. ``None`` and 1.0 are the same: NAPA estimates a curve per blurred tag, which a value above 1
    replaces. ``estimate_camera_gamma`` reads it from a recording; see the detection guide.

    ``tag_shape="tall"`` samples every other row while searching, for tags turned about the vertical axis, which look
    narrow and tall; ``"wide"`` samples every other column instead, for a camera mounted on its side. It needs
    ``min_tag_px`` up to 31 for tag36h11. At 16 it finds most of what ``min_tag_px=16`` adds over 22 at a fraction of
    its extra time; at 22 it takes about as long as ``min_tag_px=32`` and finds more of the narrow tags. The wrong
    direction is worse than not setting it; see the detection guide.

    ``fast_lens_guide=True`` (experimental, off by default) speeds up large, mostly empty frames such as
    lens-calibration shots: at two megapixels or more, with ``min_tag_px`` 22 to 31 for tag36h11 and no ``tag_shape``,
    the search covers only a rectangle around contrast found on a sparse grid. Tags between its samples can be missed;
    see the detection guide.

    ``regrow_small_tags=True`` (off by default) finds more small tags, up to about 28 pixels across, whose thin
    border comes apart when the search samples every other pixel: a candidate that doesn't fit or read is regrown
    from the full-resolution frame and tried again, at most 32 per pass. It found 2-10% more small tags in blurred
    match footage for about 2% more time, with no false detections in the benchmark; see the detection guide.

    ``fine_search=True`` (off by default) gives every blob the every-other-pixel search could not read a second look
    at full resolution, under the rules of ``min_tag_px=8`` and then once more with a threshold nearer white, and
    appends what reads after every other option has run: everything the detector finds without it, with the same
    other options, stays exactly as it was. It finds part of what ``min_tag_px=8`` adds for less extra time, and some
    tags with a washed-out border that ``min_tag_px=8`` misses. It needs a ``min_tag_px`` that samples every other
    pixel (22 to 31 for tag36h11) and no ``tag_shape``. It does nothing for tag16h5 and tagCircle21h7, whose codes
    random patterns match too easily, or on a frame ``fast_lens_guide`` crops, and it skips frames too cluttered to
    look at again cheaply; see the detection guide.

    ``camera`` (unset by default) is the camera's lens: a ``CameraCalibration``, or ``(camera_matrix,
    distortion_coefficients)`` in OpenCV's standard model, or ``(camera_matrix, distortion_coefficients, "fisheye")``
    for ``cv2.fisheye``'s. Each tag's sides are then fitted as straight lines through the lens instead of in pixels,
    which removes most of the corner error a distorting lens causes; the image is never remapped and corners stay in
    the frame's own pixels. Use the calibration made at this resolution; see the detection guide.

    ``recover_small_tags=True`` (experimental, tag36h11 only, off by default) retries undersized candidates that
    reached a first fit and appends reads with up to two corrected bits. It has no effect below ``max_hamming=2`` and
    can add wrong IDs; see the detection guide.

    ``work_budget`` (unset by default; 128 recommended, 16 to 65535) bounds the time a cluttered frame can take. Each
    search level then tries its candidates most tag-like first and stops once that many fits and decodes have failed
    since its last decoded tag, with 16 more allowed per decoded tag. Frames where no level stops give the same
    results as without it; after each call ``work_budget_cut`` holds the number of candidates left untried, 0 when
    the results are those of an unbounded call. tag36h11 only; see the detection guide.

    ``max_hamming``, ``min_contrast``, ``min_border_cells``, ``sharpening`` and ``max_detections`` set how many bits a
    read may correct, the faintest border accepted, how much of the border must read dark, payload sharpening and the
    most tags returned; docs/api.md gives their ranges.

    ``threads`` (1 by default, up to 16) lets one call use that many threads, the caller's included, for lower latency
    on a frame. Results are identical at every count. With several cameras already keeping the cores busy, leave it
    at 1; see the detection guide.

    One instance holds reusable buffers: serialize calls on each instance, and use one instance
    per thread or camera stream. The native call releases the GIL.
    """

    def __init__(
        self,
        *,
        family: str = "tag36h11",
        min_tag_px: int = 22,
        max_hamming: int | None = None,
        min_contrast: int = 20,
        min_border_cells: int = 22,
        sharpening: float = 0.25,
        max_detections: int = 64,
        split_touching: bool | str = "auto",
        recover_shadows: bool = False,
        shadow_min_tag_px: int | None = None,
        soft_decode: bool = False,
        align_corners: bool = False,
        recover_small_tags: bool = False,
        fit_tag_edges: bool = False,
        camera_gamma: float | None = None,
        tag_shape: str | None = None,
        fast_lens_guide: bool = False,
        regrow_small_tags: bool = False,
        fine_search: bool = False,
        camera: Any = None,
        threads: int = 1,
        work_budget: int | None = None,
    ) -> None:
        if isinstance(min_tag_px, bool) or not isinstance(min_tag_px, int) or not 8 <= min_tag_px <= _MAX_SIDE:
            raise ValueError(f"min_tag_px must be an integer from 8 to {_MAX_SIDE}")
        if max_hamming is not None and (
            isinstance(max_hamming, bool) or not isinstance(max_hamming, int) or not 0 <= max_hamming <= 3
        ):
            raise ValueError("max_hamming must be None or an integer from 0 to 3")
        if isinstance(min_contrast, bool) or not isinstance(min_contrast, int) or not 1 <= min_contrast <= 255:
            raise ValueError("min_contrast must be an integer from 1 to 255")
        if (
            isinstance(min_border_cells, bool)
            or not isinstance(min_border_cells, int)
            or not 0 <= min_border_cells <= _BORDER_CELLS
        ):
            raise ValueError(f"min_border_cells must be an integer from 0 to {_BORDER_CELLS}")
        sharpening_error = "sharpening must be a number from 0 to 1"
        if isinstance(sharpening, bool) or not isinstance(sharpening, (Real, Decimal)):
            raise ValueError(sharpening_error)
        try:
            sharpening = float(sharpening)
        except (OverflowError, ValueError) as exc:
            raise ValueError(sharpening_error) from exc
        if not 0.0 <= sharpening <= 1.0:
            raise ValueError(sharpening_error)
        if isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1:
            raise ValueError("max_detections must be a positive integer")
        if not isinstance(split_touching, bool) and split_touching != "auto":
            raise ValueError('split_touching must be True, False or "auto"')
        if not isinstance(recover_shadows, bool):
            raise ValueError("recover_shadows must be True or False")
        if shadow_min_tag_px is not None:
            if (
                isinstance(shadow_min_tag_px, bool)
                or not isinstance(shadow_min_tag_px, int)
                or not min_tag_px <= shadow_min_tag_px <= _MAX_SIDE
            ):
                raise ValueError(f"shadow_min_tag_px must be an integer from min_tag_px to {_MAX_SIDE}, or None")
            if not recover_shadows:
                raise ValueError("shadow_min_tag_px requires recover_shadows=True")
        available_families = families()
        if not isinstance(family, str) or family not in available_families:
            raise ValueError(f"family must be one of {', '.join(available_families)}")
        if not isinstance(soft_decode, bool):
            raise ValueError("soft_decode must be True or False")
        if soft_decode and family != "tag36h11":
            raise ValueError("soft_decode is calibrated for tag36h11 only")
        if not isinstance(recover_small_tags, bool):
            raise ValueError("recover_small_tags must be True or False")
        if recover_small_tags and family != "tag36h11":
            raise ValueError("recover_small_tags is calibrated for tag36h11 only")
        if not isinstance(align_corners, bool):
            raise ValueError("align_corners must be True or False")
        if not isinstance(fast_lens_guide, bool):
            raise ValueError("fast_lens_guide must be True or False")
        if not isinstance(regrow_small_tags, bool):
            raise ValueError("regrow_small_tags must be True or False")
        if not isinstance(fine_search, bool):
            raise ValueError("fine_search must be True or False")
        if fine_search and tag_shape is not None:
            raise ValueError("fine_search does not combine with tag_shape")
        if align_corners and family != "tag36h11":
            raise ValueError("align_corners is calibrated for tag36h11 only")
        if not isinstance(fit_tag_edges, bool):
            raise ValueError("fit_tag_edges must be True or False")
        if fit_tag_edges and family != "tag36h11":
            raise ValueError("fit_tag_edges is calibrated for tag36h11 only")
        if camera_gamma is not None:
            if (
                isinstance(camera_gamma, bool)
                or not isinstance(camera_gamma, (int, float))
                or not 1.0 <= camera_gamma <= 4.0
            ):
                raise ValueError("camera_gamma must be None or a number from 1 to 4")
            if family != "tag36h11":
                raise ValueError("camera_gamma is calibrated for tag36h11 only")
        if tag_shape not in (None, "tall", "wide"):
            raise ValueError('tag_shape must be None, "tall" or "wide"')
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= _MAX_THREADS:
            raise ValueError(f"threads must be an integer from 1 to {_MAX_THREADS}")
        if work_budget is not None:
            if (
                isinstance(work_budget, bool)
                or not isinstance(work_budget, int)
                or not _MIN_WORK_BUDGET <= work_budget <= _MAX_WORK_BUDGET
            ):
                raise ValueError(
                    f"work_budget must be None or an integer from {_MIN_WORK_BUDGET} to {_MAX_WORK_BUDGET}"
                )
            if family != "tag36h11":
                raise ValueError("work_budget is calibrated for tag36h11 only")
        lens = None if camera is None else _lens_arguments(camera)
        library = _library()
        if hasattr(library, "napa_params_size"):
            if library.napa_params_size() != ctypes.sizeof(_Params):
                raise NativeLibraryError("native napa_params layout does not match Python; rebuild napa-vision")
        elif split_touching is not False:
            raise NativeLibraryError(
                "split_touching needs a native parameter-layout check; rebuild napa-vision, "
                "or use split_touching=False with an older core"
            )
        if recover_shadows and not hasattr(library, "napa_detect_shadows"):
            raise NativeLibraryError("recover_shadows requires an updated native library; rebuild napa-vision")
        self._detect = library.napa_detect_shadows if recover_shadows else library.napa_detect
        self._extra_args = ()
        if shadow_min_tag_px is not None:
            if not hasattr(library, "napa_detect_shadows_configured"):
                raise NativeLibraryError("shadow_min_tag_px requires an updated native library; rebuild napa-vision")
            self._detect = library.napa_detect_shadows_configured
            self._extra_args = (shadow_min_tag_px,)
        if soft_decode or align_corners or recover_small_tags or fit_tag_edges:
            if not hasattr(library, "napa_detect_options"):
                raise NativeLibraryError("detector options require an updated native library; rebuild napa-vision")
            options = (
                (_OPTION_SOFT_DECODE if soft_decode else 0)
                | (_OPTION_ALIGN_CORNERS if align_corners else 0)
                | (_OPTION_RECOVER_SMALL_TAGS if recover_small_tags else 0)
                | (_OPTION_FIT_TAG_EDGES if fit_tag_edges else 0)
            )
            self._extra_args = (int(recover_shadows), shadow_min_tag_px or 0, options)
            self._detect = library.napa_detect_options
        layout = _FamilyLayout()
        _accepted(library.napa_family_info(family.encode(), ctypes.byref(layout)), "family")
        if tag_shape is not None and _search_stride(min_tag_px, layout.width) > 2:
            limit = _min_tag_px_band(2, layout.width)[1]
            raise ValueError(f"tag_shape needs fine sampling: min_tag_px from 8 to {limit} for {family}")
        if fine_search and _search_stride(min_tag_px, layout.width) != 2:
            first, last = _min_tag_px_band(2, layout.width)
            raise ValueError(f"fine_search needs min_tag_px from {first} to {last} for {family}")
        max_hamming = layout.recommended_hamming if max_hamming is None else min(max_hamming, layout.max_hamming)
        handle = library.napa_create_family(family.encode())
        if not handle:
            raise MemoryError("napa_create_family failed")
        self.family = family
        self._library = library
        self._handle = ctypes.c_void_p(handle)
        try:
            for wanted, name, flag in (
                (recover_small_tags, "recover_small_tags", _OPTION_RECOVER_SMALL_TAGS),
                (fit_tag_edges, "fit_tag_edges", _OPTION_FIT_TAG_EDGES),
            ):
                if not wanted:
                    continue
                # Probe newer napa_detect_options flags: older cores reject unknown flags.
                pixel = ctypes.c_uint8()
                probe_params = _Params(22, 0, 20, 22, 25, 2)
                status = self._detect(self._handle, ctypes.byref(pixel), 1, 1, 1, probe_params, None, 0, 0, 0, flag)
                if status != 0 or (fit_tag_edges and not hasattr(library, "napa_corner_noise")):
                    raise NativeLibraryError(f"{name} requires an updated native library; rebuild napa-vision")
            if camera_gamma is not None:
                if not hasattr(library, "napa_set_camera_gamma"):
                    raise NativeLibraryError("camera_gamma requires an updated native library; rebuild napa-vision")
                _accepted(library.napa_set_camera_gamma(self._handle, float(camera_gamma)), "camera_gamma")
            if tag_shape is not None:
                if not hasattr(library, "napa_set_tag_shape"):
                    raise NativeLibraryError("tag_shape requires an updated native library; rebuild napa-vision")
                _accepted(library.napa_set_tag_shape(self._handle, _TAG_SHAPES[tag_shape]), "tag_shape")
            if fast_lens_guide:
                if not hasattr(library, "napa_set_fast_lens_guide"):
                    raise NativeLibraryError("fast_lens_guide requires an updated native library; rebuild napa-vision")
                _accepted(library.napa_set_fast_lens_guide(self._handle, 1), "fast_lens_guide")
            if regrow_small_tags:
                if not hasattr(library, "napa_set_regrow_small_tags"):
                    raise NativeLibraryError(
                        "regrow_small_tags requires an updated native library; rebuild napa-vision"
                    )
                _accepted(library.napa_set_regrow_small_tags(self._handle, 1), "regrow_small_tags")
            if work_budget is not None:
                if not (hasattr(library, "napa_set_work_budget") and hasattr(library, "napa_work_budget_cut")):
                    raise NativeLibraryError("work_budget requires an updated native library; rebuild napa-vision")
                _accepted(library.napa_set_work_budget(self._handle, work_budget), "work_budget")
            if fine_search:
                if not hasattr(library, "napa_set_fine_search"):
                    raise NativeLibraryError("fine_search requires an updated native library; rebuild napa-vision")
                _accepted(library.napa_set_fine_search(self._handle, 1), "fine_search")
            if lens is not None:
                if not hasattr(library, "napa_set_lens"):
                    raise NativeLibraryError("camera requires an updated native library; rebuild napa-vision")
                if library.napa_set_lens(self._handle, *lens) != 0:
                    raise ValueError("the native library rejected the camera calibration")
            if threads != 1:
                if not hasattr(library, "napa_set_threads"):
                    raise NativeLibraryError("threads requires an updated native library; rebuild napa-vision")
                if library.napa_set_threads(self._handle, threads) != 0:
                    raise OSError(f"could not start {threads - 1} worker threads")
        except BaseException:
            library.napa_destroy(self._handle)
            raise
        self._finalizer = weakref.finalize(self, library.napa_destroy, self._handle)
        self._params = _Params(
            min_tag_px,
            max_hamming,
            min_contrast,
            min_border_cells,
            round(sharpening * 100),
            2 if split_touching == "auto" else int(split_touching),
        )
        self._params_ref = ctypes.byref(self._params)
        self._max_detections = max_detections
        self._results = (_Detection * max_detections)()
        # Derive the field offsets from ctypes, including the padding before the doubles.
        rows = np.frombuffer(self._results, dtype=np.dtype(_Detection))
        self._corners_all = rows["corners"].reshape(max_detections, 4, 2)
        self._ids_all = rows["id"]
        self._hamming_all = rows["hamming"]
        self._margin_all = rows["decision_margin"]
        self._corner_noise = np.zeros(max_detections) if fit_tag_edges else None
        self._gray_buf: np.ndarray | None = None
        self.min_tag_px = min_tag_px
        self.max_hamming = max_hamming
        self.split_touching = split_touching
        self.recover_shadows = recover_shadows
        self.shadow_min_tag_px = shadow_min_tag_px
        self.soft_decode = soft_decode
        self.align_corners = align_corners
        self.recover_small_tags = recover_small_tags
        self.fit_tag_edges = fit_tag_edges
        self.camera_gamma = camera_gamma
        self.tag_shape = tag_shape
        self.fast_lens_guide = fast_lens_guide
        self.regrow_small_tags = regrow_small_tags
        self.fine_search = fine_search
        self.camera = camera
        camera_size = getattr(camera, "image_size", None)
        self._camera_size = None if camera_size is None else tuple(camera_size)
        self.threads = threads
        self.work_budget = work_budget
        self.work_budget_cut = 0
        self._budget_cut = library.napa_work_budget_cut if work_budget is not None else None

    def detect(self, image: np.ndarray) -> list[FiducialImageObservation]:
        """Tags in a ``uint8`` greyscale (HxW), BGR (HxWx3) or BGRA (HxWx4) array, which may be a strided view.

        Colour is converted as OpenCV's ``BGR2GRAY`` converts it. Frames under 16 px on a side give ``[]``. A side over
        30000 px, or a size other than the ``image_size`` of the ``CameraCalibration`` given as ``camera``, raises
        ``ValueError``; a failed native allocation raises ``MemoryError``; a closed detector raises ``RuntimeError``.
        """
        if not self._finalizer.alive:
            raise RuntimeError("NapaDetector.detect() called after close()")
        if (
            type(image) is np.ndarray
            and image.dtype == np.uint8
            and image.ndim == 2
            and image.strides[1] == 1
            and image.shape[1] <= image.strides[0] <= _MAX_STRIDE
            and image.shape[0] <= _MAX_SIDE
            and image.shape[1] <= _MAX_SIDE
        ):
            gray = image
        else:
            arr = image if type(image) is np.ndarray else np.asarray(image)
            gray = _grayscale(arr, self._handle, out=self._gray_buf)
            if gray is not arr and gray.size and gray.flags.writeable and gray.flags.c_contiguous:
                self._gray_buf = gray
        height, width = gray.shape
        if self._camera_size is not None and (width, height) != self._camera_size:
            raise ValueError(
                f"camera calibration was measured at {self._camera_size[0]}x{self._camera_size[1]}, "
                f"not {width}x{height}"
            )
        self.work_budget_cut = 0
        if height < 16 or width < 16:
            return []
        count = self._detect(
            self._handle,
            gray.ctypes.data,
            width,
            height,
            gray.strides[0],
            self._params_ref,
            self._results,
            self._max_detections,
            *self._extra_args,
        )
        if count == -2:
            raise MemoryError("the native detector could not allocate working buffers (status -2)")
        if count < 0:
            raise RuntimeError(f"the native detector rejected the frame or settings (status {count})")
        if self._budget_cut is not None:
            self.work_budget_cut = self._budget_cut(self._handle)
        if count == self._max_detections:
            warnings.warn(
                f"a frame filled all {count} results (max_detections), so any further tags in it were dropped; "
                "pass a larger max_detections to keep them",
                RuntimeWarning,
                stacklevel=2,
            )
        if count == 0:
            return []
        corners = self._corners_all[:count].copy()
        ids = self._ids_all[:count].tolist()
        hammings = self._hamming_all[:count].tolist()
        margins = self._margin_all[:count].tolist()
        family = self.family
        noise: Sequence[float | None] = [None] * count
        if self._corner_noise is not None:
            self._library.napa_corner_noise(self._handle, self._corner_noise.ctypes.data, count)
            noise = self._corner_noise[:count].tolist()
        if self.soft_decode:
            return [
                FiducialImageObservation(
                    tag_id,
                    tag_corners,
                    hamming=None if hamming < 0 else hamming,
                    decision_margin=margin,
                    family=family,
                    soft_decoded=hamming < 0,
                    corner_noise_px=px,
                )
                for tag_id, tag_corners, hamming, margin, px in zip(ids, corners, hammings, margins, noise, strict=True)
            ]
        return [
            FiducialImageObservation(
                tag_id,
                tag_corners,
                hamming=hamming,
                decision_margin=margin,
                family=family,
                soft_decoded=False,
                corner_noise_px=px,
            )
            for tag_id, tag_corners, hamming, margin, px in zip(ids, corners, hammings, margins, noise, strict=True)
        ]

    def close(self) -> None:
        """Release native buffers now instead of at garbage collection."""

        self._gray_buf = None
        self._finalizer()

    def __enter__(self) -> NapaDetector:
        if not self._finalizer.alive:
            raise RuntimeError("NapaDetector entered after close()")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class CameraGammaEstimate:
    """A camera's gamma read from its tags.

    ``gamma`` is ``None`` when fewer than the required frames showed a usable tag, 1.0 when the camera reads as
    linear (leave ``camera_gamma`` unset), and otherwise the value to pass. ``low`` and ``high`` bound the middle
    80% of estimates from frames resampled with replacement, which reflects scatter between frames only; on a real
    camera the estimate can sit about 10% below the true value. ``frames`` and ``tags`` count the frames and tag
    sightings used at gamma 1, and ``bias`` maps each assumed gamma to the mean border-width bias, in cells, with it
    undone.
    """

    gamma: float | None
    low: float | None
    high: float | None
    frames: int
    tags: int
    bias: dict[float, float]


_GAMMA_GRID = (1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8, 3.1)
_LINEAR_BELOW = 1.15
_MAX_EDGE_CELLS = 1.0


def _bias_crossing(means: dict[float, float]) -> float | None:
    seen = sorted(means)
    if means[seen[0]] <= 0:
        return 1.0
    for low, high in zip(seen, seen[1:], strict=False):
        if means[low] > 0 >= means[high]:
            crossing = low + (high - low) * means[low] / (means[low] - means[high])
            return 1.0 if crossing < _LINEAR_BELOW else float(crossing)
    return None


def estimate_camera_gamma(
    frames: Iterable[np.ndarray],
    *,
    min_frames: int = 30,
    **detector_options: Any,
) -> CameraGammaEstimate:
    """Estimate a camera's gamma from its frames, for ``NapaDetector(camera_gamma=...)``.

    A tag's black border is one cell wide. On a camera that encodes light with a curve, blur makes it read narrow, and
    undoing the right gamma removes that. Each frame is detected with gammas 1.0 to 3.1 undone (steps of 0.3), and the
    result is where the mean border bias crosses zero. Tags whose edges are blurred over more than a cell are left out,
    since their border reads narrow at any gamma. Fewer than ``min_frames`` frames with a usable tag give ``None``.

    Use frames from one camera at its usual settings, showing tag36h11 tags. Mild blur helps, since a sharp border
    looks the same at every gamma. It's an estimate from the tags, not a calibration of the camera.
    """

    library = _library()
    if not hasattr(library, "napa_border_bias_cells"):
        raise NativeLibraryError("estimate_camera_gamma requires an updated native library; rebuild napa-vision")
    if isinstance(min_frames, bool) or not isinstance(min_frames, int) or min_frames < 1:
        raise ValueError("min_frames must be a positive integer")
    detector = NapaDetector(family="tag36h11", **detector_options)
    grid = _GAMMA_GRID
    tables = [np.rint(255.0 * (np.arange(256) / 255.0) ** g).astype(np.uint8) for g in grid]
    sums, counts = [], []
    corners = (ctypes.c_double * 8)()
    bias, edge = ctypes.c_double(), ctypes.c_double()
    try:
        for frame in frames:
            gray = _grayscale(frame)
            frame_sums, frame_counts = np.zeros(len(grid)), np.zeros(len(grid))
            for index, table in enumerate(tables):
                undone = gray if index == 0 else np.ascontiguousarray(table[gray])
                for observation in detector.detect(undone):
                    ctypes.memmove(corners, np.asarray(observation.corners, np.float64).tobytes(), 64)
                    status = library.napa_border_bias_cells(
                        detector._handle,
                        undone.ctypes.data,
                        undone.shape[1],
                        undone.shape[0],
                        undone.strides[0],
                        ctypes.byref(detector._params),
                        corners,
                        ctypes.byref(bias),
                        ctypes.byref(edge),
                    )
                    if status == 0 and edge.value <= _MAX_EDGE_CELLS:
                        frame_sums[index] += bias.value
                        frame_counts[index] += 1
            if frame_counts[0]:
                sums.append(frame_sums)
                counts.append(frame_counts)
    finally:
        detector.close()
    sums, counts = np.array(sums).reshape(-1, len(grid)), np.array(counts).reshape(-1, len(grid))

    def crossing(rows: np.ndarray) -> float | None:
        total, seen = sums[rows].sum(0), counts[rows].sum(0)
        return _bias_crossing({g: total[i] / seen[i] for i, g in enumerate(grid) if seen[i]})

    total, seen = sums.sum(0), counts.sum(0)
    means = {g: float(total[i] / seen[i]) for i, g in enumerate(grid) if seen[i]}
    used, tags = len(sums), int(seen[0])
    if used < min_frames:
        return CameraGammaEstimate(None, None, None, used, tags, means)
    rng = np.random.default_rng(0)
    resampled = [crossing(rng.integers(0, used, used)) for _ in range(200)]
    spread = [value for value in resampled if value is not None]
    low, high = (float(v) for v in np.percentile(spread, [10, 90])) if spread else (None, None)
    return CameraGammaEstimate(crossing(np.arange(used)), low, high, used, tags, means)


def _grayscale(
    image: np.ndarray, handle: ctypes.c_void_p | None = None, *, out: np.ndarray | None = None
) -> np.ndarray:
    """A uint8 greyscale frame with contiguous rows: grey as given, BGR(A) converted with OpenCV's BGR2GRAY values.

    Strided greyscale views, such as the luma of a YUYV frame (``frame[..., 0]``; ``frame[..., 1]`` for UYVY), are
    copied natively. ``handle`` lends a detector's threads to large colour frames.
    """

    if type(image) is not np.ndarray:
        image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError("AprilTag detection requires an 8-bit image")
    ndim = image.ndim
    shape = image.shape
    colour = ndim == 3 and (shape[2] == 3 or shape[2] == 4)
    if ndim != 2 and not colour:
        raise ValueError("AprilTag detection requires a grayscale, BGR, or BGRA image")
    height, width = shape[0], shape[1]
    if height > _MAX_SIDE or width > _MAX_SIDE:
        raise ValueError(f"frames larger than {_MAX_SIDE} pixels per side are not supported")
    if height == 0 or width == 0:
        return np.empty((height, width), dtype=np.uint8)
    if colour:
        return _native_gray(image, colour=True, handle=handle, out=out)
    strides = image.strides
    if strides[1] != 1 or not width <= strides[0] <= _MAX_STRIDE:
        return _native_gray(image, colour=False, handle=handle, out=out)
    return image


def _native_gray(
    image: np.ndarray, *, colour: bool, handle: ctypes.c_void_p | None, out: np.ndarray | None = None
) -> np.ndarray:
    """Greyscale through napa_gray_from_pixels, for views it can read in place; anything else is copied first."""

    height, width = image.shape[0], image.shape[1]
    try:
        library = _library()
    except NativeLibraryError:
        library = None
    if library is None or not hasattr(library, "napa_gray_from_pixels"):
        return _bgr_to_gray(image) if colour else np.ascontiguousarray(image)
    strides = image.strides
    step = strides[1]
    readable = (
        0 < strides[0] <= _MAX_STRIDE
        and (step == 3 or step == 4 if colour else 1 <= step <= 4)
        and (not colour or strides[2] == 1)
        and strides[0] >= (width - 1) * step + (3 if colour else 1)
    )
    if not readable:
        # Copy even a view NumPy marks contiguous: its singleton axes may still carry arbitrary strides.
        image = np.array(image, copy=True, order="C")
        strides = image.strides
        step = strides[1]
    if (
        out is not None
        and out is not image
        and image.base is not out
        and out.shape == (height, width)
        and out.dtype == np.uint8
        and out.flags.c_contiguous
        and out.flags.writeable
    ):
        gray = out
    else:
        gray = np.empty((height, width), np.uint8)
    status = library.napa_gray_from_pixels(
        handle, image.ctypes.data, width, height, strides[0], step, int(colour), gray.ctypes.data, width
    )
    if status != 0:
        raise RuntimeError(f"napa_gray_from_pixels failed with status {status}")
    return gray


def _bgr_to_gray(image: np.ndarray) -> np.ndarray:
    """BGR(A) to grayscale with OpenCV's BGR2GRAY values, for a native library without napa_gray_from_pixels."""

    try:
        import cv2
    except ImportError:
        gray = np.empty(image.shape[:2], dtype=np.uint8)
        if gray.size == 0:
            return gray
        rows = min(image.shape[0], max(1, 32768 // image.shape[1]))
        total = np.empty((rows, image.shape[1]), dtype=np.uint32)
        scratch = np.empty_like(total)
        for y in range(0, image.shape[0], rows):
            block = image[y : y + rows]
            acc, tmp = total[: len(block)], scratch[: len(block)]
            # OpenCV's 15-bit fixed-point weights and rounding, so the result equals cv2.cvtColor's.
            np.multiply(block[..., 0], _GRAY_BGR_WEIGHTS[0], out=acc, dtype=np.uint32)
            np.multiply(block[..., 1], _GRAY_BGR_WEIGHTS[1], out=tmp, dtype=np.uint32)
            acc += tmp
            np.multiply(block[..., 2], _GRAY_BGR_WEIGHTS[2], out=tmp, dtype=np.uint32)
            acc += tmp
            acc += 1 << 14
            acc >>= 15
            gray[y : y + rows] = acc
        return gray
    conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(np.ascontiguousarray(image), conversion)
