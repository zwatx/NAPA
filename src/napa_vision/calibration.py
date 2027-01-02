from __future__ import annotations

import json
import math
import os
import secrets
import stat
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import _import_cv2
from .geometry import _canonical_pinhole
from .provenance import ArtifactProvenance, ProvenanceError, ProvenanceKind

LENS_MODELS = ("brown_conrady", "fisheye")
_WIDEST_STANDARD_CORNER = 2.0  # focal lengths from the optical axis, 127 degrees from corner to corner


class CalibrationError(ValueError):
    """Raised when camera calibration data cannot be measured or validated."""


@dataclass(frozen=True, slots=True)
class CheckerboardSpec:
    """Physical checkerboard definition using the number of inner corners."""

    columns: int
    rows: int
    square_size_m: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.columns, bool)
            or isinstance(self.rows, bool)
            or not isinstance(self.columns, int)
            or not isinstance(self.rows, int)
            or self.columns < 2
            or self.rows < 2
        ):
            raise CalibrationError("checkerboard must have at least 2x2 inner corners")
        if (
            isinstance(self.square_size_m, bool)
            or not isinstance(self.square_size_m, (int, float))
            or not np.isfinite(self.square_size_m)
            or self.square_size_m <= 0.0
        ):
            raise CalibrationError("checkerboard square_size_m must be finite and greater than zero")


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """Validated camera intrinsics together with measurement provenance.

    ``lens_model`` says what ``distortion_coefficients`` mean: ``"brown_conrady"``, OpenCV's standard model, or
    ``"fisheye"``, the ``k1`` to ``k4`` of ``cv2.fisheye`` (Kannala-Brandt), which also holds 90 degrees and more from
    the lens' centre.
    """

    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    image_size: tuple[int, int] | None
    provenance: ArtifactProvenance
    rms_reprojection_error_px: float | None = None
    mean_reprojection_error_px: float | None = None
    views_used: int | None = None
    checkerboard: CheckerboardSpec | None = None
    rejected_images: tuple[str, ...] = ()
    lens_model: str = "brown_conrady"

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, ArtifactProvenance):
            raise CalibrationError("provenance must be an ArtifactProvenance")
        if self.checkerboard is not None and not isinstance(self.checkerboard, CheckerboardSpec):
            raise CalibrationError("checkerboard must be a CheckerboardSpec or null")
        if not isinstance(self.rejected_images, (tuple, list)) or not all(
            isinstance(value, str) for value in self.rejected_images
        ):
            raise CalibrationError("rejected_images must contain strings")
        try:
            matrix = np.asarray(self.camera_matrix, dtype=np.float64)
            distortion = np.asarray(self.distortion_coefficients, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise CalibrationError("calibration arrays must contain finite numbers") from exc
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise CalibrationError("camera_matrix must be a finite 3x3 matrix")
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0 or abs(float(np.linalg.det(matrix))) < 1e-12:
            raise CalibrationError("camera_matrix must have positive focal lengths and be invertible")
        if not _canonical_pinhole(matrix):
            raise CalibrationError("camera_matrix must use the canonical pinhole form")
        if self.lens_model not in LENS_MODELS:
            raise CalibrationError('lens_model must be "brown_conrady" or "fisheye"')
        if self.lens_model == "fisheye":
            if len(distortion) != 4 or not np.all(np.isfinite(distortion)):
                raise CalibrationError("a fisheye lens_model needs 4 finite distortion_coefficients, k1 to k4")
            if matrix[0, 1] != 0.0:
                raise CalibrationError("camera_matrix must have no skew with a fisheye lens_model")
        elif len(distortion) not in {4, 5, 8, 12, 14} or not np.all(np.isfinite(distortion)):
            raise CalibrationError("distortion_coefficients must contain 4, 5, 8, 12, or 14 finite values")
        if self.image_size is not None:
            if not isinstance(self.image_size, (tuple, list)) or len(self.image_size) != 2:
                raise CalibrationError("image_size must contain positive integer width and height")
            width, height = self.image_size
            if (
                isinstance(width, bool)
                or isinstance(height, bool)
                or not isinstance(width, int)
                or not isinstance(height, int)
                or width <= 0
                or height <= 0
            ):
                raise CalibrationError("image_size must contain positive integer width and height")
        for value, name in (
            (self.rms_reprojection_error_px, "rms_reprojection_error_px"),
            (self.mean_reprojection_error_px, "mean_reprojection_error_px"),
        ):
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or value < 0.0
                ):
                    raise CalibrationError(f"{name} must be finite and non-negative")
        if self.views_used is not None:
            if isinstance(self.views_used, bool) or not isinstance(self.views_used, int) or self.views_used < 1:
                raise CalibrationError("views_used must be a positive integer")
        matrix = matrix.copy()
        distortion = distortion.copy()
        matrix.setflags(write=False)
        distortion.setflags(write=False)
        object.__setattr__(self, "camera_matrix", matrix)
        object.__setattr__(self, "distortion_coefficients", distortion)
        object.__setattr__(self, "rejected_images", tuple(self.rejected_images))
        if self.image_size is not None:
            object.__setattr__(self, "image_size", tuple(self.image_size))

    @property
    def calibration_matrix(self) -> np.ndarray:
        """Read-only alias for ``camera_matrix``, satisfying ``CameraGeometry`` directly."""

        return self.camera_matrix

    def validate_for_image_size(self, width: int, height: int) -> None:
        if self.image_size is None:
            raise CalibrationError("calibration does not record its image resolution")
        if self.image_size != (width, height):
            raise CalibrationError(
                f"calibration was measured at {self.image_size[0]}x{self.image_size[1]}, not {width}x{height}"
            )

    def require_production(self) -> None:
        try:
            self.provenance.require_kind(ProvenanceKind.MEASURED, "camera calibration")
        except ProvenanceError as exc:
            raise CalibrationError(str(exc)) from exc
        if self.image_size is None:
            raise CalibrationError("production calibration must record its image resolution")
        if self.rms_reprojection_error_px is None or self.views_used is None:
            raise CalibrationError("production calibration must include reprojection error and view count")


def _number(value: object, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibrationError(f"{name} must be a number")
    result = float(value)
    if not np.isfinite(result) or (minimum is not None and result < minimum):
        qualifier = f" at least {minimum}" if minimum is not None else " finite"
        raise CalibrationError(f"{name} must be{qualifier}")
    return result


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CalibrationError(f"{name} must be a positive integer")
    return value


def _warn_if_likely_fisheye(data: dict[str, Any], calibration: CameraCalibration) -> None:
    """Warn of ``k1`` to ``k4`` saved without their ``lens_model``, which load as numbers that mean something else."""

    if "lens_model" in data or len(calibration.distortion_coefficients) != 4 or calibration.image_size is None:
        return
    (fx, _, cx), (_, fy, cy), _ = calibration.camera_matrix
    width, height = calibration.image_size
    if math.hypot(max(cx, width - cx) / fx, max(cy, height - cy) / fy) > _WIDEST_STANDARD_CORNER:
        warnings.warn(
            "this calibration has 4 distortion coefficients, no lens_model, and a wider image than OpenCV's standard "
            'model usually covers. If they are cv2.fisheye\'s, add "lens_model": "fisheye" to the file, as poses are '
            'wrong without it. Otherwise add "lens_model": "brown_conrady" to silence this warning',
            UserWarning,
            stacklevel=4,
        )


def _camera_calibration_from_dict(
    data: object,
    *,
    default_source: str,
    require_schema_version: bool = False,
    require_complete: bool = False,
) -> CameraCalibration:
    """Parse a calibration payload for standalone and embedded artifacts."""

    if not isinstance(data, dict):
        raise CalibrationError("calibration must be a JSON object")
    allowed = {
        "schema_version",
        "camera_matrix",
        "distortion_coefficients",
        "image_size",
        "rms_reprojection_error_px",
        "mean_reprojection_error_px",
        "views_used",
        "checkerboard",
        "provenance",
        "rejected_images",
        "lens_model",
    }
    unknown = set(data) - allowed
    if unknown:
        raise CalibrationError(f"unknown calibration field(s): {', '.join(sorted(unknown))}")
    if require_schema_version and "schema_version" not in data:
        raise CalibrationError("calibration is missing schema_version")
    if require_complete:
        missing = (allowed - {"checkerboard", "lens_model"}) - set(data)
        if missing:
            raise CalibrationError(f"calibration is missing field(s): {', '.join(sorted(missing))}")
    schema_version = data.get("schema_version", 1)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version != 1:
        raise CalibrationError(f"unsupported calibration schema_version {schema_version!r}; expected 1")
    if "camera_matrix" not in data:
        raise CalibrationError("calibration is missing camera_matrix")

    image_size_data = data.get("image_size")
    image_size: tuple[int, int] | None = None
    if image_size_data is not None:
        if not isinstance(image_size_data, dict):
            raise CalibrationError("image_size must be a JSON object")
        unknown = set(image_size_data) - {"width", "height"}
        if unknown:
            raise CalibrationError(f"unknown image_size field(s): {', '.join(sorted(unknown))}")
        image_size = (
            _positive_integer(image_size_data.get("width"), "image_size.width"),
            _positive_integer(image_size_data.get("height"), "image_size.height"),
        )

    checkerboard_data = data.get("checkerboard")
    checkerboard = None
    if checkerboard_data is not None:
        if not isinstance(checkerboard_data, dict):
            raise CalibrationError("checkerboard must be a JSON object")
        unknown = set(checkerboard_data) - {"columns", "rows", "square_size_m"}
        if unknown:
            raise CalibrationError(f"unknown checkerboard field(s): {', '.join(sorted(unknown))}")
        checkerboard = CheckerboardSpec(
            columns=_positive_integer(checkerboard_data.get("columns"), "checkerboard.columns"),
            rows=_positive_integer(checkerboard_data.get("rows"), "checkerboard.rows"),
            square_size_m=_number(checkerboard_data.get("square_size_m"), "checkerboard.square_size_m", minimum=0.0),
        )

    rejected = data.get("rejected_images", [])
    if not isinstance(rejected, list) or not all(isinstance(value, str) for value in rejected):
        raise CalibrationError("rejected_images must be an array of strings")
    try:
        provenance = ArtifactProvenance.from_dict(data.get("provenance"), default_source=default_source)
        calibration = CameraCalibration(
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            distortion_coefficients=np.asarray(
                data.get("distortion_coefficients", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64
            ),
            image_size=image_size,
            provenance=provenance,
            rms_reprojection_error_px=(
                None
                if data.get("rms_reprojection_error_px") is None
                else _number(data["rms_reprojection_error_px"], "rms_reprojection_error_px", minimum=0.0)
            ),
            mean_reprojection_error_px=(
                None
                if data.get("mean_reprojection_error_px") is None
                else _number(data["mean_reprojection_error_px"], "mean_reprojection_error_px", minimum=0.0)
            ),
            views_used=(
                None if data.get("views_used") is None else _positive_integer(data["views_used"], "views_used")
            ),
            checkerboard=checkerboard,
            rejected_images=tuple(rejected),
            lens_model=data.get("lens_model", "brown_conrady"),
        )
    except ProvenanceError as exc:
        raise CalibrationError(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        if isinstance(exc, CalibrationError):
            raise
        raise CalibrationError("calibration arrays must contain finite numbers") from exc
    _warn_if_likely_fisheye(data, calibration)
    return calibration


def _camera_calibration_to_dict(calibration: CameraCalibration) -> dict[str, object]:
    """Serialize a calibration payload for standalone and embedded artifacts."""

    payload: dict[str, object] = {
        "schema_version": 1,
        "camera_matrix": calibration.camera_matrix.tolist(),
        "distortion_coefficients": calibration.distortion_coefficients.tolist(),
        "image_size": (
            None
            if calibration.image_size is None
            else {"width": calibration.image_size[0], "height": calibration.image_size[1]}
        ),
        "rms_reprojection_error_px": calibration.rms_reprojection_error_px,
        "mean_reprojection_error_px": calibration.mean_reprojection_error_px,
        "views_used": calibration.views_used,
        "provenance": calibration.provenance.to_dict(),
        "rejected_images": list(calibration.rejected_images),
    }
    if calibration.lens_model != "brown_conrady":
        payload["lens_model"] = calibration.lens_model
    if calibration.checkerboard is not None:
        payload["checkerboard"] = {
            "columns": calibration.checkerboard.columns,
            "rows": calibration.checkerboard.rows,
            "square_size_m": calibration.checkerboard.square_size_m,
        }
    return payload


def load_calibration_data(path: str | Path) -> CameraCalibration:
    """Load and validate a versioned or unversioned calibration JSON file."""

    source = Path(path).expanduser()
    try:
        with source.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as exc:
        raise CalibrationError(f"calibration file not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"invalid calibration JSON at line {exc.lineno}: {exc.msg}") from exc
    except OSError as exc:
        raise CalibrationError(f"could not read calibration {source}: {exc}") from exc
    return _camera_calibration_from_dict(data, default_source=str(source))


def _write_json_atomic(destination: Path, payload: dict[str, object], label: str) -> None:
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temp_path: Path | None = None
    try:
        target = destination
        if destination.is_symlink():
            try:
                target = Path(os.path.realpath(destination, strict=True))
            except FileNotFoundError:
                fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666)
                with os.fdopen(fd, "w", encoding="utf-8") as file:
                    file.write(text)
                return
            if not os.path.samestat(os.stat(destination), os.stat(target)):
                raise OSError("symlink target changed while resolving it")
        existing_mode: int | None = None
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            st = None
        if st is not None:
            if not stat.S_ISREG(st.st_mode):
                raise CalibrationError(f"cannot write {label} to non-regular file {destination}")
            writable = os.access(target, os.W_OK) if os.name != "nt" else bool(st.st_mode & stat.S_IWRITE)
            if not writable:
                raise CalibrationError(f"could not write {label} {destination}: permission denied")
            existing_mode = stat.S_IMODE(st.st_mode)
        target.parent.mkdir(parents=True, exist_ok=True)
        create_mode = existing_mode if existing_mode is not None else 0o666
        for _ in range(16):
            candidate = target.parent / f".napa-{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(str(candidate), os.O_WRONLY | os.O_CREAT | os.O_EXCL, create_mode)
                temp_path = candidate
                break
            except FileExistsError:
                continue
        else:
            raise OSError("could not allocate temporary file")
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
            actual_mode = stat.S_IMODE(os.fstat(file.fileno()).st_mode)
        if existing_mode is not None and actual_mode != existing_mode:
            os.chmod(temp_path, existing_mode)
        os.replace(temp_path, target)
        temp_path = None
    except OSError as exc:
        raise CalibrationError(f"could not write {label} {destination}: {exc}") from exc
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def save_calibration_data(path: str | Path, calibration: CameraCalibration) -> None:
    """Write a validated, self-describing calibration artifact."""

    payload = _camera_calibration_to_dict(calibration)
    _write_json_atomic(Path(path).expanduser(), payload, "calibration")


def discover_checkerboard_images(directory: str | Path) -> tuple[Path, ...]:
    """Return common image files in deterministic order for calibration."""

    root = Path(directory).expanduser()
    if not root.is_dir():
        raise CalibrationError(f"checkerboard image directory not found: {root}")
    suffixes = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
    return tuple(sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in suffixes))


def calibrate_checkerboard_images(
    image_paths: Sequence[str | Path],
    checkerboard: CheckerboardSpec,
    *,
    minimum_views: int = 8,
    calibration_flags: int = 0,
) -> CameraCalibration:
    """Measure intrinsics from checkerboard photographs.

    Images without a complete checkerboard are recorded in ``rejected_images``.
    All accepted images must have the same resolution. ``columns`` and ``rows``
    in ``checkerboard`` count inner corners. Measurement requires at least
    three inner corners along each axis.
    """

    if checkerboard.columns < 3 or checkerboard.rows < 3:
        raise CalibrationError("checkerboard measurement needs at least 3x3 inner corners")
    cv2 = _import_cv2()

    if minimum_views < 3:
        raise CalibrationError("minimum_views must be at least 3")
    paths = tuple(Path(path).expanduser() for path in image_paths)
    if not paths:
        raise CalibrationError("at least one checkerboard image path is required")

    template = np.zeros((checkerboard.columns * checkerboard.rows, 3), dtype=np.float32)
    template[:, :2] = np.mgrid[0 : checkerboard.columns, 0 : checkerboard.rows].T.reshape(-1, 2)
    template *= checkerboard.square_size_m
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    rejected_paths: list[str] = []
    image_size: tuple[int, int] | None = None
    detection_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            rejected_paths.append(f"{path}: unreadable")
            continue
        current_size = (int(image.shape[1]), int(image.shape[0]))
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            raise CalibrationError(
                f"checkerboard images mix resolutions {image_size[0]}x{image_size[1]} and "
                f"{current_size[0]}x{current_size[1]} ({path})"
            )
        try:
            found, corners = cv2.findChessboardCorners(
                image,
                (checkerboard.columns, checkerboard.rows),
                flags=detection_flags,
            )
            if not found or corners is None:
                rejected_paths.append(f"{path}: complete checkerboard not found")
                continue
            refined = cv2.cornerSubPix(
                image,
                np.asarray(corners, dtype=np.float32),
                (11, 11),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3),
            )
        except cv2.error as exc:
            raise CalibrationError(f"OpenCV checkerboard detection failed on {path}: {exc}") from exc
        object_points.append(template.copy())
        image_points.append(refined)

    if image_size is None:
        raise CalibrationError("none of the checkerboard images could be read")
    if len(image_points) < minimum_views:
        raise CalibrationError(
            f"only {len(image_points)} complete checkerboard views were found; at least {minimum_views} are required"
        )
    try:
        rms, camera_matrix, distortion, rotation_vectors, translation_vectors = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
            flags=calibration_flags,
        )
    except cv2.error as exc:
        raise CalibrationError(f"OpenCV checkerboard calibration failed: {exc}") from exc

    view_errors: list[float] = []
    for world_points, detected, rvec, tvec in zip(
        object_points,
        image_points,
        rotation_vectors,
        translation_vectors,
        strict=True,
    ):
        projected, _ = cv2.projectPoints(world_points, rvec, tvec, camera_matrix, distortion)
        residual = projected.reshape(-1, 2) - detected.reshape(-1, 2)
        view_errors.append(float(np.sqrt(np.mean(np.sum(residual * residual, axis=1)))))
    source = f"checkerboard calibration from {len(image_points)} images"
    return CameraCalibration(
        camera_matrix=camera_matrix,
        distortion_coefficients=distortion,
        image_size=image_size,
        provenance=ArtifactProvenance(ProvenanceKind.MEASURED, source),
        rms_reprojection_error_px=float(rms),
        mean_reprojection_error_px=float(np.mean(view_errors)),
        views_used=len(image_points),
        checkerboard=checkerboard,
        rejected_images=tuple(rejected_paths),
    )


def undistorted_corner_angles(
    corners: np.ndarray, camera_matrix: np.ndarray, distortion_coefficients: np.ndarray
) -> np.ndarray:
    """Convert image corners to horizontal/vertical optical angles, through OpenCV's standard lens model.

    Omitting ``P`` makes OpenCV return normalized ideal-image coordinates, so
    this avoids rebuilding and inverting the same camera matrix for every tag.
    """

    cv2 = _import_cv2()
    normalized = cv2.undistortPoints(
        np.asarray(corners, dtype=np.float64).reshape(-1, 1, 2),
        camera_matrix,
        distortion_coefficients,
    ).reshape(-1, 2)
    return np.arctan(normalized).astype(np.float64, copy=False)
