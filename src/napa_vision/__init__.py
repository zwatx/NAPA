"""Napa: a fast AprilTag detector with optional pose processing."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any

from ._version import __version__

if TYPE_CHECKING:
    from .calibration import (
        CalibrationError as CalibrationError,
    )
    from .calibration import (
        CameraCalibration as CameraCalibration,
    )
    from .calibration import (
        CheckerboardSpec as CheckerboardSpec,
    )
    from .calibration import (
        calibrate_checkerboard_images as calibrate_checkerboard_images,
    )
    from .calibration import (
        discover_checkerboard_images as discover_checkerboard_images,
    )
    from .calibration import (
        load_calibration_data as load_calibration_data,
    )
    from .calibration import (
        save_calibration_data as save_calibration_data,
    )
    from .covariance import (
        Pose2dWithCovariance as Pose2dWithCovariance,
    )
    from .covariance import (
        PoseWithCovariance as PoseWithCovariance,
    )
    from .covariance import (
        camera_pose_covariance as camera_pose_covariance,
    )
    from .napa_detector import (
        CameraGammaEstimate as CameraGammaEstimate,
    )
    from .napa_detector import (
        NapaDetector as NapaDetector,
    )
    from .napa_detector import (
        NativeLibraryError as NativeLibraryError,
    )
    from .napa_detector import (
        estimate_camera_gamma as estimate_camera_gamma,
    )
    from .napa_detector import (
        families as families,
    )
    from .napa_detector import (
        native_available as native_available,
    )
    from .processing import (
        RollingShutterEstimate as RollingShutterEstimate,
    )
    from .processing import (
        VisionProcessor as VisionProcessor,
    )
    from .processing import (
        estimate_rolling_shutter as estimate_rolling_shutter,
    )
    from .provenance import (
        ArtifactProvenance as ArtifactProvenance,
    )
    from .provenance import (
        ProvenanceError as ProvenanceError,
    )
    from .provenance import (
        ProvenanceKind as ProvenanceKind,
    )
    from .solvers import (
        CameraPoseSolver as CameraPoseSolver,
    )
    from .solvers import (
        SingleTagPoseSolver as SingleTagPoseSolver,
    )
    from .solvers import (
        TagAngleSolver as TagAngleSolver,
    )
    from .stereo import (
        StereoPoseResult as StereoPoseResult,
    )
    from .stereo import (
        StereoPoseSolver as StereoPoseSolver,
    )
    from .stereo import (
        StereoSolveDiagnostics as StereoSolveDiagnostics,
    )
    from .stereo_calibration import (
        StereoCalibration as StereoCalibration,
    )
    from .stereo_calibration import (
        calibrate_stereo_points as calibrate_stereo_points,
    )
    from .stereo_calibration import (
        load_stereo_calibration as load_stereo_calibration,
    )
    from .stereo_calibration import (
        save_stereo_calibration as save_stereo_calibration,
    )
    from .types import (
        CameraPoseBounds as CameraPoseBounds,
    )
    from .types import (
        CameraPoseObservation as CameraPoseObservation,
    )
    from .types import (
        FiducialDetector as FiducialDetector,
    )
    from .types import (
        FiducialImageObservation as FiducialImageObservation,
    )
    from .types import (
        FrameResult as FrameResult,
    )
    from .types import (
        PoseSolveDiagnostics as PoseSolveDiagnostics,
    )
    from .types import (
        RollingShutter as RollingShutter,
    )
    from .types import (
        SingleTagPoseObservation as SingleTagPoseObservation,
    )
    from .types import (
        TagAngleObservation as TagAngleObservation,
    )

_OPENCV_INSTALL_HINT = (
    "OpenCV is not installed; pose processing and calibration need it. Install "
    "napa-vision[headless] (or napa-vision[gui] for desktop display support)"
)

_EXPORT_MODULES = {
    "ArtifactProvenance": "provenance",
    "CalibrationError": "calibration",
    "CameraCalibration": "calibration",
    "CameraGammaEstimate": "napa_detector",
    "CameraPoseBounds": "types",
    "CameraPoseObservation": "types",
    "CameraPoseSolver": "solvers",
    "CheckerboardSpec": "calibration",
    "FiducialDetector": "types",
    "FiducialImageObservation": "types",
    "FrameResult": "types",
    "RollingShutter": "types",
    "NapaDetector": "napa_detector",
    "NativeLibraryError": "napa_detector",
    "Pose2dWithCovariance": "covariance",
    "PoseSolveDiagnostics": "types",
    "PoseWithCovariance": "covariance",
    "ProvenanceError": "provenance",
    "ProvenanceKind": "provenance",
    "SingleTagPoseObservation": "types",
    "SingleTagPoseSolver": "solvers",
    "StereoCalibration": "stereo_calibration",
    "StereoPoseResult": "stereo",
    "StereoPoseSolver": "stereo",
    "StereoSolveDiagnostics": "stereo",
    "TagAngleObservation": "types",
    "TagAngleSolver": "solvers",
    "VisionProcessor": "processing",
    "RollingShutterEstimate": "processing",
    "estimate_rolling_shutter": "processing",
    "calibrate_checkerboard_images": "calibration",
    "calibrate_stereo_points": "stereo_calibration",
    "camera_pose_covariance": "covariance",
    "discover_checkerboard_images": "calibration",
    "estimate_camera_gamma": "napa_detector",
    "families": "napa_detector",
    "load_calibration_data": "calibration",
    "load_stereo_calibration": "stereo_calibration",
    "native_available": "napa_detector",
    "save_calibration_data": "calibration",
    "save_stereo_calibration": "stereo_calibration",
}

__all__ = [*_EXPORT_MODULES, "__version__"]


def _import_cv2() -> ModuleType:
    try:
        return import_module("cv2")
    except ModuleNotFoundError as exc:
        if exc.name == "cv2":
            raise RuntimeError(_OPENCV_INSTALL_HINT) from exc
        raise


def __getattr__(name: str) -> Any:
    """Load public vision APIs only when requested."""

    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = import_module(f".{module_name}", __name__)
    except ModuleNotFoundError as exc:
        if exc.name == "cv2":
            raise RuntimeError(_OPENCV_INSTALL_HINT) from exc
        raise
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
