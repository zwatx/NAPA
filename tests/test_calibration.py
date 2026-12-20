from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision.calibration import (
    CalibrationError,
    CameraCalibration,
    CheckerboardSpec,
    calibrate_checkerboard_images,
    load_calibration_data,
    save_calibration_data,
)
from napa_vision.provenance import ArtifactProvenance, ProvenanceKind


def test_versioned_calibration_round_trip_and_production_gate(tmp_path: Path) -> None:
    calibration = CameraCalibration(
        camera_matrix=np.array([[900.0, 0.0, 640.0], [0.0, 905.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion_coefficients=np.zeros(5),
        image_size=(1280, 720),
        provenance=ArtifactProvenance(ProvenanceKind.MEASURED, "camera A checkerboard run"),
        rms_reprojection_error_px=0.31,
        mean_reprojection_error_px=0.27,
        views_used=14,
        checkerboard=CheckerboardSpec(9, 6, 0.024),
    )
    path = tmp_path / "calibration.json"
    save_calibration_data(path, calibration)
    loaded = load_calibration_data(path)

    loaded.validate_for_image_size(1280, 720)
    loaded.require_production()
    assert loaded.camera_matrix == pytest.approx(calibration.camera_matrix)
    assert loaded.distortion_coefficients == pytest.approx(np.zeros(5))
    with pytest.raises(CalibrationError, match="1280x720"):
        loaded.validate_for_image_size(640, 480)


def test_checkerboard_calibration_reports_insufficient_complete_views(tmp_path: Path) -> None:
    images = []
    for index in range(3):
        path = tmp_path / f"blank-{index}.png"
        assert cv2.imwrite(str(path), np.full((480, 640), 127, dtype=np.uint8))
        images.append(path)

    with pytest.raises(CalibrationError, match="only 0 complete checkerboard views"):
        calibrate_checkerboard_images(images, CheckerboardSpec(7, 5, 0.025), minimum_views=3)


def test_calibration_rejects_invalid_intrinsics() -> None:
    with pytest.raises(CalibrationError, match="positive focal lengths"):
        CameraCalibration(
            camera_matrix=np.array([[0.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),
            distortion_coefficients=np.zeros(5),
            image_size=(1280, 720),
            provenance=ArtifactProvenance(ProvenanceKind.MEASURED, "invalid run"),
            rms_reprojection_error_px=math.inf,
            views_used=10,
        )


def _calibration(**overrides: object) -> CameraCalibration:
    fields: dict[str, object] = {
        "camera_matrix": np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),
        "distortion_coefficients": np.zeros(5),
        "image_size": (1280, 720),
        "provenance": ArtifactProvenance(ProvenanceKind.EXAMPLE, "validation test"),
    }
    return CameraCalibration(**{**fields, **overrides})


def test_calibration_requires_an_exact_pinhole_bottom_row() -> None:
    matrix = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.000009]])
    with pytest.raises(CalibrationError, match="canonical pinhole"):
        _calibration(camera_matrix=matrix)


def test_calibration_stores_a_listed_image_size_as_a_tuple() -> None:
    calibration = _calibration(image_size=[1280, 720])
    assert calibration.image_size == (1280, 720)
    calibration.validate_for_image_size(1280, 720)


@pytest.mark.parametrize("image_size", [1280, (1280, 720, 3), "1280x720"])
def test_calibration_rejects_an_image_size_without_two_values(image_size: object) -> None:
    with pytest.raises(CalibrationError, match="image_size"):
        _calibration(image_size=image_size)


def test_production_gate_requires_measured_calibration() -> None:
    calibration = CameraCalibration(
        camera_matrix=np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),
        distortion_coefficients=np.zeros(5),
        image_size=(1280, 720),
        provenance=ArtifactProvenance(ProvenanceKind.OFFICIAL, "wrong kind"),
        rms_reprojection_error_px=0.2,
        views_used=10,
    )
    with pytest.raises(CalibrationError, match="measured"):
        calibration.require_production()


@pytest.mark.parametrize("provenance", ["measured", {"kind": "guessed"}, {"kind": "measured", "source": " "}])
def test_loading_reports_bad_provenance_as_a_calibration_error(tmp_path: Path, provenance: object) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"camera_matrix": np.eye(3).tolist(), "provenance": provenance}), encoding="utf-8")
    with pytest.raises(CalibrationError, match="provenance"):
        load_calibration_data(path)


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"rms_reprojection_error_px": math.inf}, "rms_reprojection_error_px"),
        ({"mean_reprojection_error_px": -0.1}, "mean_reprojection_error_px"),
        ({"distortion_coefficients": np.zeros(3)}, "distortion_coefficients"),
        ({"views_used": 0}, "views_used"),
    ],
)
def test_calibration_rejects_each_invalid_measurement(overrides: dict, match: str) -> None:
    with pytest.raises(CalibrationError, match=match):
        _calibration(**overrides)


def _write_calibration_json(tmp_path: Path, **changes: object) -> Path:
    payload = {
        "schema_version": 1,
        "camera_matrix": [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
        "provenance": {"kind": "measured", "source": "checkerboard run"},
        **changes,
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({key: value for key, value in payload.items() if value is not None}), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"focal_length": 900.0}, "unknown calibration field"),
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": True}, "schema_version"),
        ({"camera_matrix": None}, "missing camera_matrix"),
    ],
)
def test_loading_rejects_unknown_or_incomplete_files(tmp_path: Path, changes: dict, match: str) -> None:
    with pytest.raises(CalibrationError, match=match):
        load_calibration_data(_write_calibration_json(tmp_path, **changes))


def test_loading_accepts_an_unversioned_file_with_default_distortion(tmp_path: Path) -> None:
    loaded = load_calibration_data(_write_calibration_json(tmp_path, schema_version=None))
    assert loaded.camera_matrix[0, 0] == 900.0
    assert loaded.distortion_coefficients.tolist() == [0.0] * 5
    assert loaded.image_size is None
    assert loaded.provenance.kind is ProvenanceKind.MEASURED


@pytest.mark.parametrize("columns, rows", [(2, 5), (5, 2)])
def test_legacy_checkerboard_metadata_loads_but_cannot_be_measured(tmp_path: Path, columns: int, rows: int) -> None:
    path = _write_calibration_json(tmp_path, checkerboard={"columns": columns, "rows": rows, "square_size_m": 0.025})
    checkerboard = load_calibration_data(path).checkerboard
    assert checkerboard == CheckerboardSpec(columns, rows, 0.025)
    with pytest.raises(CalibrationError, match="3x3 inner corners"):
        calibrate_checkerboard_images([tmp_path / "image.png"], checkerboard)
