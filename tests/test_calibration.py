from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision.calibration import (
    CalibrationError,
    CameraCalibration,
    CheckerboardSpec,
    _write_json_atomic,
    calibrate_checkerboard_images,
    load_calibration_data,
    save_calibration_data,
)
from napa_vision.provenance import ArtifactProvenance, ProvenanceKind
from tests._helpers import example_calibration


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


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks and modes")
def test_save_writes_through_a_symlink_and_keeps_the_mode(tmp_path: Path) -> None:
    target = tmp_path / "real.json"
    target.write_text("{}", encoding="utf-8")
    os.chmod(target, 0o644)
    link = tmp_path / "link.json"
    link.symlink_to(target)
    save_calibration_data(link, example_calibration())
    assert link.is_symlink()
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert json.loads(target.read_text(encoding="utf-8"))["provenance"]["source"]


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX modes")
def test_save_never_creates_a_broader_temporary_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = tmp_path / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    os.chmod(secret, 0o600)
    modes: list[int] = []
    real_open = os.open

    def spy_open(path, flags, mode=0o777, *args, **kwargs):
        if ".napa-" in str(path):
            modes.append(mode)
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)
    save_calibration_data(secret, example_calibration())
    monkeypatch.undo()
    assert modes == [0o600]
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks and FIFOs")
@pytest.mark.parametrize(
    "make",
    [
        lambda d: os.mkfifo(d / "pipe.json") or d / "pipe.json",
        lambda d: (d / "loop.json").symlink_to(d / "loop.json") or d / "loop.json",
        lambda d: (d / "tricky.json").symlink_to("missing/../unrelated.json") or d / "tricky.json",
        lambda d: (d / "through.json").symlink_to("present.json/../unrelated.json") or d / "through.json",
        lambda d: (d / "slash.json").symlink_to("missing_dir/") or d / "slash.json",
        lambda d: (d / "slashdot.json").symlink_to("missing_dir/.") or d / "slashdot.json",
        lambda d: d / "present.json" / "cal.json",
    ],
    ids=["fifo", "loop", "dotdot-missing", "dotdot-file", "slash", "slash-dot", "file-as-dir"],
)
def test_save_rejects_unsafe_destinations_and_leaves_files_alone(tmp_path: Path, make) -> None:
    (tmp_path / "present.json").write_text("{}", encoding="utf-8")
    (tmp_path / "unrelated.json").write_text("KEEP", encoding="utf-8")
    with pytest.raises(CalibrationError):
        save_calibration_data(make(tmp_path), example_calibration())
    assert (tmp_path / "unrelated.json").read_text(encoding="utf-8") == "KEEP"
    assert not (tmp_path / "missing_dir").exists()


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions as a non-root user")
def test_save_rejects_a_read_only_file(tmp_path: Path) -> None:
    readonly = tmp_path / "readonly.json"
    readonly.write_text("{}", encoding="utf-8")
    os.chmod(readonly, 0o444)
    try:
        with pytest.raises(CalibrationError):
            save_calibration_data(readonly, example_calibration())
    finally:
        os.chmod(readonly, 0o644)


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks")
def test_save_writes_through_a_dangling_symlink(tmp_path: Path) -> None:
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to("created.json")
    save_calibration_data(dangling, example_calibration())
    assert dangling.is_symlink()
    assert json.loads((tmp_path / "created.json").read_text(encoding="utf-8"))["provenance"]["source"]


def test_save_accepts_long_names_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _write_json_atomic(tmp_path / "nan.json", {"x": float("nan")}, "calibration")
    long_path = tmp_path / ("a" * 235 + ".json")
    save_calibration_data(long_path, example_calibration())
    assert long_path.is_file()
    assert list(tmp_path.glob(".napa-*.tmp")) == []
