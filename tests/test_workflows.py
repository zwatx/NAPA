from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from napa_vision.calibration import load_calibration_data
from napa_vision.workflows import calibration_main


def test_calibration_workflow_reports_missing_directory() -> None:
    assert (
        calibration_main(
            [
                "/does/not/exist",
                "--output",
                "unused.json",
                "--columns",
                "9",
                "--rows",
                "6",
                "--square-size-m",
                "0.025",
            ]
        )
        == 2
    )


CALIBRATION_ARGUMENTS = ["--output", "unused.json", "--columns", "9", "--rows", "6"]


@pytest.mark.parametrize("size", ["nan", "inf"])
def test_calibration_workflow_rejects_a_non_finite_square_size(tmp_path, size: str) -> None:
    with pytest.raises(SystemExit):
        calibration_main([str(tmp_path), *CALIBRATION_ARGUMENTS, "--square-size-m", size])


def test_calibration_workflow_reports_missing_opencv(tmp_path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def missing(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("OpenCV is not installed")

    monkeypatch.setattr("napa_vision.calibration.calibrate_checkerboard_images", missing)
    assert calibration_main([str(tmp_path), *CALIBRATION_ARGUMENTS, "--square-size-m", "0.025"]) == 2
    assert "napa-calibrate: error: OpenCV is not installed" in capsys.readouterr().err


def test_calibration_workflow_measures_rendered_checkerboards(tmp_path, capsys) -> None:
    camera = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    square_px, square_m = 40, 0.03
    # 8x6 squares, so 7x5 inner corners, inside a one-square white margin.
    board = np.kron(np.indices((6, 8)).sum(axis=0) % 2, np.full((square_px, square_px), 255)).astype(np.uint8)
    board = np.pad(board, square_px, constant_values=255)
    # Board pixel centres to metres on the board plane, with the first inner corner at the origin.
    origin = 2 * square_px - 0.5
    board_to_plane = np.array([[1.0, 0.0, -origin], [0.0, 1.0, -origin], [0.0, 0.0, square_px / square_m]])
    images = tmp_path / "images"
    images.mkdir()
    for index, (rvec, tvec) in enumerate(
        (
            ([0.3, 0.1, 0.05], [-0.1, -0.06, 0.5]),
            ([-0.25, 0.3, -0.1], [-0.12, -0.05, 0.55]),
            ([0.1, -0.35, 0.2], [-0.08, -0.08, 0.5]),
            ([-0.3, -0.2, 0.0], [-0.1, -0.04, 0.6]),
            ([0.2, 0.25, -0.15], [-0.11, -0.07, 0.52]),
        )
    ):
        rotation = cv2.Rodrigues(np.array(rvec))[0]
        homography = camera @ np.column_stack((rotation[:, 0], rotation[:, 1], tvec)) @ board_to_plane
        view = cv2.warpPerspective(board, homography, (640, 480), flags=cv2.INTER_AREA, borderValue=255)
        assert cv2.imwrite(str(images / f"view-{index}.PNG"), view)
    assert cv2.imwrite(str(images / "blank.png"), np.full((480, 640), 127, np.uint8))
    (images / "notes.txt").write_text("not an image", encoding="utf-8")
    output = tmp_path / "camera.json"

    arguments = ["--columns", "7", "--rows", "5", "--square-size-m", "0.03", "--minimum-views", "4"]
    status = calibration_main([str(images), "--output", str(output), *arguments])

    assert status == 0
    assert json.loads(capsys.readouterr().out)["views_used"] == 5
    calibration = load_calibration_data(output)
    calibration.require_production()
    assert calibration.image_size == (640, 480)
    assert calibration.views_used == 5
    assert calibration.rejected_images == (f"{images / 'blank.png'}: complete checkerboard not found",)
    # Measured within 1.3 px of the rendering camera, at 0.09 px RMS.
    assert calibration.camera_matrix == pytest.approx(camera, abs=5.0)
    assert calibration.rms_reprojection_error_px < 0.3
