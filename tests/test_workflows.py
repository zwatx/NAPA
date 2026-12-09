from __future__ import annotations

import pytest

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
