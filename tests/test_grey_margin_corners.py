from pathlib import Path

import numpy as np
import pytest

from napa_vision import NapaDetector
from tests._helpers import worst_corner_error


@pytest.mark.parametrize("seed", [32, 69, 241, 324, 379, 470, 800])
@pytest.mark.parametrize(
    "options", [{}, {"split_touching": True, "recover_shadows": True}], ids=["default", "recovery"]
)
def test_grey_margin_side_ends(seed: int, options: dict) -> None:
    with np.load(Path(__file__).parent / "fixtures" / f"grey-margin-{seed}.npz") as data:
        image, expected, tag_id = data["image"], data["corners"], int(data["tag_id"])
    detector = NapaDetector(**options)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [tag_id]
    assert worst_corner_error(observations[0].corners, expected) < 0.45  # measured 0.040-0.228 px


def test_steep_trapezoid_projection_is_bounded() -> None:
    import cv2

    from napa_vision.tags import tag_image

    tag = tag_image(3, cell_px=16, quiet_zone_cells=1)
    src = np.float32([[16, 16], [144, 16], [144, 144], [16, 144]]) - 0.5
    # 9:1 trapezoid puts the homography pole 1 cell past the top edge
    dst = np.float32([[100, 100], [190, 100], [150, 180], [140, 180]])
    canvas = np.full((260, 280), 220, dtype=np.uint8)
    warped = cv2.warpPerspective(
        tag, cv2.getPerspectiveTransform(src, dst), (280, 260), dst=canvas, borderMode=cv2.BORDER_TRANSPARENT
    )
    detector = NapaDetector(min_tag_px=12)
    try:
        observations = detector.detect(warped)
    finally:
        detector.close()
    assert [obs.tag_id for obs in observations] == [3]
    corners = observations[0].corners
    assert np.all(np.isfinite(corners))
    assert worst_corner_error(corners, dst) < 0.6  # measured 0.278 px
