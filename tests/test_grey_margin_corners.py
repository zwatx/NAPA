from pathlib import Path

import numpy as np
import pytest

from napa_vision import NapaDetector


@pytest.mark.parametrize("seed", [32, 69, 241, 324, 379, 470, 800])
@pytest.mark.parametrize(
    "options", [{}, {"split_touching": True, "recover_shadows": True}], ids=["default", "recovery"]
)
def test_grey_margin_side_ends(seed: int, options: dict) -> None:
    # A quiet zone as grey as the white cells, on a lighter background: specks of the margin can join the border's
    # blob near one corner, and the fitted side then pivots out onto the margin's outer edge at that end while the tag
    # still decodes. Seed 32 is a whole corner out on the margin along both sides. In seeds 324 and 800 one side
    # pivots out, and moving that whole side in a cell would pull its anchored end into the tag. In seed 379 a side
    # initially fits one cell inward onto the payload and must step outward; seed 69 relies on the stride-four level.
    # Without the repairs these corners are 3-18 px off (or lost). Regenerate with
    # tests/fixtures/generate_grey_margin.py.
    with np.load(Path(__file__).parent / "fixtures" / f"grey-margin-{seed}.npz") as data:
        image, expected, tag_id = data["image"], data["corners"], int(data["tag_id"])
    detector = NapaDetector(**options)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [tag_id]
    corners = observations[0].corners
    error = min(np.linalg.norm(np.roll(corners, shift, axis=0) - expected, axis=1).max() for shift in range(4))
    assert error < 0.45  # measured 0.040-0.228 px across all 7 seeds


def test_steep_trapezoid_projection_is_bounded() -> None:
    # A steeply foreshortened 9:1 trapezoid whose projective horizon lies within ~1 cell of the wide edge must never
    # blow up outward border projection or produce non-finite corners.
    import cv2

    from napa_vision.tags import tag_image

    tag = tag_image(3, cell_px=16, quiet_zone_cells=1)
    src = np.float32([[16, 16], [144, 16], [144, 144], [16, 144]]) - 0.5
    # Ratio 9:1 along top/bottom puts the homography pole one cell beyond the wide top edge.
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
    error = min(np.linalg.norm(np.roll(corners, shift, axis=0) - dst, axis=1).max() for shift in range(4))
    assert error < 0.6  # measured 0.278 px
