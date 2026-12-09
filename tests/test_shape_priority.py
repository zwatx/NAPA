"""Deferred proposal shapes must not displace better corner measurements."""

from pathlib import Path

import numpy as np
import pytest

from napa_vision import NapaDetector
from tests._helpers import worst_corner_error


@pytest.mark.parametrize("tag_id", [6, 390, 484])
@pytest.mark.parametrize("split", [False, True])
def test_deferred_shape_keeps_better_noisy_corners(tag_id, split):
    # Owned projected tags, seed 2468; frozen crops retain the original sampling phase.
    # Deferring non-square shapes lets the cleaner whole-tag fit keep accurate corners.
    with np.load(Path(__file__).parent / "fixtures" / f"noisy-corner-{tag_id}.npz") as fixture:
        image, expected = fixture["image"], fixture["corners"]
    detector = NapaDetector(min_tag_px=32, split_touching=split)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [o.tag_id for o in observations] == [tag_id]
    assert worst_corner_error(observations[0].corners, expected) < 0.3  # measured 0.079-0.134 px
