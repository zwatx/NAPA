"""second_chance finds marginal tags the coarse first decode missed, and leaves every other result as it was."""

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector
from tests.test_soft_decode import _art


def _narrow_tags(seed: int) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """Twelve small tags turned away from the camera (narrow and tall), near the default min_tag_px."""
    rng = np.random.default_rng(seed)
    width, height, scale = 480, 360, 4
    fine = np.full((height * scale, width * scale), 150, np.uint8)
    truth = []
    for index in range(12):
        tag_id = int(rng.integers(0, 587))
        side, squash, angle = rng.uniform(16, 26), rng.uniform(0.35, 0.8), rng.uniform(-0.3, 0.3)
        turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * [squash, 1] * side @ turn
        corners += [60 + 120 * (index % 4), 60 + 120 * (index // 4)]
        black = np.float32([[96, 96], [352, 96], [352, 352], [96, 352]]) - 0.5
        warp = cv2.getPerspectiveTransform(black, np.float32(corners * scale - 0.5))
        cv2.warpPerspective(
            _art(tag_id),
            warp,
            (width * scale, height * scale),
            dst=fine,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_TRANSPARENT,
        )
        truth.append((tag_id, corners - 0.5))
    image = cv2.GaussianBlur(
        cv2.resize(fine, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 0.8
    )
    return np.clip(image + rng.normal(0, 2.0, (height, width)), 0, 255).astype(np.uint8), truth


def _same(a, b) -> bool:
    return (a.tag_id, a.hamming, a.decision_margin) == (b.tag_id, b.hamming, b.decision_margin) and np.array_equal(
        a.corners, b.corners
    )


def test_second_chance_is_off_unless_asked_for() -> None:
    image, _ = _narrow_tags(4)
    assert NapaDetector().second_chance is False
    plain = NapaDetector(max_detections=64).detect(image)
    off = NapaDetector(max_detections=64, second_chance=False).detect(image)
    assert len(plain) == len(off) and all(_same(a, b) for a, b in zip(plain, off, strict=True))


@pytest.mark.parametrize("seed", [4, 10, 15, 16, 37])
def test_finds_more_tags_with_correct_ids_and_corners(seed: int) -> None:
    image, truth = _narrow_tags(seed)
    plain = NapaDetector(max_detections=64).detect(image)
    found = NapaDetector(max_detections=64, second_chance=True).detect(image)
    assert len(found) > len(plain)
    for observation in found[len(plain) :]:
        # The artwork's top-left black corner is the third corner reported, as for an ordinary detection.
        expected = [corners for tag_id, corners in truth if tag_id == observation.tag_id]
        assert expected
        assert min(np.linalg.norm(observation.corners - np.roll(c, 2, axis=0), axis=1).max() for c in expected) < 1.0


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"min_tag_px": 16},
        {"min_tag_px": 32},
        {"min_tag_px": 32, "recover_shadows": True, "shadow_min_tag_px": 64},
        {"min_tag_px": 16, "split_touching": True, "recover_shadows": True, "shadow_min_tag_px": 24},
        {"min_tag_px": 16, "soft_decode": True},
    ],
)
@pytest.mark.parametrize("seed", [4, 10])
def test_other_results_come_first_and_are_unchanged(options: dict, seed: int) -> None:
    image, _ = _narrow_tags(seed)
    plain = NapaDetector(max_detections=64, **options).detect(image)
    found = NapaDetector(max_detections=64, second_chance=True, **options).detect(image)
    assert len(found) >= len(plain)
    assert all(_same(a, b) for a, b in zip(plain, found[: len(plain)], strict=True))


def test_max_detections_also_limits_second_chance_tags() -> None:
    image, _ = _narrow_tags(4)
    count = len(NapaDetector(max_detections=64).detect(image))
    detector = NapaDetector(max_detections=count + 1, second_chance=True)
    with pytest.warns(RuntimeWarning, match="max_detections"):
        assert len(detector.detect(image)) == count + 1


@pytest.mark.parametrize("family", ["tag25h9", "tag16h5", "tagStandard41h12"])
def test_other_families_accept_it(family: str) -> None:
    image, _ = _narrow_tags(4)
    plain = NapaDetector(family=family, max_detections=64).detect(image)
    found = NapaDetector(family=family, max_detections=64, second_chance=True).detect(image)
    assert all(_same(a, b) for a, b in zip(plain, found[: len(plain)], strict=True))
    if family == "tag16h5":
        # Short codes get no second try: their chance-match rate has no budget for it.
        assert len(found) == len(plain)


def test_second_chance_must_be_a_bool() -> None:
    with pytest.raises(ValueError, match="second_chance"):
        NapaDetector(second_chance=1)
