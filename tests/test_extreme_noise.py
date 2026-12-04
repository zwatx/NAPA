"""Tags in extreme sensor noise."""

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector
from napa_vision.tags import tag_cells
from tests.test_napa_detector import _scene


@pytest.mark.parametrize("seed", [1, 2])
def test_extreme_noise(seed):
    # Sigma 35 is past the stride-two noise floor's ordinary cap. The raised cap after box averaging must still read a
    # strong tag in it and find nothing in noise alone. (Its point, not making a candidate of every noise blob, shows as
    # speed, which a test can't check reliably.)
    rng = np.random.default_rng(seed)
    image, corners = _scene(137, 240, angle_deg=20.0, size=(1920, 1080))
    tagged = np.clip(image.astype(np.float64) * 0.8 + 25 + rng.normal(0, 35, image.shape), 0, 255).astype(np.uint8)
    blank = np.clip(216 + rng.normal(0, 35, image.shape), 0, 255).astype(np.uint8)
    detector = NapaDetector()
    try:
        assert detector.detect(blank) == []
        observations = detector.detect(tagged)
    finally:
        detector.close()
    assert [o.tag_id for o in observations] == [137]
    np.testing.assert_allclose(observations[0].corners, corners, atol=1.0)


def test_clean_tag_on_extreme_noisy_background():
    # A clean small tag embedded inside an extreme-noise background (sigma 55) must still be rescued even though the
    # surrounding region's boxed noise floor exceeds NAPA_FLOOR_CAP, and threaded runs must match single-threaded.
    rng = np.random.default_rng(42)
    background = 128.0 + rng.normal(0, 55, (241, 321))
    cells = tag_cells(7, quiet_zone_cells=1).astype(float)
    tile = cv2.resize(cells, (30, 30), interpolation=cv2.INTER_AREA)
    background[100:130, 140:170] = 88.0 + tile * 80.0 + rng.normal(0, 6, (30, 30))
    image = np.clip(background, 0, 255).astype(np.uint8)
    results = []
    for threads in (1, 4):
        detector = NapaDetector(threads=threads)
        try:
            observations = detector.detect(image)
        finally:
            detector.close()
        assert [(o.tag_id, o.hamming) for o in observations] == [(7, 0)]
        results.append(observations[0].corners)
    np.testing.assert_array_equal(results[0], results[1])


def test_narrow_tall_frame_threaded():
    # Narrow tall frames (width < 64 after stride downsampling) exercise the deferred-rake row bound for dark_bits.
    image = np.zeros((30000, 16), dtype=np.uint8)
    image[::2, :] = 255
    for threads in (1, 2, 4):
        detector = NapaDetector(min_tag_px=32, threads=threads)
        try:
            assert detector.detect(image) == []
        finally:
            detector.close()
