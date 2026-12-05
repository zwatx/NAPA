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


@pytest.mark.parametrize(("size", "seed", "blurred"), [(25, 42, False), (30, 42, False), (27, 5, True)])
def test_clean_tag_on_extreme_noisy_background(size, seed, blurred):
    # A clean small tag embedded inside an extreme-noise background (sigma 55) must still be rescued even though the
    # surrounding region's boxed noise floor exceeds NAPA_FLOOR_CAP, and threaded runs must match single-threaded.
    rng = np.random.default_rng(seed)
    background = 128.0 + rng.normal(0, 55, (241, 321))
    cells = tag_cells(7, quiet_zone_cells=1).astype(float)
    tile = cv2.resize(cells, (size, size), interpolation=cv2.INTER_AREA)
    if blurred:
        tile = cv2.GaussianBlur(tile, (0, 0), 0.7)
    background[100 : 100 + size, 140 : 140 + size] = 88.0 + tile * 80.0 + rng.normal(0, 6, tile.shape)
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


@pytest.mark.parametrize("seed", [1303, 1307, 1583, 21067, 22399, 72355, 84427])
def test_noisy_tag_on_noisier_background(seed):
    rng = np.random.default_rng(seed)
    tag_id = int(rng.integers(587))
    image = 128 + rng.normal(0, 55, (241, 321))
    size = int(rng.integers(24, 43))
    x, y = rng.integers(64, 144, 2)
    cells = tag_cells(tag_id, quiet_zone_cells=1).astype(float)
    tile = cv2.resize(cells, (size, size), interpolation=cv2.INTER_AREA)
    image[y : y + size, x : x + size] = 88 + tile * rng.uniform(70, 105) + rng.normal(0, rng.uniform(4, 14), tile.shape)
    detector = NapaDetector()
    try:
        hits = detector.detect(np.clip(image, 0, 255).astype(np.uint8))
    finally:
        detector.close()
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 0)]


def test_calm_rescue_banded_large_frame_thread_identity():
    # Odd-width frame exceeding 98,304 stride-two samples (351 x 301 = 105,651) crosses both x86 and ARM64
    # banded-threading thresholds; a tag spanning a band boundary must match bit-for-bit across thread counts.
    rng = np.random.default_rng(99)
    background = 128.0 + rng.normal(0, 55, (601, 701))
    cells = tag_cells(19, quiet_zone_cells=1).astype(float)
    tile = cv2.resize(cells, (40, 40), interpolation=cv2.INTER_AREA)
    background[280:320, 330:370] = 75.0 + tile * 110.0 + rng.normal(0, 4, (40, 40))
    image = np.clip(background, 0, 255).astype(np.uint8)
    outputs = []
    for threads in (1, 3, 4):
        detector = NapaDetector(threads=threads)
        try:
            observations = detector.detect(image)
        finally:
            detector.close()
        assert [(o.tag_id, o.hamming) for o in observations] == [(19, 0)]
        outputs.append([(o.tag_id, o.hamming, o.decision_margin, o.corners.tobytes()) for o in observations])
    assert outputs[0] == outputs[1] == outputs[2]


def test_calm_rescue_min_contrast_base_one_and_clipped_dark():
    # Calm-tile rescue must respect caller min_contrast > NAPA_FLOOR_CAP, stay calibrated for base-one 3x3 box raking
    # (min_tag_px=8), and stay quiet on clipped dark noise.
    rng = np.random.default_rng(123)
    cells = tag_cells(11, quiet_zone_cells=1).astype(float)
    tile = cv2.resize(cells, (30, 30), interpolation=cv2.INTER_AREA)

    bg_low = 128.0 + rng.normal(0, 55, (240, 320))
    bg_low[100:130, 140:170] = 90.0 + tile * 75.0
    bg_high = 128.0 + rng.normal(0, 55, (240, 320))
    bg_high[100:130, 140:170] = 50.0 + tile * 155.0
    detector = NapaDetector(min_contrast=100)
    try:
        assert detector.detect(np.clip(bg_low, 0, 255).astype(np.uint8)) == []
        found = detector.detect(np.clip(bg_high, 0, 255).astype(np.uint8))
        assert [(o.tag_id, o.hamming) for o in found] == [(11, 0)]
    finally:
        detector.close()

    # Base-one overlapping 3x3 box rake (min_tag_px=8): blank sigma-40 noise must stay empty, clean tag rescued.
    blank_b1 = np.clip(128.0 + rng.normal(0, 40, (240, 320)), 0, 255).astype(np.uint8)
    clipped_dark = np.clip(20.0 + rng.normal(0, 50, (240, 320)), 0, 255).astype(np.uint8)
    bg_b1 = 128.0 + rng.normal(0, 45, (240, 320))
    small_tile = cv2.resize(cells, (20, 20), interpolation=cv2.INTER_AREA)
    bg_b1[110:130, 150:170] = 60.0 + small_tile * 135.0
    img_b1 = np.clip(bg_b1, 0, 255).astype(np.uint8)
    b1_corners = []
    for threads in (1, 4):
        det_b1 = NapaDetector(min_tag_px=8, threads=threads)
        try:
            assert det_b1.detect(blank_b1) == []
            assert det_b1.detect(clipped_dark) == []
            obs = det_b1.detect(img_b1)
            assert [(o.tag_id, o.hamming) for o in obs] == [(11, 0)]
            b1_corners.append(obs[0].corners)
        finally:
            det_b1.close()
    np.testing.assert_array_equal(b1_corners[0], b1_corners[1])


def _dense_board(seed):
    # A board of 9-20 px tags 1-8 px apart, each cell exactly side / 8 px, area-integrated from an 8x canvas.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    rng = np.random.default_rng([seed, 5])
    n, gap, kind = float(rng.uniform(9, 20)), float(rng.uniform(1, 8)), seed % 3
    width, height, ss = int(rng.integers(160, 400)), int(rng.integers(120, 300)), 8
    canvas = np.full((height * ss, width * ss), 255, np.uint8)
    side = int(round(n * ss / 8)) * 8
    pitch, offset = side + int(round(gap * ss)), rng.integers(0, ss, 2)
    ids, centers = [], []
    for y in range(3 * ss + int(offset[1]), height * ss - side - 3 * ss, pitch):
        for x in range(3 * ss + int(offset[0]), width * ss - side - 3 * ss, pitch):
            ids.append(int(rng.integers(587)))
            centers.append(((x + side / 2) / ss - 0.5, (y + side / 2) / ss - 0.5))
            marker = cv2.aruco.generateImageMarker(dictionary, ids[-1], 8)
            canvas[y : y + side, x : x + side] = cv2.resize(marker, (side, side), interpolation=cv2.INTER_NEAREST)
    image = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    if kind == 1:
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.4, 0.7))
    elif kind == 2:
        image = cv2.GaussianBlur(image, (5, 5), rng.uniform(0.7, 1.2))
    low, high = rng.uniform(0, 60), rng.uniform(150, 255)
    image = np.clip(np.rint(low + image.astype(float) * (high - low) / 255), 0, 255).astype(np.uint8)
    return image, np.asarray(centers), ids


@pytest.mark.parametrize(("seed", "min_tag_px", "least"), [(9600075, 22, 330), (9600286, 32, 200)])
def test_dense_board_of_small_tags_is_not_extreme_noise(seed, min_tag_px, least):
    # The cell edges of a full-frame board give its sample differences a spread as wide as extreme noise, but it has
    # far more equal neighbours. The boxed floor must keep the ordinary cap here (these read 242 of 364 and 52 of 270
    # tags under the extreme-noise cap).
    image, centers, ids = _dense_board(seed)
    detector = NapaDetector(min_tag_px=min_tag_px, max_detections=4096)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert len(observations) >= least
    matched = set()
    for observation in observations:
        distance = np.linalg.norm(centers - observation.corners.mean(axis=0), axis=1)
        index = int(distance.argmin())
        assert distance[index] < 2
        assert (observation.tag_id, observation.hamming) == (ids[index], 0)
        assert index not in matched
        matched.add(index)


def test_narrow_tall_frame_threaded():
    # Narrow tall frames (width < 64 after downsampling) exercise the deferred-rake row bound under the 48k ARM64
    # Linux threaded threshold (covered under TSan in CI via -DNAPA_LINUX_AARCH64=1).
    image = np.zeros((30000, 16), dtype=np.uint8)
    image[::2, :] = 255
    for threads in (1, 2, 4):
        detector = NapaDetector(min_tag_px=32, threads=threads)
        try:
            assert detector.detect(image) == []
        finally:
            detector.close()


def test_recover_small_tags_with_small_shadow_min_tag_px():
    # Probing recover_small_tags at construction must not fail when shadow_min_tag_px < 22.
    detector = NapaDetector(min_tag_px=12, recover_shadows=True, shadow_min_tag_px=16, recover_small_tags=True)
    try:
        assert detector.detect(np.zeros((64, 64), dtype=np.uint8)) == []
    finally:
        detector.close()
