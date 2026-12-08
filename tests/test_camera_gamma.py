from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector, estimate_camera_gamma
from tests.test_corner_bias_correction import _worst_corner_error
from tests.test_napa_detector import _scene


def _encode(light: np.ndarray, gamma: float, black: float = 0.08, span: float = 0.72) -> np.ndarray:
    return np.clip(np.rint(255 * (black + span * light) ** (1 / gamma)), 0, 255).astype(np.uint8)


def _streaked(side: int, direction: float, streak: float, angle: float, gamma: float, **tone: float):
    # A straight motion streak in linear light, `streak` cells long either way, then the camera's curve.
    image, expected = _scene(42, side, angle_deg=angle)
    half = streak * side / 8
    kernel = np.zeros((328, 328), np.float32)
    dx, dy = np.cos(np.deg2rad(direction)) * half * 4, np.sin(np.deg2rad(direction)) * half * 4
    cv2.line(kernel, (int(164 - dx), int(164 - dy)), (int(164 + dx), int(164 + dy)), 1.0, 1, cv2.LINE_AA)
    kernel = cv2.resize(kernel, (41, 41), interpolation=cv2.INTER_AREA)
    sharp = cv2.GaussianBlur(image.astype(np.float32) / 255, (0, 0), 0.5)
    light = cv2.filter2D(sharp, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    return _encode(light, gamma, **tone), expected


def _blurred(rng: np.random.Generator, gamma: float) -> np.ndarray:
    image, _ = _scene(42, int(rng.choice((40, 56, 72, 96, 128))), angle_deg=float(rng.uniform(5, 40)))
    return _encode(cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), float(rng.choice((0.6, 0.9, 1.3)))), gamma)


def _detect(image: np.ndarray, **options):
    detector = NapaDetector(min_tag_px=16, **options)
    try:
        return detector.detect(image)
    finally:
        detector.close()


@pytest.mark.parametrize("value", [True, 0.9, 4.5, float("nan"), "2.2"])
def test_rejects_invalid_gammas(value) -> None:
    with pytest.raises(ValueError, match="camera_gamma"):
        NapaDetector(camera_gamma=value)


def test_is_tag36h11_only() -> None:
    with pytest.raises(ValueError, match="tag36h11"):
        NapaDetector(family="tag16h5", camera_gamma=2.2)


@pytest.mark.parametrize("gamma", [None, 1.0])
def test_unset_or_linear_leaves_results_unchanged(gamma) -> None:
    image, _ = _streaked(80, 20, 0.9, 25, 2.2)
    plain, other = _detect(image), _detect(image, camera_gamma=gamma)
    assert [o.tag_id for o in other] == [o.tag_id for o in plain] == [42]
    np.testing.assert_array_equal(other[0].corners, plain[0].corners)


@pytest.mark.parametrize("side,direction,streak,angle", [(64, 20, 0.9, 25), (80, 20, 0.9, 25), (80, 60, 0.7, 10)])
def test_matching_gamma_removes_motion_blur_error(side: int, direction: float, streak: float, angle: float) -> None:
    # Motion blur on a gamma-encoded camera shifts corners along the streak; in linear light the fit lands on the edge.
    image, expected = _streaked(side, direction, streak, angle, 2.2)
    plain, linear = _detect(image), _detect(image, camera_gamma=2.2)
    assert [o.tag_id for o in linear] == [42]
    before, after = _worst_corner_error(plain[0].corners, expected), _worst_corner_error(linear[0].corners, expected)
    assert after < 0.15 and after < before / 3


def test_dark_tags_keep_raw_refinement() -> None:
    # Grey levels 20 to 67 hold 1 to 18 once the curve is undone, too little to fit, so it's refined as if unset.
    image, _ = _streaked(80, 20, 0.6, 25, 2.2, black=0.0037, span=0.05)
    plain, linear = _detect(image), _detect(image, camera_gamma=2.2)
    assert [o.tag_id for o in plain] == [42]
    np.testing.assert_array_equal(linear[0].corners, plain[0].corners)


@pytest.mark.parametrize("gamma", [1.0, 2.2])
def test_estimates_the_gamma_of_rendered_frames(gamma: float) -> None:
    rng = np.random.default_rng(20261110)
    estimate = estimate_camera_gamma((_blurred(rng, gamma) for _ in range(40)), min_tag_px=16)
    assert estimate.frames >= 30
    assert type(estimate.gamma) is float
    assert estimate.gamma == pytest.approx(gamma, abs=0.08)
    assert estimate.low <= estimate.gamma <= estimate.high


def test_too_few_frames_give_no_estimate() -> None:
    rng = np.random.default_rng(1)
    estimate = estimate_camera_gamma([_blurred(rng, 2.2) for _ in range(5)], min_tag_px=16)
    assert estimate.gamma is None and estimate.low is None and 0 < estimate.frames < 30
    with pytest.raises(ValueError, match="min_frames"):
        estimate_camera_gamma([], min_frames=0)


def test_undersized_tag_reads_exactly_with_gamma_and_at_a_cut_edge() -> None:
    image, expected = _streaked(20, 20, 0.25, 10, 1.0)
    plain = NapaDetector(min_tag_px=22).detect(image)
    gamma = NapaDetector(min_tag_px=22, camera_gamma=2.2).detect(image)
    assert [o.tag_id for o in plain] == [42]
    assert [o.tag_id for o in gamma] == [42]
    assert gamma[0].hamming == 0
    assert not np.array_equal(gamma[0].corners, plain[0].corners)
    assert _worst_corner_error(gamma[0].corners, expected) < 0.3  # measured 0.145 px

    # Crop flush along one edge so cut-side extension runs under camera_gamma too.
    x0 = int(np.floor(expected[:, 0].min())) + 1
    cropped = image[:, x0:].copy()
    cut_plain = NapaDetector(min_tag_px=22).detect(cropped)
    cut_obs = NapaDetector(min_tag_px=22, camera_gamma=2.2).detect(cropped)
    assert [obs.tag_id for obs in cut_obs] == [42]
    assert not np.array_equal(cut_obs[0].corners, cut_plain[0].corners)
    assert _worst_corner_error(cut_obs[0].corners, expected - [x0, 0]) < 0.65  # measured 0.311 px


@pytest.mark.parametrize("tag_id", [374, 416])
def test_gamma_encoded_compact_tags(tag_id: int) -> None:
    # Nine-pixel tags from a dense board encoded with gamma 2.2: integrated cell reading runs in linear light.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / f"gamma-compact-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    plain = NapaDetector(min_tag_px=8, max_hamming=3).detect(frame)
    hits = NapaDetector(min_tag_px=8, max_hamming=3, camera_gamma=2.2).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 0)]
    if plain:
        assert not np.array_equal(hits[0].corners, plain[0].corners)
        assert hits[0].decision_margin > plain[0].decision_margin


def test_gamma_encoded_compact_corners() -> None:
    # A nine-pixel tag with one-pixel cells, gamma 2.2: rim measurement runs on the linearized copy.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-compact-283.png"), cv2.IMREAD_GRAYSCALE)
    expected = np.array([[6.1667, 3.5], [15.1667, 3.5], [15.1667, 12.5], [6.1667, 12.5]])
    plain = NapaDetector(min_tag_px=8, max_hamming=3).detect(frame)
    hits = NapaDetector(min_tag_px=8, max_hamming=3, camera_gamma=2.2).detect(frame)
    assert [hit.tag_id for hit in hits] == [283]
    gamma_err = _worst_corner_error(np.asarray(hits[0].corners, float).reshape(4, 2), expected)
    plain_err = _worst_corner_error(np.asarray(plain[0].corners, float).reshape(4, 2), expected)
    assert gamma_err < 0.12  # measured 0.058 px with gamma 2.2, 0.202 px plain
    assert gamma_err < plain_err / 2


def test_gamma_encoded_preliminary_keeps_linear_light_only() -> None:
    # A ten-pixel gamma-2.2-encoded tag: compact unmixing applies only in linear light, not on the encoded view.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-encoded-276.png"), cv2.IMREAD_GRAYSCALE)
    plain = [hit for hit in NapaDetector(min_tag_px=8, max_hamming=3).detect(frame) if hit.tag_id == 276]
    hits = [
        hit for hit in NapaDetector(min_tag_px=8, max_hamming=3, camera_gamma=2.2).detect(frame) if hit.tag_id == 276
    ]
    assert [(h.tag_id, h.hamming) for h in hits] == [(276, 0)]
    assert not np.array_equal(hits[0].corners, plain[0].corners)
    assert hits[0].decision_margin > plain[0].decision_margin


def test_gamma_warped_compact_calibration_rejects_poor_fit() -> None:
    # A nine-pixel gamma-2.2-encoded tag whose linearized side fit latched onto an inner border edge. Rejecting the
    # unphysical calibration regression lets refinement fall back to accurate corners instead of keeping a 1.86 px warp.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-warped-191.png"), cv2.IMREAD_GRAYSCALE)
    expected = np.array([[16.5, 16.1667], [25.5, 16.1667], [25.5, 25.1667], [16.5, 25.1667]])
    hits = [
        hit for hit in NapaDetector(min_tag_px=8, max_hamming=3, camera_gamma=2.2).detect(frame) if hit.tag_id == 191
    ]
    assert [(h.tag_id, h.hamming) for h in hits] == [(191, 0)]
    assert _worst_corner_error(np.asarray(hits[0].corners, float).reshape(4, 2), expected) < 0.5


def test_gamma_undersized_tries_independent_alternate() -> None:
    # An undersized ten-pixel gamma-2.2-encoded tag at min_tag_px=22. Allowing the independent-light alternate on a
    # one-bit linearized read reaches an exact decode in linear light instead of falling back to the raw encoded frame.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-undersized-453.png"), cv2.IMREAD_GRAYSCALE)
    expected = np.array([[16.5, 16.8333], [26.5, 16.8333], [26.5, 26.8333], [16.5, 26.8333]])
    hits = [
        hit for hit in NapaDetector(min_tag_px=22, max_hamming=3, camera_gamma=2.2).detect(frame) if hit.tag_id == 453
    ]
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(453, 0)]
    assert _worst_corner_error(np.asarray(hits[0].corners, float).reshape(4, 2), expected) < 0.25
