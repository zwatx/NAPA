"""With fine_search, blobs the every-other-pixel search could not read get a second look at full resolution, and what
reads is appended: the ordinary pass's own results never change."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector, families
from napa_vision.napa_detector import _min_tag_px_band
from napa_vision.tags import family_layout, tag_image
from tests._helpers import long_streak_tag
from tests._helpers import scene as _scene
from tests.test_small_tag_regrowth import _blurred_small_tag

# Tag 48, about 9 px across and turned 5 degrees: scene(48, 9, angle_deg=5, size=(320, 240)) from tests._helpers, saved
# because whether a tag this small reads depends on how OpenCV resamples it, which differs between platforms. Only the
# second look reads it: neither the default search nor any other option does.
SAVED_TILE = cv2.imread(str(Path(__file__).with_name("fixtures") / "fine-search-48.png"), cv2.IMREAD_GRAYSCALE)


def _saved_tag_frame() -> np.ndarray:
    frame = np.full((480, 640), 255, np.uint8)
    frame[180:300, 240:400] = SAVED_TILE[60:180, 80:240]
    return frame


def _detect(image: np.ndarray, **options) -> list:
    detector = NapaDetector(**options)
    try:
        return detector.detect(image)
    finally:
        detector.close()


def _same(a, b) -> bool:
    return (a.tag_id, a.hamming, a.decision_margin, a.corners.tobytes()) == (
        b.tag_id,
        b.hamming,
        b.decision_margin,
        b.corners.tobytes(),
    )


def _small_tag(family: str, side: int, angle: float) -> np.ndarray:
    marker = tag_image(3, family=family, cell_px=8, quiet_zone_cells=2)
    small = cv2.resize(marker, (side, side), interpolation=cv2.INTER_AREA)
    turn = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
    turn[:, 2] += [160 - side / 2, 120 - side / 2]
    return cv2.warpAffine(small, turn, (320, 240), flags=cv2.INTER_LINEAR, borderValue=255)


def _base_two(family: str) -> int:
    """The smallest min_tag_px that samples every other pixel for this family."""
    return _min_tag_px_band(2, family_layout(family).width)[0]


@pytest.mark.parametrize(
    ("image", "tag_id"),
    [
        (_blurred_small_tag(7, 20, 25, 95)[0], 7),
        (_blurred_small_tag(137, 24, 12, 60)[0], 137),
        (_saved_tag_frame(), 48),
        (_scene(27, 16)[0], 27),
        (_scene(21, 10, angle_deg=25)[0], 21),
    ],
    ids=["smeared-20", "smeared-24", "saved-9", "sharp-16", "turned-10"],
)
def test_a_tag_the_coarse_grid_could_not_read_is_read_at_full_resolution(image: np.ndarray, tag_id: int) -> None:
    assert _detect(image) == []
    every_pixel = _detect(image, min_tag_px=8)
    assert [o.tag_id for o in every_pixel] == [tag_id]
    results = []
    for threads in (1, 4):
        found = _detect(image, fine_search=True, threads=threads)
        assert [o.tag_id for o in found] == [tag_id]
        # The same blob under the same rules as a search of every pixel.
        np.testing.assert_allclose(found[0].corners, every_pixel[0].corners, atol=0.05)
        results.append(found[0])
    assert _same(results[0], results[1])


def _bloomed_tag(side: int, blur: float, exposure: float, angle: float) -> np.ndarray:
    """A small tag blurred in linear light and exposed until its white clips, which lightens its thin border."""
    image, _ = _scene(33, side, angle_deg=angle, size=(320, 240))
    light = cv2.GaussianBlur((image / 255.0) ** 2.2, (0, 0), blur) * exposure
    return np.clip(np.rint(255 * light ** (1 / 2.2)), 0, 255).astype(np.uint8)


def test_a_border_lightened_by_bloom_is_read_at_the_lifted_threshold() -> None:
    lifted_only = 0
    for side in (16, 18, 20, 22, 24):
        for blur in (1.0, 1.2, 1.4, 1.6):
            for angle in (0, 10, 25):
                image = _bloomed_tag(side, blur, 1.3, angle)
                found = _detect(image, fine_search=True)
                assert {o.tag_id for o in found} <= {33}
                threaded = _detect(image, fine_search=True, threads=4)
                assert len(found) == len(threaded) and all(_same(a, b) for a, b in zip(found, threaded, strict=True))
                # A search of every pixel uses the halfway threshold, so it misses the tags only the lifted round reads.
                lifted_only += bool(found) and not _detect(image) and not _detect(image, min_tag_px=8)
    assert lifted_only >= 2


def test_the_lifted_round_reads_the_same_when_its_windows_are_split_between_threads() -> None:
    """Enough windows that the packed picture is thresholded in bands, which one small tag never is."""
    sides = [(side, blur, angle) for side in (16, 18, 20, 22, 24) for blur in (1.2, 1.4, 1.6) for angle in (0, 10, 25)]
    tiles = [_bloomed_tag(side, blur, 1.3, angle)[80:160, 120:200] for side, blur, angle in sides]
    frame = np.full((960, 1280), 255, np.uint8)
    for k in range(12 * 16):
        y, x = 80 * (k // 16), 80 * (k % 16)
        frame[y : y + 80, x : x + 80] = tiles[k % len(tiles)]
    found = _detect(frame, fine_search=True, max_detections=256)
    assert len(found) > len(_detect(frame, min_tag_px=8, max_detections=256))
    for threads in (2, 4):
        threaded = _detect(frame, fine_search=True, max_detections=256, threads=threads)
        assert len(found) == len(threaded) and all(_same(a, b) for a, b in zip(found, threaded, strict=True))


# Random patterns match these families' codes too easily for anything to be appended, as with shadow recovery.
WEAK_FAMILIES = {"tag16h5", "tagCircle21h7"}


@pytest.mark.parametrize("family", families())
def test_every_family_gains_small_tags_and_keeps_the_ordinary_results(family: str) -> None:
    min_tag_px = _base_two(family)
    plain = NapaDetector(family=family, min_tag_px=min_tag_px)
    fine = NapaDetector(family=family, min_tag_px=min_tag_px, fine_search=True)
    gained = 0
    try:
        for side in range(10, 44, 2):
            for angle in (0, 10, 20, 33):
                image = _small_tag(family, side, angle)
                before, after = plain.detect(image), fine.detect(image)
                assert len(after) >= len(before)
                assert all(_same(a, b) for a, b in zip(before, after, strict=False))
                assert {o.tag_id for o in after} <= {3}
                gained += len(after) - len(before)
    finally:
        plain.close()
        fine.close()
    assert gained == 0 if family in WEAK_FAMILIES else gained >= 1


def _mixed_frame() -> np.ndarray:
    """Tags the default reads (40 to 90 px), small ones it cannot, and the saved tag 48 only a second look reads."""
    tiles = [
        _scene(40 + k, side, angle_deg=angle, size=(320, 240))[0]
        for k, (side, angle) in enumerate([(60, 10), (12, 0), (90, 30), (16, 0), (40, 0), (10, 25), (20, 40), (70, 5)])
    ]
    tiles.append(SAVED_TILE)
    return np.vstack([np.hstack(tiles[row * 3 : row * 3 + 3]) for row in range(3)])


@pytest.mark.parametrize(
    "options",
    [{}, {"recover_shadows": True}, {"split_touching": True}, {"split_touching": False}, {"threads": 3}],
    ids=["default", "shadows", "split", "no-split", "threads"],
)
def test_everything_the_ordinary_pass_found_stays_as_it_was(options: dict) -> None:
    image = _mixed_frame()
    ordinary = _detect(image, **options)
    assert len(ordinary) >= 5
    with_fine = _detect(image, fine_search=True, **options)
    assert 48 not in {o.tag_id for o in ordinary} and 48 in {o.tag_id for o in with_fine}
    assert all(_same(a, b) for a, b in zip(ordinary, with_fine[: len(ordinary)], strict=True))
    assert len({o.tag_id for o in with_fine}) == len(with_fine)
    assert {o.tag_id for o in with_fine} <= set(range(40, 49))


def _soft_small_tag(side: int, quality: int) -> np.ndarray:
    """A small, slightly blurred, gamma-encoded and JPEG-compressed tag that the rescuing options read first."""
    image = cv2.GaussianBlur(_scene(5, side, size=(160, 120))[0], (0, 0), 0.5)
    image = np.clip(255 * (image / 255.0) ** (1 / 2.2) * 0.7 + 30, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_GRAYSCALE)


@pytest.mark.parametrize(
    ("options", "side", "quality"),
    [
        ({"soft_decode": True}, 14, 95),
        ({"recover_small_tags": True}, 10, 50),
        (
            {
                "soft_decode": True,
                "recover_small_tags": True,
                "recover_shadows": True,
                "regrow_small_tags": True,
                "align_corners": True,
            },
            14,
            95,
        ),
    ],
    ids=["soft", "recover-small", "everything"],
)
def test_the_second_look_comes_after_every_other_option(options: dict, side: int, quality: int) -> None:
    # The second look could read these tags too; it runs last, so what the other options found stays exactly.
    image = _soft_small_tag(side, quality)
    for threads in (1, 3):
        ordinary = _detect(image, threads=threads, **options)
        assert [o.tag_id for o in ordinary] == [5]
        with_fine = _detect(image, fine_search=True, threads=threads, **options)
        assert len(with_fine) == 1 and _same(ordinary[0], with_fine[0])
    ordinary, with_fine = _detect(_mixed_frame(), **options), _detect(_mixed_frame(), fine_search=True, **options)
    assert 48 not in {o.tag_id for o in ordinary} and 48 in {o.tag_id for o in with_fine}
    assert all(_same(a, b) for a, b in zip(ordinary, with_fine, strict=False))


def test_a_gamma_fallback_read_takes_the_last_slot_before_the_second_look() -> None:
    # Only the retry at gamma 2.2 reads tag 246 and only the second look reads tag 48.
    image = _saved_tag_frame()
    blurred, _ = long_streak_tag("tag36h11", 246, 22, 88, 0, 1.51)
    image[: blurred.shape[0], : blurred.shape[1]] = blurred
    assert [o.tag_id for o in _detect(image, fine_search=True)] == [246, 48]
    with pytest.warns(RuntimeWarning, match="max_detections"):
        assert [o.tag_id for o in _detect(image, fine_search=True, max_detections=1)] == [246]


def test_rows_inside_a_wider_buffer_read_like_a_frame_of_their_own() -> None:
    image = _mixed_frame()
    wide = np.full((image.shape[0], image.shape[1] + 37), 123, np.uint8)
    wide[:, : image.shape[1]] = image
    packed, strided = _detect(image, fine_search=True), _detect(wide[:, : image.shape[1]], fine_search=True)
    assert len(packed) == len(strided) and all(_same(a, b) for a, b in zip(packed, strided, strict=True))


def test_fine_search_finds_nothing_in_noise_or_checkers() -> None:
    rng = np.random.default_rng(5)
    frames = [
        rng.integers(0, 256, (480, 640), dtype=np.uint8),
        cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (5, 5), 0),
    ]
    for square in (5, 6, 9, 13):
        board = np.kron(
            (np.indices((480 // square + 1, 640 // square + 1)).sum(0) % 2) * 255, np.ones((square, square))
        )
        frames.append(board[:480, :640].astype(np.uint8))
    detector = NapaDetector(fine_search=True)
    try:
        for frame in frames:
            assert detector.detect(frame) == []
    finally:
        detector.close()


def test_a_frame_too_cluttered_to_look_at_again_is_left_to_the_ordinary_pass() -> None:
    clean = _saved_tag_frame()
    assert [o.tag_id for o in _detect(clean, fine_search=True)] == [48]
    # Dark specks the size of a small tag over the whole frame: more to look at again than a quarter of it.
    cluttered = clean.copy()
    for y in range(4, 480 - 8, 16):
        for x in range(4, 640 - 8, 16):
            if not (170 <= y < 300 and 230 <= x < 400):
                cluttered[y : y + 8, x : x + 8] = 20
    assert _detect(cluttered) == []
    assert _detect(cluttered, fine_search=True) == []
    assert [o.tag_id for o in _detect(cluttered, min_tag_px=8)] == [48]


def test_fine_search_is_off_by_default() -> None:
    image = _saved_tag_frame()
    detector = NapaDetector()
    try:
        assert detector.fine_search is False
        assert detector.detect(image) == []
        assert [o.tag_id for o in _detect(image, fine_search=True)] == [48]
    finally:
        detector.close()


def test_fine_search_must_be_a_bool() -> None:
    with pytest.raises(ValueError, match="fine_search"):
        NapaDetector(fine_search=1)


@pytest.mark.parametrize("min_tag_px", [8, 16, 21, 32, 64])
def test_fine_search_needs_a_search_of_every_other_pixel(min_tag_px: int) -> None:
    with pytest.raises(ValueError, match="fine_search needs min_tag_px from 22 to 31 for tag36h11"):
        NapaDetector(min_tag_px=min_tag_px, fine_search=True)


def test_fine_search_does_not_combine_with_a_tag_shape() -> None:
    with pytest.raises(ValueError, match="fine_search does not combine with tag_shape"):
        NapaDetector(fine_search=True, tag_shape="tall")
