"""NapaDetector(threads=...): worker threads change latency only, never results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector
from napa_vision.tags import tag_image

# Small crops of the busy frames can fill a default max_detections; the tests compare results, not counts.
pytestmark = pytest.mark.filterwarnings("ignore:a frame filled all:RuntimeWarning")


def _busy_frame(family: str = "tag36h11", seed: int = 7, size: tuple[int, int] = (1280, 960)) -> np.ndarray:
    """Tags of many sizes and tilts on texture and noise, large enough that every level is split into bands."""

    rng = np.random.default_rng(seed)
    width, height = size
    image = cv2.resize(rng.integers(90, 200, (height // 16, width // 16), dtype=np.uint8), (width, height))
    for _ in range(40):
        y, x = rng.integers(0, height - 30), rng.integers(0, width - 30)
        image[y : y + rng.integers(4, 30), x : x + rng.integers(4, 30)] = rng.integers(0, 80)
    for _ in range(24):
        tile = tag_image(int(rng.integers(0, 30)), family=family, cell_px=int(rng.integers(2, 16)))
        side = tile.shape[0]
        if side >= min(width, height) // 2:
            continue
        angle = float(rng.uniform(0, 360))
        matrix = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
        x, y = int(rng.integers(0, width - side)), int(rng.integers(0, height - side))
        matrix[:, 2] += (x, y)
        warped = cv2.warpAffine(tile, matrix, (width, height), flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpAffine(np.ones_like(tile), matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0)
        image = np.where(mask > 0, warped, image)
    noisy = image.astype(np.int16) + rng.normal(0, 4, image.shape).astype(np.int16)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _results(detector: NapaDetector, image: np.ndarray) -> list[tuple]:
    return [(o.tag_id, o.hamming, o.decision_margin, o.corners.tobytes()) for o in detector.detect(image)]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"min_tag_px": 16},
        {"min_tag_px": 32},
        {"min_tag_px": 16, "recover_shadows": True},
        {"min_tag_px": 16, "split_touching": True, "recover_shadows": True, "shadow_min_tag_px": 24},
        {"min_tag_px": 16, "tag_shape": "tall"},
        {"family": "tag25h9", "min_tag_px": 16},
        {"family": "tagStandard41h12", "min_tag_px": 16},
    ],
    ids=["default", "m16", "m32", "shadows", "preset", "tall", "tag25h9", "reversed"],
)
def test_threads_give_identical_results(options: dict) -> None:
    image = _busy_frame(options.get("family", "tag36h11"))
    expected = _results(NapaDetector(max_detections=256, **options), image)
    assert len(expected) >= 5
    for threads in (2, 3, 4, 8):
        detector = NapaDetector(max_detections=256, threads=threads, **options)
        try:
            for _ in range(2):  # the second call reuses the detector's band buffers
                assert _results(detector, image) == expected
            assert _results(detector, image[:300, :500]) == _results(
                NapaDetector(max_detections=256, **options), image[:300, :500]
            )
        finally:
            detector.close()  # joins its worker threads now rather than at garbage collection


def test_calibrated_replay_survives_worker_pool_resize() -> None:
    camera = (
        np.array([[600.0, 0.0, 319.5], [0.0, 600.0, 239.5], [0.0, 0.0, 1.0]]),
        np.array([-0.3, 0.1, 0.0, 0.0, 0.0]),
    )
    frames = [_busy_frame(seed=seed, size=(640, 480)) for seed in (7, 11)]
    serial = NapaDetector(camera=camera)
    threaded = NapaDetector(camera=camera, threads=4)
    try:
        for count in (4, 2, 1, 8, 4):
            assert threaded._library.napa_set_threads(threaded._handle, count) == 0
            for frame in frames:
                expected = _results(serial, frame)
                assert len(expected) >= 5
                assert _results(threaded, frame) == expected
    finally:
        threaded.close()
        serial.close()


def test_threads_across_detectors_running_at_once() -> None:
    frames = [_busy_frame(seed=seed) for seed in range(3)]
    expected = [_results(NapaDetector(min_tag_px=16), frame) for frame in frames]

    def run(index: int) -> None:
        with NapaDetector(min_tag_px=16, threads=3) as detector:
            for _ in range(3):
                assert _results(detector, frames[index]) == expected[index]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in [pool.submit(run, index) for index in range(3)]:
            future.result()


@pytest.mark.parametrize("threads", [0, -1, 17, 2.0, True, "4"])
def test_threads_must_be_a_count_from_1_to_16(threads) -> None:
    with pytest.raises(ValueError, match="threads"):
        NapaDetector(threads=threads)


def test_threads_attribute() -> None:
    assert NapaDetector().threads == 1
    assert NapaDetector(threads=4).threads == 4


def test_narrow_tall_frame_threaded() -> None:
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


def test_listed_pair_box_assembly_matches_serial() -> None:
    # Exercise the listed 8-byte pair_box + tail packing and SIMD skip_unsized_boxes screen
    # on a dense 1080p scene with oversized clutter, multi-prong shapes, and tags across thread counts.
    height, width = 1080, 1920
    image = np.full((height, width), 240, dtype=np.uint8)
    image[10 : height - 10, 10:26] = 20
    image[10 : height - 10, width - 26 : width - 10] = 20
    for x in range(40, width - 40, 6):
        image[20 : height - 20, x : x + 2] = 25
    for y in (300, 600, 900):
        image[y : y + 4, 40 : width - 40] = 25
    for y in range(64, height - 64, 32):
        for k in range(8):
            x0 = 100 + k * 210
            image[y - 24 : y + 24, x0 : x0 + 60] = 240
            image[y - 14 : y + 6, x0 + 4 : x0 + 10] = 20
            image[y - 14 : y + 6, x0 + 24 : x0 + 30] = 20
            image[y + 2 : y + 8, x0 + 4 : x0 + 30] = 20
    placements = [
        (120, 160, 4),
        (244, 320, 5),
        (252, 520, 4),
        (380, 720, 6),
        (500, 200, 5),
        (508, 420, 4),
        (516, 640, 3),
        (632, 860, 5),
        (756, 1080, 4),
        (764, 1300, 6),
        (890, 1520, 5),
        (180, 1400, 4),
    ]
    for idx, (y, x, cell) in enumerate(placements):
        tile = tag_image(idx + 1, cell_px=cell)
        side = tile.shape[0]
        image[y - 10 : y + side + 10, x - 10 : x + side + 10] = 245
        image[y : y + side, x : x + side] = tile

    for min_tag_px in (22, 16, 8):
        with NapaDetector(min_tag_px=min_tag_px, max_detections=256, threads=1) as serial:
            expected = _results(serial, image)
        assert len(expected) >= 10
        for threads in (2, 3, 4, 8):
            with NapaDetector(min_tag_px=min_tag_px, max_detections=256, threads=threads) as threaded:
                assert _results(threaded, image) == expected


def test_changing_sizes_and_concurrent_color_frames() -> None:
    # Two concurrent detectors switching between large (>= 2 MiB, probing gray_bw/place_bw/rake_cap)
    # and small frames plus runtime thread-count changes must match serial detection exactly.
    large = _busy_frame(seed=13, size=(1920, 1080))
    medium = _busy_frame(seed=19, size=(1280, 960))
    small = medium[:360, :480].copy()
    large_bgr = np.repeat(large[:, :, None], 3, axis=2)
    frames = [large, large_bgr, small, medium, large, large_bgr, small, large]
    with NapaDetector(min_tag_px=16, max_detections=256, threads=1) as serial:
        expected = [_results(serial, frame) for frame in frames]
    assert len(expected[0]) >= 5

    def worker(seed: int) -> None:
        with NapaDetector(min_tag_px=16, max_detections=256, threads=4) as detector:
            for round_idx in range(3):
                if round_idx == 2:
                    assert detector._library.napa_set_threads(detector._handle, 3 if seed == 0 else 8) == 0
                for idx, frame in enumerate(frames):
                    assert _results(detector, frame) == expected[idx]

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(worker, s) for s in range(2)]:
            future.result()


def test_parallel_restore_corner_and_failed_before_matches_serial() -> None:
    # Exercise parallel memo_restore_fit (dark corner spurs/notches on real tags) and
    # multi-level failed_before filtering (decoy quads failing decode across pyramid levels).
    rng = np.random.default_rng(42)
    height, width = 720, 1280
    image = np.full((height, width), 235, dtype=np.uint8)
    for idx in range(12):
        tile = tag_image(idx + 5, cell_px=6 + (idx % 4))
        side = tile.shape[0]
        y = 50 + (idx // 4) * 210
        x = 60 + (idx % 4) * 280
        image[y : y + side, x : x + side] = tile
        # Add a small dark ear at one corner so initial rough_pick misses and restore_rough_corner rescues it.
        if idx % 2 == 0:
            image[y - 3 : y + 4, x - 3 : x + 4] = 15
    # Add decoy tag-sized dark frames with random invalid payloads that fit cleanly but fail decode at s=1/s=2.
    for idx in range(20):
        side = 28 + (idx % 5) * 14
        y = 140 + (idx // 5) * 145
        x = 170 + (idx % 5) * 215
        if y + side + 6 >= height or x + side + 6 >= width:
            continue
        image[y : y + side, x : x + side] = 20
        cell = max(2, side // 8)
        for r in range(1, 7):
            for c in range(1, 7):
                if rng.integers(0, 2):
                    image[y + r * cell : y + (r + 1) * cell, x + c * cell : x + (c + 1) * cell] = 230

    for min_tag_px in (22, 16, 8):
        with NapaDetector(min_tag_px=min_tag_px, max_detections=256, threads=1) as serial:
            expected = _results(serial, image)
        assert len(expected) >= 8
        for threads in (2, 3, 4, 8):
            with NapaDetector(min_tag_px=min_tag_px, max_detections=256, threads=threads) as threaded:
                assert _results(threaded, image) == expected


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_close_up_grid_touching_the_top_edge(threads: int) -> None:
    """The 8x level must not fuse-read pixels from the lent parent buffer it writes labels into."""
    image = np.full((1200, 1920), 230, np.uint8)
    image[:8, np.arange(1920) // 8 % 2 == 1] = 0
    side, gap, top = 800, 240, 16
    for tag_id, left in enumerate((40, 40 + side + gap)):
        tile = tag_image(tag_id, cell_px=100)
        margin = (tile.shape[0] - side) // 2
        tag = tile[margin : margin + side, margin : margin + side]
        image[top : top + side, left : left + side] = np.where(tag > 127, 230, 0)
        for y in (top - gap, top + side):
            for x in (left - gap, left + side):
                image[max(y, 0) : y + gap, max(x, 0) : x + gap] = 0
    with NapaDetector(threads=threads) as detector:
        assert sorted(o.tag_id for o in detector.detect(image)) == [0, 1]


def test_odd_width_tight_stride_fused_levels() -> None:
    """Odd widths 32*k-1 have lw = (w+1)/2 > w/2, exercising non-pair tail gathers under ASan."""
    for width in (63, 191, 319, 639, 1023, 1439):
        for height in (97, 273):
            ys = np.arange(height, dtype=np.int32)[:, None] // 12
            xs = np.arange(width + 5, dtype=np.int32)[None, :] // 12
            padded = np.where((xs ^ ys) & 1, 220, 20).astype(np.uint8)
            tight = np.ascontiguousarray(padded[:, :width])
            for frame in (tight, padded[:, :width]):
                for min_tag_px in (8, 15, 22):
                    with NapaDetector(min_tag_px=min_tag_px, threads=1) as serial:
                        expected = _results(serial, frame)
                    with NapaDetector(min_tag_px=min_tag_px, threads=4) as threaded:
                        assert _results(threaded, frame) == expected
