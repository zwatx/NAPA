from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector

FIXTURES = Path(__file__).with_name("fixtures")


def test_resolved_payload_on_tilted_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "tag339.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == 339


@pytest.mark.parametrize(
    ("tag_id", "truth", "limit"),
    [
        (246, [[66.5678, 89.3417], [58.2621, 57.9229], [64.0175, 8.6135], [72.7201, 39.9906]], 1.9),
        (285, [[42.8392, 62.8230], [69.9583, 58.8368], [107.6265, 71.8253], [80.5935, 76.9582]], 1.2),
    ],
)
def test_blurred_rim_intersections(tag_id, truth, limit) -> None:
    frame = cv2.imread(str(FIXTURES / f"blur-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == tag_id
    assert np.linalg.norm(hit.corners - truth, axis=1).max() < limit


def test_projected_corner_of_clipped_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "blur-558.png"), cv2.IMREAD_GRAYSCALE)
    truth = [[94.3719, 50.7798], [145.6824, 66.0992], [81.3121, 72.0437], [29.7917, 55.7817]]
    detector = NapaDetector(min_tag_px=8)
    truth = np.asarray(truth)
    for _ in range(4):
        (hit,) = detector.detect(frame)
        assert hit.tag_id == 558
        assert np.linalg.norm(hit.corners - truth, axis=1).max() < 4.5
        truth = np.column_stack((truth[:, 1], frame.shape[1] - 1 - truth[:, 0]))
        frame = np.rot90(frame)


@pytest.mark.parametrize("tag_id", [33, 40, 132])
def test_compact_print_at_one_native_pixel_per_cell(tag_id: int) -> None:
    # Lossless 32x32 crops from the first two ICRA-forward frames.
    frame = cv2.imread(str(FIXTURES / f"icra-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    assert tag_id in [hit.tag_id for hit in NapaDetector(min_tag_px=8).detect(frame)]


def test_adjacent_weak_compact_reads() -> None:
    # Lossless crop from ICRA-forward frame 0016. Both partial pixel grids share the same exposure.
    frame = cv2.imread(str(FIXTURES / "icra-11-12.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8).detect(frame)
    assert {11, 12} <= {hit.tag_id for hit in hits}


@pytest.mark.parametrize(("row", "tag_id"), list(enumerate([159, 112, 0, 44, 90, 50, 33])))
def test_refined_compact_read_preserves_payload(row: int, tag_id: int) -> None:
    # Each 32x32 tile is an independent lossless ICRA-forward crop.
    tiles = cv2.imread(str(FIXTURES / "compact-refined.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8).detect(tiles[32 * row : 32 * (row + 1)])
    assert tag_id in [hit.tag_id for hit in hits]


def test_acute_rim_crossings_on_a_small_field_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "field-oblique.png"), cv2.IMREAD_GRAYSCALE)
    truth = np.array([[38.282, 12.0336], [71.313, 16.1447], [45.0097, 22.6662], [12.4395, 18.2831]])
    errors = [
        np.linalg.norm(hit.corners - truth, axis=1).max()
        for hit in NapaDetector(min_tag_px=8).detect(frame)
        if hit.tag_id == 0
    ]
    assert min(errors) < 4.3


def test_resolved_invalid_payload_cannot_calibrate_its_own_decode() -> None:
    # The original 6x6 payload differs from the nearest family code in five cells.
    frame = cv2.imread(str(FIXTURES / "invalid-compact.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8).detect(frame) == []


def test_clipped_short_side_retains_measured_endpoint() -> None:
    frame = cv2.imread(str(FIXTURES / "clip-111.png"), cv2.IMREAD_GRAYSCALE)
    detector = NapaDetector(min_tag_px=8)
    for turns in range(4):
        (hit,) = detector.detect(np.rot90(frame, turns))
        assert (hit.tag_id, hit.hamming) == (111, 0)


def test_five_flipped_cells_on_an_unresolved_print() -> None:
    frame = cv2.imread(str(FIXTURES / "invalid-329.png"), cv2.IMREAD_GRAYSCALE)
    detector = NapaDetector(min_tag_px=8)
    for turns in range(4):
        assert detector.detect(np.rot90(frame, turns)) == []
