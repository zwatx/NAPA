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


@pytest.mark.parametrize(
    ("row", "tag_id", "hamming", "bounds"),
    [
        (0, 24, 0, (14.14, 10.87, 24.82, 21.55)),
        (1, 153, 1, (15.12, 16.937, 25.8, 27.616)),
        (2, 96, 1, (11.98, 12.943, 22.92, 23.882)),
    ],
)
def test_compact_axis_aligned_rim(row, tag_id, hamming, bounds) -> None:
    # Independent 40x40 crops from ICRA frames 00013 and 00014.
    tiles = cv2.imread(str(FIXTURES / "compact-axis-rims.png"), cv2.IMREAD_GRAYSCALE)
    frame = tiles[40 * row : 40 * (row + 1)]
    left, top, right, bottom = bounds
    truth = [[right, bottom], [left, bottom], [left, top], [right, top]]
    for soft in (False, True):
        hit = next(hit for hit in NapaDetector(soft_decode=soft).detect(frame) if hit.tag_id == tag_id)
        assert hit.hamming == hamming
        assert np.linalg.norm(hit.corners - truth, axis=1).max() < 0.25


def test_coarse_profiles_on_oblique_board_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "coarse-oblique.png"), cv2.IMREAD_GRAYSCALE)
    for threads in (1, 4):
        hits = NapaDetector(min_tag_px=32, threads=threads).detect(frame)
        assert (53, 0) in [(hit.tag_id, hit.hamming) for hit in hits]


@pytest.mark.parametrize("threads", [1, 4])
def test_oblique_rim_split_between_overlapping_fragments(threads) -> None:
    # Penn Tango Bottom frame 00432. The two narrow strips overlap in projection.
    frame = cv2.imread(str(FIXTURES / "oblique-fragment-pair.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(threads=threads).detect(frame)
    assert (45, 2) in [(hit.tag_id, hit.hamming) for hit in hits]


def render_clipped_print(tag_id, corners, blur, kernel, size=128):
    # Both the template and destination use pixel centres. Downsampling integrates ink coverage.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 128)
    source = np.float32([[0, 0], [128, 0], [128, 128], [0, 128]]) - 0.5
    truth = np.asarray(corners)
    transform = cv2.getPerspectiveTransform(source, np.float32(4 * (truth + 0.5) - 0.5))
    raster = cv2.warpPerspective(marker, transform, (4 * size, 4 * size), flags=cv2.INTER_NEAREST, borderValue=255)
    return cv2.GaussianBlur(cv2.resize(raster, (size, size), interpolation=cv2.INTER_AREA), (kernel, kernel), blur)


@pytest.mark.parametrize(
    ("tag_id", "corners", "blur", "kernel"),
    [
        (20, [[108.13177, 39.61885], [146.34170, 61.89076], [25.78416, 60.29807], [-12.52506, 38.02111]], 0.85494, 5),
        (228, [[68.15905, 65.79051], [105.02175, 78.14600], [21.61096, 103.78589], [-12.69704, 91.63937]], 0.76691, 5),
        (458, [[47.80233, -8.00041], [62.54094, 12.05359], [74.21763, 114.49787], [58.52037, 95.26284]], 0.66364, 5),
        (72, [[44.22250, -1.29985], [71.25716, 35.30092], [30.92854, 40.12748], [4.85492, 3.38330]], 1.20876, 5),
        (96, [[84.45098, 100.81740], [6.58196, 76.35081], [-11.52642, -9.98433], [66.42614, 16.90123]], 1.04587, 9),
        (572, [[10.62269, 9.94732], [23.97242, -0.33278], [128.36476, 9.34305], [114.07810, 18.49835]], 1.31813, 9),
        (299, [[161.80704, 104.14760], [94.53073, 80.09026], [16.27545, 18.04565], [85.23033, 41.04931]], 0.59594, 5),
    ],
)
def test_visible_print_constrains_projected_corners(tag_id, corners, blur, kernel) -> None:
    frame = render_clipped_print(tag_id, corners, blur, kernel)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == tag_id
    assert np.linalg.norm(hit.corners - corners, axis=1).max() < 0.30


def test_large_clipped_print_keeps_native_rim() -> None:
    truth = [[338.44123, 121.24013], [518.37803, 148.76874], [505.33441, 400.23255], [328.76475, 376.77625]]
    frame = render_clipped_print(97, truth, 0.30092, 9, size=512)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == 97
    assert np.linalg.norm(hit.corners - truth, axis=1).max() < 0.2


@pytest.mark.parametrize(
    ("tag_id", "corners", "blur", "kernel"),
    [
        (308, [[5.52899, 3.15838], [41.84605, 12.81642], [21.14848, 127.25362], [-12.06826, 117.49398]], 0.24173, 9),
        (467, [[122.83034, 107.78545], [113.12428, 131.68501], [-4.20053, 118.34102], [5.67750, 94.79672]], 1.96214, 9),
        (255, [[18.37927, 40.53592], [-13.36232, -2.02099], [44.34227, -0.16231], [76.52934, 43.13251]], 1.80587, 9),
        (578, [[61.43537, 100.14601], [62.94278, 36.28971], [78.97439, -31.35987], [79.38962, 30.76088]], 0.65, 5),
        (186, [[57.32888, 24.09734], [77.17576, -35.98817], [71.90856, 43.70588], [52.48574, 102.37337]], 0.65, 5),
    ],
)
def test_profile_support_at_clipped_pixel_faces(tag_id, corners, blur, kernel) -> None:
    frame = render_clipped_print(tag_id, corners, blur, kernel)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == tag_id
    assert np.linalg.norm(hit.corners - corners, axis=1).max() < 0.6
