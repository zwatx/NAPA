from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector
from napa_vision.tags import tag_cells
from tests._helpers import lattice_81_frame, rot90_corners, worst_corner_error

FIXTURES = Path(__file__).with_name("fixtures")


def test_resolved_payload_on_tilted_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "tag339.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == 339


def test_rotated_compact_rim_preserves_payload() -> None:
    frame = cv2.imread(str(FIXTURES / "compact-449.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert (hit.tag_id, hit.hamming) == (449, 0)


@pytest.mark.parametrize("sharpening", [0.25, 0])
@pytest.mark.parametrize("side", [11, 13])
@pytest.mark.parametrize("turns", range(4))
def test_compact_integer_raster(turns: int, side: int, sharpening: float) -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 123, side)
    frame = np.pad(np.rot90(marker, turns), 8, constant_values=239)
    (hit,) = NapaDetector(min_tag_px=8, sharpening=sharpening).detect(frame)
    assert (hit.tag_id, hit.hamming) == (123, 0)
    far = 7.5 + side
    corners = np.array([[7.5, 7.5], [far, 7.5], [far, far], [7.5, far]])
    np.testing.assert_array_equal(hit.corners, np.roll(corners, turns, axis=0))


@pytest.mark.parametrize(
    ("name", "tag_id"),
    [
        ("raster-180", 180),
        ("raster-477", 477),
        ("integrated-511", 511),
        ("integrated-286", 286),
        ("calibrated-469", 469),
        ("calibrated-289", 289),
    ],
)
def test_compact_reads_without_sharpening(name: str, tag_id: int) -> None:
    # Dense-board tags of about 9-11 pixels that min 8 reads with sharpening off.
    frame = cv2.imread(str(FIXTURES / f"compact-gain0-{name}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=3, sharpening=0).detect(frame)
    assert [hit.tag_id for hit in hits] == [tag_id]


@pytest.mark.parametrize(
    ("flips", "limit", "expected"),
    [
        ((), 0, [(42, 0)]),
        ((0,), 0, []),
        ((0,), 1, [(42, 1)]),
        ((0, 1, 2), 3, [(42, 3)]),
        ((0, 15, 30), 3, []),
        ((0, 7, 14, 21, 28), 3, []),
    ],
)
def test_near_binary_raster_obeys_final_correction_rules(flips, limit, expected):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    cells = cv2.aruco.generateImageMarker(dictionary, 42, 8)
    for bit in flips:
        cells[1 + bit // 6, 1 + bit % 6] ^= 255
    marker = cv2.resize(cells, (11, 11), interpolation=cv2.INTER_NEAREST)
    marker[1, 0] = 1
    frame = np.pad(marker, 25, constant_values=239)
    hits = NapaDetector(min_tag_px=8, max_hamming=limit).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == expected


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


def assert_clipped_corners_in_each_orientation(frame, truth, tag_id, limit):
    detector = NapaDetector(min_tag_px=8)
    truth = np.asarray(truth)
    for _ in range(4):
        (hit,) = detector.detect(frame)
        assert (hit.tag_id, hit.hamming) == (tag_id, 0)
        assert np.linalg.norm(hit.corners - truth, axis=1).max() < limit
        truth = rot90_corners(truth, frame.shape[1])
        frame = np.rot90(frame)


def test_projected_corner_of_clipped_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "blur-558.png"), cv2.IMREAD_GRAYSCALE)
    truth = [[94.3719, 50.7798], [145.6824, 66.0992], [81.3121, 72.0437], [29.7917, 55.7817]]
    assert_clipped_corners_in_each_orientation(frame, truth, 558, 0.25)  # measured 0.090-0.092 px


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


def test_slender_tag_uses_border_levels_from_its_payload_grid() -> None:
    frame = cv2.imread(str(FIXTURES / "slender-rim-193.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=2).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(193, 2)]


def test_resolved_invalid_payload_cannot_calibrate_its_own_decode() -> None:
    # The original 6x6 payload differs from the nearest family code in five cells.
    frame = cv2.imread(str(FIXTURES / "invalid-compact.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8).detect(frame) == []


@pytest.mark.parametrize("max_hamming", [0, 1, 2, 3])
def test_resolved_tilted_tag_decodes_exactly_at_every_hamming_limit(max_hamming) -> None:
    # The narrow side still has enough pixels to sample the cells on the fitted quad.
    frame = cv2.imread(str(FIXTURES / "compact-resolved-tilt.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=max_hamming).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(520, 0)]


@pytest.mark.parametrize(("fixture", "tag_id"), [("coarse-border-consensus", 114), ("sheared-outline", 523)])
@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize(("dy", "dx"), [(0, 0), (1, 0), (0, 1), (1, 1)])
def test_first_fit_reads_tags_in_every_stride_two_phase(fixture, tag_id, turns, dy, dx) -> None:
    frame = cv2.imread(str(FIXTURES / f"{fixture}.png"), cv2.IMREAD_GRAYSCALE)
    # Shift the print by one native pixel without changing the image dimensions.
    shifted = np.full_like(frame, frame[0, 0])
    shifted[dy:, dx:] = frame[: frame.shape[0] - dy, : frame.shape[1] - dx]
    hits = NapaDetector().detect(np.rot90(shifted, turns))
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 0)]


@pytest.mark.parametrize("turns", range(4))
def test_first_fit_accounts_for_pixel_extent_at_frame_boundary(turns) -> None:
    # The observed corner is the edge pixel's centre, half a pixel inside the sensor boundary.
    frame = cv2.imread(str(FIXTURES / "clipped-438.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8).detect(np.rot90(frame, turns))
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(438, 0)]


def test_default_first_fit_preserves_small_tag_on_dense_print() -> None:
    frame = cv2.imread(str(FIXTURES / "compact-dense-border.png"), cv2.IMREAD_GRAYSCALE)
    hits = [hit for hit in NapaDetector().detect(frame) if np.linalg.norm(hit.corners.mean(axis=0) - [24, 10]) < 3]
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(540, 0)]


@pytest.mark.parametrize(
    ("tag_id", "minimum", "center"),
    [(148, 22, (12, 12)), (220, 22, (16, 16)), (344, 32, (16, 16))],
)
def test_coarse_first_fit_preserves_border_on_dense_print(tag_id, minimum, center) -> None:
    # Nearby prints can place more than one border crossing in a wide profile.
    frame = cv2.imread(str(FIXTURES / f"coarse-dense-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=minimum, max_hamming=3).detect(frame)
    near = [hit for hit in hits if np.linalg.norm(hit.corners.mean(axis=0) - center) < 3]
    assert [(hit.tag_id, hit.hamming) for hit in near] == [(tag_id, 0)]


@pytest.mark.parametrize(("tag_id", "hamming"), [(193, 2), (216, 1), (366, 0)])
@pytest.mark.parametrize("turns", range(4))
def test_native_border_fit_resists_neighbouring_edges(tag_id, hamming, turns) -> None:
    frame = cv2.imread(str(FIXTURES / f"dense-rim-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=16).detect(np.rot90(frame, turns))
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, hamming)]


@pytest.mark.parametrize("tag_id", [270, 278, 353, 359, 435])
def test_compact_read_can_correct_two_clearly_damaged_cells(tag_id) -> None:
    frame = cv2.imread(str(FIXTURES / f"compact-damaged-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=2).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 2)]


@pytest.mark.parametrize("max_hamming", range(4))
def test_uncertain_initial_cell_on_intact_tilted_tag(max_hamming) -> None:
    frame = cv2.imread(str(FIXTURES / "compact-intact-298.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=max_hamming).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(298, 0)]


def test_refined_grid_resolves_provisional_cell_errors() -> None:
    frame = cv2.imread(str(FIXTURES / "compact-provisional-35.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=1).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(35, 1)]


def test_filtered_raster_preserves_integer_cell_phases() -> None:
    frame = cv2.imread(str(FIXTURES / "compact-filtered-raster-482.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, soft_decode=True).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(482, 0)]


@pytest.mark.parametrize(("tag", "hamming", "sharpening"), [(340, 0, 0.25), (22, 2, 0.25), (340, 0, 0), (22, 0, 0)])
@pytest.mark.parametrize("turns", range(4))
def test_integrated_board_cells(tag: int, hamming: int, sharpening: float, turns: int) -> None:
    # Each print is an unflipped code: a read may only need fewer corrections.
    frame = cv2.imread(str(FIXTURES / f"compact-board-{tag}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, sharpening=sharpening).detect(np.ascontiguousarray(np.rot90(frame, turns)))
    found = [hit.hamming for hit in hits if hit.tag_id == tag]
    assert len(found) == 1 and found[0] <= hamming


@pytest.mark.parametrize("tag_id", [66, 399])
def test_mixture_keeps_clearly_measured_cells(tag_id: int) -> None:
    # Board tags under ten pixels whose integrated cells measure the exact code: shared mixtures classify only
    # cells measured below the read's mean level.
    frame = cv2.imread(str(FIXTURES / f"compact-decided-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=0).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 0)]


def test_native_raster_preserves_three_disconnected_errors() -> None:
    # The print differs from ID 455 in three disconnected cells. Erasing
    # one disagreement would turn it into an admissible two-bit correction.
    frame = cv2.imread(str(FIXTURES / "compact-three-error-raster.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8, max_hamming=3).detect(frame) == []
    # The candidate is reached: compared whole, it is tag 455; bit by bit its errors are too far apart to correct.
    assert [(hit.tag_id, hit.hamming) for hit in NapaDetector(min_tag_px=8, soft_decode=True).detect(frame)] == [
        (455, None)
    ]


@pytest.mark.parametrize("max_hamming", [2, 3])
def test_integrated_read_rejects_uncorroborated_clear_errors(max_hamming: int) -> None:
    # A blurred random payload seven bits from its nearest code must not pass as
    # an integrated two-bit match when its disagreements are strong and uncorroborated.
    frame = cv2.imread(str(FIXTURES / "compact-integrated-random-308.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8, max_hamming=max_hamming).detect(frame) == []


def test_provisional_sample_check_requires_connected_three_bit_budget() -> None:
    # Leaving three disconnected provisional errors must not bypass compact unmixing
    # on the refined quad and fall back to a worse centred geometry.
    frame = cv2.imread(str(FIXTURES / "compact-provisional-44.png"), cv2.IMREAD_GRAYSCALE)
    truth = np.array([[19.0595, 20.2241], [10.342, 25.942], [11.1145, 15.8876], [17.5736, 10.5001]])
    (hit,) = NapaDetector(min_tag_px=8, max_hamming=3).detect(frame)
    assert (hit.tag_id, hit.hamming) == (44, 0)
    assert worst_corner_error(hit.corners, truth) < 0.6


def test_refinement_keeps_independently_confirmed_exact_read() -> None:
    # Both fits read the intact ICRA-forward tag exactly before compact calibration.
    frame = cv2.imread(str(FIXTURES / "compact-confirmed-23.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=0).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(23, 0)]


@pytest.mark.parametrize(("fixture", "tag_id"), [("compact-axis-near", 384), ("compact-visible-rim", 172)])
def test_compact_remains_exact_with_a_side_near_the_sensor_axis(fixture, tag_id) -> None:
    frame = cv2.imread(str(FIXTURES / f"{fixture}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=0).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 0)]


def test_blurred_random_payload_does_not_decode() -> None:
    # The 9 px print at the center of this crop has a random payload six bits from its nearest code and must not decode.
    frame = cv2.imread(str(FIXTURES / "blurred-random-payload.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8).detect(frame) == []


def test_weighs_an_undersized_tag_read_only_as_an_exact_code() -> None:
    # A 10 px ICRA board tag, under min_tag_px 22: no exact code reads, but its two wrong cells read near the
    # threshold. max_hamming below 3 keeps exact codes only.
    frame = cv2.imread(str(FIXTURES / "undersized-weighed-106.png"), cv2.IMREAD_GRAYSCALE)
    assert [(hit.tag_id, hit.hamming) for hit in NapaDetector().detect(frame)] == [(106, 2)]
    assert NapaDetector(max_hamming=2).detect(frame) == []


def test_compact_calibration_does_not_erase_a_stable_wrong_cell() -> None:
    # Three cells differ from the nearest code. Two reads of the
    # extra wrong cell prevent calibration from turning this into an H2 match.
    frame = cv2.imread(str(FIXTURES / "blurred-random-three-bit.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8, max_hamming=3).detect(frame) == []


def test_small_tag_with_four_changed_cells_does_not_decode() -> None:
    frame = cv2.imread(str(FIXTURES / "blurred-four-cell-errors.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=16, max_hamming=3).detect(frame) == []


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


@pytest.mark.parametrize("regrow", [False, True])
def test_rim_majority_side_on_compact_tag(regrow: bool) -> None:
    # 48x48 crop of ICRA frame 00017 around tag 36 (12 px, 1.5 px cells). Its right
    # border straddles two pixels, so two of the six refinement profiles on that side
    # find the stronger payload edge two cells in.
    frame = cv2.imread(str(FIXTURES / "rim-majority-36.png"), cv2.IMREAD_GRAYSCALE)
    hits = [hit for hit in NapaDetector(regrow_small_tags=regrow).detect(frame) if hit.tag_id == 36]
    assert [hit.hamming for hit in hits] == [0]
    left, top, right, bottom = 18.25, 18.76, 30.05, 30.56
    truth = [[right, bottom], [left, bottom], [left, top], [right, top]]
    assert np.linalg.norm(hits[0].corners - truth, axis=1).max() < 0.25


@pytest.mark.parametrize("min_tag_px", [8, 16])
def test_rim_majority_side_kept_when_fit_keeps_rim(min_tag_px: int) -> None:
    # 48x48 crop of a dense synthetic board around tag 2 (10 px, 1.25 px cells). In the
    # first refinement pass its bottom side has five profiles on the rim and one on the
    # payload edge, and the ordinary fit keeps all six, so that fit must stand.
    frame = cv2.imread(str(FIXTURES / "rim-crossing-board-2.png"), cv2.IMREAD_GRAYSCALE)
    hits = [hit for hit in NapaDetector(min_tag_px=min_tag_px).detect(frame) if hit.tag_id == 2]
    assert [hit.hamming for hit in hits] == [0]
    truth = [[19.5, 18.83], [29.5, 18.83], [29.5, 28.83], [19.5, 28.83]]
    assert np.linalg.norm(hits[0].corners - truth, axis=1).max() < 0.25


def _threaded_digest(frame: np.ndarray, **options) -> list[tuple[int, int | None, float | None, bytes]]:
    results = []
    for threads in (1, 4):
        detector = NapaDetector(threads=threads, **options)
        try:
            hits = detector.detect(frame)
        finally:
            detector.close()
        results.append([(h.tag_id, h.hamming, h.decision_margin, h.corners.tobytes()) for h in hits])
    assert results[0] == results[1]
    return results[0]


def test_coarse_profiles_on_oblique_board_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "coarse-oblique.png"), cv2.IMREAD_GRAYSCALE)
    hits = _threaded_digest(frame, min_tag_px=32)
    assert (53, 0) in [(tag_id, hamming) for tag_id, hamming, _, _ in hits]


def test_oblique_rim_split_between_overlapping_fragments() -> None:
    # Penn Tango Bottom frame 00432. The two narrow strips overlap in projection.
    frame = cv2.imread(str(FIXTURES / "oblique-fragment-pair.png"), cv2.IMREAD_GRAYSCALE)
    hits = _threaded_digest(frame)
    assert (45, 2) in [(tag_id, hamming) for tag_id, hamming, _, _ in hits]


def render_clipped_print(tag_id, corners, blur):
    # Both the template and destination use pixel centres. Downsampling integrates ink coverage.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, 128)
    source = np.float32([[0, 0], [128, 0], [128, 128], [0, 128]]) - 0.5
    truth = np.asarray(corners)
    transform = cv2.getPerspectiveTransform(source, np.float32(4 * (truth + 0.5) - 0.5))
    raster = cv2.warpPerspective(marker, transform, (512, 512), flags=cv2.INTER_NEAREST, borderValue=255)
    return cv2.GaussianBlur(cv2.resize(raster, (128, 128), interpolation=cv2.INTER_AREA), (5, 5), blur)


def test_clipped_elongated_component_preserves_projected_tip() -> None:
    truth = [[80.01091, 25.29362], [89.27211, -18.73207], [103.50067, 62.37589], [95.00602, 108.37345]]
    frame = render_clipped_print(562, truth, 0.733199)
    assert_clipped_corners_in_each_orientation(frame, truth, 562, 0.5)


@pytest.mark.parametrize(
    ("tag_id", "corners", "blur", "limit"),
    [
        (
            20,
            [[108.13177, 39.61885], [146.34170, 61.89076], [25.78416, 60.29807], [-12.52506, 38.02111]],
            0.85494,
            0.15,  # measured 0.058 px
        ),
        (
            228,
            [[68.15905, 65.79051], [105.02175, 78.14600], [21.61096, 103.78589], [-12.69704, 91.63937]],
            0.76691,
            0.15,  # measured 0.040 px
        ),
        (
            458,
            [[47.80233, -8.00041], [62.54094, 12.05359], [74.21763, 114.49787], [58.52037, 95.26284]],
            0.66364,
            0.5,  # measured 0.237 px
        ),
        (
            407,
            [[16.98342, 77.56835], [39.27457, 7.03561], [131.76965, -43.62623], [111.92962, 27.25818]],
            0.774408,
            0.15,  # measured 0.033 px
        ),
        (
            77,
            [[32.45033, 100.62443], [49.49674, 123.67175], [-3.48815, 120.30646], [2.22749, 102.19218]],
            1.296384,
            3.175,  # measured 2.675 px
        ),
        (
            72,
            [[44.22250, -1.29985], [71.25716, 35.30092], [30.92854, 40.12748], [4.85492, 3.38330]],
            1.20876,
            0.15,  # measured 0.049 px
        ),
        (
            419,
            [[135.07415, 98.69548], [81.14057, 95.81592], [10.22121, 0.34677], [63.47955, 2.76972]],
            0.42288,
            0.15,  # measured 0.031 px
        ),
    ],
)
def test_clipped_rim_preserves_corner_accuracy(tag_id, corners, blur, limit) -> None:
    frame = render_clipped_print(tag_id, corners, blur)
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == tag_id
    assert np.linalg.norm(hit.corners - corners, axis=1).max() <= limit


@pytest.mark.parametrize("side", [217, 218, 219])
def test_large_clipped_print_uses_resolved_outer_edges(side) -> None:
    # The interior cells round to unequal pixel widths. The visible outer edges remain straight.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 37, 8)
    frame = np.full((320, 320), 235, np.uint8)
    frame[48 : 48 + side, : side - 3] = cv2.resize(marker, (side, side), interpolation=cv2.INTER_NEAREST_EXACT)[:, 3:]
    truth = np.array([[-3.5, 47.5], [side - 3.5, 47.5], [side - 3.5, side + 47.5], [-3.5, side + 47.5]])
    (hit,) = NapaDetector(min_tag_px=8).detect(frame)
    assert hit.tag_id == 37
    assert np.linalg.norm(hit.corners - truth, axis=1).max() < 0.5


@pytest.mark.parametrize(
    ("fixture", "tag_id", "limit", "hamming"),
    [
        ("stride-two-split-rim.png", 61, None, 2),
        ("stride-two-attached-ink.png", 242, 0, 0),
        ("stride-two-isolated-pixel.png", 239, 0, 0),
        ("stride-two-stable-angle.png", 93, 0, 0),
    ],
)
def test_stride_two_contour_selection(fixture, tag_id, limit, hamming) -> None:
    frame = cv2.imread(str(FIXTURES / fixture), cv2.IMREAD_GRAYSCALE)
    hits = _threaded_digest(frame, max_hamming=limit)
    assert (tag_id, hamming) in [(tid, h) for tid, h, _, _ in hits]


@pytest.mark.parametrize(("tag_id", "limit", "bits"), [(516, 0, 0), (516, 1, 0), (32, 1, 1)])
def test_offset_border_applies_hamming_limit_after_repair(tag_id, limit, bits) -> None:
    frame = cv2.imread(str(FIXTURES / f"offset-border-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(max_hamming=limit).detect(frame)
    assert (tag_id, bits) in [(hit.tag_id, hit.hamming) for hit in hits]
    if bits:
        assert tag_id not in [hit.tag_id for hit in NapaDetector(max_hamming=0).detect(frame)]


def test_ordinary_rough_read_may_resolve_to_another_id() -> None:
    # Generated board 9401479 (no ID 326 on it): one corner of a 15-pixel tag's first fit is 4.5 px off, and that
    # quad reads ID 326 at four bits, within the H2 limit plus slack. Refinement reads ID 540 exactly; only
    # provisional reads must keep their ID.
    frame = cv2.imread(str(FIXTURES / "rough-id-switch-540.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=22, max_hamming=2, max_detections=4096).detect(frame)
    assert (540, 0) in [(hit.tag_id, hit.hamming) for hit in hits]
    assert 326 not in [hit.tag_id for hit in hits]


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_internally_exact_candidate_retains_rough_read(limit) -> None:
    # The 40-pixel crop needs the larger frame's sampling stride.
    crop = cv2.imread(str(FIXTURES / "gopro-rough-8.png"), cv2.IMREAD_GRAYSCALE)
    frame = np.pad(crop, 172, constant_values=240)
    hits = NapaDetector(max_hamming=limit).detect(frame)
    assert (8, 0) in [(hit.tag_id, hit.hamming) for hit in hits]


@pytest.mark.parametrize("limit", [0, 1])
def test_closed_border_rough_read_at_strict_limits(limit) -> None:
    # A 13-pixel board tag at the frame edge (generated board 9401561) whose first fit is 1.3 px short: its closed
    # border earns the family's rough allowance, and the refined read is exact.
    frame = cv2.imread(str(FIXTURES / "closed-rough-449.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=22, max_hamming=limit, max_detections=4096).detect(frame)
    assert (449, 0) in [(hit.tag_id, hit.hamming) for hit in hits]


@pytest.mark.parametrize(
    ("fixture", "pad", "limit", "tag_id", "bits"),
    [("basler-rough-14.png", 32, 1, 14, 1), ("locus-split-4.png", 0, 0, 4, 0)],
)
def test_strict_rough_read_preserves_supported_rims(fixture, pad, limit, tag_id, bits) -> None:
    # An isolated bright edge sample still supports the Basler outline. The
    # contiguous gap on Locus leaves the independently fitted split piece eligible.
    crop = cv2.imread(str(FIXTURES / fixture), cv2.IMREAD_GRAYSCALE)
    frame = np.pad(crop, pad, constant_values=160)
    hits = NapaDetector(max_hamming=limit).detect(frame)
    assert (tag_id, bits) in [(hit.tag_id, hit.hamming) for hit in hits]


@pytest.mark.parametrize(("row", "tag_id", "hamming"), [(0, 46, 1), (1, 46, 2), (2, 46, 1), (3, 15, 0)])
def test_compact_payload_on_tilted_field_rims(row, tag_id, hamming) -> None:
    # Independent 24x24 crops from GoPro frames 402, 826, 1192 and RF-test frame 239.
    tiles = cv2.imread(str(FIXTURES / "compact-mixed-rims.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = NapaDetector(min_tag_px=8).detect(tiles[row * 24 : (row + 1) * 24])
    assert (hit.tag_id, hit.hamming) == (tag_id, hamming)


def test_touching_strip_keeps_its_split_tags() -> None:
    # A connected row from raw ICRA 00066 qualifies as one elongated candidate.
    frame = cv2.imread(str(FIXTURES / "touching-strip.png"), cv2.IMREAD_GRAYSCALE)
    hits = _threaded_digest(frame, min_tag_px=8)
    assert {0, 4, 6, 7, 8, 12, 14, 15, 16, 17, 18, 20, 21, 24, 29, 36} <= {tid for tid, _, _, _ in hits}


@pytest.mark.parametrize(
    ("name", "tag_id", "hamming"),
    [("slender-field-45", 45, 0), ("oblique-field-209", 209, 1), ("clipped-field-72", 72, 0)],
)
def test_field_payload_on_resolved_geometry(name: str, tag_id: int, hamming: int) -> None:
    frame = cv2.imread(str(FIXTURES / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8).detect(frame)
    assert (tag_id, hamming) in [(hit.tag_id, hit.hamming) for hit in hits]


@pytest.mark.parametrize(
    ("source", "tag_id", "hamming", "truth", "limit"),
    [
        ("tilted", 523, 1, [[15.3594, 7.2994], [16.8020, 16.9476], [6.0918, 15.3603], [6.8021, 6.7555]], 0.721),
        ("tilted", 216, 0, [[14.6490, 6.6950], [15.0367, 18.6562], [8.4070, 25.7404], [6.3745, 14.2514]], 0.739),
        ("tilted", 246, 0, [[15.4190, 6.3943], [22.8176, 12.8196], [14.1710, 13.7723], [6.4645, 7.0991]], 0.790),
        ("icra", 43, 1, [[18.99, 18.98], [8.79, 18.98], [8.79, 8.79], [18.99, 8.79]], 0.6),
        ("icra", 134, 1, [[81.44, 59.994], [71.01, 59.994], [71.01, 49.562], [81.44, 49.562]], 0.5),
        # Labelled camera crops whose ordinary fits already close to a parallelogram.
        ("locus", 11, 0, [[40.69021, 25.5047], [28.38921, 34.65034], [12.09871, 22.12113], [24.42248, 12.84734]], 0.5),
        ("vk", 279, 0, [[13.7737, 12.9981], [25.5962, 14.8025], [23.9946, 26.3984], [12.1221, 24.598]], 0.1),
    ],
)
def test_compact_rim_corner_accuracy(source, tag_id, hamming, truth, limit) -> None:
    frame = cv2.imread(str(FIXTURES / f"{source}-rim-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = [hit for hit in NapaDetector(min_tag_px=8).detect(frame) if hit.tag_id == tag_id]
    assert hit.hamming == hamming
    assert np.linalg.norm(hit.corners - truth, axis=1).max() < limit
    (with_soft,) = [hit for hit in NapaDetector(min_tag_px=8, soft_decode=True).detect(frame) if hit.tag_id == tag_id]
    assert with_soft.hamming == hamming
    np.testing.assert_array_equal(with_soft.corners, hit.corners)


def test_mixture_read_survives_failed_refinement() -> None:
    # Lossless 32x32 crop from ICRA-forward frame 0000 (8.2 px tag): the final read's independent cell samples
    # cannot resolve 1 px cells, so only the exact shared-mixture read of the first fit reads it.
    frame = cv2.imread(str(FIXTURES / "icra-keep-11.png"), cv2.IMREAD_GRAYSCALE)
    assert [(hit.tag_id, hit.hamming) for hit in NapaDetector(min_tag_px=8).detect(frame)] == [(11, 0)]


def test_board_lattice_reads_merged_grid_tags() -> None:
    # Lossless crop of an ICRA AprilGrid (frame 0066, 11.5 px tags). The corner squares join the tags into one
    # blob; the tags that read predict their neighbours one board pitch away.
    frame = cv2.imread(str(FIXTURES / "icra-grid-66.png"), cv2.IMREAD_GRAYSCALE)
    board = {first + k for first in (81, 104, 127, 150) for k in range(7)}
    ids = [hit.tag_id for hit in NapaDetector(min_tag_px=8).detect(frame)]
    assert len(ids) == len(set(ids)) >= 27
    assert set(ids) <= board
    # The shadow pass after it must see the lattice's reads as found, not read them again.
    shadows = [hit.tag_id for hit in NapaDetector(min_tag_px=8, recover_shadows=True).detect(frame)]
    assert len(shadows) == len(set(shadows)) and set(ids) <= set(shadows)


def test_soft_read_moves_kept_early_corners() -> None:
    # Lossless 32x32 crop from ICRA-forward frame 0007 (tag 97, about 8 px). Refinement fails, so the ordinary pass
    # keeps the first fit's unrefined read; with soft_decode the soft pass's aligned read of the same tag lends it its
    # corners, and the ordinary read keeps everything else.
    frame = cv2.imread(str(FIXTURES / "icra-soft-97.png"), cv2.IMREAD_GRAYSCALE)
    (plain,) = NapaDetector(min_tag_px=8).detect(frame)
    (soft,) = NapaDetector(min_tag_px=8, soft_decode=True).detect(frame)
    assert (plain.tag_id, plain.soft_decoded) == (97, False)
    assert (soft.tag_id, soft.hamming, soft.decision_margin, soft.soft_decoded) == (
        97,
        plain.hamming,
        plain.decision_margin,
        False,
    )
    # The labelled centre, in the crop's pixel-centre coordinates.
    assert np.linalg.norm(plain.corners.mean(axis=0) - (16.19, 16.226)) > 0.1
    assert np.linalg.norm(soft.corners.mean(axis=0) - (16.19, 16.226)) < 0.05


def test_soft_read_moves_lattice_corners() -> None:
    # Lossless 64x64 crop from ICRA-forward frame 0009 (tag 56, about 10 px). The board lattice reads tag 56 from its
    # neighbours with poorly fitted corners; with soft_decode the soft pass's aligned read of the same tag lends it its
    # corners, and the lattice read keeps everything else.
    frame = cv2.imread(str(FIXTURES / "icra-lattice-soft-56.png"), cv2.IMREAD_GRAYSCALE)
    (plain,) = [hit for hit in NapaDetector(min_tag_px=8).detect(frame) if hit.tag_id == 56]
    soft = [hit for hit in NapaDetector(min_tag_px=8, soft_decode=True).detect(frame) if hit.tag_id == 56]
    assert not plain.soft_decoded
    assert [(hit.hamming, hit.decision_margin, hit.soft_decoded) for hit in soft] == [
        (plain.hamming, plain.decision_margin, False)
    ]
    # The labelled corners, in the crop's pixel-centre coordinates and NAPA's corner order.
    labelled = np.array([[36.63, 36.87], [26.88, 36.87], [26.88, 27.113], [36.63, 27.113]])
    assert np.linalg.norm(plain.corners - labelled, axis=1).max() > 0.4
    assert np.linalg.norm(soft[0].corners - labelled, axis=1).max() < 0.25


def test_board_lattice_keeps_a_weighed_read_of_the_predicted_tag() -> None:
    # Lossless 64x64 crop from ICRA-forward frame 0003 (8.6 px tags). At tag 108's lattice site the first fit reads
    # it with at most one corrected bit, the plain final reads fail, and the weighed ladder reads the same ID with 3.
    frame = cv2.imread(str(FIXTURES / "icra-lattice-108.png"), cv2.IMREAD_GRAYSCALE)
    (hit,) = [hit for hit in NapaDetector(min_tag_px=8).detect(frame) if hit.tag_id == 108]
    assert hit.hamming == 3
    # The labelled centre, in the crop's pixel-centre coordinates.
    assert np.linalg.norm(hit.corners.mean(axis=0) - (32.275, 32.199)) < 0.1


def test_board_lattice_never_reads_a_decoy_site() -> None:
    # A 7x5 board of 12 px tags at a pitch of 1.5 sides; every third site carries a random payload inside an intact
    # border. The lattice visits every decoy site from its read neighbours and must read none of them.
    rng = np.random.default_rng(5)
    up, cell, pitch = 8, 12, 18 * 8
    canvas = np.full((6 * pitch, 8 * pitch), 230.0)
    anchors = {}
    for row in range(5):
        for col in range(7):
            tag_id = 7 * row + col + 300
            cells = tag_cells(tag_id, quiet_zone_cells=0)
            if (row + 2 * col) % 3 == 0:
                cells[1:7, 1:7] = rng.integers(0, 2, (6, 6)).astype(bool)
            else:
                anchors[tag_id] = (pitch * (col + 1), pitch * (row + 1))
            art = np.kron(np.where(cells, 230.0, 30.0), np.ones((cell, cell)))
            y, x = pitch * (row + 1) - 4 * cell, pitch * (col + 1) - 4 * cell
            canvas[y : y + 8 * cell, x : x + 8 * cell] = art
    frame = cv2.resize(canvas, None, fx=1 / up, fy=1 / up, interpolation=cv2.INTER_AREA)
    frame = np.clip(np.rint(cv2.GaussianBlur(frame, (0, 0), 0.4)), 0, 255).astype(np.uint8)
    hits = NapaDetector(min_tag_px=8).detect(frame)
    assert len(hits) >= 18
    for hit in hits:
        assert hit.tag_id in anchors
        centre = (np.asarray(anchors[hit.tag_id]) - up / 2) / up
        assert np.linalg.norm(hit.corners.mean(axis=0) - centre) < 1


def test_split_touching_recovers_pair_without_lattice() -> None:
    # A 1x2 rotated AprilGrid strip: at most two tags exist, so lattice recovery (which needs >= 3 tags) cannot
    # run, proving split_touching=True separates corner-touching quads on its own.
    cell = 10
    pitch = 10 * cell
    board = np.full((pitch + 2 * cell, 2 * pitch + 2 * cell), 255, np.uint8)
    for row in range(2):
        for col in range(3):
            board[row * pitch : row * pitch + 2 * cell, col * pitch : col * pitch + 2 * cell] = 0
    for col, tag_id in enumerate((10, 11)):
        cells = tag_cells(tag_id, quiet_zone_cells=0)
        art = np.kron(np.where(cells, 255, 0).astype(np.uint8), np.ones((cell, cell), dtype=np.uint8))
        board[2 * cell : 2 * cell + 8 * cell, 2 * cell + col * pitch : 2 * cell + col * pitch + 8 * cell] = art
    margin = np.pad(board, 4 * cell, constant_values=255)
    angle = np.deg2rad(12.0)
    scale = 48.0 / (8 * cell)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    centre = np.array(margin.shape[::-1]) / 2
    dst = np.array([320.0, 240.0])
    mat = np.hstack([rot, (dst - rot @ centre)[:, None]])
    frame = cv2.warpAffine(margin, mat, (640, 480), flags=cv2.INTER_AREA, borderValue=255)
    no_split = {h.tag_id for h in NapaDetector(min_tag_px=22, split_touching=False).detect(frame)}
    with_split = {h.tag_id for h in NapaDetector(min_tag_px=22, split_touching=True).detect(frame)}
    assert len(no_split) < len(with_split)
    assert with_split == {10, 11}


def test_board_lattice_recovers_default_sized_board_and_rejects_decoys() -> None:
    # A 5x5 board of 40 px tags at a pitch of 1.5 sides at default min_tag_px=22:
    # two interior tags are bridged by a wide dark bar (not a narrow corner neck, so neck splitting alone leaves
    # them merged), and every third site carries a random payload inside an intact border.
    # Generalized board-lattice recovery under split_touching=True must find both bridged tags and zero decoys.
    rng = np.random.default_rng(11)
    side, pitch = 40, 60
    canvas = np.full((6 * pitch, 6 * pitch), 230, dtype=np.uint8)
    anchors = {}
    bridged = {(2, 2), (3, 2)}
    for row in range(5):
        for col in range(5):
            tag_id = 5 * row + col + 200
            cells = tag_cells(tag_id, quiet_zone_cells=0)
            is_decoy = (row + 2 * col) % 3 == 0 and (row, col) not in bridged
            if is_decoy:
                cells[1:7, 1:7] = rng.integers(0, 2, (6, 6)).astype(bool)
            else:
                anchors[tag_id] = (pitch * (col + 1), pitch * (row + 1))
            art = np.kron(np.where(cells, 230, 30), np.ones((side // 8, side // 8), dtype=np.uint8))
            y, x = pitch * (row + 1) - side // 2, pitch * (col + 1) - side // 2
            canvas[y : y + side, x : x + side] = art
    # Wide dark bridge across the quiet zone between the two interior tags.
    y0 = pitch * 3 - side // 2
    x0 = pitch * 3 - side // 2
    canvas[y0 + side : y0 + pitch, x0 + side // 2 - 4 : x0 + side // 2 + 4] = 30
    frame = np.clip(np.rint(cv2.GaussianBlur(canvas.astype(np.float64), (0, 0), 0.5)), 0, 255).astype(np.uint8)
    no_split = {h.tag_id for h in NapaDetector(min_tag_px=22, split_touching=False).detect(frame)}
    auto_hits = NapaDetector(min_tag_px=22).detect(frame)
    forced_hits = NapaDetector(min_tag_px=22, split_touching=True).detect(frame)
    assert {212, 217} - no_split == {212, 217}
    for hits in (auto_hits, forced_hits):
        ids = {h.tag_id for h in hits}
        assert {212, 217} <= ids
        assert ids <= set(anchors)
        for hit in hits:
            centre = np.asarray(anchors[hit.tag_id]) - 0.5
            assert np.linalg.norm(hit.corners.mean(axis=0) - centre) < 1.0
    mt_hits = NapaDetector(min_tag_px=22, threads=4).detect(frame)
    assert [(h.tag_id, h.hamming, h.decision_margin, h.corners.tolist()) for h in mt_hits] == [
        (h.tag_id, h.hamming, h.decision_margin, h.corners.tolist()) for h in auto_hits
    ]


def test_board_lattice_skips_edge_clipped_default_sized_tag() -> None:
    # A 4x4 board of 40 px tags where the top row's corners sit slightly outside the frame:
    # generalized board-lattice recovery must not emit tags whose fitted corners fall outside the image.
    side, pitch = 40, 60
    canvas = np.full((5 * pitch, 5 * pitch), 230, dtype=np.uint8)
    for row in range(4):
        for col in range(4):
            tag_id = 4 * row + col + 250
            cells = tag_cells(tag_id, quiet_zone_cells=0)
            art = np.kron(np.where(cells, 230, 30), np.ones((side // 8, side // 8), dtype=np.uint8))
            y, x = pitch * (row + 1) - side // 2, pitch * (col + 1) - side // 2
            canvas[y : y + side, x : x + side] = art
    # Crop the top of the frame 4 px inside the top row's black border.
    crop_y = pitch - side // 2 + 4
    frame = np.clip(np.rint(cv2.GaussianBlur(canvas[crop_y:, :].astype(np.float64), (0, 0), 0.4)), 0, 255).astype(
        np.uint8
    )
    hits = NapaDetector(min_tag_px=22, split_touching=True).detect(frame)
    # The three unclipped rows (12 tags, IDs 254..265) must still be found so the frame-bound check isn't vacuous.
    assert set(range(254, 266)) <= {h.tag_id for h in hits}
    h, w = frame.shape
    for hit in hits:
        assert np.all(hit.corners[:, 0] >= 0) and np.all(hit.corners[:, 0] <= w - 1)
        assert np.all(hit.corners[:, 1] >= 0) and np.all(hit.corners[:, 1] <= h - 1)


def test_lattice_recover_runs_with_large_max_out() -> None:
    frame = lattice_81_frame()
    with NapaDetector(min_tag_px=16, split_touching=False, max_detections=128) as no_lattice:
        assert {t.tag_id for t in no_lattice.detect(frame)} == set(range(80))
    with NapaDetector(min_tag_px=12, split_touching=False, max_detections=500_000) as detector:
        found = detector.detect(frame)
        assert {t.tag_id for t in found} == set(range(81))
