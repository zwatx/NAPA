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
        truth = np.column_stack((truth[:, 1], frame.shape[1] - 1 - truth[:, 0]))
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
    # Board tags under ten pixels whose integrated cells measure the exact code. The shared mixtures classify only
    # cells measured below the read's mean level: applied to every cell they flipped a clear one.
    frame = cv2.imread(str(FIXTURES / f"compact-decided-{tag_id}.png"), cv2.IMREAD_GRAYSCALE)
    hits = NapaDetector(min_tag_px=8, max_hamming=0).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(tag_id, 0)]


def test_native_raster_preserves_three_disconnected_errors() -> None:
    # The print differs from ID 455 in three disconnected cells. Erasing
    # one disagreement would turn it into an admissible two-bit correction.
    frame = cv2.imread(str(FIXTURES / "compact-three-error-raster.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8, max_hamming=3).detect(frame) == []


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
    error = min(np.linalg.norm(np.roll(hit.corners, shift, axis=0) - truth, axis=1).max() for shift in range(4))
    assert error < 0.6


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


def test_gamma_refined_corners_on_resolved_clipped_tag() -> None:
    frame = cv2.imread(str(FIXTURES / "gamma-clipped-460.png"), cv2.IMREAD_GRAYSCALE)
    truth = [[130.6564, 37.6031], [123.0817, 58.6652], [96.4867, 30.3885], [102.8054, 10.8190]]
    (hit,) = NapaDetector(min_tag_px=8, camera_gamma=2.2).detect(frame)
    assert (hit.tag_id, hit.hamming) == (460, 0)
    assert np.linalg.norm(hit.corners - truth, axis=1).max() < 1.5


def test_blurred_random_payload_does_not_decode() -> None:
    # The 9 px print at the center of this crop has a random payload whose nearest code is six bits away.
    # Compact reconstruction used to turn it into a two-bit match to tag 572.
    frame = cv2.imread(str(FIXTURES / "blurred-random-payload.png"), cv2.IMREAD_GRAYSCALE)
    assert NapaDetector(min_tag_px=8).detect(frame) == []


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
