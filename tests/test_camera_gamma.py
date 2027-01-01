import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector, estimate_camera_gamma
from tests._helpers import DICTIONARY, encode_gamma, long_streak_tag, scene, streaked_scene, worst_corner_error
from tests.test_napa_detector import _aprilgrid


def _blurred(rng: np.random.Generator, gamma: float) -> np.ndarray:
    image, _ = scene(42, int(rng.choice((40, 56, 72, 96, 128))), angle_deg=float(rng.uniform(5, 40)))
    return encode_gamma(
        cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), float(rng.choice((0.6, 0.9, 1.3)))), gamma
    )


def _ordered_corner_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Worst corner error with the corners in order: unlike worst_corner_error, a turned read fails."""
    return float(np.linalg.norm(actual - expected, axis=1).max())


def _detect(image: np.ndarray, min_tag_px: int = 16, **options):
    detector = NapaDetector(min_tag_px=min_tag_px, **options)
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
    image, _ = streaked_scene(80, 20, 0.9, 25, 2.2)
    plain, other = _detect(image), _detect(image, camera_gamma=gamma)
    assert [o.tag_id for o in other] == [o.tag_id for o in plain] == [42]
    np.testing.assert_array_equal(other[0].corners, plain[0].corners)


@pytest.mark.parametrize(
    "side,direction,streak,angle,strict",
    [
        (64, 20, 0.9, 25, False),
        (80, 20, 0.9, 25, False),
        (80, 60, 0.7, 10, False),
        (30, 20, 0.9, 25, False),
        (80, 45, 0.8, 25, True),
    ],
)
def test_matching_gamma_removes_motion_blur_error(
    side: int, direction: float, streak: float, angle: float, strict: bool
) -> None:
    # Motion blur on a gamma-encoded camera shifts corners along the streak; in linear light the fit lands on the edge.
    # Where not strict, the default per-tag gamma estimate already reaches < 0.15 px.
    image, expected = streaked_scene(side, direction, streak, angle, 2.2)
    plain, linear = _detect(image), _detect(image, camera_gamma=2.2)
    assert [o.tag_id for o in plain] == [42]
    assert [o.tag_id for o in linear] == [42]
    before, after = worst_corner_error(plain[0].corners, expected), worst_corner_error(linear[0].corners, expected)
    assert after < 0.15
    if strict:
        assert after < before / 3
    else:
        assert before < 0.15
        assert after <= before + 0.02


@pytest.mark.parametrize(
    "side,direction,streak,angle,gamma,limit",
    [(200, 138, 0.44, 3, 2.2, 0.05), (160, 45, 0.45, 0, 2.2, 0.05), (232, 0, 0.6, 45, 1.8, 0.12)],
)
def test_even_motion_blur_keeps_its_fit(
    side: int, direction: float, streak: float, angle: float, gamma: float, limit: float
) -> None:
    # All four sides are equally wide and the border measurement already undid the shrink. Measuring such tags below
    # the ordinary edge floor and refitting them on a per-tag gamma estimate moved them by 0.3 to 1.0 px.
    image, expected = streaked_scene(side, direction, streak, angle, gamma)
    plain = _detect(image)
    assert [o.tag_id for o in plain] == [42]
    assert worst_corner_error(plain[0].corners, expected) < limit


@pytest.mark.parametrize(
    ("blur", "limit"),
    [(0.15, 0.15), (0.18, 0.35), (0.21, 0.2), (0.23, 0.05), (0.25, 0.1), (0.27, 0.35), (0.30, 0.2), (0.36, 0.7)],
)
def test_defocused_tag_keeps_the_better_of_two_corrections(blur: float, limit: float) -> None:
    # One tag at rising defocus (in cells). The per-tag gamma estimate is good at 0.23 and from 0.30 up, where the
    # ordinary size correction is 0.1 to 1.5 px off. It runs low at 0.21, 0.25 and 0.27 and would shrink the tag by
    # 0.35 to 0.77 px. Each limit only holds for the better one.
    image, expected = scene(289, 136, angle_deg=26, size=(245, 243))
    light = cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), blur * 136 / 8)
    [tag] = _detect(encode_gamma(light, 2.2))
    assert tag.tag_id == 289
    assert worst_corner_error(tag.corners, expected) < limit


@pytest.mark.parametrize("side", [37, 58])
def test_small_defocused_tag_keeps_its_fit(side: int) -> None:
    # A small evenly blurred tag says little about its tone curve: keeping that refit moved these 0.2 px.
    image, expected = scene(42, side, size=(160, 160))
    light = cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), 0.26 * side / 8)
    [tag] = _detect(encode_gamma(light, 2.2))
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.05


@pytest.mark.parametrize("side,direction,streak,angle,limit", [(192, 80, 0.43, 0, 0.15), (216, 105, 0.48, 45, 0.3)])
def test_linearized_refit_without_level_model_is_discarded(
    side: int, direction: float, streak: float, angle: float, limit: float
) -> None:
    # A refit in the linearized crop finds no level model, on the retry for the first tag and on the first pass for the
    # second. Accepting it anyway moved these by 0.5 to 1.0 px.
    image, expected = streaked_scene(side, direction, streak, angle, 1.8)
    plain = _detect(image)
    assert [o.tag_id for o in plain] == [42]
    assert worst_corner_error(plain[0].corners, expected) < limit


@pytest.mark.parametrize(
    ("side", "angle", "covered", "along", "radius", "direction", "streak", "gamma", "limit"),
    [
        (70, 79, 0, 0.2, 8, 20, 8.75, 2.2, 2.0),
        (162, 89, 1, 0.55, 17, 43, 25.4, 1.0, 0.5),
        (147, 76, 1, 0.38, 21, 175, 24.0, 1.0, 0.5),
    ],
    ids=["linear-light", "wider-window", "wider-window-flat"],
)
def test_refit_is_dropped_when_a_covered_side_pulls_it(
    side: int,
    angle: float,
    covered: int,
    along: float,
    radius: int,
    direction: float,
    streak: float,
    gamma: float,
    limit: float,
) -> None:
    # A dark disc over one side of a streaked tag pulls the refit, in linear light or through the wider window, which
    # would move a corner by 2.5 to 5 px.
    image, expected = scene(42, side, angle_deg=angle, size=(2 * side + 60, 2 * side + 60))
    x, y = expected[covered] + along * (expected[(covered + 1) % 4] - expected[covered])
    cv2.circle(image, (round(x), round(y)), radius, 0, -1)
    kernel = np.zeros((81, 81), np.float32)
    dx, dy = 0.5 * streak * np.cos(np.deg2rad(direction)), 0.5 * streak * np.sin(np.deg2rad(direction))
    cv2.line(kernel, (round(40 - dx), round(40 - dy)), (round(40 + dx), round(40 + dy)), 1.0)
    light = cv2.filter2D(image.astype(np.float32) / 255, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    [tag] = NapaDetector().detect(encode_gamma(cv2.GaussianBlur(light, (0, 0), 0.7), gamma))
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < limit


@pytest.mark.parametrize("align", [False, True])
def test_linear_light_refit_never_adds_a_wrong_bit(align: bool) -> None:
    # One grey payload cell reads wrong at the first corners and at the linear-light ones. The size correction clears it
    # for the ordinary read.
    marker = cv2.aruco.generateImageMarker(DICTIONARY, 293, 8)
    marker[2, 3] = 97
    marker = cv2.resize(marker, (83, 83), interpolation=cv2.INTER_NEAREST)
    turn = cv2.getRotationMatrix2D((41.5, 41.5), 6, 1)
    turn[:, 2] += 96 - 41.5
    light = cv2.warpAffine(marker, turn, (192, 192), borderValue=255).astype(np.float32) / 255
    light = cv2.blur(cv2.GaussianBlur(light, (0, 0), 0.6), (13, 1))
    [tag] = NapaDetector(align_corners=align).detect(encode_gamma(light, 2.5, 0.04, 1.1))
    assert (tag.tag_id, tag.hamming) == (293, 0)


@pytest.mark.parametrize(
    ("tag_id", "corners", "streak", "gamma", "span", "cell", "grey"),
    [
        (207, [[189, 49], [192, 209], [56, 192], [38, 43]], 18, 1.8, 0.8, (2, 5), 80),
        (370, [[73, 38], [231, 98], [176, 226], [44, 157]], 25, 2.2, 0.96, (4, 2), 110),
    ],
)
def test_wider_refit_never_adds_a_wrong_bit(
    tag_id: int, corners: list, streak: int, gamma: float, span: float, cell: tuple, grey: int
) -> None:
    # The wider fit reads these exactly, as the ordinary one does, but its own corner corrections turn the grey cell.
    marker = np.full((10, 10), 255, np.uint8)
    marker[1:9, 1:9] = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 8)
    marker[cell[0] + 1, cell[1] + 1] = grey
    marker = cv2.resize(marker, (100, 100), interpolation=cv2.INTER_NEAREST)
    square = np.array([[9.5, 9.5], [89.5, 9.5], [89.5, 89.5], [9.5, 89.5]], np.float32)
    warp = cv2.getPerspectiveTransform(square, np.array(corners, np.float32))
    light = cv2.warpPerspective(marker, warp, (256, 256), borderValue=255).astype(np.float32) / 255
    light = cv2.blur(cv2.GaussianBlur(light, (0, 0), 0.6), (streak, 1))
    [tag] = NapaDetector().detect(encode_gamma(light, gamma, 0.04, span))
    assert (tag.tag_id, tag.hamming) == (tag_id, 0)


def test_lens_bowed_blurred_tag_is_not_linearized() -> None:
    # Radial distortion that keeps the corners in place bows the sides, and straight sides do not fit them: without the
    # curve guard this read 2.9 px off instead of 0.8.
    image, expected = scene(42, 136, size=(288, 288))
    y, x = np.indices(image.shape, np.float32) - 144
    scale = 1 + 0.075 * ((x * x + y * y) / (136 * 136 / 2) - 1)
    bowed = cv2.remap(image, 144 + x * scale, 144 + y * scale, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = cv2.blur(cv2.GaussianBlur(bowed.astype(np.float32) / 255, (0, 0), 0.5), (19, 1))
    plain = _detect(encode_gamma(light, 1.8))
    assert [o.tag_id for o in plain] == [42]
    assert worst_corner_error(plain[0].corners, expected) < 0.9


def test_wider_fit_is_not_replaced_by_a_linear_light_fit_of_the_narrow_one() -> None:
    # Re-fitting the narrow read in linear light as well would put this one 1.05 px off.
    image, expected = long_streak_tag("tag36h11", 42, 233, 11, 15, 0.653)
    [hit] = _detect(image, min_tag_px=22)
    assert _ordered_corner_error(hit.corners, expected) < 0.3  # measured 0.03 px


def test_bowed_streaked_tag_keeps_the_narrow_fit() -> None:
    # The wider fit for long streaks follows the straight sides off a bowed tag: 4.3 px off instead of 0.9.
    image, expected = scene(42, 160, angle_deg=15, size=(360, 360))
    y, x = np.indices(image.shape, np.float32) - 180
    scale = 1 + 0.08 * ((x * x + y * y) / (160 * 160 / 2) - 1)
    bowed = cv2.remap(image, 180 + x * scale, 180 + y * scale, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = cv2.blur(cv2.GaussianBlur(bowed.astype(np.float32) / 255, (0, 0), 0.5), (1, 15))
    [tag] = NapaDetector().detect(encode_gamma(light, 1.0))
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 2.0


def test_streaked_tag_with_a_wrong_bit_keeps_the_narrow_fit() -> None:
    # The wider fit puts this one 0.8 px off.
    image, expected = long_streak_tag("tag36h11", 303, 124, 26, 28, 0.94, ((2, 3),))
    [tag] = NapaDetector().detect(image)
    assert (tag.tag_id, tag.hamming) == (303, 1)
    assert worst_corner_error(tag.corners, expected) < 0.3


@pytest.mark.parametrize(("case", "cut"), [((427, 115, 50, 136, 1.33), 67), ((7, 119, 45, 151, 0.72), 66)])
def test_streaked_tag_with_a_corner_past_the_frame_is_refitted_in_linear_light(case: tuple, cut: int) -> None:
    # One corner lies 3.0 or 1.2 px outside the frame. Left at their ordinary corners these read 3.8 and 1.9 px off.
    image, expected = long_streak_tag("tag36h11", *case)
    [tag] = _detect(np.ascontiguousarray(image[:, cut:]))
    assert tag.tag_id == case[0]
    assert worst_corner_error(tag.corners, expected - [cut, 0]) < 1.0  # measured 0.30 and 0.09 px


def test_slightly_bowed_overexposed_streak_is_refitted_in_linear_light() -> None:
    # Two sides bow by 0.4 px, so the ordinary corners come from the curved side fit. They read 3.9 px off.
    image, expected = scene(42, 127, angle_deg=41, size=(314, 314))
    y, x = np.indices(image.shape, np.float32) - np.float32(156.5)
    cos, sin = np.cos(np.deg2rad(41)), np.sin(np.deg2rad(41))
    shift = -0.39 * ((2 * (x * cos + y * sin) / 127) ** 2 - 1)  # 0 at the corners
    map_x, map_y = (156.5 + x - sin * shift).astype(np.float32), (156.5 + y + cos * shift).astype(np.float32)
    bowed = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = cv2.blur(cv2.GaussianBlur(bowed.astype(np.float32) / 255, (0, 0), 0.5), (15, 1))
    [tag] = NapaDetector().detect(encode_gamma(light, 2.4, black=0.02, span=1.13))
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 2.5  # measured 1.59 px


@pytest.mark.parametrize("case", [(78, 12, 0.34, 89, 2.4), (75, 79, 0.35, 89, 2.4), (80, 75, 0.36, 11, 2.4)])
def test_short_streak_on_a_small_tag_is_refitted_in_linear_light(case: tuple) -> None:
    # The widest side's edge is only 3 to 6.5 px wide. Left at their ordinary corners these read 0.24 to 0.29 px off.
    image, expected = streaked_scene(*case)
    [tag] = NapaDetector().detect(image)
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.15  # measured 0.03 to 0.07 px


@pytest.mark.parametrize(("case", "cut"), [((130, 154, 53, 83, 1.02), 79), ((199, 44, 61, 170, 1.2), 44)])
def test_streaked_tag_past_the_frame_is_refitted_at_a_small_tag_size(case: tuple, cut: int) -> None:
    # Below 16 px the ordinary corners of a tag over the frame's edge come from its rim: 2.5 and 1.4 px off here.
    image, expected = long_streak_tag("tag36h11", *case)
    [tag] = _detect(np.ascontiguousarray(image[:, cut:]), min_tag_px=12)
    assert tag.tag_id == case[0]
    assert worst_corner_error(tag.corners, expected - [cut, 0]) < 0.8  # measured 0.28 and 0.14 px


@pytest.mark.parametrize("case", [(110, 103, 31, 33, 1.1), (343, 100, 31, 27, 1.1), (322, 93, 26, 23, 1.1)])
def test_overexposed_streak_is_refitted_in_linear_light(case: tuple) -> None:
    # Clipped whites hide part of the curve. These were 2.8 to 3.5 px off while clipped tags were left out.
    image, expected = long_streak_tag("tag36h11", *case)
    [tag] = _detect(np.clip(image * 1.15, 0, 255).astype(np.uint8))
    assert tag.tag_id == case[0]
    assert worst_corner_error(tag.corners, expected) < 0.3


@pytest.mark.parametrize(
    ("camera_gamma", "median_limit", "p95_limit"), [(None, 0.22, 1.05), (2.2, 0.09, 0.155)], ids=["unset", "given"]
)
def test_corner_error_over_a_sweep_of_streaks(
    camera_gamma: float | None, median_limit: float, p95_limit: float
) -> None:
    # 96 tags over size, streak length (in cells) and direction, each turned 25 degrees further than the last. The
    # limits leave about a third over what is measured: 0.16 and 0.78 px unset, 0.07 and 0.12 px given. Without the
    # re-fit in linear light the unset median is 0.75 px. Without the wider fit the 95th percentiles are 3.7 and 3.3 px.
    cases = [
        (side, direction, streak)
        for side in (64, 104, 144, 184)
        for streak in (0.5, 0.7, 0.9, 1.1)
        for direction in range(0, 180, 30)
    ]
    detector = NapaDetector(camera_gamma=camera_gamma)
    errors = []
    for k, (side, direction, streak) in enumerate(cases):
        image, expected = streaked_scene(side, direction, streak, 25 * k % 90)
        hits = detector.detect(image)
        assert [(hit.tag_id, hit.hamming) for hit in hits] == [(42, 0)], cases[k]
        errors.append(_ordered_corner_error(hits[0].corners, expected))
    assert np.median(errors) < median_limit
    assert np.percentile(errors, 95) < p95_limit


@pytest.mark.parametrize(
    "side,direction,streak,angle", [(64, 20, 0.9, 25), (80, 45, 0.8, 25), (110, 45, 0.45, 0), (104, 135, 0.45, 3)]
)
def test_linear_motion_blur_leaves_corners_accurate_and_unchanged(
    side: int, direction: float, streak: float, angle: float
) -> None:
    # Motion blur in linear light has no tone curve to undo and must stay accurate. camera_gamma=1.0 is the unset path,
    # so the equality only pins that; the bound is what shows nothing moved the corners.
    image, expected = streaked_scene(side, direction, streak, angle, 1.0)
    plain, explicit = _detect(image), _detect(image, camera_gamma=1.0)
    assert [o.tag_id for o in plain] == [42]
    assert [o.tag_id for o in explicit] == [42]
    np.testing.assert_array_equal(plain[0].corners, explicit[0].corners)
    assert worst_corner_error(plain[0].corners, expected) < 0.15


def test_gamma_paths_are_translation_invariant_with_soft_and_small_recovery() -> None:
    # Corners refitted in a gamma crop must shift back exactly wherever the tag sits in the frame.
    patch, expected = streaked_scene(80, 20, 0.9, 25, 2.2)
    ph, pw = patch.shape
    h, w = ph + 240, pw + 320
    bg = int(patch[0, 0])
    frame_a = np.full((h, w), bg, dtype=np.uint8)
    frame_b = np.full((h, w), bg, dtype=np.uint8)
    ox_a, oy_a = 16, 16
    ox_b, oy_b = 224, 176
    frame_a[oy_a : oy_a + ph, ox_a : ox_a + pw] = patch
    frame_b[oy_b : oy_b + ph, ox_b : ox_b + pw] = patch
    for opts in (
        {"soft_decode": True},
        {"recover_small_tags": True},
        {"soft_decode": True, "recover_small_tags": True},
    ):
        hits_a = _detect(frame_a, **opts)
        hits_b = _detect(frame_b, **opts)
        assert [(h.tag_id, h.hamming) for h in hits_a] == [(42, 0)]
        assert [(h.tag_id, h.hamming) for h in hits_b] == [(42, 0)]
        np.testing.assert_allclose(hits_b[0].corners - [ox_b, oy_b], hits_a[0].corners - [ox_a, oy_a], atol=1e-6)
        assert worst_corner_error(hits_b[0].corners, expected + [ox_b, oy_b]) < 0.15


@pytest.mark.parametrize(
    ("family", "tag_id", "side", "angle", "direction", "streak", "limit"),
    [
        ("tag36h11", 2, 47, 24, 44, 1.5, 0.1),
        ("tag36h11", 0, 110, 55, 162, 1.7, 0.3),
        ("tag25h9", 11, 37, 6, 117, 1.7, 0.2),
        ("tag36h10", 11, 55, 45, 68, 1.7, 0.2),
    ],
)
def test_gamma_fallback_reads_a_long_streak(
    family: str, tag_id: int, side: int, angle: float, direction: float, streak: float, limit: float
) -> None:
    # The edge fit fails on these as they are and works in linear light.
    image, expected = long_streak_tag(family, tag_id, side, angle, direction, streak)
    options = {"family": family, "soft_decode": family == "tag36h11", "recover_small_tags": family == "tag36h11"}
    [hit] = _detect(image, family=family)
    assert (hit.tag_id, hit.hamming) == (tag_id, 0)
    assert _ordered_corner_error(hit.corners, expected) < limit

    # The fallback's crop corners must shift back exactly.
    ox, oy = 144, 112
    frame = np.full((image.shape[0] + 180, image.shape[1] + 220), int(image[0, 0]), np.uint8)
    frame[oy : oy + image.shape[0], ox : ox + image.shape[1]] = image
    [shifted] = _detect(frame, **options)
    assert (shifted.tag_id, shifted.hamming) == (tag_id, 0)
    np.testing.assert_allclose(shifted.corners - [ox, oy], hit.corners, atol=1e-6)


def test_gamma_fallback_reads_a_long_streak_with_a_calibrated_lens() -> None:
    image, expected = long_streak_tag("tag36h11", 0, 110, 55, 162, 1.7)
    middle = image.shape[0] / 2
    matrix = np.array([[900.0, 0, middle], [0, 900.0, middle], [0, 0, 1]])
    [hit] = _detect(image, camera=(matrix, np.array([-0.1, 0, 0, 0])))
    assert (hit.tag_id, hit.hamming) == (0, 0)
    assert _ordered_corner_error(hit.corners, expected) < 0.35  # measured 0.23 px


def test_gamma_fallback_reads_a_clipped_streak() -> None:
    image, expected = long_streak_tag("tag36h11", 12, 54, 13, 107, 1.2)
    [hit] = _detect(np.clip(image * 1.25, 0, 255).astype(np.uint8))
    assert (hit.tag_id, hit.hamming) == (12, 0)
    assert _ordered_corner_error(hit.corners, expected) < 0.8


@pytest.mark.parametrize(("case", "cut"), [((70, 46, 183, 4, 1.08), 56), ((240, 105, 179, 7, 1.07), 89)])
def test_gamma_fallback_skips_a_tag_cut_by_the_frame(case: tuple, cut: int) -> None:
    # The frame cuts one side off. The fallback does not extend cut sides, so it would put two corners on the frame's
    # edge, 4.5 and 7.5 px off.
    image, _ = long_streak_tag("tag36h11", *case)
    assert _detect(image) != []
    assert _detect(np.ascontiguousarray(image[:, cut:])) == []


def _streaked_board() -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Sixteen tags, some read only where their neighbours predict them."""
    sharp, expected = _aprilgrid(list(range(100, 116)), columns=4, tag_px=32, angle_deg=23, size=(256, 256))
    blurred = cv2.blur(cv2.GaussianBlur(sharp.astype(np.float32) / 255, (0, 0), 0.6), (5, 1))
    return encode_gamma(blurred, 2.2), expected


def test_gamma_fallback_leaves_board_tags_to_the_later_passes() -> None:
    # Tag 113's refined fit fails, and the board's lattice reads it from its neighbours. The fallback would place it
    # 3.6 px off and leave 114 unread.
    image, expected = _streaked_board()
    hits = _detect(image)
    assert {hit.tag_id for hit in hits} == set(expected)
    for hit in hits:
        assert _ordered_corner_error(hit.corners, expected[hit.tag_id]) < 1.5


@pytest.mark.parametrize(
    ("first_id", "count", "columns", "tag_px", "angle", "size", "sigma", "streak", "gamma"),
    [
        (242, 16, 4, 27, 38, 204, 0.8, (1, 6), 2.4),
        (117, 16, 4, 23, 46, 173, 0.8, (1, 3), 2.2),
        (541, 12, 4, 22, 86, 176, 1.0, (4, 1), 2.2),
    ],
)
def test_corrected_corners_keep_the_rest_of_the_board(
    first_id: int,
    count: int,
    columns: int,
    tag_px: int,
    angle: float,
    size: int,
    sigma: float,
    streak: tuple,
    gamma: float,
) -> None:
    # One or two tags of each board are read only where their neighbours' ordinary corners predict them. Predicting them
    # from corrected corners would lose them.
    ids = range(first_id, first_id + count)
    sharp, _ = _aprilgrid(list(ids), columns=columns, tag_px=tag_px, angle_deg=angle, size=(size, size))
    blurred = cv2.blur(cv2.GaussianBlur(sharp.astype(np.float32) / 255, (0, 0), sigma), streak)
    assert {hit.tag_id for hit in NapaDetector().detect(encode_gamma(blurred, gamma))} == set(ids)


@pytest.mark.parametrize(
    ("case", "option"),
    [((282, 29, 70, 118, 1.84), "fine_search"), ((246, 22, 88, 0, 1.51), "recover_shadows")],
)
def test_options_keep_the_gamma_fallback_reads(case: tuple, option: str) -> None:
    # The option's own pass also reads this tag, 0.5 to 1.6 px worse, so the fallback has to come first.
    image, expected = long_streak_tag("tag36h11", *case)
    [plain] = NapaDetector().detect(image)
    assert _ordered_corner_error(plain.corners, expected) < 0.5
    [hit] = NapaDetector(**{option: True}).detect(image)
    assert (hit.tag_id, hit.hamming, hit.decision_margin) == (plain.tag_id, plain.hamming, plain.decision_margin)
    np.testing.assert_array_equal(hit.corners, plain.corners)


def test_gamma_fallback_forgets_the_last_frame() -> None:
    # The guide finds no contrast in the faint frame and ends the pass early. The marked frame's fit must be gone.
    image, _ = long_streak_tag("tag36h11", 250, 93, 64, 1, 1.6)
    marked = np.full((1200, 1920), int(image[0, 0]), np.uint8)
    marked[300 : 300 + image.shape[0], 700 : 700 + image.shape[1]] = image
    faint = np.round(marked[0, 0] - (marked[0, 0] - marked.astype(float)) / 4).astype(np.uint8)
    marked[16:64, 16:64] = marked[-64:-16, -64:-16] = 0
    detector = NapaDetector(fast_lens_guide=True, min_contrast=30)
    detector.detect(marked)
    assert detector.detect(faint) == []


def _twelve_streaked_tags() -> tuple[np.ndarray, set[int]]:
    """Tags that are re-fitted in linear light, through the wider window, or read by the gamma-2.2 fallback."""
    cases = [(2, 47, 24, 44, 1.5), (0, 110, 55, 162, 1.7), (30, 148, 0, 0, 0.9), (31, 148, 0, 90, 0.9)]
    cases += [(10 + k, 60 + 8 * k, 9 * k, 17 * k, 0.4 + 0.12 * k) for k in range(8)]
    frame = np.full((1080, 1440), 255, np.uint8)
    for k, case in enumerate(cases):
        image, _ = long_streak_tag("tag36h11", *case)
        y, x = 360 * (k // 4), 360 * (k % 4)
        frame[y : y + image.shape[0], x : x + image.shape[1]] = image
    return frame, {case[0] for case in cases}


def test_worker_threads_correct_blurred_tags_like_one_thread() -> None:
    frame, ids = _twelve_streaked_tags()
    single, threaded = _detect(frame), _detect(frame, threads=4)
    assert {d.tag_id for d in single} == ids
    assert [d.tag_id for d in threaded] == [d.tag_id for d in single]
    for a, b in zip(single, threaded, strict=True):
        assert (a.hamming, a.decision_margin) == (b.hamming, b.decision_margin)
        np.testing.assert_array_equal(a.corners, b.corners)


def _reads_on_small_stack(tmp_path: Path, frames: list[np.ndarray], stack_kb: int, options: str = "") -> list[int]:
    """Tags read in each frame on a thread with `stack_kb` KB of stack, in its own process, as running out would crash.
    A core built with AddressSanitizer (preloaded in CI) needs far more and gets 1 MB."""
    if "libasan" in os.environ.get("LD_PRELOAD", ""):
        stack_kb = 1024
    np.savez(tmp_path / "frames.npz", *frames)
    script = f"""
import sys, threading
import numpy as np
from napa_vision import NapaDetector
frames = np.load(sys.argv[1])
detector = NapaDetector(min_tag_px=16, {options})
threading.stack_size({stack_kb} * 1024)
thread = threading.Thread(target=lambda: print(*(len(detector.detect(f)) for f in frames.values())))
thread.start()
thread.join()
"""
    command = [sys.executable, "-c", script, str(tmp_path / "frames.npz")]
    done = subprocess.run(
        command, env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)}, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return [int(count) for count in done.stdout.split()]


@pytest.mark.parametrize("options", ["", "align_corners=True", "fit_tag_edges=True"])
def test_blurred_tags_fit_a_small_thread_stack(tmp_path: Path, options: str) -> None:
    # musl gives a thread 128 KB. Boards refine predicted tags deeper in the stack than separate ones are. The last
    # board is sharp, so that tag edge fits run in full.
    sharp, _ = _aprilgrid(list(range(100, 116)), columns=4, tag_px=64, angle_deg=8)
    frames = [_twelve_streaked_tags()[0], _streaked_board()[0], sharp]
    assert _reads_on_small_stack(tmp_path, frames, 128, options) == [12, 16, 16]


def test_tag_at_the_clip_level_fits_a_smaller_thread_stack(tmp_path: Path) -> None:
    # The first fit sees clipped black and puts off its alternative fit, which the unclipped final read then asks for.
    # That fit must not start on top of the border correction's: Clang then needs 112 KB instead of 80 (arm64 macOS).
    image, _ = scene(42, 64)
    light = cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), 1.0)
    shaded = np.rint(4 + 196 * light + 0.1 * (np.arange(640) - 320))
    assert _reads_on_small_stack(tmp_path, [np.clip(shaded, 0, 255).astype(np.uint8)], 96) == [1]


def test_gamma_fallback_leaves_short_codes_out() -> None:
    # tag16h5's codes match clutter too easily for another try, even where it would read the right one as here.
    image, _ = long_streak_tag("tag16h5", 18, 168, 82, 133, 1.7)
    assert _detect(image, family="tag16h5") == []


@pytest.mark.parametrize("family", ["tag36h11", "tag25h9", "tag36h10"])
@pytest.mark.parametrize(
    ("tag_id", "side", "angle", "direction", "streak", "flipped"),
    [
        (25, 36, 9, 53, 1.2, ((6, 4), (2, 4), (5, 6))),
        (20, 48, 9, 85, 0.9, ((6, 3), (4, 6), (4, 5))),
        (20, 55, 70, 106, 0.9, ((5, 5), (4, 3), (2, 6))),
    ],
)
def test_gamma_fallback_rejects_three_wrong_bits(
    family: str, tag_id: int, side: int, angle: float, direction: float, streak: float, flipped
) -> None:
    # Near-codes that reach the fallback: it may not read more wrong bits than max_hamming allows.
    image, _ = long_streak_tag(family, tag_id, side, angle, direction, streak, flipped)
    assert _detect(image, family=family) == []


def test_gamma_fallback_reads_fewer_wrong_bits_in_tags_cut_from_a_board() -> None:
    # Tag 182 has two wrong bits. Alone it reads; cut from a board, where more shapes get a try, it may have only one.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h10)
    sharp, corners = _aprilgrid(
        range(182, 186), columns=2, tag_px=24, angle_deg=0, size=(96, 96), dictionary=dictionary
    )
    x, y = np.rint(corners[182][0] + 0.5).astype(int)
    sharp[y + 15 : y + 18, x + 12 : x + 18] ^= 255
    alone = np.full_like(sharp, 255)
    alone[y : y + 24, x : x + 24] = sharp[y : y + 24, x : x + 24]
    for frame, ids in ((sharp, {183, 184, 185}), (alone, {182})):
        blurred = cv2.blur(cv2.GaussianBlur(frame.astype(np.float32) / 255, (0, 0), 0.6), (1, 4))
        assert {hit.tag_id for hit in NapaDetector(family="tag36h10").detect(encode_gamma(blurred, 2.2))} == ids


@pytest.mark.parametrize(
    ("family", "case", "max_hamming"),
    [
        ("tag36h11", (6, 59, 5, 146, 1.7, ((2, 6),)), 0),
        ("tag36h11", (30, 86, 23, 103, 1.4, ((6, 2), (6, 6))), 1),
        ("tag25h9", (23, 65, 75, 116, 1.8, ((5, 5), (4, 3), (4, 4))), 1),
    ],
)
def test_gamma_fallback_keeps_a_lower_max_hamming(family: str, case: tuple, max_hamming: int) -> None:
    image, _ = long_streak_tag(family, *case)
    assert _detect(image, family=family, max_hamming=max_hamming) == []


def test_dark_tags_keep_raw_refinement() -> None:
    # Grey levels 20 to 67 hold 1 to 18 once the curve is undone, too little to fit, so it's refined as if unset.
    image, _ = streaked_scene(80, 20, 0.6, 25, 2.2, black=0.0037, span=0.05)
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
    image, expected = streaked_scene(20, 20, 0.25, 10, 1.0)
    plain = NapaDetector(min_tag_px=22).detect(image)
    gamma = NapaDetector(min_tag_px=22, camera_gamma=2.2).detect(image)
    assert [o.tag_id for o in plain] == [42]
    assert [o.tag_id for o in gamma] == [42]
    assert gamma[0].hamming == 0
    assert not np.array_equal(gamma[0].corners, plain[0].corners)
    assert worst_corner_error(gamma[0].corners, expected) < 0.2  # measured 0.145 px

    # Crop flush along one edge so cut-side extension runs under camera_gamma too.
    x0 = int(np.floor(expected[:, 0].min())) + 1
    cropped = image[:, x0:].copy()
    cut_plain = NapaDetector(min_tag_px=22).detect(cropped)
    cut_obs = NapaDetector(min_tag_px=22, camera_gamma=2.2).detect(cropped)
    assert [obs.tag_id for obs in cut_obs] == [42]
    assert not np.array_equal(cut_obs[0].corners, cut_plain[0].corners)
    assert worst_corner_error(cut_obs[0].corners, expected - [x0, 0]) < 0.4  # measured 0.311 px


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
    gamma_err = worst_corner_error(hits[0].corners, expected)
    plain_err = worst_corner_error(plain[0].corners, expected)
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
    # A nine-pixel gamma-2.2-encoded tag: rejecting an unphysical linearized calibration fit keeps corners < 0.5 px.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-warped-191.png"), cv2.IMREAD_GRAYSCALE)
    expected = np.array([[16.5, 16.1667], [25.5, 16.1667], [25.5, 25.1667], [16.5, 25.1667]])
    hits = [
        hit for hit in NapaDetector(min_tag_px=8, max_hamming=3, camera_gamma=2.2).detect(frame) if hit.tag_id == 191
    ]
    assert [(h.tag_id, h.hamming) for h in hits] == [(191, 0)]
    assert worst_corner_error(hits[0].corners, expected) < 0.5


def test_gamma_undersized_tries_independent_alternate() -> None:
    # An undersized ten-pixel gamma-2.2-encoded tag at min_tag_px=22: the independent-light alternate decodes
    # exactly in linear light.
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-undersized-453.png"), cv2.IMREAD_GRAYSCALE)
    expected = np.array([[16.5, 16.8333], [26.5, 16.8333], [26.5, 26.8333], [16.5, 26.8333]])
    hits = [
        hit for hit in NapaDetector(min_tag_px=22, max_hamming=3, camera_gamma=2.2).detect(frame) if hit.tag_id == 453
    ]
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(453, 0)]
    assert worst_corner_error(hits[0].corners, expected) < 0.25


def test_gamma_refined_corners_on_resolved_clipped_tag() -> None:
    frame = cv2.imread(str(Path(__file__).with_name("fixtures") / "gamma-clipped-460.png"), cv2.IMREAD_GRAYSCALE)
    truth = [[130.6564, 37.6031], [123.0817, 58.6652], [96.4867, 30.3885], [102.8054, 10.8190]]
    (hit,) = NapaDetector(min_tag_px=8, camera_gamma=2.2).detect(frame)
    assert (hit.tag_id, hit.hamming) == (460, 0)
    assert np.linalg.norm(hit.corners - truth, axis=1).max() < 1.5


@pytest.mark.parametrize("fit_tag_edges", [False, True])
def test_gamma_threaded_matches_single_thread_on_multi_tag_and_touching_grid(fit_tag_edges: bool) -> None:
    # Parallel decode-ahead and fit_tag_edges under camera_gamma must keep worker linearization,
    # corner-touching checks, and edge-fit output bit-identical across thread counts.
    tiles = [streaked_scene(72, 20 + 15 * i, 0.7, 10 + 7 * i, 2.2)[0][120:360, 200:440] for i in range(6)]
    canvas = np.full((600, 900), 220, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, 3)
        h, w = tile.shape
        canvas[20 + r * 280 : 20 + r * 280 + h, 20 + c * 280 : 20 + c * 280 + w] = tile
    grid, _ = _aprilgrid(list(range(100, 109)), columns=3, tag_px=64, angle_deg=12.0, size=(640, 480))
    grid_gamma = encode_gamma(cv2.GaussianBlur(grid.astype(np.float64) / 255.0, (0, 0), 0.7), 2.2)

    for frame in (canvas, grid_gamma):
        ref = _detect(frame, min_tag_px=22, camera_gamma=2.2, fit_tag_edges=fit_tag_edges, threads=1)
        assert len(ref) >= 6
        for threads in (2, 4):
            got = _detect(frame, min_tag_px=22, camera_gamma=2.2, fit_tag_edges=fit_tag_edges, threads=threads)
            assert [(o.tag_id, o.hamming, o.decision_margin) for o in got] == [
                (o.tag_id, o.hamming, o.decision_margin) for o in ref
            ]
            for a, b in zip(got, ref, strict=True):
                np.testing.assert_array_equal(a.corners, b.corners)
