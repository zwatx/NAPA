from pathlib import Path

import cv2
import numpy as np
import pytest

import benchmarks.performance_matrix as matrix
from napa_vision.napa_detector import NapaDetector
from napa_vision.tags import tag_cells
from tests._helpers import scene, streaked_scene, worst_corner_error


def _blurred(side: int, angle: float) -> tuple[np.ndarray, np.ndarray]:
    image, corners = scene(42, side, angle_deg=angle)
    return cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), 0.8), corners


@pytest.mark.parametrize("side,angle", [(96, 0.0), (96, 20.0), (160, 35.0)])
@pytest.mark.parametrize("gamma", [1.0, 2.2])
def test_corners_stay_accurate_whatever_the_camera_encoding(side: int, angle: float, gamma: float) -> None:
    light, expected = _blurred(side, angle)
    # Levels clear of 0 and 255, so this isn't the separately handled clipped case.
    image = np.clip(np.rint(255 * (0.08 + 0.72 * light) ** (1 / gamma)), 0, 255).astype(np.uint8)
    found = NapaDetector(min_tag_px=16, recover_shadows=False).detect(image)
    assert [o.tag_id for o in found] == [42]
    assert worst_corner_error(found[0].corners, expected) < 0.2


@pytest.mark.parametrize("border", [0.9, 1.0])
def test_sharp_printed_border_width_does_not_move_corners(border: float) -> None:
    tag_id = 42
    corners = np.array([[94.25, 81.6], [174.15, 95.1], [159.2, 175.8], [85.35, 161.45]])
    square = np.array([[1, 1], [9, 1], [9, 9], [1, 9]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), square)
    # Keep the outer black square fixed and redistribute the six inner cells.
    bounds = np.r_[0, 1, 1 + border, 1 + border + np.arange(1, 7) * (8 - 2 * border) / 6, 9, 10]
    size, oversample = 200, 8
    axis = (np.arange(size * oversample) + 0.5) / oversample - 0.5
    pixels = np.stack(np.meshgrid(axis, axis), axis=-1)
    u, v = cv2.perspectiveTransform(pixels.reshape(1, -1, 2), matrix).reshape(-1, 2).T
    col = np.searchsorted(bounds, u, side="right") - 1
    row = np.searchsorted(bounds, v, side="right") - 1
    inside = (0 <= row) & (row < 10) & (0 <= col) & (col < 10)
    white = tag_cells(tag_id)[row.clip(0, 9), col.clip(0, 9)]
    levels = np.where(inside, np.where(white, 0.8, 0.05), 0.3)
    image = levels.reshape(size, oversample, size, oversample).mean(axis=(1, 3))
    # Linear light and unclipped levels isolate the artwork from camera tone.
    image = np.rint(image * (255 * 0.85 / 0.8)).astype(np.uint8)
    found = NapaDetector(min_tag_px=22).detect(image)
    assert [tag.tag_id for tag in found] == [tag_id]
    assert worst_corner_error(found[0].corners, corners) < 0.05


def test_clipped_highlights_keep_the_outer_edge_when_payload_confirms_the_shift() -> None:
    image, corners = scene(42, 48, angle_deg=23.0, size=(260, 200))
    light = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.25)
    clipped = np.clip(25 + 1.65 * light, 0, 255).astype(np.uint8)

    [tag] = NapaDetector().detect(clipped)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, corners) < 0.06


def _outward_shift(actual: np.ndarray, expected: np.ndarray) -> float:
    best = min((np.roll(actual, shift, axis=0) for shift in range(4)), key=lambda q: float(np.abs(q - expected).sum()))
    center = expected.mean(axis=0)
    outward = (expected - center) / np.linalg.norm(expected - center, axis=1, keepdims=True)
    return float(((best - expected) * outward).sum(axis=1).mean())


def test_overexposed_frames_keep_the_tag_size() -> None:
    # Clipped white reads too dark, so every edge slides toward the black and the tag shrinks on all sides alike.
    # 1.0.0 left these tags 0.014 px small on average and single tags 0.23 px small. Their cells are wide enough
    # that the border profile samples each edge coarsely; at 640x480 it resolves them, and the faded share stands.
    detector = NapaDetector()
    shifts, errors = [], []
    for index in range(10):
        frame = matrix.render_frame("overexposed", index, (1280, 720))
        found = {tag.tag_id: tag.corners for tag in detector.detect(frame.image)}
        assert sorted(found) == sorted(tag.tag_id for tag in frame.tags)
        for tag in frame.tags:
            shifts.append(_outward_shift(found[tag.tag_id], tag.corners))
            errors.append(worst_corner_error(found[tag.tag_id], tag.corners))
    assert abs(np.mean(shifts)) < 0.03
    # The mean could hide tags grown and shrunk alike.
    assert max(abs(shift) for shift in shifts) < 0.12
    assert np.percentile(errors, 90) < 0.2
    assert max(errors) < 0.27


def _glared(
    side: int, angle: float, peak: float, sigma: float, centre: tuple[float, float], blur: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    image, expected = scene(42, side, angle_deg=angle)
    light = cv2.GaussianBlur(image.astype(np.float64), (0, 0), blur) if blur else image.astype(np.float64)
    yy, xx = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    glow = peak * np.exp(-((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2) / (2 * sigma**2))
    return np.clip(np.rint(30 + 1.3 * light + glow), 0, 255).astype(np.uint8), expected


def test_glare_on_the_black_does_not_grow_the_tag() -> None:
    # A glow lights part of the border's black, so edges there shift more than elsewhere; the payload's edges then
    # read a larger spread than the outline has, and taking it grows the tag 0.19 px.
    glared, expected = _glared(200, 17.0, 160, 70.0, (350, 220))

    [tag] = NapaDetector().detect(glared)

    assert tag.tag_id == 42
    assert abs(_outward_shift(tag.corners, expected)) < 0.1


@pytest.mark.parametrize(
    "angle,blur,peak,sigma,centre,limit",
    [
        (0.0, 0.0, 125, 57.6, (320, 240), 0.09),
        (17.0, 0.0, 125, 57.6, (320, 240), 0.06),
        (0.0, 1.0, 125, 57.6, (320, 240), 0.07),
        (0.0, 0.0, 100, 57.6, (320, 240), 0.1),
        (0.0, 0.0, 150, 30.0, (270, 290), 0.11),
        (30.0, 0.0, 150, 30.0, (270, 290), 0.04),
    ],
)
def test_glare_inside_a_clipped_tag_does_not_move_its_corners(
    angle: float, blur: float, peak: float, sigma: float, centre: tuple[float, float], limit: float
) -> None:
    # The border reads evenly, but a glow inside the tag lifts some payload blacks toward the threshold, so their
    # edges shift by more or less than the clipped white moves the outline. Taking the payload's spread there grew
    # the centred tags by up to 3 px and shrank the off-centre ones by 0.06 px.
    glared, expected = _glared(320, angle, peak, sigma, centre, blur)

    [tag] = NapaDetector().detect(glared)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < limit


def _lit(side: int, angle: float, blur: float, gain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image, expected = scene(42, side, angle_deg=angle)
    light = cv2.GaussianBlur(image.astype(np.float64), (0, 0), blur)
    return np.clip(np.rint(15 + light * gain), 0, 255).astype(np.uint8), expected


_Y, _X = np.ogrid[-240:240, -320:320]


@pytest.mark.parametrize("angle", [17.0, 30.0, 43.0])
def test_a_shadow_across_a_clipped_tag_keeps_the_tag_size(angle: float) -> None:
    # Every white still clips and every black reads alike, but the shadow lowers the exposure, and with it the
    # clipped white's spread, toward the tag's middle: the payload's edges read 1.02 px where the outline moved
    # 1.36 px, and taking the payload's figure left the tag 0.5 px small.
    shadow = 3 * (1 - 0.6 * np.exp(-(_X**2 + _Y**2) / (2 * 80.0**2)))
    lit, expected = _lit(320, angle, 0.5, shadow)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.2


@pytest.mark.parametrize("side,gain,depth,limit", [(96, 1.3, 0.6, 1.5), (320, 1.65, 0.4, 1.6)])
def test_side_light_on_a_clipped_tag_does_not_grow_it(side: int, gain: float, depth: float, limit: float) -> None:
    # Light from one side spreads the clipped white further on the bright side than on the dark one. On the small
    # tag the dark side's whites stop clipping; on the large one they still clip and only the dark side's own border
    # reads the smaller shift. Growing every side by the larger shift moved the corners 0.5-1 px further off.
    light = gain * (1 + depth * np.tanh(10 * (_X / side + 0.15)))
    lit, expected = _lit(side, 30.0, 1.5, light)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < limit


def test_a_spotlight_inside_a_clipped_tag_does_not_grow_it() -> None:
    # The spot spreads the payload's clipped white further than the border's: the payload reads 1.43 px against
    # the outline's 1.11 px, and growing the tag by the payload's figure moves its corners 0.47 px.
    spot = 1.65 + 2 * np.exp(-(_X**2 + _Y**2) / (2 * 96.0**2))
    lit, expected = _lit(320, 17.0, 0.5, spot)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.05


def test_light_rising_across_a_clipped_tag_does_not_grow_it() -> None:
    # Every white clips and every black reads alike, but the exposure doubles across the tag, and the border's
    # sides read the clipped white's spread as 0.52 to 1.03 px. Their edges are sampled finely enough for that
    # difference to be real; growing every side by the smallest moved the corners 0.31 px further off.
    light = 1 + 0.5 * (1 + np.tanh(12 * (_X / 80 + 0.15)))
    lit, expected = _lit(80, 36.0, 1.2, light)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.85


def test_blur_along_one_axis_does_not_grow_a_clipped_tag() -> None:
    # Blur 3.5 px along x and 1.5 px along y spreads the clipped white 0.87 px into two sides and 0.44 px into the
    # other two. One shift for all four moved the corners 0.17 px further off.
    image, expected = scene(42, 160, angle_deg=12.0)
    light = cv2.GaussianBlur(image.astype(np.float64), (0, 0), 3.5, sigmaY=1.5)
    lit = np.clip(np.rint(15 + 1.1 * light), 0, 255).astype(np.uint8)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.15


def test_a_border_side_without_readings_supports_no_shift() -> None:
    # Tag 100's payload column beside one side of its border is all black, so that side never reads a width; the
    # three that do agreed, and taking them for all four moved the corners of this small tag 0.07 px.
    image, expected = scene(100, 30, angle_deg=0.0)
    light = cv2.GaussianBlur(image.astype(np.float64), (0, 0), 0.65)
    lit = np.clip(np.rint(15 + 0.96 * light), 0, 255).astype(np.uint8)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 100
    assert worst_corner_error(tag.corners, expected) < 0.06


def test_light_on_the_border_side_without_readings_does_not_grow_the_tag() -> None:
    # The light is four times brighter on the side of tag 100 that never reads. The three sides that do read
    # cannot speak for it, and taking them as support moved the corners 0.03 px further off.
    image, expected = scene(100, 240, angle_deg=0.0)
    image, expected = image[60:420, 140:500], expected - [140, 60]
    x = np.arange(-180, 180)[np.newaxis, :]
    light = cv2.GaussianBlur(image.astype(np.float64), (0, 0), 0.5)
    gain = 1 + 3 * (0.5 + 0.5 * np.tanh(16 * (0.1 - x / 240)))
    lit = np.clip(np.rint(15 + light * gain), 0, 255).astype(np.uint8)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 100
    assert worst_corner_error(tag.corners, expected) < 1.08


def test_light_falling_off_beside_a_clipped_tag_does_not_grow_it() -> None:
    # The light falls to nothing past one side. Every payload white still clips and the border's blacks read alike,
    # but the quiet zone on the dark side reads 110: only that read shows the exposure is not one level, and
    # growing the tag without it moved the corners 0.09 px further off.
    image, expected = scene(42, 240, angle_deg=43.0)
    light = cv2.GaussianBlur(image.astype(np.float64), (0, 0), 0.75)
    lit = np.clip(np.rint((10 + 2.1 * light) * np.maximum(0, 1 + _X / 240)), 0, 255).astype(np.uint8)

    [tag] = NapaDetector().detect(lit)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 1.22


def test_glare_that_lights_the_blacks_unevenly_does_not_grow_a_clipped_tag() -> None:
    # The glow lifts the black cells under it, so they no longer read alike; growing the tag as if one exposure
    # covered it left the worst corner 0.21 px off instead of 0.08 px.
    glared, expected = _glared(320, 10.0, 150, 57.6, (400, 250), 0.75)

    [tag] = NapaDetector().detect(glared)

    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, expected) < 0.12


@pytest.mark.parametrize("side,angle,sigma", [(64, 15.0, 2.2), (40, 20.0, 1.4), (80, 10.0, 2.6)])
def test_blur_under_a_gamma_curve_does_not_shrink_the_tag(side: int, angle: float, sigma: float) -> None:
    # Blur in linear light, then encode: the fitted edges drift inward by a few percent, a direct range error.
    image, expected = scene(42, side, angle_deg=angle)
    light = cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), sigma)
    encoded = np.clip(np.rint(255 * (0.08 + 0.72 * light) ** (1 / 2.2)), 0, 255).astype(np.uint8)
    found = NapaDetector(min_tag_px=16, recover_shadows=False).detect(encoded)
    assert [o.tag_id for o in found] == [42]
    assert abs(_outward_shift(found[0].corners, expected)) < 0.005 * side


@pytest.mark.parametrize("side,angle,blur", [(64, 15.0, 0.40), (48, 25.0, 0.42), (96, 20.0, 0.40)])
def test_blur_on_a_straight_tone_curve_does_not_grow_the_tag(side: int, angle: float, blur: float) -> None:
    image, expected = scene(42, side, angle_deg=angle)
    light = cv2.GaussianBlur(image.astype(np.float64) / 255, (0, 0), blur * side / 8)
    encoded = np.clip(np.rint(255 * (0.08 + 0.72 * light)), 0, 255).astype(np.uint8)
    found = NapaDetector(min_tag_px=16, recover_shadows=False).detect(encoded)
    assert [o.tag_id for o in found] == [42]
    assert abs(_outward_shift(found[0].corners, expected)) < 0.005 * side


@pytest.mark.parametrize(
    "side,direction,streak,angle", [(64, 20.0, 0.9, 25.0), (80, 20.0, 0.9, 25.0), (96, 20.0, 0.6, 25.0)]
)
def test_motion_blur_under_a_gamma_curve_keeps_corners_close(
    side: int, direction: float, streak: float, angle: float
) -> None:
    # Motion widens the edges of only some sides, so the sides disagree about the border's width for a reason
    # that has nothing to do with tone; a corner refit that trusts that disagreement pulls corners off.
    encoded, expected = streaked_scene(side, direction, streak, angle)
    found = NapaDetector(min_tag_px=16, recover_shadows=False).detect(encoded)
    assert [o.tag_id for o in found] == [42]
    assert worst_corner_error(found[0].corners, expected) < 1.6


@pytest.mark.parametrize(
    "side,direction,streak,angle",
    [
        (168, 0, 0.8, 45),
        (200, 0, 0.8, 0),
        (200, 105, 0.8, 45),
        (232, 20, 0.8, 25),
        (232, 138, 0.8, 3),
        (232, 90, 0.9, 0),
        (232, 90, 1.0, 3),
        (200, 0, 1.0, 0),
    ],
)
def test_default_fit_spans_long_linear_motion_streaks(side: int, direction: int, streak: float, angle: int) -> None:
    image, expected = streaked_scene(side, direction, streak, angle, gamma=1.0)
    found = NapaDetector().detect(image)
    assert [o.tag_id for o in found] == [42]
    assert worst_corner_error(found[0].corners, expected) < 0.2


@pytest.mark.parametrize("side,direction,streak,angle", [(232, 138, 0.8, 3), (232, 90, 1.0, 3), (200, 105, 0.8, 45)])
def test_wider_fit_spans_long_streaks_at_a_given_camera_gamma(
    side: int, direction: int, streak: float, angle: int
) -> None:
    # The narrow fit leaves these 3.1 to 8.0 px off.
    image, expected = streaked_scene(side, direction, streak, angle, gamma=2.2)
    found = NapaDetector(camera_gamma=2.2).detect(image)
    assert [o.tag_id for o in found] == [42]
    assert worst_corner_error(found[0].corners, expected) < 0.25  # measured 0.09, 0.16 and 0.08 px


@pytest.mark.parametrize("side,direction,angle,gamma,limit", [(168, 45, 45, 1.8, 0.4), (232, 20, 0, 2.2, 1.2)])
def test_wider_and_linear_light_fits_together_stay_close(
    side: int, direction: int, angle: int, gamma: float, limit: float
) -> None:
    # The wider fit is compared with the narrow one before either is corrected for gamma. On the second tag it wins and,
    # corrected, is 1.0 px off, where the narrow one would be 0.3 px off. Without any correction it is 1.9 px off.
    image, expected = streaked_scene(side, direction, 0.44, angle, gamma)
    found = NapaDetector().detect(image)
    assert [o.tag_id for o in found] == [42]
    assert worst_corner_error(found[0].corners, expected) < limit


def test_align_corners_is_off_unless_asked_for() -> None:
    image, _ = streaked_scene(80, 20.0, 0.9, 25.0)
    a = NapaDetector(min_tag_px=16, recover_shadows=False).detect(image)
    b = NapaDetector(min_tag_px=16, recover_shadows=False, align_corners=False).detect(image)
    assert np.array_equal(a[0].corners, b[0].corners)


@pytest.mark.parametrize(
    "side,direction,streak,angle,strict",
    [
        (80, 20.0, 0.9, 25.0, False),
        (64, 20.0, 0.9, 25.0, False),
        (80, 45.0, 0.7, 25.0, True),
        (30, 20.0, 0.9, 25.0, False),
    ],
)
def test_align_corners_follows_motion_blur(
    side: int, direction: float, streak: float, angle: float, strict: bool
) -> None:
    image, expected = streaked_scene(side, direction, streak, angle)
    plain = NapaDetector(min_tag_px=16, recover_shadows=False).detect(image)
    aligned = NapaDetector(min_tag_px=16, recover_shadows=False, align_corners=True).detect(image)
    assert [o.tag_id for o in aligned] == [42]
    plain_err = worst_corner_error(plain[0].corners, expected)
    aligned_err = worst_corner_error(aligned[0].corners, expected)
    assert plain_err < (0.35 if strict else 0.10)  # measured 0.051, 0.024, 0.243 and 0.066 px
    assert aligned_err < 0.20  # measured 0.051, 0.024, 0.120 and 0.066 px
    assert aligned_err < plain_err if strict else aligned_err <= plain_err


@pytest.mark.parametrize("family", ["tag16h5", "tag25h9", "tag36h10", "tagStandard41h12"])
def test_align_corners_refuses_other_families(family: str) -> None:
    with pytest.raises(ValueError, match="tag36h11"):
        NapaDetector(family=family, align_corners=True)


def test_align_corners_must_be_a_bool() -> None:
    with pytest.raises(ValueError, match="align_corners"):
        NapaDetector(align_corners=1)


@pytest.mark.parametrize("side,angle,blur,limit", [(28, 0.7, 0.4, 0.56), (30, 0.7, 0.4, 0.57), (40, 0.7, 0.6, 0.42)])
def test_sides_nearly_along_the_pixel_grid_stay_accurate(side: int, angle: float, blur: float, limit: float) -> None:
    # A side that hugs the grid keeps one pixel phase along its whole length, so phase errors don't average out.
    image, expected = scene(42, side, angle_deg=angle)
    found = NapaDetector(min_tag_px=16, recover_shadows=False).detect(cv2.GaussianBlur(image, (0, 0), blur))
    assert [o.tag_id for o in found] == [42]
    assert worst_corner_error(found[0].corners, expected) < limit


def test_foreshortened_tag_is_not_shrunk_by_its_thick_sides() -> None:
    # A 9 x 37 px tag on a board seen at a steep angle, white clipped. Along its short sides the cells are 1.1 px wide:
    # the payload there is grey, those sides' borders read about 1.5 px wider than a cell, and undoing that as a tone
    # bias moved every side in by 0.85 px, most of a cell on the long sides (1.44 px corner error).
    with np.load(Path(__file__).parent / "fixtures" / "oblique-thin-border-85.npz") as fixture:
        image, expected, tag_id = fixture["image"], fixture["corners"], int(fixture["tag_id"])
    detector = NapaDetector(min_tag_px=8)
    try:
        observations = [o for o in detector.detect(image) if o.tag_id == tag_id]
    finally:
        detector.close()
    assert len(observations) == 1
    assert worst_corner_error(observations[0].corners, expected) < 0.3  # measured 0.138 px


@pytest.mark.parametrize("side,angle,blur,gain,limit", [(16, 0.0, 0.25, 2.2, 0.3), (20, 11.0, 0.5, 1.65, 0.15)])
def test_small_clipped_tags_keep_their_correction(
    side: int, angle: float, blur: float, gain: float, limit: float
) -> None:
    # Cells of 2 and 2.5 px, where the correction is a real share of a cell: left out, these read 0.71 and 0.32 px.
    image, corners = scene(42, side, angle_deg=angle, size=(120, 100))
    light = cv2.GaussianBlur(image.astype(np.float32), (0, 0), blur)
    clipped = np.clip(25 + gain * light, 0, 255).astype(np.uint8)
    detector = NapaDetector(min_tag_px=8)
    try:
        [tag] = detector.detect(clipped)
    finally:
        detector.close()
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, corners) < limit  # measured 0.197 and 0.082 px
