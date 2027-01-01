"""fit_tag_edges: the joint outer and interior edge fit, on tags rendered with exact corners."""

from __future__ import annotations

import ctypes
import itertools
import re
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector, napa_detector
from tests._helpers import DICTIONARY, long_streak_tag, scene, streaked_scene, worst_corner_error
from tests.test_lens_model import K, _lens_render
from tests.test_napa_detector import _aprilgrid

_SIZE = (480, 360)
_CAMERA = (np.array([[400.0, 0, 240], [0, 400.0, 180], [0, 0, 1]]), np.array([-0.02, 0, 0, 0]))


def _render(
    tag_id: int,
    corners: np.ndarray,
    *,
    sigma: float = 0.0,
    gain: float = 1.0,
    strip: tuple[float, float, float, float] | None = None,
    k1: float = 0.0,
    bounds: np.ndarray | None = None,
    quiet: float | None = None,
    pattern: np.ndarray | None = None,
) -> np.ndarray:
    """Tag `tag_id` with its outer corners at `corners` (cells (0,0), (8,0), (8,8), (0,8)), area-sampled 8x8 per
    pixel, then a Gaussian blur of sd `sigma` px, a gain and uint8 clipping. `strip` = (u0, v0, u1, v1) in cells paints
    that segment white, 0.3 cell wide, over the tag before blurring. With `k1`, the picture is seen through _CAMERA's
    matrix with radial distortion k1: `corners` lie in the undistorted image and every sample is undistorted first.
    `bounds` (uniform: 0..9) gives where pattern columns and rows 1..9 and the outside start, for an unevenly rasterised
    tag. With `quiet`, the light quiet zone ends that many cells outside the black square, and past it lies a checker of
    3 px squares. `pattern` replaces the tag's 10x10 cells, quiet ring included."""

    if pattern is None:
        pattern = np.full((10, 10), 255, np.uint8)
        pattern[1:9, 1:9] = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 8, borderBits=1)
    square = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float64)
    to_cells = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), square.astype(np.float32))
    width, height = _SIZE
    ss = 8
    offsets = (np.arange(ss) + 0.5) / ss - 0.5
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    light = np.zeros((height, width))
    for dy in offsets:
        for dx in offsets:
            x, y = _undistort(xs + dx, ys + dy, k1) if k1 else (xs + dx, ys + dy)
            pts = np.stack([x, y, np.ones_like(xs)], -1) @ to_cells.T
            u, v = pts[..., 0] / pts[..., 2], pts[..., 1] / pts[..., 2]
            if bounds is None:
                col, row = np.floor(u).astype(int) + 1, np.floor(v).astype(int) + 1
            else:
                col, row = np.searchsorted(bounds, u, "right"), np.searchsorted(bounds, v, "right")
            inside = (col >= 0) & (col < 10) & (row >= 0) & (row < 10)
            value = np.full(u.shape, 255.0)
            value[inside] = pattern[row[inside], col[inside]]
            if quiet is not None:
                clutter = (np.minimum(u, v) < -quiet) | (np.maximum(u, v) > 8 + quiet)
                value[clutter] = 255.0 * ((np.floor(x[clutter] / 3) + np.floor(y[clutter] / 3)) % 2)
            if strip is not None:
                u0, v0, u1, v1 = strip
                along = np.array([u1 - u0, v1 - v0]) / np.hypot(u1 - u0, v1 - v0)
                t = (u - u0) * along[0] + (v - v0) * along[1]
                d = np.abs(-(u - u0) * along[1] + (v - v0) * along[0])
                value[(d < 0.15) & (t > 0) & (t < np.hypot(u1 - u0, v1 - v0))] = 255
            light += value
    light = 30 + light / (ss * ss) * (200 / 255)
    if sigma > 0:
        light = cv2.GaussianBlur(light, (0, 0), sigma)
    return np.clip(np.rint(light * gain), 0, 255).astype(np.uint8)


def _undistort(x: np.ndarray, y: np.ndarray, k1: float) -> tuple[np.ndarray, np.ndarray]:
    matrix = _CAMERA[0]
    xd, yd = (x - matrix[0, 2]) / matrix[0, 0], (y - matrix[1, 2]) / matrix[1, 1]
    xu, yu = xd, yd
    for _ in range(20):
        scale = 1 + k1 * (xu * xu + yu * yu)
        xu, yu = xd / scale, yd / scale
    return xu * matrix[0, 0] + matrix[0, 2], yu * matrix[1, 1] + matrix[1, 2]


def _distort(points: np.ndarray, k1: float) -> np.ndarray:
    matrix = _CAMERA[0]
    xu, yu = (points[:, 0] - matrix[0, 2]) / matrix[0, 0], (points[:, 1] - matrix[1, 2]) / matrix[1, 1]
    scale = 1 + k1 * (xu * xu + yu * yu)
    return np.stack([xu * scale * matrix[0, 0] + matrix[0, 2], yu * scale * matrix[1, 1] + matrix[1, 2]], -1)


def _tag_corners(side: float, angle: float, tilt: float = 0.1) -> np.ndarray:
    turn = np.deg2rad(angle)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    unit = np.array([[-0.5, -0.5], [0.5 + tilt, -0.5 - tilt / 2], [0.5 + tilt, 0.5 + tilt / 2], [-0.5, 0.5]])
    return unit @ rotation.T * side + np.array(_SIZE) / 2 + 0.37


def _pair(image: np.ndarray, min_tag_px: int = 16, **options: object):
    with (
        closing(NapaDetector(min_tag_px=min_tag_px, **options)) as off,
        closing(NapaDetector(min_tag_px=min_tag_px, fit_tag_edges=True, **options)) as on,
    ):
        return off.detect(image), on.detect(image)


def _errors(detection, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(detection.corners) - truth, axis=1)


def test_overexposed_tag_corners_move_onto_the_edges() -> None:
    # Clipping blurred white into the black border reads every edge too far into the dark: the per-axis shifts absorb
    # it.
    truth = _tag_corners(150, 17)
    off, on = _pair(_render(7, truth, sigma=0.8, gain=2.2))
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [7]
    assert on[0].hamming <= off[0].hamming
    before, after = _errors(off[0], truth).max(), _errors(on[0], truth).max()
    assert after < 0.02  # measured 0.011 px
    assert after < 0.25 * before  # measured 0.069 px


@pytest.mark.parametrize(
    ("strip", "fitted"), [((1.2, 2.1, 6.8, 5.4), True), ((1.0, 4.06, 7.0, 4.06), False)], ids=["across", "along"]
)
def test_white_strip_over_interior_edges_keeps_corners_accurate(
    strip: tuple[float, float, float, float], fitted: bool
) -> None:
    # A glare strip across the payload moves a few stations, which the robust loss drops. One along an interior
    # boundary moves a whole line, and the fit is refused.
    truth = _tag_corners(150, -23)
    off, on = _pair(_render(311, truth, sigma=0.8, strip=strip))
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [311]
    assert on[0].hamming <= off[0].hamming
    assert np.array_equal(on[0].corners, off[0].corners) is not fitted
    # Measured 0.0021 px across; along keeps the ordinary 0.0121 px; unstriped 0.0013 px.
    assert _errors(on[0], truth).max() < 0.02


@pytest.mark.parametrize(("direction", "streak"), [(60, 0.4), (100, 0.4), (135, 0.3), (135, 0.4)])
def test_directional_blur_under_gamma_is_not_misread(direction: float, streak: float) -> None:
    # A motion streak blurs one tag axis's edges more than the other's, and gamma encoding shifts each blurred edge by a
    # share of its blur: one shift per axis follows that (a single shared shift moved these corners up to 0.7 px).
    image, truth = streaked_scene(184, direction, streak, 17, gamma=2.2)
    off, on = _pair(image)
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [42]
    before, after = worst_corner_error(off[0].corners, truth), worst_corner_error(on[0].corners, truth)
    assert after < 0.8 * before  # measured 0.030 -> 0.018, 0.051 -> 0.036, 0.174 -> 0.025 and 0.422 -> 0.013 px


def _barrel(image: np.ndarray, k: float) -> np.ndarray:
    """Radial distortion about a point off the image centre, as an uncalibrated lens bends a tag's sides."""
    height, width = image.shape
    y, x = np.indices(image.shape, np.float32)
    cx, cy = width / 2 + 40, height / 2 - 30
    f = 1 + k * ((x - cx) ** 2 + (y - cy) ** 2) / (width * width / 4)
    return cv2.remap(image, cx + (x - cx) * f, cy + (y - cy) * f, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _corner_outside_frame() -> np.ndarray:
    truth = _tag_corners(130, 30)
    return _render(17, truth - np.array([truth[:, 0].min() + 1, 0]), sigma=0.8)


_UNEVEN = np.array([0, 0.96, 2.08, 3.04, 4, 4.96, 5.92, 7.04, 8, 9])  # border 0.96 cell, cells 2 and 7 1.12 cells


def _one_axis_unmeasured() -> np.ndarray:
    """A sharp 128 px tag on the pixel grid whose two pixel rows about every interior row boundary are swapped, so each
    profile across one crosses twice, with a grey row 1 px outside the top side and one 1 px inside the bottom side."""

    marker = cv2.aruco.generateImageMarker(DICTIONARY, 5, 128)
    image = np.full((208, 208), 230, np.uint8)
    image[40:168, 40:168] = np.where(marker, 230, 30)
    for y in range(56, 153, 16):
        image[[y - 1, y]] = image[[y, y - 1]]
    image[[38, 166], 40:168] = 130
    return image


def _side_unmeasured() -> np.ndarray:
    corners, grid = _tag_corners(134, 37, 0.06), np.arange(9.0)
    image = _render(104, corners, bounds=grid + 0.23 / (134 / 8) * np.sin(np.pi * grid / 8))
    square = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
    to_pixels = cv2.getPerspectiveTransform(square, corners.astype(np.float32))
    edge = np.array([[[-1.2, -1.2], [-0.21, -1.2], [-0.21, 9.2], [-1.2, 9.2]]])
    mask = np.zeros_like(image)
    outline = np.rint(cv2.perspectiveTransform(edge, to_pixels)[0] * 16).astype(np.int32)
    cv2.fillConvexPoly(mask, outline, 255, cv2.LINE_AA, 4)
    mounted = np.rint(image + (40.0 - image) * (mask / 255)).astype(np.uint8)
    return cv2.GaussianBlur(mounted, (0, 0), 0.7)


def _interior_underdetermined() -> np.ndarray:
    """Tag 0 from a 104x103 raster (one row of cells a pixel short), area-sampled onto 28x40 px."""

    raster = cv2.resize(cv2.aruco.generateImageMarker(DICTIONARY, 0, 8), (104, 103), interpolation=cv2.INTER_NEAREST)

    def covered(cells: int, extent: float) -> np.ndarray:
        edges, pixel = 32.2 + np.arange(cells + 1) * extent / cells, np.arange(96)[:, None]
        return np.clip(np.minimum(pixel + 0.5, edges[1:]) - np.maximum(pixel - 0.5, edges[:-1]), 0, None)

    dark = covered(103, 40) @ (raster == 0).astype(float) @ covered(104, 28).T
    return np.rint(230 - 200 * dark).astype(np.uint8)


def _over_shifted(across: int, along_sd: float = 0.7, gain: float = 3) -> np.ndarray:
    """A tag clipped by `gain` and blurred by `along_sd` px along one of its axes (turned `across` degrees from its top
    side) and 0.5 px along the other."""

    y, x = np.mgrid[-8:9, -8:9].astype(np.float64)
    turn = np.deg2rad(17 + across)
    along, aside = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
    kernel = np.exp(-0.5 * ((along / along_sd) ** 2 + (aside / 0.5) ** 2))
    sharp = _render(7, _tag_corners(150, 17)).astype(np.float64)
    blurred = cv2.filter2D(sharp, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    return np.clip(np.rint(gain * blurred), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("make", "options"),
    [
        # A corner tip outside the frame (near_frame, which every cut tag also sets).
        (_corner_outside_frame, {}),
        # Uncalibrated lens distortion bends the outer sides off the fitted lines by more than their station noise.
        (lambda: _barrel(_render(23, _tag_corners(170, 13), sigma=0.7), 0.02), {}),
        # The same bend, milder: the coarse passes' stations still fit, every station does not.
        (lambda: _barrel(_render(23, _tag_corners(170, 13), sigma=0.7), 0.010), {}),
        # Clipping so strong the shift passes half the edge width: the edge is no longer a blurred step.
        (lambda: _render(7, _tag_corners(150, 17), sigma=0.7, gain=4), {}),
        # The shift of one axis alone passes half that axis' edge width.
        (lambda: _over_shifted(90, along_sd=0.8, gain=3.5), {}),
        # Interior cell boundaries up to 0.08 cell off the grid (as in the ICRA 2020 renders): whole interior lines sit
        # off the fitted ones, which the shifts would otherwise absorb.
        (lambda: _render(99, _tag_corners(150, 0, 0), bounds=_UNEVEN), {}),
        # Lightly bowed sides, with corners 0.5 px off either way.
        (lambda: _barrel(_render(33, _tag_corners(178, 4), sigma=0.6), 0.0074), {}),
        # Cells of 1.4 px: too little to fit (the native check_eligibility test pins the 1.5 px guard).
        (lambda: _render(99, _tag_corners(11, 8), sigma=0.3), {"min_tag_px": 8}),
        # No interior edge across one axis measures, and a grey line beside two sides moves them: nothing contradicts
        # the fit, which put these corners 0.24 px off (ordinary 0.05 px).
        (_one_axis_unmeasured, {}),
        # The interior edges measured across one axis all have one polarity, so they cannot tell the shift from a
        # translation and contradict no fit: it put these corners 0.17 px off (ordinary 0.01 px).
        (_interior_underdetermined, {"min_tag_px": 22}),
    ],
    ids=[
        "corner-outside-frame",
        "bowed-sides",
        "mildly-bowed-sides",
        "over-clipped",
        "over-shifted-down",
        "uneven-cells",
        "lightly-bowed-sides",
        "small",
        "one-axis-unmeasured",
        "interior-underdetermined",
    ],
)
def test_untrusted_fits_keep_the_ordinary_corners(make, options: dict) -> None:
    image = make()
    options = {"min_tag_px": 16, **options}
    with (
        closing(NapaDetector(**options)) as off_detector,
        closing(NapaDetector(fit_tag_edges=True, **options)) as on_detector,
    ):
        off, on = off_detector.detect(image), on_detector.detect(image)
    assert len(off) == 1 and [d.tag_id for d in on] == [off[0].tag_id]
    assert on[0].hamming == off[0].hamming
    np.testing.assert_array_equal(on[0].corners, off[0].corners)


@pytest.mark.parametrize(
    ("make", "options", "bound"),
    [
        # Edges 0.6 cell wide, too wide to measure one by one: the whole tag is fitted (measured 0.028 -> 0.0073 px).
        (lambda: (_render(44, _tag_corners(100, 14), sigma=2.5), _tag_corners(100, 14)), {}, 0.01),
        # Clipped by 2.5 and blurred more along one axis (0.193 -> 0.0057 px).
        (lambda: (_over_shifted(0, gain=2.5), _tag_corners(150, 17)), {}, 0.008),
        # A long gamma-encoded streak (0.134 -> 0.081 px).
        (lambda: streaked_scene(200, 0, 0.8, 0, 2.2), {"min_tag_px": 22}, 0.1),
        # Another, the lines straying 0.083 px of a blur of sd 5.4 px (1.136 -> 0.043 px).
        (lambda: streaked_scene(184, 30, 0.8, 0, 2.2), {}, 0.06),
        # A quiet zone of 0.2 cell over a 3 px checker: rows that reach the clutter are cut short (0.158 -> 0.0144 px).
        (lambda: (_render(262, _tag_corners(110, 7), sigma=0.7, quiet=0.2), _tag_corners(110, 7)), {}, 0.02),
        # With 0.27 cell of it (0.323 -> 0.0075 px).
        (
            lambda: (
                _render(202, _tag_corners(73.7, 32.9, 0.0214), sigma=0.9, quiet=0.27),
                _tag_corners(73.7, 32.9, 0.0214),
            ),
            {},
            0.009,
        ),
    ],
    ids=[
        "wide-edges",
        "over-shifted-across",
        "gamma-streak",
        "stray-gamma-streak",
        "cluttered-quiet-zone",
        "slightly-cluttered-quiet-zone",
    ],
)
def test_hard_tags_are_fitted_onto_their_corners(make, options: dict, bound: float) -> None:
    image, truth = make()
    off, on = _pair(image, **{"min_tag_px": 16, **options})
    assert [d.tag_id for d in off] == [d.tag_id for d in on]
    assert worst_corner_error(on[0].corners, truth) < min(bound, worst_corner_error(off[0].corners, truth))


def test_mount_edge_beside_a_side_leaves_corners_no_worse() -> None:
    # A dark mount edge 0.21 cell from one side, with interior lines that bow up to 0.23 px: the fit keeps the
    # ordinary error (0.195 -> 0.193 px).
    off, on = _pair(_side_unmeasured())
    truth = _tag_corners(134, 37, 0.06)
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [104]
    assert worst_corner_error(on[0].corners, truth) <= worst_corner_error(off[0].corners, truth)


def test_each_shift_is_limited_by_its_own_axis_width() -> None:
    # The shift across the wider edges passes half the width of the narrower ones, which is not its limit.
    truth = _tag_corners(150, 17)
    off, on = _pair(_over_shifted(0, 1.0, 2.2))
    assert _errors(on[0], truth).max() < 0.02 < _errors(off[0], truth).max()  # measured 0.009 and 0.334 px


@pytest.mark.parametrize(
    ("k1", "shift"),
    [(-0.008, (0, 0)), (-0.008, (-80, 50)), (-0.15, (0, 0)), (0.08, (0, 0))],
    ids=["mild-centre", "mild-off-centre", "barrel", "pincushion"],
)
def test_camera_lens_is_fitted_in_its_undistorted_plane(k1: float, shift: tuple[int, int]) -> None:
    # With camera= the edges are straight only in the lens' undistorted plane. A pixel homography through a mildly bent
    # tag (sides off straight by under 0.05 px) moved these corners 0.03-0.04 px off; bent more, it never ran.
    corners = _tag_corners(130, 17) + np.array(shift)
    truth = _distort(corners, k1)
    off, on = _pair(_render(311, corners, sigma=0.7, k1=k1), camera=(_CAMERA[0], np.array([k1, 0, 0, 0])))
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [311]
    assert not np.array_equal(on[0].corners, off[0].corners)
    assert _errors(on[0], truth).max() < 0.008  # measured 0.0016, 0.0016, 0.0032, 0.0055 px; off up to 0.0128


@pytest.mark.parametrize("k1", [-0.04, -0.3], ids=["slight", "strong"])
def test_blurred_tag_is_fitted_through_the_lens(k1: float) -> None:
    # Blurred over much of a 4 px cell, only the whole-tag fit can place it, and only through the lens: refused for the
    # lens, the ordinary corners stayed. A fit in pixels would keep the sides' bend.
    plane = _tag_corners(34, 12) + (90, 60)
    image, truth = _render(7, plane, sigma=2.2, k1=k1), _distort(plane, k1)
    off, on = _pair(image, camera=(_CAMERA[0], np.array([k1, 0, 0, 0])))
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [7]
    assert _errors(off[0], truth).max() > 0.2  # measured 0.214 and 0.282 px
    assert _errors(on[0], truth).max() < 0.04  # measured 0.023 and 0.007 px


def test_fisheye_lens_is_fitted_in_its_undistorted_plane() -> None:
    distortion = np.array([-0.1, 0.02, 0, 0])
    image, truth = _lens_render(distortion, True, (0, 0), 0.2)
    off, on = _pair(image, camera=(K, distortion, "fisheye"))
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [7]
    assert _errors(on[0], truth).max() < 0.004 < _errors(off[0], truth).max()  # measured 0.0012 and 0.0082 px


@pytest.mark.parametrize(
    ("side", "direction", "streak", "angle"), [(168, 15, 0.55, 3), (200, 105, 0.55, 3), (232, 15, 0.6, 25)]
)
def test_tags_read_through_the_wider_window_are_fitted(side: int, direction: int, streak: float, angle: int) -> None:
    image, truth = streaked_scene(side, direction, streak, angle)
    off, on = _pair(image, min_tag_px=22)
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [42]
    # measured 0.35, 0.32 and 0.20 px without the fit, 0.011, 0.018 and 0.014 px with it
    assert worst_corner_error(on[0].corners, truth) < 0.05 < worst_corner_error(off[0].corners, truth)


def test_gamma_fallback_reads_are_left_unfitted() -> None:
    image, _ = long_streak_tag("tag36h11", 0, 110, 55, 162, 1.7)
    off, on = _pair(image)
    assert [d.tag_id for d in off] == [d.tag_id for d in on] == [0]
    np.testing.assert_array_equal(on[0].corners, off[0].corners)


def _board(seed: int) -> np.ndarray:
    """A crowded board of 24 tags 40-110 px wide, close enough that their quiet zones touch, blurred 0.8 px."""

    rng = np.random.default_rng(seed)
    canvas = np.full((720, 960), 255, np.uint8)
    for k in range(24):
        side = rng.uniform(40, 110)
        centre = np.array([80 + 160 * (k % 6), 90 + 180 * (k // 6)]) + rng.uniform(-20, 20, 2)
        corners = _tag_corners(side, rng.uniform(0, 90), rng.uniform(0, 0.2)) - np.array(_SIZE) / 2 - 0.37 + centre
        marker = cv2.aruco.generateImageMarker(DICTIONARY, int(rng.integers(587)), 80, borderBits=1)
        source = np.array([[0, 0], [80, 0], [80, 80], [0, 80]], np.float32) - 0.5
        warp = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
        mask = cv2.warpPerspective(np.ones_like(marker), warp, canvas.shape[::-1], flags=cv2.INTER_NEAREST)
        tag = cv2.warpPerspective(marker, warp, canvas.shape[::-1], flags=cv2.INTER_AREA, borderValue=255)
        canvas = np.where(mask > 0, tag, canvas)
    return cv2.GaussianBlur(canvas, (0, 0), 0.8)


@pytest.mark.parametrize("min_tag_px", [8, 16, 22])
def test_option_never_changes_which_tags_are_read(min_tag_px: int) -> None:
    # Every pass decides what to read on the corners the option-off run has (coverage of later candidates, duplicates,
    # lattice support); the fitted corners replace them only at the end, so the reads are the same tags. Each fitted
    # tag is read again at its fitted corners, which moves one tag's decision margin on these boards.
    # No corner, in the returned order, moves more than 0.5 px (measured 0.315 px).
    margins = 0
    for seed in range(4):
        image = _board(seed)
        with (
            closing(NapaDetector(min_tag_px=min_tag_px)) as off_detector,
            closing(NapaDetector(min_tag_px=min_tag_px, fit_tag_edges=True)) as on_detector,
        ):
            off, on = off_detector.detect(image), on_detector.detect(image)
        assert [(d.tag_id, d.hamming) for d in off] == [(d.tag_id, d.hamming) for d in on]
        assert 0 < max(np.linalg.norm(a.corners - b.corners, axis=1).max() for a, b in zip(off, on, strict=True)) <= 0.5
        margins += sum(a.decision_margin != b.decision_margin for a, b in zip(off, on, strict=True))
    assert margins > 0


@pytest.mark.parametrize(
    "options",
    [
        {"fine_search": True},
        {"recover_shadows": True},
        {"align_corners": True},
        {"recover_small_tags": True, "soft_decode": True, "fine_search": True, "recover_shadows": True},
    ],
    ids=["fine-search", "shadows", "align-corners", "all-passes"],
)
def test_option_combines_with_the_other_passes(options: dict) -> None:
    # The same boards with the options that add passes or move corners: the same reads, some of them fitted.
    fitted = 0
    for seed in range(4):
        off, on = _pair(_board(seed), min_tag_px=22, **options)
        assert [(d.tag_id, d.hamming) for d in off] == [(d.tag_id, d.hamming) for d in on]
        moves = [np.linalg.norm(a.corners - b.corners, axis=1).max() for a, b in zip(off, on, strict=True)]
        assert max(moves) <= 0.5
        fitted += np.count_nonzero(moves)
    assert fitted >= 8


@pytest.mark.parametrize("k1", [None, -0.01], ids=["no-camera", "camera"])
def test_worker_threads_fit_like_one_thread(k1: float | None) -> None:
    # Four threads give the exact one-thread fitted corners on a multi-tag board.
    image = _board(5)
    options = {"min_tag_px": 16}
    if k1 is not None:
        options["camera"] = (_CAMERA[0], np.array([k1, 0, 0, 0]))
    with (
        closing(NapaDetector(**options)) as off_detector,
        closing(NapaDetector(fit_tag_edges=True, **options)) as one,
        closing(NapaDetector(fit_tag_edges=True, threads=4, **options)) as four,
    ):
        off, single, threaded = off_detector.detect(image), one.detect(image), four.detect(image)
    assert [d.tag_id for d in threaded] == [d.tag_id for d in single] == [d.tag_id for d in off]
    for a, b in zip(single, threaded, strict=True):
        assert (a.hamming, a.decision_margin) == (b.hamming, b.decision_margin)
        np.testing.assert_array_equal(a.corners, b.corners)
    assert sum(not np.array_equal(a.corners, b.corners) for a, b in zip(off, single, strict=True)) >= 4


def test_lattice_reads_are_fitted() -> None:
    # On this grid of touching tags the board-lattice pass of split_touching reads 24 of the 36; its reads are fitted
    # like every other pass's (without its note they kept the option-off corners).
    image, _ = _aprilgrid(list(range(100, 136)), columns=6, tag_px=90, angle_deg=25.0)
    options = {"min_tag_px": 32, "max_detections": 128, "split_touching": True, "recover_shadows": False}
    with (
        closing(NapaDetector(**options)) as off_detector,
        closing(NapaDetector(fit_tag_edges=True, **options)) as on_detector,
    ):
        off, on = off_detector.detect(image), on_detector.detect(image)
    assert [d.tag_id for d in off] == [d.tag_id for d in on] and len(on) == 36
    assert all(not np.array_equal(a.corners, b.corners) for a, b in zip(off, on, strict=True))


def test_small_recovery_reads_are_fitted() -> None:
    # A 36 px tag under min_tag_px with two payload and two border cells inverted: only the recover_small_tags replay
    # reads it, with both bits corrected, and its read is fitted like every other pass's while keeping the recovery
    # guards intact.
    pattern = np.full((10, 10), 255, np.uint8)
    pattern[1:9, 1:9] = cv2.aruco.generateImageMarker(DICTIONARY, 226, 8, borderBits=1)
    for row, column in [(3, 3), (5, 6), (8, 5), (1, 2)]:
        pattern[row, column] ^= 255
    truth = _tag_corners(36, 10, 0.2)
    image = _render(226, truth, sigma=0.4, gain=0.5, pattern=pattern)
    options = {"min_tag_px": 96, "max_hamming": 2}
    with closing(NapaDetector(**options)) as plain:
        assert plain.detect(image) == []
    options |= {"recover_small_tags": True}
    with (
        closing(NapaDetector(**options)) as off_detector,
        closing(NapaDetector(fit_tag_edges=True, **options)) as on_detector,
    ):
        off, on = off_detector.detect(image), on_detector.detect(image)
    assert [(d.tag_id, d.hamming) for d in off] == [(d.tag_id, d.hamming) for d in on] == [(226, 2)]
    assert not np.array_equal(on[0].corners, off[0].corners)
    assert _errors(on[0], truth).max() < 0.4 * _errors(off[0], truth).max()  # measured 0.0518 -> 0.0177 px
    assert 0 < on[0].corner_noise_px < 0.1

    # One bright pixel on the border leaves the fitted corners one dark border cell short of what a recovery needs, so
    # the recovery guard must reject the edge fit and keep the ordinary corners.
    guarded = image.copy()
    guarded[176, 230] = 82
    with (
        closing(NapaDetector(**options)) as off_detector,
        closing(NapaDetector(fit_tag_edges=True, **options)) as on_detector,
    ):
        g_off, g_on = off_detector.detect(guarded), on_detector.detect(guarded)
    assert [(d.tag_id, d.hamming) for d in g_off] == [(d.tag_id, d.hamming) for d in g_on] == [(226, 2)]
    np.testing.assert_array_equal(g_on[0].corners, g_off[0].corners)
    assert g_on[0].corner_noise_px == 0.2


def test_auto_split_memo_replay_keeps_fitted_corners() -> None:
    image, _ = _aprilgrid(list(range(100, 136)), columns=6, tag_px=90, angle_deg=25.0)
    options = {"min_tag_px": 32, "max_detections": 128, "split_touching": "auto", "recover_shadows": False}
    with (
        closing(NapaDetector(**options)) as off_det,
        closing(NapaDetector(fit_tag_edges=True, **options)) as one,
        closing(NapaDetector(fit_tag_edges=True, threads=4, **options)) as four,
    ):
        off = off_det.detect(image)
        first_1, second_1 = one.detect(image), one.detect(image)
        first_4, second_4 = four.detect(image), four.detect(image)
    assert len(first_1) == len(off) == 36
    for reads in (second_1, first_4, second_4):
        assert [(d.tag_id, d.hamming) for d in reads] == [(d.tag_id, d.hamming) for d in first_1]
        for a, b in zip(first_1, reads, strict=True):
            np.testing.assert_array_equal(a.corners, b.corners)
    assert all(not np.array_equal(a.corners, b.corners) for a, b in zip(off, second_1, strict=True))


def test_shadow_and_fine_search_recoveries_are_fitted() -> None:
    # A uniformly dim tag beside a bright region that only recover_shadows finds.
    bright, _ = scene(137, 96, angle_deg=17)
    dim = (bright * 0.35).astype(np.uint8)
    dim[:, 385:] = 250
    with closing(NapaDetector(min_tag_px=16, recover_shadows=False)) as plain:
        assert plain.detect(dim) == []
    with (
        closing(NapaDetector(min_tag_px=16, recover_shadows=True)) as off_s,
        closing(NapaDetector(min_tag_px=16, recover_shadows=True, fit_tag_edges=True)) as on_s,
        closing(NapaDetector(min_tag_px=16, recover_shadows=True, fit_tag_edges=True, threads=4)) as on_s4,
    ):
        s_off, s_on, s_on4 = off_s.detect(dim), on_s.detect(dim), on_s4.detect(dim)
    assert [d.tag_id for d in s_off] == [d.tag_id for d in s_on] == [d.tag_id for d in s_on4] == [137]
    np.testing.assert_array_equal(s_on[0].corners, s_on4[0].corners)
    assert not np.array_equal(s_on[0].corners, s_off[0].corners)

    # A tag whose quiet zone bridges to a nearby dark bar on the coarse grid, so only fine_search recovers it.
    corners = _tag_corners(32, 0, 0.0)
    fine_img = _render(33, corners, sigma=0.5)
    x1 = int(np.ceil(corners[:, 0].max()))
    y0, y1 = int(np.floor(corners[:, 1].min())), int(np.ceil(corners[:, 1].max()))
    fine_img[y0:y1, x1 + 1 : x1 + 13] = 20
    opts = {"min_tag_px": 22, "split_touching": False}
    with closing(NapaDetector(fine_search=False, **opts)) as plain_f:
        assert plain_f.detect(fine_img) == []
    with (
        closing(NapaDetector(fine_search=True, **opts)) as off_f,
        closing(NapaDetector(fine_search=True, fit_tag_edges=True, **opts)) as on_f,
        closing(NapaDetector(fine_search=True, fit_tag_edges=True, threads=4, **opts)) as on_f4,
    ):
        f_off, f_on, f_on4 = off_f.detect(fine_img), on_f.detect(fine_img), on_f4.detect(fine_img)
    assert [d.tag_id for d in f_off] == [d.tag_id for d in f_on] == [d.tag_id for d in f_on4] == [33]
    np.testing.assert_array_equal(f_on[0].corners, f_on4[0].corners)
    assert not np.array_equal(f_on[0].corners, f_off[0].corners)


def test_fit_improves_corners_with_camera_gamma() -> None:
    corners = _tag_corners(140, 21)
    light = (_render(58, corners, sigma=1.2) / 255.0) ** 2.2
    encoded = np.rint(255 * cv2.GaussianBlur(light, (0, 0), 1.0) ** (1 / 2.2)).astype(np.uint8)
    off, on = _pair(encoded, camera_gamma=2.2)
    assert [d.tag_id for d in on] == [d.tag_id for d in off] == [58]
    assert not np.array_equal(on[0].corners, off[0].corners)
    assert _errors(on[0], corners).max() < _errors(off[0], corners).max()

    # Multiple eligible tags under camera_gamma exercise the serial fallback when threads > 1.
    tiled = np.hstack([encoded, encoded])
    with (
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True, camera_gamma=2.2)) as one,
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True, camera_gamma=2.2, threads=4)) as four,
    ):
        single, threaded = one.detect(tiled), four.detect(tiled)
    assert len(single) == len(threaded) == 2
    for a, b in zip(single, threaded, strict=True):
        assert (a.tag_id, a.hamming, a.decision_margin) == (b.tag_id, b.hamming, b.decision_margin)
        np.testing.assert_array_equal(a.corners, b.corners)


def test_fit_improves_corners_with_camera_gamma_and_lens() -> None:
    k1 = -0.12
    corners = _tag_corners(140, 21) + np.array([60.0, -40.0])
    truth = _distort(corners, k1)
    light = _render(58, corners, sigma=0.8, k1=k1) / 255.0
    encoded = np.rint(255 * np.clip(light, 0, 1) ** (1 / 2.2)).astype(np.uint8)
    camera = (_CAMERA[0], np.array([k1, 0, 0, 0]))
    off, on = _pair(encoded, camera=camera, camera_gamma=2.2)
    assert [d.tag_id for d in on] == [d.tag_id for d in off] == [58]
    assert not np.array_equal(on[0].corners, off[0].corners)
    assert _errors(on[0], truth).max() < _errors(off[0], truth).max()


def test_max_detections_cap_keeps_identical_fitted_corners() -> None:
    image = _board(5)
    with (
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True, max_detections=64)) as full,
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True, max_detections=8, threads=4)) as capped,
    ):
        all_reads = full.detect(image)
        with pytest.warns(RuntimeWarning, match="max_detections"):
            kept = capped.detect(image)
    assert len(all_reads) > 8 and len(kept) == 8
    for a, b in zip(all_reads[:8], kept, strict=True):
        assert (a.tag_id, a.hamming, a.decision_margin) == (b.tag_id, b.hamming, b.decision_margin)
        np.testing.assert_array_equal(a.corners, b.corners)


@pytest.mark.parametrize(
    ("macro", "value", "documented"),
    [
        ("NAPA_EDGE_MOVE_PX", 1.0, "more than 1 px"),
        ("NAPA_EDGE_MOVE_WIDTHS", 0.4, "more than 0.4 of the widest edge's width"),
        ("NAPA_EDGE_EARLY_MOVE", 1.2, "over 1.2 times its limit already refuses"),
        ("NAPA_EDGE_MAX_INSET", 0.5, "half an edge width"),
        ("NAPA_EDGE_OUTER_MISFIT_PX", 0.08, "more than 0.08 px off to one side"),
        ("NAPA_EDGE_INNER_MISFIT_PX", 0.10, "more than 0.1 px"),
        ("NAPA_EDGE_SUPPORT_PX", 0.08, "0.08 px plus four"),
        ("NAPA_EDGE_SUPPORT_SE", 4, "four of their standard errors"),
        ("NAPA_EDGE_AGREE_PX", 0.14, "0.14 px"),
        ("NAPA_EDGE_LOCATE_PX", 0.5, "standard error of 0.5 px"),
        ("NAPA_EDGE_MIN_CELL_PX", 3, "under 3 px"),
        ("NAPA_BLUR_SMALL_CELL_PX", 4, "under 4 px"),
        ("NAPA_BLUR_MIN_CELL_PX", 1.5, "under 1.5 px"),
        ("NAPA_EDGE_MAX_CELLS", 3, "wider than 3 cells"),
        ("NAPA_EDGE_BOW_PX", 0.035, "bow past 0.035 px"),
        ("NAPA_EDGE_CLUTTERED", 0.25, "more than a quarter of the rows"),
        ("NAPA_BLUR_SETTLED_PX", 0.2, "over 0.2 px"),
        ("NAPA_BLUR_RESIDUAL", 0.085, "8.5% of the tag's contrast"),
        ("NAPA_BLUR_STRAY_PX", 0.2, "strays more than 0.2 px"),
        ("NAPA_BLUR_STRAY_SD", 0.02, "2% of the blur's rms radius"),
        ("NAPA_BLUR_MOVE_PX", 1.5, "more than 1.5 px"),
        ("NAPA_BLUR_THIN_FAR_PX", 1.0, "moved a corner more than 1 px"),
        ("NAPA_BLUR_THIN_NEAR_PX", 0.3, "moved none more than 0.3 px"),
        ("NAPA_BLUR_THIN_OVER", 1.1, "over 1.1 times its limit"),
        ("NAPA_BLUR_FULL_OVER", 1.3, "over 1.3 times its limit"),
    ],
)
def test_documented_limits_are_the_core_s(macro: str, value: float, documented: str) -> None:
    root = Path(__file__).resolve().parents[1]
    core = root / "src/napa_vision/_native/core"
    source = "".join((core / name).read_text(encoding="utf-8") for name in ("tag_edges.c", "tag_edge_blur.c"))
    found = re.findall(rf"^#define {macro} ([\d.]+)", source, re.MULTILINE)
    assert [float(number) for number in found] == [value]
    refusals = (root / "docs/how-it-works.md").read_text(encoding="utf-8").split("The ordinary corners stay when")[1]
    assert documented in " ".join(refusals.split())


def test_option_off_keeps_the_detector_s_corners() -> None:
    """The corners of the detector before the option existed, on a tag the fit moves."""

    before = [
        (232.96813790224553, 95.82166247898459),
        (337.9508292611577, 176.091233282489),
        (253.09599371608033, 277.2365072934937),
        (155.83660299542774, 187.75565899551214),
    ]
    image = _render(5, _tag_corners(120, 40), sigma=1.0, gain=1.3)
    with (
        closing(NapaDetector(min_tag_px=16)) as default,
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=False)) as off,
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True)) as fitted,
    ):
        assert default.fit_tag_edges is False
        found = [detector.detect(image) for detector in (default, off, fitted)]
    assert [[(d.tag_id, d.hamming, d.decision_margin) for d in reads] for reads in found] == [[(5, 0, 216.0)]] * 3
    for reads in found[:2]:
        np.testing.assert_allclose(reads[0].corners, before, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(found[0][0].corners, found[1][0].corners)
    assert np.abs(found[2][0].corners - before).max() > 0.01


def _noisy(image: np.ndarray, seed: int, sd: float = 3.0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sd, image.shape)
    return np.clip(np.rint(image + noise), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(("side", "gain"), [(16, 1.0), (22, 1.0), (22, 1.4), (30, 1.0)])
def test_small_tags_are_fitted_to_their_whole_picture(side: float, gain: float) -> None:
    # Cells of 2 to 3.75 px. Measured medians: 0.065 -> 0.024, 0.042 -> 0.020, 0.134 -> 0.032 (clipped), 0.033 -> 0.017.
    before, after = [], []
    for seed in range(12):
        truth = _tag_corners(side, 10 + 5 * seed)
        image = _noisy(_render(99, truth, sigma=0.6, gain=gain), seed)
        off, on = _pair(image, min_tag_px=8)
        assert [d.tag_id for d in off] == [d.tag_id for d in on] == [99]
        before.append(_errors(off[0], truth).max()), after.append(_errors(on[0], truth).max())
    assert np.median(after) < (0.8 if side == 30 else 0.6) * np.median(before)


def test_small_clipped_tags_are_fitted() -> None:
    # White far past 255: its flat pixels tell only that, and taken as readings put the median corner 0.043 px off.
    after = []
    with closing(NapaDetector(min_tag_px=8, fit_tag_edges=True)) as detector:
        for seed in range(10):
            truth = _tag_corners(20, 8 + 7 * seed)
            [tag] = detector.detect(_noisy(_render(99, truth, sigma=0.9, gain=1.4), seed, sd=2.0))
            after.append(_errors(tag, truth).max())
            assert 0 < tag.corner_noise_px < 0.1
    assert np.median(after) < 0.03  # measured 0.020 px


@pytest.mark.parametrize("side", [22, 30, 60, 120])
def test_corner_noise_matches_the_corners_error(side: float) -> None:
    # For small tags and for both fits. Measured means: 0.85, 0.84, 0.90, 0.71.
    with closing(NapaDetector(min_tag_px=16, fit_tag_edges=True)) as detector:
        ratios = []
        for seed in range(40):
            truth = _tag_corners(side, 10 + 1.7 * seed)
            [tag] = detector.detect(_noisy(_render(99, truth, sigma=0.7), seed))
            assert 0 < tag.corner_noise_px < 0.1
            ratios.append(((tag.corners - truth) ** 2).mean() / tag.corner_noise_px**2)
    assert 0.3 < np.mean(ratios) < 1.5


def test_corner_noise_follows_its_tag() -> None:
    image = _board(5)
    with (
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True)) as single,
        closing(NapaDetector(min_tag_px=16, fit_tag_edges=True, threads=4)) as threaded,
        closing(NapaDetector(min_tag_px=16)) as plain,
    ):
        known, shared, ordinary = (detector.detect(image) for detector in (single, threaded, plain))
    assert len(known) > 8 and len({tag.corner_noise_px for tag in known}) > 8
    assert [(t.tag_id, t.corner_noise_px) for t in known] == [(t.tag_id, t.corner_noise_px) for t in shared]
    assert all(tag.corner_noise_px is None for tag in ordinary)


def test_corner_noise_belongs_to_its_tag() -> None:
    # A sharp tag, a small noisy one and one no fit takes, in every order: each keeps the noise it has alone.
    crops = {
        99: _render(99, _tag_corners(120, 12), sigma=0.7),
        7: _noisy(_render(7, _tag_corners(24, 25), sigma=0.8), 3, sd=6.0),
        311: _render(311, _tag_corners(150, -23), sigma=0.8, strip=(1.0, 4.06, 7.0, 4.06)),
    }
    with closing(NapaDetector(min_tag_px=16, fit_tag_edges=True)) as detector:
        alone = {}
        for tag_id, crop in crops.items():
            [tag] = detector.detect(crop)
            assert tag.tag_id == tag_id
            alone[tag_id] = tag.corner_noise_px
        assert alone[311] == 0.2 and 4 * alone[99] < alone[7] < 0.1
        for order in itertools.permutations(crops):
            tags = detector.detect(np.hstack([crops[tag_id] for tag_id in order]))
            assert {tag.tag_id: tag.corner_noise_px for tag in tags} == pytest.approx(alone, rel=0.05)


def _sloped(image: np.ndarray, truth: np.ndarray, angle: float, darkest: float) -> np.ndarray:
    """The light falls from 1 on one side of the tag to `darkest` on the other."""
    ys, xs = np.mgrid[: image.shape[0], : image.shape[1]]
    along = xs * np.cos(angle) + ys * np.sin(angle)
    ends = truth @ [np.cos(angle), np.sin(angle)]
    return image * np.clip(1 - (1 - darkest) * (along - ends.min()) / np.ptp(ends), 0.1, 1.2)


@pytest.mark.parametrize("side", [18, 28, 36, 48])
@pytest.mark.parametrize("darkest", [0.7, 0.5])
def test_light_that_slopes_over_a_tag_does_not_move_its_corners(side: float, darkest: float) -> None:
    before, after, ratios = [], [], []
    with (
        closing(NapaDetector(min_tag_px=8)) as plain,
        closing(NapaDetector(min_tag_px=8, fit_tag_edges=True)) as fitting,
    ):
        for seed in range(12):
            truth = _tag_corners(side, 8 + 7 * seed)
            light = _sloped(_render(99, truth, sigma=0.9), truth, 0.5 * seed, darkest)
            image = _noisy(light, seed, sd=1.5)
            [off], [on] = plain.detect(image), fitting.detect(image)
            before.append(_errors(off, truth).max()), after.append(_errors(on, truth).max())
            ratios.append(np.sqrt(((on.corners - truth) ** 2).mean()) / on.corner_noise_px)
    # Measured medians 0.017 to 0.027 px, and no more than 0.012 px over the ordinary corners: taking the light for even
    # put the worst 0.25 to 0.8 px over them, 7 to 9 times the noise it stated.
    assert np.all(np.array(after) < np.array(before) + 0.05)
    assert np.median(after) < 0.04
    assert max(ratios) < 3


def test_corner_noise_grows_under_a_shadow() -> None:
    # The fit's light is a slope; a shadow's edge across the tag is not, and its noise must say so.
    ratios = []
    with closing(NapaDetector(min_tag_px=8, fit_tag_edges=True)) as detector:
        for seed in range(24):
            truth = _tag_corners(30 + seed, 8 + 7 * seed)
            ys, xs = np.mgrid[: _SIZE[1], : _SIZE[0]] - truth.mean(0)[::-1, None, None]
            along = (xs * np.cos(seed) + ys * np.sin(seed)) / (0.15 * (30 + seed))
            light = _render(99, truth, sigma=0.9) * (1 - 0.2 * (1 + np.tanh(along)))
            [tag] = detector.detect(_noisy(light, seed, sd=1.5))
            ratios.append(np.sqrt(((tag.corners - truth) ** 2).mean()) / tag.corner_noise_px)
    assert np.median(ratios) < 2.5 and np.percentile(ratios, 90) < 3.2  # measured 1.8 and 2.7; 3.7 and 4.3 without it


def test_corners_no_fit_took_have_a_typical_noise() -> None:
    with closing(NapaDetector(min_tag_px=16, fit_tag_edges=True)) as detector:
        [tag] = detector.detect(_corner_outside_frame())
    assert tag.corner_noise_px == 0.2


def test_corner_noise_call_reports_the_last_detection_only() -> None:
    image = np.ascontiguousarray(_board(5))
    height, width = image.shape
    with closing(NapaDetector(min_tag_px=16, fit_tag_edges=True)) as detector:
        library, handle, fit_edges = detector._library, detector._handle, 8
        params, rows = napa_detector._Params(16, 0, 20, 22, 25, 0), (napa_detector._Detection * 64)()
        noise = (ctypes.c_double * 64)()

        def detect(options: int, stride: int = width) -> int:
            return library.napa_detect_options(
                handle, image.ctypes.data, width, height, stride, ctypes.byref(params), rows, 64, 0, 0, options
            )

        count = detect(fit_edges)
        assert count > 8 and library.napa_corner_noise(handle, noise, 64) == count
        every = noise[:count]
        assert min(every) > 0 and noise[count] == 0
        noise[2] = -1
        assert library.napa_corner_noise(handle, noise, 2) == 2 and noise[:3] == [*every[:2], -1]
        assert library.napa_corner_noise(handle, None, 0) == 0
        for bad in ((None, noise, 64), (handle, None, 64), (handle, noise, -1)):
            assert library.napa_corner_noise(*bad) == -1

        assert detect(0) == count and library.napa_corner_noise(handle, noise, 64) == 0
        for options, stride in ((fit_edges | 1 << 20, width), (fit_edges, width - 1)):
            assert detect(fit_edges) == count
            assert detect(options, stride) < 0 and library.napa_corner_noise(handle, noise, 64) == 0


def test_keyword_is_a_tag36h11_bool() -> None:
    with pytest.raises(ValueError, match="fit_tag_edges must be True or False"):
        NapaDetector(fit_tag_edges=1)
    with pytest.raises(ValueError, match="fit_tag_edges is calibrated for tag36h11 only"):
        NapaDetector(family="tag25h9", fit_tag_edges=True)
    with closing(NapaDetector(fit_tag_edges=True)) as detector:
        assert detector.fit_tag_edges is True


def test_fit_tag_edges_rejects_a_library_without_the_option(monkeypatch) -> None:
    library = napa_detector._library()
    destroyed = []

    class OlderOptions:
        def __getattr__(self, name):
            return getattr(library, name)

        def napa_detect_options(self, *args):
            assert args[-1] == napa_detector._OPTION_FIT_TAG_EDGES
            return -1

        def napa_destroy(self, handle):
            destroyed.append(handle)
            library.napa_destroy(handle)

    monkeypatch.setattr(napa_detector, "_library", lambda: OlderOptions())
    with pytest.raises(napa_detector.NativeLibraryError, match="fit_tag_edges.*rebuild"):
        NapaDetector(fit_tag_edges=True)
    assert len(destroyed) == 1
