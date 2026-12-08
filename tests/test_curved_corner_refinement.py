from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector
from napa_vision import tags as tag_art
from tests.test_napa_detector import _scene


@pytest.mark.parametrize(
    "fixture,tag_id,limit",
    [("local-edge-motion-blurred-535.npz", 535, 3.1), ("local-edge-fisheye-466.npz", 466, 5.0)],
)
def test_extrapolated_corner_follows_nearby_edges(fixture: str, tag_id: int, limit: float) -> None:
    # Cropped synthetic tags with projected vertex truth. On the blurred edge an unsupported
    # extrapolation misses by 5.02 px. On the bowed edge discarding a supported one misses by 6.31 px.
    with np.load(Path(__file__).parent / "fixtures" / fixture) as data:
        image, corners = data["image"], data["corners"]
        camera = (data["camera_matrix"], data["distortion"]) if "camera_matrix" in data else None
    detector = NapaDetector(min_tag_px=22, min_contrast=8, camera=camera)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [(o.tag_id, o.hamming) for o in observations] == [(tag_id, 0)]
    observed = observations[0].corners
    error = min(np.abs(np.roll(observed, k, axis=0) - corners).max() for k in range(4))
    assert error < limit


@pytest.mark.parametrize("minimum", [16, 32])
@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("radial", [0.0, 0.2], ids=["straight", "curved"])
def test_radially_warped_tag_corners(minimum: int, recovery: bool, radial: float) -> None:
    # Own artwork, 4x4 area sampling, integer pixel centers. Truth uses the analytic forward
    # radial map of the square's vertices; it is independent of the detector's curve fit.
    fixture = Path(__file__).parent / "fixtures" / f"radial-tag23-{radial:.1f}.npz"
    with np.load(fixture) as data:
        image, expected, tag_id = data["image"], data["corners"], int(data["tag_id"])
    detector = NapaDetector(min_tag_px=minimum, recover_shadows=recovery, split_touching=recovery)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [tag_id]
    # Compare physical vertices independently of the artwork's canonical starting corner.
    error = min(
        np.linalg.norm(observations[0].corners - np.roll(expected, shift, axis=0), axis=1).max() for shift in range(4)
    )
    assert error < (0.02 if radial == 0 else 0.5)  # measured 0.0033 px (0.0) and 0.254 px (0.2)


def _warped(side: int, angle: float, k: float) -> tuple[np.ndarray, np.ndarray]:
    image, corners = _scene(42, side, angle_deg=angle)
    height, width = image.shape[:2]
    center, scale = np.array([width / 2, height / 2]), max(width, height) / 2
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    grow = 1 + k * (((xs - center[0]) / scale) ** 2 + ((ys - center[1]) / scale) ** 2)
    light = cv2.remap(
        image.astype(np.float32) / 255,
        np.float32(center[0] + (xs - center[0]) * grow),
        np.float32(center[1] + (ys - center[1]) * grow),
        cv2.INTER_CUBIC,
    )
    light = cv2.GaussianBlur(light.astype(np.float64), (0, 0), 0.8)
    encoded = np.clip(np.rint(255 * (0.08 + 0.72 * light) ** (1 / 2.2)), 0, 255).astype(np.uint8)
    expected = []
    for corner in np.asarray(corners, float):
        point = corner.copy()
        for _ in range(30):
            offset = (point - center) / scale
            point = center + (corner - center) / (1 + k * (offset @ offset))
        expected.append(point)
    return encoded, np.array(expected)


@pytest.mark.parametrize(
    "angle,k,limit,fixture",
    [
        (20.0, 0.1, 0.3, None),
        (20.0, 0.2, 0.55, None),
        (35.0, 0.2, 0.7, None),
        pytest.param(20.0, 0.1, 0.3, "bowed-gamma-small-refit.npz", id="frozen-opencv47"),
    ],
)
def test_bowed_gamma_tag_corners_follow_their_edges(angle: float, k: float, limit: float, fixture: str | None) -> None:
    # Bowed enough that a whole-side fit misses the corners, and gamma-encoded so the half level is off the edge.
    if fixture is None:
        image, expected = _warped(240, angle, k)
    else:
        # _warped(240, 20, 0.1) under OpenCV 4.7; later interpolation changes hide the small-refit regression.
        with np.load(Path(__file__).parent / "fixtures" / fixture) as data:
            image, expected = data["image"], data["truth"]
    detector = NapaDetector(min_tag_px=32)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [42]
    error = min(
        np.linalg.norm(observations[0].corners - np.roll(expected, shift, axis=0), axis=1).max() for shift in range(4)
    )
    assert error < limit


def _frame_corners(rng: np.random.Generator, side: int, overhang: float, edge: int) -> np.ndarray:
    width, height = 640, 480
    angle = rng.uniform(0.12, 0.55) * rng.choice([-1, 1])
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * side @ turn
    corners += rng.uniform(-0.05, 0.05, (4, 2)) * side
    low, high = corners.min(0), corners.max(0)
    along = rng.uniform(0.35, 0.65)
    return (
        corners
        + {
            0: [-overhang - low[0], along * height],
            1: [width + overhang - high[0], along * height],
            2: [along * width, -overhang - low[1]],
            3: [along * width, height + overhang - high[1]],
        }[edge]
    )


def _tag_art(cell: int) -> np.ndarray:
    art = cv2.resize(tag_art.tag_image(57).astype(np.uint8), (10 * cell, 10 * cell), interpolation=cv2.INTER_NEAREST)
    return cv2.copyMakeBorder(art, 2 * cell, 2 * cell, 2 * cell, 2 * cell, cv2.BORDER_CONSTANT, value=255)


def _crossing_frame(
    rng: np.random.Generator, side: float, overhang: float, edge: int, noise: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    width, height, scale, cell = 640, 480, 4, 32
    corners = _frame_corners(rng, side, overhang, edge)
    black = np.float32([[3, 3], [11, 3], [11, 11], [3, 11]]) * cell - 0.5
    warp = cv2.getPerspectiveTransform(black, np.float32(corners * scale - 0.5))
    fine = cv2.warpPerspective(
        _tag_art(cell), warp, (width * scale, height * scale), flags=cv2.INTER_LINEAR, borderValue=90
    )
    image = cv2.GaussianBlur(
        cv2.resize(fine, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 0.7
    )
    return np.clip(image + rng.normal(0, noise, (height, width)), 0, 255).astype(np.uint8), corners - 0.5


@pytest.mark.parametrize("side,overhang,limit", [(80, 1.0, 1.5), (80, 2.0, 2.5), (128, 2.0, 1.5)])
def test_straight_tags_cut_by_the_frame_do_not_extrapolate_a_curve(side: int, overhang: float, limit: float) -> None:
    # A side cut by the frame has no samples at its true end; a curve fitted to the rest bends freely past it.
    rng = np.random.default_rng(20261109)
    detector = NapaDetector(max_detections=16)
    worst = 0.0
    try:
        for trial in range(120):
            image, expected = _crossing_frame(rng, side, overhang, trial % 4)
            found = [observation for observation in detector.detect(image) if observation.tag_id == 57]
            assert len(found) == 1, (side, overhang, trial)
            errors = min(
                np.linalg.norm(found[0].corners - np.roll(expected, shift, axis=0), axis=1).max() for shift in range(4)
            )
            worst = max(worst, float(errors))
    finally:
        detector.close()
    assert worst < limit


@pytest.mark.parametrize("noise", [6.0, 10.0])
def test_small_straight_tags_at_the_frame_take_no_lens_from_noise(noise: float) -> None:
    # One corner half a pixel inside the frame makes a small tag eligible for the shared radial lens estimate, and its
    # noisy sides must not pass for a bow. Straight fits keep these corners near 0.3 px;
    # a spurious lens estimate can move them 1-2 px.
    rng = np.random.default_rng(20261117)
    detector = NapaDetector(max_detections=16)
    worst = 0.0
    try:
        for trial in range(48):
            image, expected = _crossing_frame(rng, rng.uniform(24, 40), -1.0, trial % 4, noise)
            found = [observation for observation in detector.detect(image) if observation.tag_id == 57]
            assert len(found) == 1, (noise, trial)
            errors = min(
                np.linalg.norm(found[0].corners - np.roll(expected, shift, axis=0), axis=1).max() for shift in range(4)
            )
            worst = max(worst, float(errors))
    finally:
        detector.close()
    assert worst < 0.5


def test_straight_tag_nearly_parallel_to_frame_keeps_its_corners() -> None:
    # Mixing gradient centroids with intensity crossings can invent a lens on this straight tag.
    fixture = Path(__file__).parent / "fixtures" / "straight-frame-cut-shallow.npz"
    with np.load(fixture) as data:
        image, expected, tag_id = data["image"], data["truth"], int(data["tag_id"])
    detector = NapaDetector(max_detections=16)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [tag_id]
    error = min(
        np.linalg.norm(observations[0].corners - np.roll(expected, shift, axis=0), axis=1).max() for shift in range(4)
    )
    assert error < 0.1


def _bowed_crossing_frame(
    rng: np.random.Generator, side: int, overhang: float, edge: int, k: float, *, blur_before_crop: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    width, height, scale, cell, pad = 640, 480, 3, 32, 240
    halo = 16 if blur_before_crop else 0
    corners = _frame_corners(rng, side, overhang, edge)
    center, radius = np.array([width / 2, height / 2]), max(width, height) / 2

    def bend(points: np.ndarray) -> np.ndarray:
        offset = points - center
        return center + offset * (1 + k * ((offset / radius) ** 2).sum(-1, keepdims=True))

    black = np.float32([[3, 3], [11, 3], [11, 11], [3, 11]]) * cell - 0.5
    warp = cv2.getPerspectiveTransform(black, np.float32((bend(corners) + pad) * scale - 0.5))
    flat = cv2.warpPerspective(
        _tag_art(cell),
        warp,
        ((width + 2 * pad) * scale, (height + 2 * pad) * scale),
        flags=cv2.INTER_LINEAR,
        borderValue=90,
    ).astype(np.float32)
    ys, xs = np.mgrid[-halo * scale : (height + halo) * scale, -halo * scale : (width + halo) * scale]
    source = bend(np.dstack(((xs + 0.5) / scale, (ys + 0.5) / scale)))
    image = cv2.remap(
        flat,
        np.float32((source[..., 0] + pad) * scale - 0.5),
        np.float32((source[..., 1] + pad) * scale - 0.5),
        cv2.INTER_LINEAR,
    )
    image = cv2.GaussianBlur(
        cv2.resize(image, (width + 2 * halo, height + 2 * halo), interpolation=cv2.INTER_AREA), (0, 0), 0.8
    )
    if halo:
        image = image[halo:-halo, halo:-halo]
    return np.clip(image + rng.normal(0, 2.0, (height, width)), 0, 255).astype(np.uint8), corners - 0.5


def test_a_side_cut_by_the_frame_takes_its_bow_from_the_others() -> None:
    # A shared radial term carries the bow of the fully seen sides onto the cut one.
    rng = np.random.default_rng(20261109)
    detector = NapaDetector(max_detections=16)
    errors = []
    try:
        for trial in range(16):
            image, expected = _bowed_crossing_frame(rng, 128, 2.0, trial % 4, 0.1)
            found = [observation for observation in detector.detect(image) if observation.tag_id == 57]
            if found:
                errors.append(
                    min(
                        np.linalg.norm(found[0].corners - np.roll(expected, shift, axis=0), axis=1).max()
                        for shift in range(4)
                    )
                )
    finally:
        detector.close()
    assert len(errors) == 16
    assert max(errors) < 0.15  # measured median 0.022 px, max 0.064 px


@pytest.mark.parametrize(
    ("fixture_name", "limit"),
    [
        ("pincushion-frame-cut.npz", 0.15),
        ("pincushion-frame-cut-partial.npz", 0.15),
        ("pincushion-frame-cut-physical.npz", 0.15),
        ("barrel-frame-cut-partial.npz", 0.5),
    ],
    ids=["complete", "partial", "physical", "barrel"],
)
def test_lens_distorted_tag_cut_by_frame_keeps_subpixel_corners(fixture_name: str, limit: float) -> None:
    # _bowed_crossing_frame supplies analytic corner truth for both signs of radial distortion.
    # The physical case blurs before cropping; the others retain the original renderer's reflected boundary.
    # Freeze the pixels so interpolation changes between OpenCV versions cannot hide the regression.
    with np.load(Path(__file__).parent / "fixtures" / fixture_name) as fixture:
        image, expected = fixture["image"], fixture["truth"]
    detector = NapaDetector(max_detections=16)
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [57]
    error = min(
        np.linalg.norm(observations[0].corners - np.roll(expected, shift, axis=0), axis=1).max() for shift in range(4)
    )
    assert error < limit  # measured 0.017-0.066 px (pincushion) and 0.339 px (barrel)


def test_large_uncalibrated_tag_with_bowed_sides() -> None:
    # Two quadratic shears give a smooth image warp with an exact inverse. The native
    # binary edges have pixel-wide quantization, and the physical vertices are known.
    side, bend, center = 260, 0.00055, 256.2
    angle = 0.4
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    unit = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    expected = side * unit @ rotation
    expected[:, 0] += bend * expected[:, 1] ** 2
    expected[:, 1] -= bend * expected[:, 0] ** 2
    expected += center

    y, x = np.mgrid[:512, :512] - center
    y += bend * x**2
    x -= bend * y**2
    uv = np.stack([x, y], axis=-1) @ rotation.T
    cells = np.clip(np.floor(uv * (8 / side) + 5).astype(int), 0, 9)
    art = tag_art.tag_image(57)
    image = np.where(art[cells[:, :, 1], cells[:, :, 0]], 225, 29).astype(np.uint8)
    detector = NapaDetector()
    try:
        observations = detector.detect(image)
    finally:
        detector.close()
    assert [observation.tag_id for observation in observations] == [57]
    # tag_image uses the official artwork's 180-degree rotation relative to OpenCV.
    assert np.linalg.norm(observations[0].corners - np.roll(expected, 2, axis=0), axis=1).max() < 0.2


def test_occluded_straight_rim_keeps_native_corners() -> None:
    # Preserve the sampling phase of vk/00288 while storing only its tag patch.
    with np.load(Path(__file__).parent / "fixtures" / "vk-00288-tag181.npz") as data:
        patch, (x, y) = data["image"], data["xy"]
        frame = np.full((480, 640), int(data["background"]), np.uint8)
        frame[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
    (tag,) = NapaDetector(min_tag_px=32).detect(frame)
    assert (tag.tag_id, tag.hamming) == (181, 0)
    truth = [[159.5860, 296.6051], [124.0590, 170.0531], [249.0145, 141.5441], [290.7135, 261.0033]]
    assert np.linalg.norm(tag.corners - truth, axis=1).max() < 0.05
