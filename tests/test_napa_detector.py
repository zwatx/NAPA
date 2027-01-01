from __future__ import annotations

import ctypes
import pickle
import warnings
from decimal import Decimal

import cv2
import numpy as np
import pytest

import napa_vision.napa_detector as napa_detector
from napa_vision import FiducialImageObservation, NapaDetector, NativeLibraryError, VisionProcessor, native_available
from napa_vision.tags import tag_image
from tests._helpers import DICTIONARY, rot90_corners, streaked_scene, worst_corner_error
from tests._helpers import scene as _scene


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_decodes_every_tag_id_with_exact_corner_order(rotation: int) -> None:
    detector = NapaDetector()
    for tag_id in range(0, 587, 1 if rotation == 0 else 7):
        image, corners = _scene(tag_id, 120, angle_deg=90.0 * rotation)
        observations = detector.detect(image)
        assert [observation.tag_id for observation in observations] == [tag_id]
        np.testing.assert_allclose(observations[0].corners, corners, atol=0.35)


@pytest.mark.parametrize("side", [32, 48, 96, 240])
@pytest.mark.parametrize("angle", [0.0, 17.0, 45.0, 71.0])
def test_sub_pixel_corners_across_sizes_and_angles(side: int, angle: float) -> None:
    image, corners = _scene(42, side, angle_deg=angle)
    observations = NapaDetector().detect(image)
    assert [observation.tag_id for observation in observations] == [42]
    assert np.abs(observations[0].corners - corners).max() < 0.25  # measured 0.107 px


@pytest.mark.parametrize(("tag_id", "angle", "tolerance"), [(42, 32, 0.5), (83, 0, 0.6)])
def test_reads_a_tiny_tag_after_pixel_averaging(tag_id: int, angle: int, tolerance: float) -> None:
    # A nine-pixel print, with optical coverage integrated over each output pixel.
    image, corners = _scene(tag_id, 9 * 8, angle_deg=angle, size=(512, 512))
    frame = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    (observation,) = NapaDetector(min_tag_px=8).detect(frame)
    assert observation.tag_id == tag_id
    np.testing.assert_allclose(observation.corners, (corners + 0.5) / 8 - 0.5, atol=tolerance)


@pytest.mark.parametrize("rotate", [False, True])
def test_reads_a_sheared_tag_with_a_narrow_border(rotate: bool) -> None:
    marker = cv2.aruco.generateImageMarker(DICTIONARY, 37, 128)
    source = np.float32([[0, 0], [128, 0], [128, 128], [0, 128]]) - 0.5
    corners = np.float32([[60, 30], [72, 70], [72, 170], [60, 130]])
    # Render at four samples per axis so each native pixel integrates the sheared cells.
    transform = cv2.getPerspectiveTransform(source, (corners + 0.5) * 4 - 0.5)
    fine = cv2.warpPerspective(marker, transform, (640, 800), flags=cv2.INTER_NEAREST, borderValue=255)
    frame = cv2.resize(fine, (160, 200), interpolation=cv2.INTER_AREA)
    if rotate:
        corners = rot90_corners(corners, frame.shape[1])
        frame = np.rot90(frame)
    (observation,) = NapaDetector(min_tag_px=8).detect(frame)
    assert (observation.tag_id, observation.hamming) == (37, 0)
    np.testing.assert_allclose(observation.corners, corners, atol=0.35)  # measured 0.177 px


def test_accepts_colour_and_strided_frames() -> None:
    image, corners = _scene(5, 100)
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    bgra = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    wide = np.zeros((image.shape[0], image.shape[1] * 2), np.uint8)
    wide[:, ::2] = image
    padded = np.full((image.shape[0] + 10, image.shape[1] + 30), 255, np.uint8)
    padded[5:-5, 10:-20] = image
    detector = NapaDetector()
    for frame in (bgr, bgra, wide[:, ::2], padded[5:-5, 10:-20]):
        observations = detector.detect(frame)
        assert [observation.tag_id for observation in observations] == [5]
        np.testing.assert_allclose(observations[0].corners, corners, atol=0.35)


def test_unpickles_observations_written_before_corner_noise_was_added() -> None:
    observation = FiducialImageObservation(7, np.zeros((4, 2)), corner_noise_px=0.2)
    assert pickle.loads(pickle.dumps(observation)).corner_noise_px == 0.2

    del observation.corner_noise_px  # This slot did not exist when v1.1.0 wrote its state.
    restored = pickle.loads(pickle.dumps(observation))
    assert restored.corner_noise_px is None
    assert restored.tag_id == observation.tag_id
    np.testing.assert_array_equal(restored.corners, observation.corners)


def test_detector_reads_padded_native_results_without_numpy_buffer_warning() -> None:
    frame, corners = _scene(42, 120)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "A builtin ctypes object gave a PEP3118 format string", RuntimeWarning)
        with NapaDetector() as detector:
            (observation,) = detector.detect(frame)
    assert (observation.tag_id, observation.hamming) == (42, 0)
    np.testing.assert_allclose(observation.corners, corners, atol=0.35)


def test_rejects_invalid_images_and_parameters() -> None:
    detector = NapaDetector()
    with pytest.raises(ValueError, match="8-bit"):
        detector.detect(np.zeros((64, 64), np.float32))
    with pytest.raises(ValueError, match="grayscale"):
        detector.detect(np.zeros((64, 64, 2), np.uint8))
    assert detector.detect(np.zeros((8, 8), np.uint8)) == []
    with pytest.raises(ValueError, match="30000"):
        detector.detect(np.lib.stride_tricks.as_strided(np.zeros(1, np.uint8), (16, 30001), (0, 0)))
    for kwargs in (
        {"min_tag_px": 4},
        {"max_hamming": 4},
        {"min_contrast": 0},
        {"min_border_cells": 29},
        {"sharpening": 2.0},
        {"max_detections": 0},
        {"min_tag_px": True},
    ):
        with pytest.raises(ValueError):
            NapaDetector(**kwargs)


@pytest.mark.parametrize("sharpening", [None, "0.25", True, np.bool_(False), float("nan"), -0.01, 1.01])
def test_sharpening_rejects_invalid_values(sharpening: object) -> None:
    with pytest.raises(ValueError, match="sharpening must be a number from 0 to 1"):
        NapaDetector(sharpening=sharpening)


@pytest.mark.parametrize("sharpening", [0, 1, 0.5, np.float32(0.25), np.int64(1), Decimal("0.25")])
def test_sharpening_accepts_real_numbers(sharpening: float | Decimal) -> None:
    with NapaDetector(sharpening=sharpening) as detector:
        assert detector._params.sharpening_x100 == round(float(sharpening) * 100)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("soft_decode", True),
        ("recover_small_tags", True),
        ("align_corners", True),
        ("fit_tag_edges", True),
        ("camera_gamma", 2.2),
        ("work_budget", 128),
    ],
)
def test_unknown_family_takes_precedence_over_family_options(option: str, value: bool | int | float) -> None:
    with pytest.raises(ValueError, match="family must be one of tag36h11"):
        NapaDetector(family="tag99h9", **{option: value})


def test_no_false_positives_on_noise_text_and_flat_frames() -> None:
    rng = np.random.default_rng(7)
    detector = NapaDetector()
    frames = [
        np.zeros((480, 640), np.uint8),
        np.full((480, 640), 255, np.uint8),
        rng.integers(0, 256, (480, 640), dtype=np.uint8),
        cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (5, 5), 0),
    ]
    text = np.full((480, 640), 230, np.uint8)
    for row in range(12):
        cv2.putText(text, "NAPA 2468 ## []", (10, 40 * row + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 3)
    frames.append(text)
    checker = np.kron((np.indices((12, 16)).sum(0) % 2) * 255, np.ones((40, 40))).astype(np.uint8)
    frames.append(checker)
    for frame in frames:
        assert detector.detect(frame) == []


def _corrupt(image, cells):
    """Invert whole cells of the 200 px tag centred in a 640x480 _scene (grid rows/cols 0-7)."""

    cell = 200 / 8
    for row, column in cells:
        y0 = int(240 - 100 + row * cell + 4)
        x0 = int(320 - 100 + column * cell + 4)
        patch = image[y0 : y0 + int(cell) - 8, x0 : x0 + int(cell) - 8]
        patch[...] = 255 - patch
    return image


def test_corrects_three_touching_bits_like_an_obstruction() -> None:
    image = _corrupt(_scene(100, 200)[0], ((3, 3), (3, 4), (4, 4)))
    found = NapaDetector().detect(image)
    assert [observation.tag_id for observation in found] == [100]
    assert found[0].hamming == 3
    assert NapaDetector(max_hamming=2).detect(image) == []


def test_rejects_three_scattered_bits_but_corrects_two() -> None:
    # Three wrong cells far apart look like a chance match, not damage: rejected.
    assert NapaDetector().detect(_corrupt(_scene(100, 200)[0], ((2, 2), (4, 5), (6, 3)))) == []
    # Two scattered wrong cells are corrected, as upstream AprilTag does.
    found = NapaDetector().detect(_corrupt(_scene(100, 200)[0], ((2, 2), (6, 5))))
    assert [(observation.tag_id, observation.hamming) for observation in found] == [(100, 2)]


def _toward_threshold(image, cells, fraction):
    """Move whole cells of the 200 px tag centred in a 640x480 _scene to the given fraction of the way past the
    127.5 threshold: positive reads wrong by that much, negative reads right."""

    cell = 200 / 8
    for row, column in cells:
        y0 = int(240 - 100 + row * cell + 4)
        x0 = int(320 - 100 + column * cell + 4)
        patch = image[y0 : y0 + int(cell) - 8, x0 : x0 + int(cell) - 8]
        patch[...] = np.clip(127.5 + fraction * (127.5 - patch.astype(float)), 0, 255)
    return image


SCATTERED = ((2, 2), (4, 5), (6, 3), (1, 5), (5, 1), (3, 3))


def test_corrects_scattered_bits_that_read_near_the_threshold() -> None:
    # A quarter of the way to the opposite colour: each cell reads wrong, but only just.
    image = _toward_threshold(_scene(100, 200)[0], SCATTERED[:3], 0.25)
    found = NapaDetector().detect(image)
    assert [(observation.tag_id, observation.hamming) for observation in found] == [(100, 3)]
    assert NapaDetector(max_hamming=2).detect(image) == []


@pytest.mark.parametrize("wrong", [4, 5, 6])
def test_weighed_read_caps_correction_at_max_hamming(wrong: int) -> None:
    # Unsharpened, so each wrong cell reads a tenth of the way past the threshold. Weighed reads stay within
    # max_hamming (3), so 4 or more wrong bits are never accepted.
    image = _toward_threshold(_scene(100, 200)[0], SCATTERED[:wrong], 0.1)
    assert NapaDetector(sharpening=0).detect(image) == []


def test_weighed_read_refuses_a_payload_of_grey_cells() -> None:
    # Three wrong cells read near the threshold, but so do the 33 right ones, as on a blurred random payload:
    # thousands of cell sets read as close, so the three are no evidence of this code.
    payload = [(row, column) for row in range(1, 7) for column in range(1, 7)]
    image = _toward_threshold(_scene(100, 200)[0], SCATTERED[:3], 0.1)
    image = _toward_threshold(image, [cell for cell in payload if cell not in SCATTERED[:3]], -0.1)
    assert NapaDetector(sharpening=0).detect(image) == []


@pytest.mark.parametrize(("light_border", "expected"), [(5, [(100, 3)]), (6, [])])
def test_clear_three_bit_correction_needs_a_mostly_dark_border(light_border: int, expected) -> None:
    # Three touching cells read clearly wrong. Beside more than five light border cells that is refused.
    border = ((0, 2), (0, 4), (7, 3), (7, 5), (2, 0), (5, 7))[:light_border]
    image = _corrupt(_toward_threshold(_scene(100, 200)[0], border, 1.0), ((3, 3), (3, 4), (4, 4)))
    found = NapaDetector().detect(image)
    assert [(observation.tag_id, observation.hamming) for observation in found] == expected


def test_reports_hamming_and_decision_margin() -> None:
    image, _corners = _scene(7, 120)
    (observation,) = NapaDetector().detect(image)
    assert observation.hamming == 0
    assert observation.decision_margin > 60  # a clean tag: every bit far from the threshold


def test_multiple_tags_and_processor_default() -> None:
    frame = np.full((480, 640), 255, np.uint8)
    expected = {}
    for index, (tag_id, x, y) in enumerate(((1, 60, 60), (42, 400, 60), (200, 60, 300), (586, 420, 300))):
        side = 72 + 24 * index
        frame[y : y + side, x : x + side] = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, side, borderBits=1)
        expected[tag_id] = np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]]) - 0.5
    processor = VisionProcessor()
    assert isinstance(processor.detector, NapaDetector)
    result = processor.process(frame, timestamp=1.0)
    found = {observation.tag_id: observation.corners for observation in result.image_observations}
    assert set(found) == set(expected)
    for tag_id, corners in expected.items():
        np.testing.assert_allclose(found[tag_id], corners, atol=0.2)


def test_missing_native_library_is_a_clear_error(monkeypatch, tmp_path) -> None:
    napa_detector._library.cache_clear()
    monkeypatch.setenv("NAPA_CORE_LIBRARY", str(tmp_path / "missing.so"))
    try:
        assert not native_available()
        with pytest.raises(napa_detector.NativeLibraryError, match="NAPA_CORE_LIBRARY"):
            NapaDetector()
    finally:
        napa_detector._library.cache_clear()


def test_border_bias_binding_does_not_require_regrowth_symbol(monkeypatch) -> None:
    import ctypes

    # Load a fresh CDLL so a previously cached binding cannot hide missing pointer types.
    library = ctypes.CDLL(napa_detector._library()._name)

    class WithoutRegrowth:
        def __getattr__(self, name):
            if name == "napa_set_regrow_small_tags":
                raise AttributeError(name)
            return getattr(library, name)

    monkeypatch.setattr(ctypes, "CDLL", lambda path: WithoutRegrowth())
    bound = napa_detector._library.__wrapped__()
    assert bound.napa_border_bias_cells.argtypes[:2] == [ctypes.c_void_p, ctypes.c_void_p]


@pytest.mark.parametrize(
    ("call", "options", "handles"),
    [
        ("napa_family_info", {}, 0),
        ("napa_set_camera_gamma", {"camera_gamma": 2.2}, 1),
        ("napa_set_tag_shape", {"tag_shape": "tall"}, 1),
        ("napa_set_regrow_small_tags", {"regrow_small_tags": True}, 1),
        ("napa_set_work_budget", {"work_budget": 128}, 1),
        ("napa_set_fine_search", {"fine_search": True}, 1),
    ],
)
def test_a_setting_the_native_library_rejects_is_an_error(monkeypatch, call: str, options: dict, handles: int) -> None:
    library = napa_detector._library()
    destroyed = []

    class Rejecting:
        def __getattr__(self, name):
            return (lambda *args: -1) if name == call else getattr(library, name)

        def napa_destroy(self, handle):
            destroyed.append(handle)
            library.napa_destroy(handle)

    monkeypatch.setattr(napa_detector, "_library", lambda: Rejecting())
    setting = next(iter(options), "family")
    with pytest.raises(napa_detector.NativeLibraryError, match=rf"rejected {setting} \(status -1\)"):
        NapaDetector(**options)
    assert len(destroyed) == handles  # a handle made before the rejection is not leaked


def test_native_rejection_reports_invalid_frame_or_settings(monkeypatch) -> None:
    detector = NapaDetector()
    monkeypatch.setattr(detector, "_detect", lambda *args: -1)
    with pytest.raises(RuntimeError, match=r"rejected the frame or settings \(status -1\)"):
        detector.detect(np.zeros((32, 32), np.uint8))


def test_detect_after_close_raises_instead_of_crashing() -> None:
    detector = NapaDetector()
    detector.close()
    detector.close()
    with pytest.raises(RuntimeError, match="after close"):
        detector.detect(np.zeros((64, 64), np.uint8))


def test_minimum_size_guarantee_holds_at_every_sampling_phase() -> None:
    """Tags at min_tag_px are found whatever their sub-pixel phase and rotation relative to the rake."""

    detector = NapaDetector(min_tag_px=32)
    width, height = 320, 240
    source = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], np.float32) - 0.5
    misses = []
    for side in (32, 48):
        for angle in range(0, 90, 9):
            for offset in (0.0, 1.0, 1.75, 2.5):
                tag_id = (side + angle * 7 + int(offset * 4)) % 587
                padded = np.full((100, 100), 255, np.uint8)
                padded[10:90, 10:90] = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 80, borderBits=1)
                theta = np.deg2rad(angle)
                rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
                unit = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
                corners = unit @ rotation.T * side + [width / 2 + offset, height / 2 + offset / 2]
                # Render at 4x and area-average down, as a camera integrates light over each pixel.
                homography = cv2.getPerspectiveTransform(source, (corners * 4 + 1.5).astype(np.float32))
                large = cv2.warpPerspective(padded, homography, (width * 4, height * 4), borderValue=255)
                image = cv2.GaussianBlur(cv2.resize(large, (width, height), interpolation=cv2.INTER_AREA), (0, 0), 0.8)
                found = [o for o in detector.detect(image) if o.tag_id == tag_id]
                if not found or np.abs(found[0].corners - corners).max() > 0.5:
                    misses.append((side, angle, offset))
    assert misses == []


def _tilted_scene(tag_id: int, side: float, tilt_deg: float, spin_deg: float, size: tuple[int, int] = (640, 480)):
    """A tag turned spin_deg in its own plane, then tilted tilt_deg away from a pinhole camera."""

    width, height = size
    spin, tilt = np.deg2rad(spin_deg), np.deg2rad(tilt_deg)
    unit = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * side
    planar = unit @ np.array([[np.cos(spin), -np.sin(spin)], [np.sin(spin), np.cos(spin)]]).T
    focal = 2.0 * side  # the tag's centre sits one focal length away, so the perspective is strong
    depth = focal + planar[:, 1] * np.sin(tilt)
    corners = np.stack([planar[:, 0], planar[:, 1] * np.cos(tilt)], 1) * (focal / depth)[:, None]
    corners += [width / 2, height / 2]
    padded = np.full((100, 100), 255, np.uint8)
    padded[10:90, 10:90] = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 80, borderBits=1)
    source = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], np.float32) - 0.5
    homography = cv2.getPerspectiveTransform(source, (corners * 4 + 1.5).astype(np.float32))
    large = cv2.warpPerspective(padded, homography, (width * 4, height * 4), borderValue=255)
    return cv2.resize(large, (width, height), interpolation=cv2.INTER_AREA), corners


def test_finds_steeply_tilted_tags_at_any_rotation() -> None:
    """At 68 degrees of tilt a corner turns blunt and sits between the axis and diagonal directions."""

    detector = NapaDetector()
    misses = []
    for spin in range(0, 90, 6):
        tag_id = 11 + spin
        image, corners = _tilted_scene(tag_id, 150, 68.0, spin)
        found = [o for o in detector.detect(image) if o.tag_id == tag_id]
        if not found or np.abs(found[0].corners - corners).max() > 0.5:
            misses.append(spin)
    assert misses == []


@pytest.mark.parametrize("tilt", [78.0, 80.0])
def test_finds_tags_tilted_past_seventy_five_degrees(tilt: float) -> None:
    """Foreshortened more than 4:1, but with a narrow side still well above min_tag_px."""

    image, corners = _tilted_scene(42, 300, tilt, 0, size=(640, 480))
    observations = NapaDetector(min_tag_px=16).detect(image)
    assert [o.tag_id for o in observations] == [42]
    assert np.abs(observations[0].corners - corners).max() < 0.5


def test_warns_when_a_frame_fills_max_detections() -> None:
    image, _ = _scene(7, 100)
    with pytest.warns(RuntimeWarning, match="max_detections"):
        assert len(NapaDetector(max_detections=1).detect(image)) == 1
    detector = NapaDetector(max_detections=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert len(detector.detect(image)) == 1
    assert not [w for w in caught if "max_detections" in str(w.message)]


@pytest.mark.parametrize("min_tag_px", [16, 32])
def test_finds_low_contrast_tags_in_heavy_sensor_noise(min_tag_px: int) -> None:
    """Tag black and white 40 grey levels apart under noise of sigma 12: the averaging rake's case."""

    rng = np.random.default_rng(12)
    detector = NapaDetector(min_tag_px=min_tag_px)
    found = 0
    for k in range(12):
        image, _corners = _scene(50 + k, 90, angle_deg=13.0 * k)
        low = 100.0 + image.astype(np.float64) * (40.0 / 255.0)
        noisy = np.clip(np.rint(low + rng.normal(0.0, 12.0, low.shape)), 0, 255).astype(np.uint8)
        found += [o.tag_id for o in detector.detect(noisy)] == [50 + k]
    assert found >= 11


def test_finds_low_contrast_tags_in_underexposed_frames() -> None:
    """Corpus frames at a fifth of their exposure: tags have 30-45 grey levels, under the bright-frame finest floor."""

    from benchmarks.performance_matrix import render_frame

    detector = NapaDetector()
    found = total = 0
    for k in range(12):
        frame = render_frame("small-tags", k, (640, 480))
        noise = np.random.default_rng(k).normal(0.0, 2.0, frame.image.shape)
        dim = np.clip(np.rint(frame.image * 0.2 + noise), 0, 255).astype(np.uint8)
        truth = {tag.tag_id for tag in frame.tags}
        ids = [o.tag_id for o in detector.detect(dim)]
        assert set(ids) <= truth
        found += len(set(ids))
        total += len(truth)
    assert found >= total - 1  # 27 of 31 with the bright-frame floor


def test_noise_floor_is_local_to_each_region() -> None:
    """Heavy texture over most of the frame must not raise the contrast floor where the tag is."""

    rng = np.random.default_rng(45)
    detector = NapaDetector()
    found = 0
    for k in range(10):
        image, _corners = _scene(200 + k, 100, angle_deg=9.0 * k)
        low = 130.0 + image.astype(np.float64) * (45.0 / 255.0)
        frame = np.full((480, 640), 175.0)
        frame[:, 400:] = low[:, 160:400]  # the tag, re-centred at x = 520
        frame[:, :384] = rng.uniform(0, 255, (480, 384))  # 60% of the frame is random texture
        frame = np.clip(np.rint(frame + rng.normal(0.0, 1.5, frame.shape)), 0, 255).astype(np.uint8)
        found += [o.tag_id for o in detector.detect(frame)] == [200 + k]
    assert found == 10


def test_a_textured_patch_does_not_hide_a_clean_tag_beside_it() -> None:
    """A region's floor never rises above the frame's: texture sharing a region with a small tag can't hide it."""

    rng = np.random.default_rng(3)
    detector = NapaDetector()
    for k, side in enumerate((32, 40, 48) * 4):
        image, _corners = _scene(300 + k, side)
        low = 130.0 + image.astype(np.float64) * (45.0 / 255.0)
        frame = np.full((480, 640), 175.0)
        frame[56:136, 112:192] = low[200:280, 280:360]  # the tag, centred at (152, 96)
        frame[0:192, 0:112] = rng.uniform(0, 255, (192, 112))  # texture about 10 px from its quiet zone
        frame = np.clip(np.rint(frame + rng.normal(0.0, 1.5, frame.shape)), 0, 255).astype(np.uint8)
        assert [o.tag_id for o in detector.detect(frame)] == [300 + k], side


@pytest.mark.parametrize(
    "side,tilt,spin",
    [
        (48, 74, 45),
        (72, 65, 30),
        (88, 65, 30),
        (88, 70, 30),
        (112, 70, 30),
        (112, 74, 15),
        (112, 74, 30),
        (112, 74, 45),
    ],
)
def test_dense_proposals_preserve_narrow_tilted_tags(side, tilt, spin) -> None:
    image, corners = _tilted_scene(42, side, tilt, spin, size=(320, 320))
    observations = NapaDetector(min_tag_px=16).detect(image)
    assert [o.tag_id for o in observations] == [42]
    assert np.abs(observations[0].corners - corners).max() < 0.5


@pytest.mark.parametrize("side,size,contrast", [(32, (256, 128), 30), (48, (128, 128), 40)])
def test_terminal_dense_level_preserves_noisy_low_contrast_crops(side, size, contrast) -> None:
    image, _ = _scene(42, side, size=size)
    rng = np.random.default_rng((side, 12, contrast, *size))
    noisy = np.clip(np.rint(100 + image.astype(float) * contrast / 255 + rng.normal(0, 12, image.shape)), 0, 255)
    assert [o.tag_id for o in NapaDetector(min_tag_px=16).detect(noisy.astype(np.uint8))] == [42]


@pytest.mark.parametrize("size", [(128, 128), (256, 128), (640, 480)])
@pytest.mark.parametrize("side", [32, 48, 64, 80])
def test_local_quiet_zone_damage_does_not_reject_intact_border(side, size) -> None:
    image, corners = _scene(42, side, size=size)
    left, top = size[0] / 2 - side / 2, size[1] / 2 - side / 2
    cell = side / 8
    # Damage the two sparse probe sites on two sides; all black border cells remain intact.
    for along in (0.25, 0.75):
        for x, y in ((left + side * along, top - cell / 2), (left - cell / 2, top + side * along)):
            radius = max(1, int(cell / 4))
            x, y = round(x), round(y)
            image[y - radius : y + radius + 1, x - radius : x + radius + 1] = 0
    [observation] = NapaDetector(min_tag_px=16).detect(image)
    assert observation.tag_id == 42
    assert np.abs(observation.corners - corners).max() < 0.5


def _aprilgrid(ids, *, columns: int, tag_px: int, angle_deg: float, size=(1280, 960), dictionary=DICTIONARY):
    """An AprilGrid-style board: tags separated by quarter-tag gaps, with a black square at every gap
    crossing that touches the four tags around it at their corners. Returns the frame and each tag's
    OpenCV-order corners."""

    cell = 10  # board pixels per tag cell before warping
    rows = len(ids) // columns
    pitch = 10 * cell  # an 8-cell tag and a 2-cell gap
    board = np.full((rows * pitch + 2 * cell, columns * pitch + 2 * cell), 255, np.uint8)
    for row in range(rows + 1):
        for column in range(columns + 1):
            board[row * pitch : row * pitch + 2 * cell, column * pitch : column * pitch + 2 * cell] = 0
    truth = {}
    for index, tag_id in enumerate(ids):
        y, x = 2 * cell + (index // columns) * pitch, 2 * cell + (index % columns) * pitch
        board[y : y + 8 * cell, x : x + 8 * cell] = cv2.aruco.generateImageMarker(
            dictionary, tag_id, 8 * cell, borderBits=1
        )
        truth[tag_id] = (
            np.array([[x, y], [x + 8 * cell, y], [x + 8 * cell, y + 8 * cell], [x, y + 8 * cell]], float) - 0.5
        )
    margin = np.pad(board, 4 * cell, constant_values=255)
    angle = np.deg2rad(angle_deg)
    scale = tag_px / (8 * cell)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    centre = np.array(margin.shape[::-1]) / 2
    affine = np.hstack([rotation, (np.array(size) / 2 - rotation @ centre)[:, None]])
    image = cv2.warpAffine(margin, affine, size, flags=cv2.INTER_AREA, borderValue=255)
    corners = {i: (c + 4 * cell + 0.5) @ rotation.T + affine[:, 2] - 0.5 for i, c in truth.items()}
    return image, corners


@pytest.mark.parametrize(
    ("tag_px", "angle", "min_tag_px", "at_least"),
    [
        (48, 0.0, 32, 36),
        (48, 0.0, 16, 36),
        (48, 12.0, 16, 33),
        (48, 12.0, 22, 29),
        (36, 8.0, 32, 30),
        (90, 25.0, 16, 24),
    ],
)
def test_split_touching_finds_aprilgrid_tags(tag_px: int, angle: float, min_tag_px: int, at_least: int) -> None:
    ids = list(range(100, 136))
    image, corners = _aprilgrid(ids, columns=6, tag_px=tag_px, angle_deg=angle)
    ordinary = NapaDetector(
        min_tag_px=min_tag_px, max_detections=128, recover_shadows=False, split_touching=False
    ).detect(image)
    found = NapaDetector(min_tag_px=min_tag_px, max_detections=128, split_touching=True, recover_shadows=False).detect(
        image
    )
    # Filled corner contacts are separated in the ordinary pass. Rotated/antialiased
    # necks may still need the optional recovery, which must preserve its prefix.
    if angle == 0.0:
        assert {o.tag_id for o in ordinary} == set(ids)
    assert len(found) >= at_least
    assert len({observation.tag_id for observation in found}) == len(found)
    for observation in found:
        assert observation.tag_id in corners
        assert np.abs(observation.corners - corners[observation.tag_id]).max() < 1.5
    # Pieces are only appended: the other detections are exactly the ordinary ones.
    assert [(o.tag_id, o.corners.tolist()) for o in found[: len(ordinary)]] == [
        (o.tag_id, o.corners.tolist()) for o in ordinary
    ]


@pytest.mark.parametrize(("tag_px", "at_least"), [(11, 14), (12, 24)])
def test_split_touching_reads_aprilgrid_tags_below_the_default_band(tag_px: int, at_least: int) -> None:
    # 5-6 samples at stride two: a whole of that size is tried as undersized, so its piece must be too.
    ids = list(range(100, 136))
    image, corners = _aprilgrid(ids, columns=6, tag_px=tag_px, angle_deg=0.0)
    assert NapaDetector(max_detections=128, split_touching=False).detect(image) == []
    found = NapaDetector(max_detections=128, split_touching=True).detect(image)
    assert len(found) >= at_least
    for observation in found:
        assert observation.tag_id in corners
        assert np.abs(observation.corners - corners[observation.tag_id]).max() < 1.0
    four = NapaDetector(max_detections=128, split_touching=True, threads=4).detect(image)
    assert [(o.tag_id, o.corners.tolist()) for o in four] == [(o.tag_id, o.corners.tolist()) for o in found]


@pytest.mark.parametrize("shape", ["square", "bar", "bar_neck"])
@pytest.mark.parametrize("tag_px", [48, 96, 160])
def test_split_touching_finds_a_tag_touching_one_shape(shape: str, tag_px: int) -> None:
    """A tag against one dark shape at a corner, such as a field element's edge: the case outside boards."""

    image = np.full((480, 640), 255, np.uint8)
    x0, y0 = 240, 160
    image[y0 : y0 + tag_px, x0 : x0 + tag_px] = cv2.aruco.generateImageMarker(DICTIONARY, 7, tag_px, borderBits=1)
    if shape == "square":
        image[y0 - 40 : y0, x0 - 40 : x0] = 0
    elif shape == "bar":  # a long bar, not tag-shaped itself
        image[y0 - 12 : y0, 20:x0] = 0
    else:  # the bar touches through a one-pixel neck
        image[y0 - 12 : y0 - 1, 20 : x0 - 1] = 0
        image[y0 - 1, x0 - 1] = 0
    for frame in (image, cv2.GaussianBlur(image, (0, 0), 1.0)):
        for min_tag_px in (16, 32):
            found = NapaDetector(min_tag_px=min_tag_px, split_touching=True).detect(frame)
            assert [observation.tag_id for observation in found] == [7]


def test_split_touching_changes_nothing_without_touching_shapes() -> None:
    frames = [_scene(tag_id, side, angle_deg=angle)[0] for tag_id, side, angle in ((3, 40, 10.0), (77, 120, 33.0))]
    frames.append(cv2.GaussianBlur(np.random.default_rng(3).integers(0, 256, (480, 640), dtype=np.uint8), (3, 3), 0))
    for min_tag_px in (16, 22, 32):
        ordinary = NapaDetector(min_tag_px=min_tag_px, split_touching=False)
        split = NapaDetector(min_tag_px=min_tag_px, split_touching=True)
        for frame in frames:
            assert [(o.tag_id, o.corners.tolist()) for o in split.detect(frame)] == [
                (o.tag_id, o.corners.tolist()) for o in ordinary.detect(frame)
            ]


def test_split_touching_has_no_false_positives_on_noise_text_and_checkers() -> None:
    rng = np.random.default_rng(11)
    frames = [rng.integers(0, 256, (480, 640), dtype=np.uint8)]
    frames.append(cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (5, 5), 0))
    for square in (6, 13, 40):  # checkerboards: every square touches four others at its corners
        frames.append(
            np.kron((np.indices((480 // square + 1, 640 // square + 1)).sum(0) % 2) * 255, np.ones((square, square)))[
                :480, :640
            ].astype(np.uint8)
        )
    for min_tag_px in (16, 32):
        detector = NapaDetector(min_tag_px=min_tag_px, split_touching=True)
        for frame in frames:
            assert detector.detect(frame) == []


@pytest.mark.parametrize(
    ("tag_px", "angle", "min_tag_px"), [(48, 0.0, 16), (48, 0.0, 32), (36, 8.0, 32), (90, 25.0, 16)]
)
@pytest.mark.parametrize("shadows", [False, True])
def test_split_touching_auto_splits_boards_as_split_touching_does(
    tag_px: int, angle: float, min_tag_px: int, shadows: bool
) -> None:
    image, _ = _aprilgrid(list(range(100, 136)), columns=6, tag_px=tag_px, angle_deg=angle)
    kwargs = dict(min_tag_px=min_tag_px, max_detections=128, recover_shadows=shadows)
    split = NapaDetector(split_touching=True, **kwargs).detect(image)
    auto = NapaDetector(split_touching="auto", **kwargs).detect(image)
    assert [(o.tag_id, o.corners.tolist()) for o in auto] == [(o.tag_id, o.corners.tolist()) for o in split]


def test_split_touching_auto_needs_one_tag_found_to_split() -> None:
    # Turned 12 degrees at 48 px, every tag of this board merges with its corner squares: the ordinary pass finds
    # none, so there's no tag to show the board's squares and auto gives the ordinary result.
    image, _ = _aprilgrid(list(range(100, 136)), columns=6, tag_px=48, angle_deg=12.0)
    kwargs = dict(min_tag_px=16, max_detections=128, recover_shadows=False)
    assert NapaDetector(split_touching=False, **kwargs).detect(image) == []
    assert NapaDetector(split_touching="auto", **kwargs).detect(image) == []
    assert len(NapaDetector(split_touching=True, **kwargs).detect(image)) >= 33


def test_split_touching_auto_changes_nothing_without_touching_tags() -> None:
    rng = np.random.default_rng(5)
    frames = [_scene(tag_id, side, angle_deg=angle)[0] for tag_id, side, angle in ((3, 40, 10.0), (77, 120, 33.0))]
    frames.append(cv2.GaussianBlur(rng.integers(0, 256, (480, 640), dtype=np.uint8), (3, 3), 0))
    frames.append(np.kron((np.indices((25, 33)).sum(0) % 2) * 255, np.ones((20, 20)))[:480, :640].astype(np.uint8))
    for min_tag_px in (16, 32):
        ordinary = NapaDetector(min_tag_px=min_tag_px, split_touching=False)
        auto = NapaDetector(min_tag_px=min_tag_px, split_touching="auto")
        for frame in frames:
            assert [(o.tag_id, o.corners.tolist()) for o in auto.detect(frame)] == [
                (o.tag_id, o.corners.tolist()) for o in ordinary.detect(frame)
            ]


@pytest.mark.parametrize("threads", [1, 4])
def test_split_touching_auto_board_runs_match_fresh_detectors(threads: int) -> None:
    # After a frame that needed the split pass, a detector replays its ordinary pass's first fits and decode
    # outcomes in the split pass.
    frames = [
        _aprilgrid(list(range(100, 136)), columns=6, tag_px=tag_px, angle_deg=angle)[0]
        for tag_px, angle in ((90, 25.0), (90, 25.0), (48, 0.0), (36, 8.0), (90, 25.0))
    ]
    frames.insert(2, _scene(3, 40, angle_deg=10.0)[0])
    kwargs = dict(min_tag_px=16, max_detections=128, split_touching="auto", threads=threads)
    running = NapaDetector(**kwargs)
    for frame in frames:
        fresh = NapaDetector(**kwargs).detect(frame)
        assert [(o.tag_id, o.hamming, o.decision_margin, o.corners.tolist()) for o in running.detect(frame)] == [
            (o.tag_id, o.hamming, o.decision_margin, o.corners.tolist()) for o in fresh
        ]


def test_split_touching_auto_gives_the_same_tags_at_any_thread_count() -> None:
    image, _ = _aprilgrid(list(range(100, 136)), columns=6, tag_px=90, angle_deg=25.0)
    one = NapaDetector(min_tag_px=16, max_detections=128, split_touching="auto").detect(image)
    four = NapaDetector(min_tag_px=16, max_detections=128, split_touching="auto", threads=4).detect(image)
    assert len(one) > len(NapaDetector(min_tag_px=16, max_detections=128, split_touching=False).detect(image))
    assert [(o.tag_id, o.corners.tolist()) for o in four] == [(o.tag_id, o.corners.tolist()) for o in one]


def test_split_touching_must_be_a_bool_or_auto() -> None:
    for value in (1, 0, "yes", "Auto", None):
        with pytest.raises(ValueError, match="split_touching"):
            NapaDetector(split_touching=value)
    assert NapaDetector().split_touching == "auto"
    assert NapaDetector(split_touching=False).split_touching is False
    detector = NapaDetector()
    detector._params.split_touching = 3  # the C core validates the field too
    with pytest.raises(RuntimeError, match="status -1"):
        detector.detect(_scene(1, 100)[0])


def _barrel_lens(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """A mild barrel lens, bowed enough at the frame edge that the fit would use the lens plane. The frames aren't
    rendered through it: it only checks that setting a lens doesn't lose cut tags (test_lens_model measures that)."""

    h, w = shape[:2]
    matrix = np.array([[0.9 * w, 0, (w - 1) / 2], [0, 0.9 * w, (h - 1) / 2], [0, 0, 1]])
    return matrix, np.array([-0.05, 0.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("edges", ["left", "top", "right", "bottom", "top-left", "bottom-right"])
@pytest.mark.parametrize("cut", [4, 10])
def test_measures_tags_whose_border_runs_off_the_frame(edges: str, cut: int) -> None:
    """A close tag can fill the frame: its white margin and part of its black border fall outside the image.

    The corners outside the frame are measured from the border's inner edge, as accurately as any others.
    """

    image, corners = _scene(42, 161)  # the black square spans x = 239.5..400.5 and y = 159.5..320.5
    x0, y0 = (240 + cut if "left" in edges else 0), (160 + cut if "top" in edges else 0)
    x1, y1 = (401 - cut if "right" in edges else 640), (321 - cut if "bottom" in edges else 480)
    frame = np.ascontiguousarray(image[y0:y1, x0:x1])
    lens = _barrel_lens(frame.shape)
    for kwargs in ({}, {"min_tag_px": 16}, {"camera": lens}):
        results = []
        for threads in (1, 4):
            detector = NapaDetector(threads=threads, **kwargs)
            try:
                [observation] = detector.detect(frame)
            finally:
                detector.close()
            assert observation.tag_id == 42
            assert np.abs(observation.corners - (corners - [x0, y0])).max() < 0.1
            results.append((observation.hamming, observation.decision_margin, observation.corners.tobytes()))
        assert results[0] == results[1]


def test_measures_a_tilted_tag_cut_at_a_frame_corner() -> None:
    """In perspective, cut by the frame's top and left edges: both corners there lie outside the image."""

    cells = 10
    marker = cv2.aruco.generateImageMarker(DICTIONARY, 521, 8 * cells, borderBits=1)
    padded = np.full((10 * cells, 10 * cells), 255, np.uint8)
    padded[cells : 9 * cells, cells : 9 * cells] = marker
    source = np.array([[cells, cells], [9 * cells, cells], [9 * cells, 9 * cells], [cells, 9 * cells]]) - 0.5
    corners = np.array([[-7.8, -8.9], [208.7, 1.4], [178.2, 210.2], [-8.7, 194.1]])
    homography = cv2.getPerspectiveTransform(source.astype(np.float32), corners.astype(np.float32))
    frame = cv2.warpPerspective(padded, homography, (544, 503), flags=cv2.INTER_AREA, borderValue=255)
    for detector in (NapaDetector(), NapaDetector(min_tag_px=16), NapaDetector(camera=_barrel_lens(frame.shape))):
        [observation] = detector.detect(frame)
        assert observation.tag_id == 521
        assert np.abs(observation.corners - corners).max() < 0.1


def test_a_cut_border_is_not_confused_with_a_dark_row_inside_it() -> None:
    """tag16h5 id 12 has an all-dark payload row inside its top border. Cut more than a cell, that row looks like
    the border, and the square read a cell off decodes as another tag: it must not be reported."""

    image = tag_image(12, family="tag16h5", cell_px=10, quiet_zone_cells=1)
    canvas = np.full((image.shape[0] + 160, image.shape[1] + 160), 255, np.uint8)
    canvas[80 : 80 + image.shape[0], 80 : 80 + image.shape[1]] = image
    for cut in (11, 12, 13):  # the black square starts at row 90
        frame = np.ascontiguousarray(cv2.GaussianBlur(canvas[90 + cut :], (3, 3), 0.8))
        for detector in (NapaDetector(family="tag16h5"), NapaDetector(family="tag16h5", min_tag_px=16)):
            assert all(o.tag_id == 12 for o in detector.detect(frame)), cut


# The next two run on every platform the wheels are built for; test_camera_gamma.py and test_tag_edges.py have the rest.


@pytest.mark.parametrize(
    ("side", "direction", "streak", "angle", "gamma"),
    [(100, 20, 0.9, 25, 2.2), (168, 0, 0.8, 45, 1.0)],
    ids=["linear-light", "wider-window"],
)
def test_streaked_tags_are_refitted_by_default(
    side: int, direction: int, streak: float, angle: int, gamma: float
) -> None:
    image, corners = streaked_scene(side, direction, streak, angle, gamma)
    [tag] = NapaDetector().detect(image)
    assert tag.tag_id == 42
    assert worst_corner_error(tag.corners, corners) < 0.3  # the ordinary fit is 1.0 to 1.1 px off


def test_fit_tag_edges_places_an_overexposed_tag_better() -> None:
    image, corners = _scene(42, 120, angle_deg=12)
    image = np.clip(1.4 * cv2.GaussianBlur(image, (0, 0), 1.0) + 20, 0, 255).astype(np.uint8)
    [ordinary] = NapaDetector().detect(image)
    detector = NapaDetector(fit_tag_edges=True)
    [fitted], [again] = detector.detect(image), detector.detect(image)
    assert (fitted.tag_id, fitted.hamming) == (ordinary.tag_id, ordinary.hamming) == (42, 0)
    assert worst_corner_error(fitted.corners, corners) < 0.5 * worst_corner_error(ordinary.corners, corners)
    np.testing.assert_array_equal(fitted.corners, again.corners)  # measured 0.047 -> 0.004 px


def test_missing_mandatory_symbol_raises_native_library_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyLib:
        pass

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: EmptyLib())
    with pytest.raises(NativeLibraryError, match="napa_destroy"):
        napa_detector._library.__wrapped__()


def test_border_bias_cells_rejects_degenerate_zero_side_quad() -> None:
    with NapaDetector() as detector:
        image = np.full((64, 64), 200, dtype=np.uint8)
        corners = (ctypes.c_double * 8)(10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0)
        bias = ctypes.c_double(42.0)
        edge = ctypes.c_double(42.0)
        status = detector._library.napa_border_bias_cells(
            detector._handle,
            image.ctypes.data,
            64,
            64,
            64,
            ctypes.byref(detector._params),
            corners,
            ctypes.byref(bias),
            ctypes.byref(edge),
        )
        assert status == 1
        assert bias.value == 42.0 and edge.value == 42.0


def test_closed_detector_refuses_to_detect() -> None:
    with NapaDetector() as detector:
        assert detector.detect(np.full((64, 64), 255, dtype=np.uint8)) == []
    with pytest.raises(RuntimeError, match="close"):
        detector.detect(np.full((64, 64), 255, dtype=np.uint8))
