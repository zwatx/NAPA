import ctypes
from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import ArtifactProvenance, CameraCalibration, NapaDetector, ProvenanceKind, VisionProcessor
from napa_vision.napa_detector import _library
from tests._helpers import DICTIONARY, encode_gamma, scene, worst_corner_error

K = np.array([[420.0, 0.0, 319.5], [0.0, 420.0, 239.5], [0.0, 0.0, 1.0]])
BROWN_CONRADY = np.array([-0.32, 0.12, 0.0005, -0.0003, -0.02])
FISHEYE = np.array([0.02, -0.01, 0.003, -0.001])


def _rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.deg2rad([pitch, yaw, roll]))
    return rotation


def _lens_render(
    distortion: np.ndarray,
    fisheye: bool,
    center: tuple[float, float],
    side_m: float,
    *,
    tag_id: int = 7,
    turn: tuple[float, float, float] = (18.0, -12.0, 9.0),
):
    """A tag seen through a lens, rendered by inverse mapping: every one of 4x4 sub-pixels is undistorted with OpenCV,
    met with the tag's plane and read from 40-pixel-per-cell artwork, then averaged. Truth is OpenCV's projection of
    the black square's corners."""

    size, cells, scale = (640, 480), 10, 40
    marker = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 8 * scale, borderBits=1)
    art = np.full((cells * scale, cells * scale), 255, np.uint8)
    art[scale : 9 * scale, scale : 9 * scale] = marker
    # The tag faces the camera at 0.6 m, turned by `turn` (yaw, pitch, roll), its middle seen at `center` (normalized
    # coordinates).
    rotation = _rotation(*turn)
    direction = np.array([center[0], center[1], 1.0])
    translation = 0.6 * direction / np.linalg.norm(direction)
    half = side_m / 2
    square = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]])
    rvec, _ = cv2.Rodrigues(rotation)
    if fisheye:
        truth, _ = cv2.fisheye.projectPoints(square.reshape(-1, 1, 3), rvec, translation, K, distortion)
    else:
        truth, _ = cv2.projectPoints(square, rvec, translation, K, distortion)
    truth = truth.reshape(4, 2)
    x0, y0 = np.floor(truth.min(0) - 0.3 * np.ptp(truth, 0)).astype(int)
    x1, y1 = np.ceil(truth.max(0) + 0.3 * np.ptp(truth, 0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size[0] - 1), min(y1, size[1] - 1)
    sub = (np.arange(4) + 0.5) / 4 - 0.5
    xs = (np.arange(x0, x1 + 1)[:, None] + sub).ravel()
    ys = (np.arange(y0, y1 + 1)[:, None] + sub).ravel()
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 1, 2)
    exact = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-14)
    if fisheye:
        normal = cv2.fisheye.undistortPoints(grid, K, distortion, criteria=exact).reshape(-1, 2)
    else:
        # OpenCV 4 takes stopping criteria only in undistortPointsIter; OpenCV 5 folded them into undistortPoints.
        if hasattr(cv2, "undistortPointsIter"):
            normal = cv2.undistortPointsIter(grid, K, distortion, None, None, exact)
        else:
            normal = cv2.undistortPoints(grid, K, distortion, criteria=exact)
        normal = normal.reshape(-1, 2)
    # Normalized point to the tag's plane coordinates: the inverse of [r1 r2 t].
    plane = np.linalg.inv(np.column_stack([rotation[:, 0], rotation[:, 1], translation]))
    tag = np.column_stack([normal, np.ones(len(normal))]) @ plane.T
    tag = tag[:, :2] / tag[:, 2:]
    # Plane metres to artwork pixels: the black square spans 8 of the artwork's 10 cells.
    pixels = (tag / side_m * 8 + 5) * scale - 0.5
    shape = (len(ys), len(xs))
    sampled = cv2.remap(
        art.astype(np.float32),
        pixels[:, 0].reshape(shape).astype(np.float32),
        pixels[:, 1].reshape(shape).astype(np.float32),
        cv2.INTER_LINEAR,
        borderValue=255,
    )
    image = np.full(size[::-1], 255.0)
    image[y0 : y1 + 1, x0 : x1 + 1] = cv2.resize(sampled, (x1 - x0 + 1, y1 - y0 + 1), interpolation=cv2.INTER_AREA)
    return np.clip(np.rint(30 + image * 0.78), 0, 255).astype(np.uint8), truth


def _detect(image: np.ndarray, **options):
    detector = NapaDetector(min_tag_px=16, **options)
    try:
        return detector.detect(image)
    finally:
        detector.close()


def _calibration(distortion: np.ndarray) -> CameraCalibration:
    return CameraCalibration(
        camera_matrix=K,
        distortion_coefficients=distortion,
        image_size=(640, 480),
        provenance=ArtifactProvenance(ProvenanceKind.EXAMPLE, "synthetic lens test"),
    )


@pytest.mark.parametrize(
    "camera",
    [
        "pinhole",
        (K,),
        (K, BROWN_CONRADY, "kannala"),
        (K[:2], BROWN_CONRADY),
        (np.array([[420.0, 0, 320], [0, -420.0, 240], [0, 0, 1]]), BROWN_CONRADY),
        (K, np.zeros(6)),
        (K, BROWN_CONRADY, "fisheye"),
        (K, np.r_[BROWN_CONRADY, np.zeros(7), 0.01, 0.0]),
        (K, [np.nan, 0, 0, 0]),
    ],
)
def test_rejects_invalid_cameras(camera) -> None:
    with pytest.raises(ValueError, match="camera"):
        NapaDetector(camera=camera)


def test_the_detector_and_a_calibration_agree_on_the_pinhole_form() -> None:
    nearly = K.copy()
    nearly[1, 0] = 1e-13
    NapaDetector(camera=_calibration(BROWN_CONRADY)).close()
    NapaDetector(camera=(nearly, BROWN_CONRADY)).close()
    stretched = K.copy()
    stretched[2, 2] = 1.000009
    with pytest.raises(ValueError, match="camera matrix"):
        NapaDetector(camera=(stretched, BROWN_CONRADY))


def test_native_setter_validates_and_clears() -> None:
    library = _library()
    handle = ctypes.c_void_p(library.napa_create_family(b"tag36h11"))
    try:
        intrinsics = (ctypes.c_double * 5)(420, 420, 319.5, 239.5, 0)
        coefficients = (ctypes.c_double * 5)(*BROWN_CONRADY)
        assert library.napa_set_lens(handle, 1, intrinsics, coefficients, 5) == 0
        assert library.napa_set_lens(handle, 2, intrinsics, coefficients, 5) == -1  # fisheye takes 4
        assert library.napa_set_lens(handle, 1, intrinsics, coefficients, 6) == -1
        assert library.napa_set_lens(handle, 3, intrinsics, coefficients, 4) == -1
        assert library.napa_set_lens(handle, 1, None, coefficients, 4) == -1
        bad = (ctypes.c_double * 5)(0, 420, 319.5, 239.5, 0)
        assert library.napa_set_lens(handle, 1, bad, coefficients, 5) == -1
        assert library.napa_set_lens(handle, 0, None, None, 0) == 0
    finally:
        library.napa_destroy(handle)


def test_a_lens_that_bends_nothing_leaves_results_unchanged() -> None:
    # Zero distortion keeps every side straight, so each tag is fitted in pixels exactly as without a camera.
    image, _ = scene(42, 120, angle_deg=23.0)
    plain = _detect(image)
    for camera in ((K, np.zeros(5)), _calibration(np.zeros(5)), (K, np.zeros(4))):
        other = _detect(image, camera=camera)
        assert [o.tag_id for o in other] == [o.tag_id for o in plain] == [42]
        np.testing.assert_array_equal(other[0].corners, plain[0].corners)


def test_a_lens_that_bends_nothing_leaves_compact_tags_unchanged() -> None:
    # Nine-pixel tags from a generated dense board: a zero-distortion camera keeps compact reads and corners identical.
    image = cv2.imread(str(Path(__file__).with_name("fixtures") / "lens-compact-board.png"), cv2.IMREAD_GRAYSCALE)
    height, width = image.shape
    camera = (np.array([[600.0, 0.0, width / 2], [0.0, 600.0, height / 2], [0.0, 0.0, 1.0]]), np.zeros(5))

    def read(**options) -> list[tuple[int, int, np.ndarray]]:
        hits = NapaDetector(min_tag_px=8, max_hamming=3, max_detections=4096, **options).detect(image)
        return sorted(((o.tag_id, o.hamming, np.asarray(o.corners)) for o in hits), key=lambda r: (r[0], *r[2].mean(0)))

    plain, other = read(), read(camera=camera)
    assert len(plain) > 100
    assert [(i, h) for i, h, _ in other] == [(i, h) for i, h, _ in plain]
    for (_, _, a), (_, _, b) in zip(other, plain, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "distortion,fisheye,center,side",
    [
        (BROWN_CONRADY, False, (0.45, 0.3), 0.3),
        (BROWN_CONRADY, False, (-0.5, -0.25), 0.3),
        (FISHEYE, True, (0.45, 0.3), 0.3),
        (FISHEYE, True, (-0.5, -0.25), 0.22),
    ],
    ids=["brown-conrady-a", "brown-conrady-b", "fisheye-a", "fisheye-b"],
)
def test_lens_aware_fit_finds_distorted_corners(distortion, fisheye, center, side) -> None:
    # For these off-axis tags the known calibration improves on the uncalibrated measurement,
    # including when the native border fit already resolves the bow to a few hundredths of a pixel.
    image, truth = _lens_render(distortion, fisheye, center, side)
    camera = (K, distortion, "fisheye") if fisheye else (K, distortion)
    plain, lens = _detect(image), _detect(image, camera=camera)
    assert [o.tag_id for o in plain] == [o.tag_id for o in lens] == [7]
    before, after = worst_corner_error(plain[0].corners, truth), worst_corner_error(lens[0].corners, truth)
    assert after < min(before, 0.05)


MILD_BARREL = np.array([-0.05, 0.0, 0.0, 0.0, 0.0])


def _beside_left_edge(gap: float) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Tag 42 through a mild barrel lens, its left side upright in the image (rolled 0.6 degrees), the frame cropped
    `gap` px left of its leftmost corner (negative cuts into it). Returns the frame, its truth and its camera."""

    image, truth = _lens_render(MILD_BARREL, False, (-0.45, -0.2), 0.2, tag_id=42, turn=(0.0, 0.0, -0.6))
    x0 = int(np.floor(truth[:, 0].min() - gap))
    matrix = K.copy()
    matrix[0, 2] -= x0
    return np.ascontiguousarray(image[:, x0:]), truth - [x0, 0], (matrix, MILD_BARREL)


@pytest.mark.parametrize("gap", [1, 3, 8])
def test_lens_fit_holds_for_a_whole_tag_beside_the_frame_edge(gap) -> None:
    # Its left side runs along the frame edge with a few pixels of white margin in view: at gaps 1 and 3, fitting in
    # pixels would leave it off by 0.21 px; through the lens it stays within about 0.01 px. Gap 8 is a control.
    frame, truth, camera = _beside_left_edge(gap)
    [observation] = _detect(frame, camera=camera)
    assert observation.tag_id == 42
    assert worst_corner_error(observation.corners, truth) < 0.05


def test_lens_set_keeps_a_tag_the_frame_cuts() -> None:
    # The frame cuts about 4 px into the black border, leaving both left corners outside it. The frame edge isn't
    # straight through the lens, so the tag is fitted in pixels, as with no lens set (off by about 0.65 px here).
    frame, truth, camera = _beside_left_edge(-5)
    plain, lens = _detect(frame), _detect(frame, camera=camera)
    assert [o.tag_id for o in plain] == [o.tag_id for o in lens] == [42]
    assert worst_corner_error(lens[0].corners, truth) < 1.0


def test_a_mildly_wrong_calibration_keeps_subpixel_corners() -> None:
    image, truth = _lens_render(BROWN_CONRADY, False, (-0.5, -0.25), 0.3)
    # A 20% error in k1 leaves a measurable residual even on a sharply observed border.
    for scale in (0.8, 1.2):
        distortion = BROWN_CONRADY.copy()
        distortion[0] *= scale
        assert worst_corner_error(_detect(image, camera=(K, distortion))[0].corners, truth) < 0.3


def test_accepts_a_camera_calibration_and_reports_it() -> None:
    calibration = _calibration(BROWN_CONRADY)
    detector = NapaDetector(camera=calibration)
    try:
        assert detector.camera is calibration
    finally:
        detector.close()


def test_vision_processor_gives_its_calibration_to_its_own_detector() -> None:
    calibration = _calibration(BROWN_CONRADY)
    processor = VisionProcessor(calibration=calibration, tag_size_m=0.16)
    assert processor.detector.camera is calibration
    supplied = NapaDetector()
    assert VisionProcessor(detector=supplied, calibration=calibration, tag_size_m=0.16).detector.camera is None


def test_a_calibration_holds_only_at_its_resolution() -> None:
    calibration = _calibration(BROWN_CONRADY)  # measured at 640x480
    detector = NapaDetector(camera=calibration)
    try:
        assert detector.detect(np.full((480, 640), 255, np.uint8)) == []
        with pytest.raises(ValueError, match="640x480, not 1280x720"):
            detector.detect(np.full((720, 1280), 255, np.uint8))
        with pytest.raises(ValueError, match="not 480x640"):
            detector.detect(np.full((640, 480, 3), 255, np.uint8))  # transposed colour frame
    finally:
        detector.close()
    # The bare (K, D) form records no resolution, so nothing is checked.
    tuple_detector = NapaDetector(camera=(K, BROWN_CONRADY))
    try:
        assert tuple_detector.detect(np.full((720, 1280), 255, np.uint8)) == []
    finally:
        tuple_detector.close()


def test_blurred_gamma_tag_keeps_the_lens_centre_in_its_linear_crop() -> None:
    image, truth = _lens_render(BROWN_CONRADY, False, (0.3, -0.2), 0.14)
    light = cv2.blur((image.astype(np.float32) - 30) / 199, (11, 1))
    [tag] = _detect(encode_gamma(light, 2.2), camera=(K, BROWN_CONRADY))
    assert tag.tag_id == 7
    assert worst_corner_error(tag.corners, truth) < 0.3  # 0.11 px; 1.07 without the shift
