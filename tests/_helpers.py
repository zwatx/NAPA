"""Shared OpenCV synthetic scene and geometry helpers for detector tests."""

from __future__ import annotations

import cv2
import numpy as np

from napa_vision import ArtifactProvenance, CameraCalibration, ProvenanceKind
from napa_vision.tags import tag_image

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def scene(
    tag_id: int, side: int, *, angle_deg: float = 0.0, size: tuple[int, int] = (640, 480)
) -> tuple[np.ndarray, np.ndarray]:
    """Warp an ideal tag36h11 marker into a frame and return it with exact OpenCV-order corners."""

    width, height = size
    cells = 10
    marker = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 8 * cells, borderBits=1)
    padded = np.full((10 * cells, 10 * cells), 255, np.uint8)
    padded[cells : 9 * cells, cells : 9 * cells] = marker
    source = np.array([[cells, cells], [9 * cells, cells], [9 * cells, 9 * cells], [cells, 9 * cells]]) - 0.5
    angle = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    unit = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    corners = unit @ rotation.T * side + [width / 2, height / 2]
    homography = cv2.getPerspectiveTransform(source.astype(np.float32), corners.astype(np.float32))
    image = cv2.warpPerspective(padded, homography, (width, height), flags=cv2.INTER_AREA, borderValue=255)
    return image, corners


def encode_gamma(light: np.ndarray, gamma: float, black: float = 0.08, span: float = 0.72) -> np.ndarray:
    return np.clip(np.rint(255 * (black + span * light) ** (1 / gamma)), 0, 255).astype(np.uint8)


def streaked_scene(
    side: int, direction: float, streak: float, angle: float, gamma: float = 2.2, **tone: float
) -> tuple[np.ndarray, np.ndarray]:
    """Render tag 42 under a linear-light motion streak `streak` cells long, then gamma-encode it."""

    image, expected = scene(42, side, angle_deg=angle)
    length = streak * side / 8
    kernel = np.zeros((328, 328), np.float32)  # drawn at 8 times the scale it is used at
    dx, dy = np.cos(np.deg2rad(direction)) * length * 4, np.sin(np.deg2rad(direction)) * length * 4
    cv2.line(kernel, (int(164 - dx), int(164 - dy)), (int(164 + dx), int(164 + dy)), 1.0, 1, cv2.LINE_AA)
    kernel = cv2.resize(kernel, (41, 41), interpolation=cv2.INTER_AREA)
    sharp = cv2.GaussianBlur(image.astype(np.float32) / 255, (0, 0), 0.5)
    light = cv2.filter2D(sharp, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    return encode_gamma(light, gamma, **tone), expected


def long_streak_tag(
    family: str,
    tag_id: int,
    side: int,
    angle: float,
    direction: float,
    streak: float,
    flipped: tuple[tuple[int, int], ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """A tag under a linear-light streak `streak` cells long, gamma 2.2; `flipped` (row, column) cells are inverted."""

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, f"DICT_APRILTAG_{family.removeprefix('tag')}"))
    width = dictionary.markerSize + 2
    cells = np.full((width + 2, width + 2), 255, np.uint8)
    cells[1:-1, 1:-1] = cv2.aruco.generateImageMarker(dictionary, tag_id, width, borderBits=1)
    for row, column in flipped:
        cells[row, column] ^= 255
    size = 2 * side + 60
    turn = np.deg2rad(angle)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    unit = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    corners = unit @ rotation.T * side + size / 2
    source = np.array([[1, 1], [width + 1, 1], [width + 1, width + 1], [1, width + 1]], np.float32) * 20 - 0.5
    homography = cv2.getPerspectiveTransform(source, ((corners + 0.5) * 4 - 0.5).astype(np.float32))
    artwork = cv2.resize(cells, None, fx=20, fy=20, interpolation=cv2.INTER_NEAREST)
    sharp = cv2.warpPerspective(artwork, homography, (4 * size, 4 * size), flags=cv2.INTER_AREA, borderValue=255)
    half = 2 * streak * side / width
    dx, dy = np.cos(np.deg2rad(direction)) * half, np.sin(np.deg2rad(direction)) * half
    kernel = np.zeros((257, 257), np.float32)
    cv2.line(kernel, (round(128 - dx), round(128 - dy)), (round(128 + dx), round(128 + dy)), 1.0, 1, cv2.LINE_AA)
    light = cv2.filter2D(sharp.astype(np.float32) / 255, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    light = cv2.resize(light, (size, size), interpolation=cv2.INTER_AREA)
    return encode_gamma(light, 2.2, black=0.04, span=0.8), corners


def worst_corner_error(actual: np.ndarray, expected: np.ndarray) -> float:
    actual_pts = np.asarray(actual, dtype=float).reshape(4, 2)
    expected_pts = np.asarray(expected, dtype=float).reshape(4, 2)
    return min(
        float(np.linalg.norm(np.roll(actual_pts, shift, axis=0) - expected_pts, axis=1).max()) for shift in range(4)
    )


def rot90_corners(corners: np.ndarray, width: int) -> np.ndarray:
    """Transform pixel-center corners to match one counter-clockwise np.rot90 step of an image of `width`."""

    pts = np.asarray(corners, dtype=float)
    return np.column_stack((pts[:, 1], width - 1 - pts[:, 0]))


def example_calibration() -> CameraCalibration:
    """A distortion-free 640x480 example calibration."""

    return CameraCalibration(
        camera_matrix=np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
        distortion_coefficients=np.zeros(5),
        image_size=(640, 480),
        provenance=ArtifactProvenance(ProvenanceKind.EXAMPLE, "test calibration"),
    )


def lattice_81_frame() -> np.ndarray:
    """A 9x9 board of tags with 2 px cells; a blot on the last tag leaves it for board-lattice recovery to read."""

    frame = np.full((300, 300), 255, dtype=np.uint8)
    pitch = 24
    for r in range(9):
        for c in range(9):
            tag = tag_image(r * 9 + c, cell_px=2, quiet_zone_cells=0)
            y0, x0 = 40 + r * pitch, 40 + c * pitch
            frame[y0 : y0 + tag.shape[0], x0 : x0 + tag.shape[1]] = tag
    frame[40 + 8 * pitch + 14 : 40 + 8 * pitch + 20, 40 + 8 * pitch + 14 : 40 + 8 * pitch + 22] = 0
    return frame
