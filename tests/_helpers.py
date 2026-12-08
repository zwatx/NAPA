"""Shared OpenCV synthetic scene and geometry helpers for detector tests."""

from __future__ import annotations

import cv2
import numpy as np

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
    """Render tag 42 with a linear-light motion streak (`streak` cells half-length) and gamma encoding."""

    image, expected = scene(42, side, angle_deg=angle)
    half = streak * side / 8
    kernel = np.zeros((328, 328), np.float32)
    dx, dy = np.cos(np.deg2rad(direction)) * half * 4, np.sin(np.deg2rad(direction)) * half * 4
    cv2.line(kernel, (int(164 - dx), int(164 - dy)), (int(164 + dx), int(164 + dy)), 1.0, 1, cv2.LINE_AA)
    kernel = cv2.resize(kernel, (41, 41), interpolation=cv2.INTER_AREA)
    sharp = cv2.GaussianBlur(image.astype(np.float32) / 255, (0, 0), 0.5)
    light = cv2.filter2D(sharp, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    return encode_gamma(light, gamma, **tone), expected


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
