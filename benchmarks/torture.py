"""Deterministic high-stress synthetic generators targeting real optical, geometric, family, and negative failure modes.

Four streams feed directly into the master benchmark catalog:
- ``iter_optical``: linear-light cast shadows, specular glare, heavy motion blur, extreme low-light shot+read noise,
  rolling-shutter row shear, and heavy JPEG compression with sharpening halos.
- ``iter_geometry``: tiny tags (10-18 px), extreme oblique tilt (55-72 deg), huge close-up tags, Brown-Conrady radial
  fisheye tags near the frame edge (with exact analytically distorted corners), tightly packed touching tag grids, and
  cardinal 0/90/180/270 rotations near frame boundaries.
- ``iter_families``: all nine NAPA tag families (classic and reversed-border) under oblique perspective, blur+noise,
  low contrast, small scale, and lighting gradients with exact subpixel corners.
- ``iter_negatives``: adversarial tag-free frames (near-code 4-5 bit flips with perspective/blur/noise, cross-family
  tags under tag36h11, and multi-scale checkerboards / concentric / QR-like / barcode textures).
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import cv2
import numpy as np

from benchmarks import performance_matrix as pm
from benchmarks import photometric as ph
from napa_vision import families
from napa_vision.tags import family_layout, tag_cells

OPTICAL_SCENARIOS = (
    "shadow-bisect",
    "specular-glare",
    "heavy-motion-blur",
    "extreme-low-light",
    "rolling-shutter",
    "heavy-compression",
)
GEOMETRY_SCENARIOS = (
    "tiny-tags",
    "extreme-oblique",
    "huge-closeup",
    "fisheye-edge",
    "touching-grid",
    "quad-rotations",
)
FAMILY_SCENARIOS = (
    "oblique",
    "blur-noise",
    "low-contrast",
    "small-20px",
    "shadow-gradient",
)
NEGATIVE_SCENARIOS = (
    "near-code-4bit",
    "near-code-5bit",
    "other-family",
    "adversarial-patterns",
)


def _render_pattern_exact(
    image: np.ndarray,
    cells: np.ndarray,
    detected_width: int,
    corners: np.ndarray,
    *,
    black: float = 30.0,
    white: float = 235.0,
) -> None:
    """Composite an n x n cell grid (0 black, 255 white) whose inner ``detected_width`` square maps to ``corners``."""
    height, width = image.shape
    n = cells.shape[0]
    inset = (n - detected_width) / 2.0
    lo, hi = inset - 0.5, n - inset - 0.5
    source = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi]], np.float64)
    to_image = cv2.getPerspectiveTransform(source.astype(np.float32), np.asarray(corners, np.float32)).astype(
        np.float64
    )
    outer = cv2.perspectiveTransform(
        np.array([[[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]]], np.float64), to_image
    )[0]
    x0 = max(0, int(math.floor(outer[:, 0].min())) - 1)
    y0 = max(0, int(math.floor(outer[:, 1].min())) - 1)
    x1 = min(width, int(math.ceil(outer[:, 0].max())) + 2)
    y1 = min(height, int(math.ceil(outer[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    ss = pm.SUPERSAMPLE
    step = 1.0 / ss
    xs = x0 - 0.5 + (np.arange((x1 - x0) * ss) + 0.5) * step
    ys = y0 - 0.5 + (np.arange((y1 - y0) * ss) + 0.5) * step
    grid_x, grid_y = np.meshgrid(xs, ys)
    to_cells = np.linalg.inv(to_image)
    w = to_cells[2, 0] * grid_x + to_cells[2, 1] * grid_y + to_cells[2, 2]
    u = (to_cells[0, 0] * grid_x + to_cells[0, 1] * grid_y + to_cells[0, 2]) / w
    v = (to_cells[1, 0] * grid_x + to_cells[1, 1] * grid_y + to_cells[1, 2]) / w
    col = np.floor(u + 0.5).astype(np.int64)
    row = np.floor(v + 0.5).astype(np.int64)
    inside = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    values = np.where(inside, cells[np.clip(row, 0, n - 1), np.clip(col, 0, n - 1)], 255).astype(np.float32)
    values = black + (white - black) * values / 255.0
    shape = (y1 - y0, ss, x1 - x0, ss)
    coverage = inside.astype(np.float32).reshape(shape).mean(axis=(1, 3))
    tag = (values * inside).reshape(shape).sum(axis=(1, 3)) / (ss * ss)
    patch = image[y0:y1, x0:x1]
    patch *= 1.0 - coverage
    patch += tag


def render_family_tag(
    image: np.ndarray,
    family: str,
    tag_id: int,
    corners: np.ndarray,
    *,
    black: float = 30.0,
    white: float = 235.0,
) -> None:
    """Composite any NAPA family tag with 4x4 supersampling and exact detected-square corner mapping.

    ``tag_cells`` draws in official AprilRobotics orientation (rotated 180 deg from OpenCV/NAPA canonical corner
    order), so rotating the cell grid 180 deg aligns its corners with NAPA's canonical corner order.
    """
    layout = family_layout(family)
    cells = np.rot90(tag_cells(tag_id, family=family, quiet_zone_cells=1), 2).astype(np.uint8) * 255
    _render_pattern_exact(image, cells, layout.width, corners, black=black, white=white)


def _srgb_encode(radiance: np.ndarray) -> np.ndarray:
    return 255.0 * ph.TONES["srgb"][0](np.clip(radiance, 0.0, 1.0).astype(np.float64))


def _srgb_decode(encoded: np.ndarray | float) -> np.ndarray | float:
    return ph.TONES["srgb"][1](np.clip(encoded, 0.0, 255.0) / 255.0)


def _optical_frame(scenario: str, index: int, seed: int) -> tuple[str, str, str, np.ndarray, list[pm.TagTruth], dict]:
    width, height = (1280, 720) if index % 2 else (640, 480)
    rng = np.random.default_rng((seed, 9101, OPTICAL_SCENARIOS.index(scenario), index))
    scale = height / 480.0
    bg_name = str(rng.choice(("uniform", "texture", "shapes")))
    bg = pm.BACKGROUNDS[bg_name](rng, width, height)
    radiance = _srgb_decode(bg).astype(np.float32)

    count = int(rng.integers(1, 4))
    side_range = (42.0 * scale, 130.0 * scale)
    tags = pm.place_tags(rng, width, height, count, side_range, max_tilt_deg=35.0)
    for tag in tags:
        black = float(rng.uniform(15, 50))
        white = float(rng.uniform(195, 245))
        pm.render_tag(
            radiance,
            tag.tag_id,
            tag.corners,
            black=float(_srgb_decode(black)),
            white=float(_srgb_decode(white)),
        )

    details: dict[str, object] = {"scenario": scenario, "background": bg_name}
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    if scenario == "shadow-bisect":
        # Cast a sharp linear-light shadow cutting diagonally across the first tag's centre.
        anchor = tags[0].corners.mean(axis=0) if tags else np.array([width / 2.0, height / 2.0])
        angle = float(rng.uniform(0, 2 * math.pi))
        attenuation = float(rng.uniform(0.22, 0.55))
        penumbra = float(rng.uniform(1.2, 4.5)) * scale
        signed = (xx - anchor[0]) * math.cos(angle) + (yy - anchor[1]) * math.sin(angle)
        mask = 0.5 * (1.0 + np.tanh(signed / penumbra))
        radiance *= attenuation + (1.0 - attenuation) * mask
        radiance = cv2.GaussianBlur(radiance, (0, 0), 0.45)
        encoded = _srgb_encode(radiance) + rng.normal(0.0, 1.5, (height, width))
        details.update(attenuation=round(attenuation, 3), penumbra_px=round(penumbra, 2))

    elif scenario == "specular-glare":
        # Bright specular hotspot near one tag corner/side that saturates highlights in linear light.
        for tag in tags[:1]:
            corner = tag.corners[int(rng.integers(0, 4))]
            center = tag.corners.mean(axis=0)
            side = float(np.linalg.norm(tag.corners[1] - tag.corners[0]))
            # Place glare near or slightly outside a corner so an edge is washed out while payload stays readable.
            outward = corner - center
            outward = outward / max(float(np.linalg.norm(outward)), 1e-6)
            cx, cy = corner + outward * float(rng.uniform(0.0, 0.35)) * side
            sigma = float(rng.uniform(0.14, 0.30)) * side
            peak = float(rng.uniform(0.65, 1.35))
            radiance += peak * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
            details.update(glare_peak=round(peak, 2), glare_sigma_px=round(sigma, 2))
        radiance = cv2.GaussianBlur(radiance, (0, 0), 0.5)
        encoded = _srgb_encode(radiance) + rng.normal(0.0, 1.5, (height, width))

    elif scenario == "heavy-motion-blur":
        length = round(float(rng.uniform(7.0, 15.0)) * scale, 1)
        deg = round(float(rng.uniform(0.0, 180.0)), 1)
        radiance = cv2.GaussianBlur(radiance, (0, 0), 0.45)
        radiance = cv2.filter2D(radiance, -1, ph.motion_kernel(length, deg))
        encoded = _srgb_encode(radiance) + rng.normal(0.0, 1.5, (height, width))
        details.update(motion_px=length, motion_deg=deg)

    elif scenario == "extreme-low-light":
        # Dim linear exposure + Poisson shot noise + Gaussian sensor read noise.
        gain = float(rng.uniform(0.025, 0.085))
        photons = float(rng.uniform(120.0, 320.0))
        expected = np.clip(radiance * gain, 0.0, 1.0) * photons
        noisy_rad = rng.poisson(expected).astype(np.float32) / photons
        read_noise = rng.normal(0.0, float(rng.uniform(2.5, 5.5)), (height, width))
        encoded = _srgb_encode(noisy_rad) + read_noise
        details.update(gain=round(gain, 4), full_well_photons=round(photons, 1))

    elif scenario == "rolling-shutter":
        # Horizontal row shear: x_out = x_in + shear * (y - height/2); update exact ground-truth corners.
        shear = float(rng.uniform(0.04, 0.14)) * float(rng.choice((-1.0, 1.0)))
        cy = height / 2.0
        matrix = np.array([[1.0, shear, -shear * cy], [0.0, 1.0, 0.0]], dtype=np.float32)
        radiance = cv2.GaussianBlur(radiance, (0, 0), 0.45)
        warped = cv2.warpAffine(
            radiance, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        sheared_tags = []
        for tag in tags:
            c = tag.corners.copy()
            c[:, 0] = c[:, 0] + shear * (c[:, 1] - cy)
            # Only keep tags whose shifted corners stay comfortably inside the image.
            if (c[:, 0] >= 4).all() and (c[:, 0] <= width - 5).all():
                sheared_tags.append(pm.TagTruth(tag.tag_id, c))
        tags = sheared_tags
        encoded = _srgb_encode(warped) + rng.normal(0.0, 1.5, (height, width))
        details.update(shear_px_per_row=round(shear, 4))

    else:  # heavy-compression
        quality = int(rng.integers(12, 29))
        sharpen = float(rng.uniform(0.4, 1.1))
        radiance = cv2.GaussianBlur(radiance, (0, 0), 0.5)
        raw = pm._to_uint8(_srgb_encode(radiance) + rng.normal(0.0, 1.5, (height, width)))
        # Add unsharp-mask ringing before heavy JPEG quantization.
        blurred = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 1.2)
        ringed = pm._to_uint8(raw.astype(np.float32) + sharpen * (raw.astype(np.float32) - blurred))
        ok, buf = cv2.imencode(".jpg", ringed, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        encoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        details.update(jpeg_quality=quality, unsharp_amount=round(sharpen, 2))

    return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(encoded), tags, details


def iter_optical(cases: int, seed: int = 2468) -> Iterator[tuple[str, str, str, np.ndarray, list[pm.TagTruth], dict]]:
    for scenario in OPTICAL_SCENARIOS:
        for index in range(cases):
            yield _optical_frame(scenario, index, seed)


def _distort_points_bc(pts: np.ndarray, cx: float, cy: float, fx: float, fy: float, k1: float, k2: float) -> np.ndarray:
    """Apply Brown-Conrady radial distortion to undistorted pixel coordinates."""
    xn = (pts[:, 0] - cx) / fx
    yn = (pts[:, 1] - cy) / fy
    r2 = xn * xn + yn * yn
    scale = 1.0 + k1 * r2 + k2 * r2 * r2
    return np.stack([cx + fx * xn * scale, cy + fy * yn * scale], axis=-1)


def _undistort_grid_bc(
    width: int, height: int, cx: float, cy: float, fx: float, fy: float, k1: float, k2: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build inverse remap (distorted -> undistorted pixel) via Newton iteration for exact cv2.remap distortion."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    xd = (xx - cx) / fx
    yd = (yy - cy) / fy
    rd = np.hypot(xd, yd)
    # Solve r * (1 + k1*r^2 + k2*r^4) = rd for r via 6 Newton steps.
    r = rd.copy()
    for _ in range(6):
        r2 = r * r
        f = r * (1.0 + k1 * r2 + k2 * r2 * r2) - rd
        df = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
        r -= f / np.maximum(df, 1e-6)
    ratio = np.where(rd > 1e-9, r / np.maximum(rd, 1e-9), 1.0)
    xu = (cx + fx * xd * ratio).astype(np.float32)
    yu = (cy + fy * yd * ratio).astype(np.float32)
    return xu, yu


def _geometry_frame(scenario: str, index: int, seed: int) -> tuple[str, str, str, np.ndarray, list[pm.TagTruth], dict]:
    rng = np.random.default_rng((seed, 9202, GEOMETRY_SCENARIOS.index(scenario), index))
    details: dict[str, object] = {"scenario": scenario}

    if scenario == "tiny-tags":
        width, height = (1280, 720) if index % 2 else (640, 480)
        image = pm.BACKGROUNDS[str(rng.choice(("uniform", "texture")))](rng, width, height)
        tags = pm.place_tags(rng, width, height, int(rng.integers(2, 6)), (10.0, 18.5), max_tilt_deg=25.0)
        for tag in tags:
            pm.render_tag(
                image, tag.tag_id, tag.corners, black=float(rng.uniform(15, 45)), white=float(rng.uniform(205, 245))
            )
        image += rng.normal(0.0, 1.5, image.shape)
        return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(image), tags, details

    if scenario == "extreme-oblique":
        width, height = (1280, 720) if index % 2 else (640, 480)
        scale = height / 480.0
        image = pm.BACKGROUNDS[str(rng.choice(("uniform", "texture")))](rng, width, height)
        tags = pm.place_tags(
            rng,
            width,
            height,
            int(rng.integers(1, 4)),
            (70.0 * scale, 150.0 * scale),
            min_tilt_deg=55.0,
            max_tilt_deg=72.0,
        )
        for tag in tags:
            pm.render_tag(
                image, tag.tag_id, tag.corners, black=float(rng.uniform(15, 45)), white=float(rng.uniform(205, 245))
            )
        image += rng.normal(0.0, 1.5, image.shape)
        return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(image), tags, details

    if scenario == "huge-closeup":
        width, height = (1280, 720) if index % 2 else (640, 480)
        image = pm.BACKGROUNDS[str(rng.choice(("uniform", "texture")))](rng, width, height)
        side = float(rng.uniform(0.58, 0.80)) * height
        center = (
            width / 2.0 + float(rng.uniform(-0.12, 0.12)) * width,
            height / 2.0 + float(rng.uniform(-0.08, 0.08)) * height,
        )
        corners = pm.tag_pose(rng, side, center, max_tilt_deg=18.0)
        # Ensure corners stay inside image bounds.
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        if lo[0] < 8 or lo[1] < 8 or hi[0] > width - 9 or hi[1] > height - 9:
            corners = pm.tag_pose(rng, 0.56 * height, (width / 2.0, height / 2.0), max_tilt_deg=12.0)
        tag = pm.TagTruth(int(rng.integers(pm.TAG_COUNT)), corners)
        pm.render_tag(
            image, tag.tag_id, tag.corners, black=float(rng.uniform(15, 45)), white=float(rng.uniform(205, 245))
        )
        image += rng.normal(0.0, 1.5, image.shape)
        return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(image), [tag], details

    if scenario == "fisheye-edge":
        # Render in an expanded undistorted canvas, then apply exact Brown-Conrady barrel distortion.
        width, height = 1280, 720
        cx, cy = width / 2.0, height / 2.0
        fx = fy = float(rng.uniform(560.0, 720.0))
        # Keep 1 + 3*k1*r^2 + 5*k2*r^4 > 0 across all corners so Brown-Conrady stays strictly monotonic & invertible.
        k1 = float(rng.uniform(-0.22, -0.12))
        k2 = float(rng.uniform(0.06, 0.12))
        pad = 320
        big_w, big_h = width + 2 * pad, height + 2 * pad
        canvas = pm.BACKGROUNDS["uniform"](rng, big_w, big_h)
        # Place 4-6 tags distributed across center and perimeter so both lens estimation and bowed-edge polish engage.
        ids = rng.choice(pm.TAG_COUNT, size=6, replace=False)
        anchors_distorted = [
            (width * 0.50, height * 0.50),
            (width * 0.25, height * 0.35),
            (width * 0.75, height * 0.65),
            (width * 0.08, height * 0.14),
            (width * 0.92, height * 0.18),
            (width * 0.91, height * 0.84),
        ]
        # Build undistorted remap once and place tags at undistorted coordinates that land at anchors_distorted.
        map_x, map_y = _undistort_grid_bc(width, height, cx, cy, fx, fy, k1, k2)
        tags: list[pm.TagTruth] = []
        for idx_t, (ax, ay) in enumerate(anchors_distorted):
            ax = float(np.clip(ax + rng.uniform(-35, 35), 42, width - 42))
            ay = float(np.clip(ay + rng.uniform(-30, 30), 42, height - 42))
            ux = float(map_x[int(round(ay)), int(round(ax))]) + pad
            uy = float(map_y[int(round(ay)), int(round(ax))]) + pad
            side = float(rng.uniform(75.0, 125.0))
            u_corners = pm.tag_pose(rng, side, (ux, uy), max_tilt_deg=22.0)
            d_corners = _distort_points_bc(u_corners - np.array([pad, pad]), cx, cy, fx, fy, k1, k2)
            # Keep tags whose distorted corners all land inside the visible frame (near edges allowed).
            if (
                (d_corners[:, 0] >= 2).all()
                and (d_corners[:, 0] <= width - 3).all()
                and (d_corners[:, 1] >= 2).all()
                and (d_corners[:, 1] <= height - 3).all()
            ):
                if all(np.linalg.norm(d_corners.mean(0) - t.corners.mean(0)) > 95.0 for t in tags):
                    pm.render_tag(
                        canvas,
                        int(ids[idx_t]),
                        u_corners,
                        black=float(rng.uniform(18, 45)),
                        white=float(rng.uniform(210, 245)),
                    )
                    tags.append(pm.TagTruth(int(ids[idx_t]), d_corners))
        distorted = cv2.remap(
            canvas, map_x + pad, map_y + pad, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        distorted += rng.normal(0.0, 1.5, distorted.shape)
        details.update(fx=round(fx, 1), k1=round(k1, 4), k2=round(k2, 4))
        return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(distorted), tags, details

    if scenario == "touching-grid":
        # Dense 2x2 or 3x3 cluster of tags with tight quiet-zone spacing (tests split_touching and dense separation).
        width, height = 1280, 720
        image = pm.BACKGROUNDS[str(rng.choice(("uniform", "texture")))](rng, width, height)
        rows = int(rng.choice((2, 3)))
        cols = int(rng.choice((2, 3)))
        side = float(rng.uniform(55.0, 95.0))
        gap_cells = float(rng.uniform(1.0, 2.2))
        pitch = side * (1.0 + gap_cells / 8.0)
        # Apply a shared 3D plane homography to the entire board so all tags lie on one tilted plane.
        roll = float(rng.uniform(0.0, 2 * math.pi))
        tilt = math.radians(float(rng.uniform(0.0, 35.0)))
        axis = float(rng.uniform(0.0, 2 * math.pi))
        roll_m = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
        k = np.array([math.cos(axis), math.sin(axis), 0.0])
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        tilt_m = np.eye(3) + math.sin(tilt) * kx + (1 - math.cos(tilt)) * kx @ kx
        board_span = max(rows, cols) * pitch
        dist = 3.0 * board_span
        center = np.array([width / 2.0 + rng.uniform(-90, 90), height / 2.0 + rng.uniform(-60, 60)])
        ids = rng.choice(pm.TAG_COUNT, size=rows * cols, replace=False)
        tags = []
        black, white = float(rng.uniform(15, 45)), float(rng.uniform(210, 245))
        # Paint onto a dedicated white board with min-compositing so quiet zones never erase a neighbor's black border.
        board_layer = np.full_like(image, white)
        board_mask = np.zeros_like(image)
        for r in range(rows):
            for c in range(cols):
                ox = (c - (cols - 1) / 2.0) * pitch
                oy = (r - (rows - 1) / 2.0) * pitch
                sq = np.array(
                    [
                        [ox - side / 2, oy - side / 2, 0.0],
                        [ox + side / 2, oy - side / 2, 0.0],
                        [ox + side / 2, oy + side / 2, 0.0],
                        [ox - side / 2, oy + side / 2, 0.0],
                    ]
                )
                pts = sq @ roll_m.T @ tilt_m.T
                proj = pts[:, :2] / (dist + pts[:, 2:3]) * dist + center
                tid = int(ids[r * cols + c])
                single = np.full_like(image, white)
                pm.render_tag(single, tid, proj, black=black, white=white)
                board_layer = np.minimum(board_layer, single)
                # Mark board coverage (including quiet zone)
                hull = cv2.convexHull(proj.astype(np.float32))
                cv2.fillConvexPoly(board_mask, np.round(hull).astype(np.int32), 1.0)
                tags.append(pm.TagTruth(tid, proj))
        board_mask = cv2.dilate(board_mask, np.ones((15, 15), np.uint8))
        image = np.where(board_mask > 0, board_layer, image)
        image += rng.normal(0.0, 1.5, image.shape)
        details.update(grid=f"{rows}x{cols}", gap_cells=round(gap_cells, 2))
        return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(image), tags, details

    # quad-rotations: exact 0/90/180/270 rotations near all four image edges.
    width, height = 640, 480
    image = pm.BACKGROUNDS["uniform"](rng, width, height)
    rot_idx = index % 4
    angle = rot_idx * (math.pi / 2.0)
    side = float(rng.uniform(44.0, 96.0))
    half = side / 2.0
    margin = side * 0.14 + float(rng.uniform(2.0, 8.0))
    edge_centers = [
        (margin + half, height / 2.0),
        (width - margin - half, height / 2.0),
        (width / 2.0, margin + half),
        (width / 2.0, height - margin - half),
    ]
    cx, cy = edge_centers[(index // 4) % 4]
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    sq = np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) @ rot.T + np.array([cx, cy])
    tag = pm.TagTruth(int(rng.integers(pm.TAG_COUNT)), sq)
    pm.render_tag(image, tag.tag_id, tag.corners, black=float(rng.uniform(15, 45)), white=float(rng.uniform(210, 245)))
    image += rng.normal(0.0, 1.5, image.shape)
    details.update(rotation_deg=rot_idx * 90)
    return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(image), [tag], details


def iter_geometry(cases: int, seed: int = 2468) -> Iterator[tuple[str, str, str, np.ndarray, list[pm.TagTruth], dict]]:
    for scenario in GEOMETRY_SCENARIOS:
        for index in range(cases):
            yield _geometry_frame(scenario, index, seed)


def _family_torture_frame(
    family: str, scenario: str, index: int, seed: int
) -> tuple[str, str, str, np.ndarray, list[pm.TagTruth], dict]:
    width, height = 640, 480
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, 9303, FAMILY_SCENARIOS.index(scenario), index, *family.encode()])
    )
    layout = family_layout(family)
    image = pm.BACKGROUNDS[str(rng.choice(("uniform", "texture")))](rng, width, height)

    if scenario == "small-20px":
        side = float(rng.uniform(20.0, 32.0))
        max_tilt = 22.0
    elif scenario == "oblique":
        side = float(rng.uniform(75.0, 130.0))
        max_tilt = 52.0
    else:
        side = float(rng.uniform(55.0, 120.0))
        max_tilt = 32.0

    # Leave extra margin for reversed-border families whose outer printed canvas is wider than the detected square.
    ratio = layout.total_width / max(layout.width, 1)
    max_side = (min(width, height) * 0.42 - 12.0) / (ratio * 0.85)
    side = min(side, max_side)
    reach = side * ratio * 0.85 + 12.0
    cx = float(rng.uniform(reach, width - reach))
    cy = float(rng.uniform(reach, height - reach))
    min_tilt = 35.0 if scenario == "oblique" else 0.0
    corners = pm.tag_pose(rng, side, (cx, cy), min_tilt_deg=min_tilt, max_tilt_deg=max_tilt)
    tag_id = int(rng.integers(layout.ncodes))

    if scenario == "low-contrast":
        black = float(rng.uniform(75, 115))
        white = black + float(rng.uniform(42, 78))
    else:
        black = float(rng.uniform(15, 50))
        white = float(rng.uniform(200, 245))

    render_family_tag(image, family, tag_id, corners, black=black, white=white)

    if scenario == "blur-noise":
        image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.8, 1.6)))
        image += rng.normal(0.0, float(rng.uniform(5.0, 11.0)), image.shape)
    elif scenario == "shadow-gradient":
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        angle = float(rng.uniform(0, 2 * math.pi))
        grad = (xx / width - 0.5) * math.cos(angle) + (yy / height - 0.5) * math.sin(angle)
        image *= 0.45 + 0.55 * np.clip(grad + 0.5, 0.0, 1.0)
        image += rng.normal(0.0, 2.0, image.shape)
    else:
        image += rng.normal(0.0, 1.5, image.shape)

    return (
        f"{family}-{scenario}-{index:03d}",
        scenario,
        family,
        pm._to_uint8(image),
        [pm.TagTruth(tag_id, corners)],
        {"scenario": scenario, "family": family, "side_px": round(side, 1)},
    )


def iter_families(cases: int, seed: int = 2468) -> Iterator[tuple[str, str, str, np.ndarray, list[pm.TagTruth], dict]]:
    for family in families():
        for scenario in FAMILY_SCENARIOS:
            for index in range(cases):
                yield _family_torture_frame(family, scenario, index, seed)


def _negative_frame(scenario: str, index: int, seed: int) -> tuple[str, str, str, np.ndarray, None, dict]:
    width, height = 1280, 720
    rng = np.random.default_rng((seed, 9404, NEGATIVE_SCENARIOS.index(scenario), index))
    image = pm.BACKGROUNDS[str(rng.choice(("uniform", "texture", "shapes")))](rng, width, height)
    details: dict[str, object] = {"scenario": scenario}

    if scenario in {"near-code-4bit", "near-code-5bit"}:
        # tag36h11 default max_hamming is 3 (min_distance 11), so flipping 4 or 5 bits from any valid code stays
        # strictly beyond max_hamming=3 and must never decode.
        flips = 4 if scenario == "near-code-4bit" else 5
        layout = family_layout("tag36h11")
        n_tags = int(rng.integers(6, 15))
        placed = pm.place_tags(rng, width, height, n_tags, (40.0, 96.0), max_tilt_deg=35.0)
        for tag in placed:
            code = layout.codes[int(rng.integers(layout.ncodes))]
            for bit in rng.choice(layout.nbits, size=flips, replace=False):
                code ^= 1 << int(bit)
            cells = np.zeros((layout.width, layout.width), np.uint8)
            for k, (x, y) in enumerate(layout.cells):
                cells[y, x] = 255 * ((code >> (layout.nbits - 1 - k)) & 1)
            cells = np.pad(cells, 1, constant_values=255)
            pm.render_cells(
                image,
                cells,
                tag.corners,
                black=float(rng.uniform(15, 45)),
                white=float(rng.uniform(210, 245)),
            )
        if index % 2:
            image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.3, 0.8)))
        image += rng.normal(0.0, float(rng.uniform(1.5, 5.0)), image.shape)
        details.update(flips=flips, count=len(placed))

    elif scenario == "other-family":
        # Render valid tags from non-36h11 families; detector runs as tag36h11 and must reject all of them.
        others = [f for f in families() if f != "tag36h11"]
        other = others[index % len(others)]
        layout = family_layout(other)
        placed = pm.place_tags(rng, width, height, int(rng.integers(4, 10)), (35.0, 105.0), max_tilt_deg=35.0)
        for tag in placed:
            tid = int(rng.integers(layout.ncodes))
            render_family_tag(
                image,
                other,
                tid,
                tag.corners,
                black=float(rng.uniform(15, 50)),
                white=float(rng.uniform(200, 245)),
            )
        image += rng.normal(0.0, 2.0, image.shape)
        details.update(source_family=other, count=len(placed))

    else:  # adversarial-patterns: multi-scale checkerboards, nested squares, QR-like finders, barcodes
        canvas = pm._to_uint8(image)
        # Checkerboard patch
        step = int(rng.choice((6, 10, 16, 24)))
        yy, xx = np.mgrid[0:240, 0:240]
        checker = (((xx // step) + (yy // step)) % 2 * 210 + 20).astype(np.uint8)
        ox, oy = int(rng.integers(20, width - 260)), int(rng.integers(20, height - 260))
        canvas[oy : oy + 240, ox : ox + 240] = checker
        # Nested concentric squares (QR-finder lookalikes)
        for _ in range(12):
            cx, cy = int(rng.integers(60, width - 60)), int(rng.integers(60, height - 60))
            sz = int(rng.integers(14, 55))
            for ring, val in ((sz, 240), (int(sz * 0.8), 20), (int(sz * 0.55), 240), (int(sz * 0.3), 20)):
                cv2.rectangle(canvas, (cx - ring, cy - ring), (cx + ring, cy + ring), val, -1)
        # Barcode stripes
        bx, by = int(rng.integers(20, width - 220)), int(rng.integers(20, height - 140))
        x = bx
        while x < bx + 200:
            w = int(rng.integers(2, 9))
            cv2.rectangle(canvas, (x, by), (min(x + w, bx + 200), by + 110), int(rng.choice((20, 235))), -1)
            x += w
        image = cv2.GaussianBlur(canvas.astype(np.float32), (0, 0), float(rng.uniform(0.3, 1.0)))
        image += rng.normal(0.0, float(rng.uniform(1.5, 6.0)), image.shape)

    return f"{scenario}-{index:03d}", scenario, "tag36h11", pm._to_uint8(image), None, details


def iter_negatives(cases: int, seed: int = 2468) -> Iterator[tuple[str, str, str, np.ndarray, None, dict]]:
    for scenario in NEGATIVE_SCENARIOS:
        for index in range(cases):
            yield _negative_frame(scenario, index, seed)
