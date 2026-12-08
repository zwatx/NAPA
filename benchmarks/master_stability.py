"""Measure detections' response to controlled changes in the same pixels."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from benchmarks.cpu_backends import DetectFn, Detection
from benchmarks.external import corner_distances

PERTURBATIONS = ("noise-1", "noise-2", "noise-3", "shift-x", "shift-y")


def images(image: np.ndarray, seed: int, frame: int):
    """Perturbations are identical across backends and independent of run selection."""
    rng = np.random.default_rng((seed, frame))
    for name in PERTURBATIONS[:3]:
        noise = rng.integers(-1, 2, image.shape, dtype=np.int16)
        changed = (image.astype(np.int16) + noise).clip(0, 255).astype(np.uint8)
        yield name, changed, (0, 0)
    for name, dx, dy in (("shift-x", 1, 0), ("shift-y", 0, 1)):
        changed = cv2.copyMakeBorder(image, dy, 0, dx, 0, cv2.BORDER_REPLICATE)[: image.shape[0], : image.shape[1]]
        yield name, np.ascontiguousarray(changed), (dx, dy)


def response(
    before: list[Detection],
    detect: DetectFn,
    image: np.ndarray,
    displacement: tuple[int, int],
) -> dict:
    after = detect(image)
    counts = Counter(i for i, _ in before)
    augmented = Counter(i for i, _ in after)
    lookup = dict(after)
    deltas = [
        float(corner_distances(lookup[i] - displacement, q).max()) for i, q in before if counts[i] == augmented[i] == 1
    ]
    return {
        "ids_removed": sum((counts - augmented).values()),
        "ids_added": sum((augmented - counts).values()),
        "unique_shared": len(deltas),
        "worst_corner_delta_px": deltas,
    }
