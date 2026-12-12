"""Renders that blur, expose and clip in linear light and then apply a camera tone curve.

The matrix renderer blurs the 8-bit encoded values directly, which is only right for a linear camera. Real cameras
integrate light, so the optics, motion, exposure gain and sensor clipping act on radiance, and the tone curve comes
after. An edge blurred that way no longer crosses the encoded midpoint at its true position. Every frame here is
rendered once per tone curve from the same seed, so the curves see the same tags, poses, levels and blur, and a
difference between them is the tone curve's alone. Under ``linear`` the curve is the identity, so the degradations
act on encoded values as in the matrix renderer, though with their own kernels and ranges.

``python -m benchmarks.photometric OUTPUT`` freezes the set as a master-bench pack: ``list.txt``, ``master-truth.jsonl``
(labels, render details and file hashes) and ``SHA256SUMS``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from benchmarks import performance_matrix as pm


def _srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _srgb_inverse(y: np.ndarray) -> np.ndarray:
    return np.where(y <= 0.04045, y / 12.92, np.power((y + 0.055) / 1.055, 2.4))


def _rec709(x: np.ndarray) -> np.ndarray:
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 0.45) - 0.099)


def _rec709_inverse(y: np.ndarray) -> np.ndarray:
    return np.where(y < 0.081, y / 4.5, np.power((y + 0.099) / 1.099, 1 / 0.45))


def _gamma(exponent: float) -> tuple[Callable, Callable]:
    return (lambda x: np.power(x, 1 / exponent)), (lambda y: np.power(y, exponent))


# Encode (linear 0-1 to encoded 0-1) and decode, per curve.
TONES: dict[str, tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]] = {
    "linear": (lambda x: x, lambda y: y),
    "gamma1.8": _gamma(1.8),
    "gamma2.2": _gamma(2.2),
    "srgb": (_srgb, _srgb_inverse),
    "rec709": (_rec709, _rec709_inverse),
}
# Degradations, each with its draw of parameters in ``_optics``.
KINDS = ("sharp", "blur", "motion", "overexposed")
NOISE_SIGMA = 1.5


@dataclass(frozen=True)
class Optics:
    """What happens to the light: Gaussian PSF sigma, motion length and angle, exposure gain before clipping."""

    blur_sigma: float = 0.0
    motion_px: float = 0.0
    motion_deg: float = 0.0
    gain: float = 1.0


def motion_kernel(length: float, angle_deg: float) -> np.ndarray:
    """A centred box of ``length`` px along ``angle_deg``, splatted bilinearly from 64 samples per pixel."""
    reach = int(math.ceil(length / 2)) + 1
    kernel = np.zeros((2 * reach + 1, 2 * reach + 1), np.float64)
    count = max(2, int(math.ceil(64 * length)))
    t = (np.arange(count) + 0.5) / count - 0.5
    x = reach + t * length * math.cos(math.radians(angle_deg))
    y = reach + t * length * math.sin(math.radians(angle_deg))
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(kernel, (y0 + dy, x0 + dx), w)
    return (kernel / kernel.sum()).astype(np.float32)


def expose(radiance: np.ndarray, optics: Optics, tone: str) -> np.ndarray:
    """Linear radiance (1.0 = sensor full well at unit gain) to encoded 0-255 values, before noise and rounding."""
    image = radiance.astype(np.float32)
    if optics.blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), optics.blur_sigma)
    if optics.motion_px > 0:
        image = cv2.filter2D(image, -1, motion_kernel(optics.motion_px, optics.motion_deg))
    image = np.clip(image * optics.gain, 0.0, 1.0)
    return 255.0 * TONES[tone][0](image.astype(np.float64))


def _optics(rng: np.random.Generator, kind: str) -> Optics:
    if kind == "sharp":
        return Optics(blur_sigma=round(float(rng.uniform(0.3, 0.6)), 2))
    if kind == "blur":
        return Optics(blur_sigma=round(float(rng.uniform(0.8, 2.0)), 2))
    if kind == "motion":
        return Optics(
            blur_sigma=0.5,
            motion_px=round(float(rng.uniform(3, 13)), 1),
            motion_deg=round(float(rng.uniform(0, 180)), 1),
        )
    return Optics(blur_sigma=round(float(rng.uniform(0.5, 1.2)), 2), gain=round(float(rng.uniform(1.3, 2.5)), 2))


def render(kind: str, index: int, tone: str, resolution: tuple[int, int] = (640, 480), seed: int = 2468) -> pm.Frame:
    """One frame. The scene, optics and noise depend on kind, index, resolution and seed, never on the tone curve.

    Background and tag levels are drawn as encoded values, as in the matrix, and decoded with the frame's curve, so
    every curve shows the same flat levels and only the blurred and clipped transitions differ.
    """
    width, height = resolution
    # 4242 keeps these draws apart from the matrix renderer's (seed, scenario, width, height, index) streams.
    rng = np.random.default_rng((seed, 4242, KINDS.index(kind), width, height, index))
    decode = TONES[tone][1]
    background = str(rng.choice(("uniform", "texture")))
    image = pm.BACKGROUNDS[background](rng, width, height)
    radiance = decode(np.clip(image, 0, 255).astype(np.float64) / 255.0).astype(np.float32)
    tags = pm.place_tags(rng, width, height, int(rng.integers(1, 4)), (20.0, 110.0), max_tilt_deg=30)
    levels = []
    for tag in tags:
        black, white = float(rng.uniform(15, 60)), float(rng.uniform(190, 245))
        levels.append((round(black, 2), round(white, 2)))
        pm.render_tag(
            radiance, tag.tag_id, tag.corners, black=float(decode(black / 255.0)), white=float(decode(white / 255.0))
        )
    optics = _optics(rng, kind)
    noise = rng.normal(0.0, NOISE_SIGMA, (height, width))
    encoded = pm._to_uint8(expose(radiance, optics, tone) + noise)
    details = {"kind": kind, "tone": tone, "background": background, "levels": levels, **vars(optics)}
    return pm.Frame(f"{tone}/{kind}", index, resolution, encoded, tags, details)


def iter_frames(cases: int, seed: int = 2468) -> Iterator[pm.Frame]:
    for kind in KINDS:
        for index in range(cases):
            for tone in TONES:
                yield render(kind, index, tone, seed=seed)


def export(output: Path, cases: int, seed: int) -> int:
    """Write the frames as PNGs plus the pack metadata the master bench reads, and a checksum list."""
    output.mkdir(parents=True)
    names, sums = [], []
    with (output / "master-truth.jsonl").open("w") as rows:
        for frame in iter_frames(cases, seed=seed):
            tone, kind = frame.scenario.split("/")
            name = f"{tone}/{kind}-{frame.index:03d}.png"
            (output / tone).mkdir(exist_ok=True)
            ok, data = cv2.imencode(".png", frame.image)
            if not ok:
                raise RuntimeError("PNG encoding failed")
            (output / name).write_bytes(data.tobytes())
            digest = hashlib.sha256(data.tobytes()).hexdigest()
            row = {
                "path": name,
                "panel": frame.scenario,
                "family": "tag36h11",
                "shape": list(frame.image.shape),
                "truth": [{"id": t.tag_id, "corners": t.corners.tolist()} for t in frame.tags],
                "file_sha256": digest,
                "pixel_sha256": hashlib.sha256(frame.image).hexdigest(),
                "source_frame": {"seed": seed, "index": frame.index, **frame.details},
            }
            rows.write(json.dumps(row, allow_nan=False) + "\n")
            names.append(name)
            sums.append(f"{digest}  {name}")
    (output / "list.txt").write_text("\n".join(names) + "\n")
    (output / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return len(names)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new pack directory")
    parser.add_argument("--cases", type=pm._positive_int, default=48, help="scenes per degradation (default: 48)")
    parser.add_argument("--seed", type=int, default=2468)
    args = parser.parse_args(argv)
    print(f"{export(args.output, args.cases, args.seed)} frames in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
