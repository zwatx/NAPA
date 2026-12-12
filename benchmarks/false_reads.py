"""Reads of tags that are not there, on tag-free frames and on generated hard negatives.

A frame of hard negatives is a grid of tag-shaped squares, each with a valid black border and a payload that is not
a code of the detector's family: uniform random bits, a valid code with exactly ``k`` bits flipped, or another
family's tag. Each square reaches the decoder, so one frame holds 130 known candidates and ten million candidates
take about 77,000 frames. Every frame is regenerated from its seed; the run records a digest of all pixels, so two
runs can show they saw the same corpus without storing it.

Reads are tallied by outcome and corrected bits: ``source/hK`` when a ``near`` square reads back as the code it was
made from, ``other/hK`` otherwise. ``uniform_rate`` is the model the false-read budget assumes: a uniformly random
word lies exactly ``h`` bits from one of the family's codes, in one of its four turns, with probability
4·N·C(n, h)/2^n per code lookup. A candidate costs at least one lookup, so reads per candidate on the generated grids
are an upper bound on the detector's false reads per lookup, the rate to hold against that model. Tag-free frames
(``clutter`` and ``pack``) have no known candidates and give reads per frame.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from benchmarks import performance_matrix as pm
from benchmarks.master_inputs import Source, pack_frames
from napa_vision import NapaDetector, families
from napa_vision.tags import FamilyLayout, family_layout

KINDS = ("random", "near", "other-family", "clutter")
# Families whose tag is a black square around the payload, the layout ``pattern`` draws.
CLASSIC = tuple(name for name in families() if not family_layout(name).reversed)
SIZE = (1280, 960)
TILE = 96
NO_SQUARES = np.zeros((0, 0), int)


def uniform_rate(family_codes: int, bits: int, hamming: int) -> float:
    """Chance per lookup that a uniform random word is exactly ``hamming`` bits from some code in some turn."""
    return 4 * family_codes * math.comb(bits, hamming) / 2**bits


def pattern(layout: FamilyLayout, code: int) -> np.ndarray:
    """Cells (0 black, 255 white) of a classic family's tag carrying any ``code`` word, in a one-cell quiet zone."""
    cells = np.zeros((layout.width, layout.width), np.uint8)
    for k, (x, y) in enumerate(layout.cells):
        cells[y, x] = 255 * (code >> (layout.nbits - 1 - k) & 1)
    return np.pad(cells, 1, constant_values=255)


def flip(code: int, bits: int, k: int, rng: np.random.Generator) -> int:
    for bit in rng.choice(bits, size=k, replace=False):
        code ^= 1 << int(bit)
    return code


def frame(layout: FamilyLayout, kind: str, index: int, seed: int, *, flips: int = 0, others=()):
    """One frame and, per TILE x TILE tile, the ID its square was made from (-1 for none), as a rows x columns array.

    ``near`` squares carry a valid code with ``flips`` bits flipped; ``other-family`` squares carry a random tag of
    one of ``others`` (layouts), on that family's own cell grid. ``clutter`` frames are the matrix's tag-free
    scenarios, text, texture, shapes and checkerboards or random-payload decoys, and plant no squares.
    """
    if kind == "clutter":
        return pm.render_frame(("clutter-only", "decoys")[index % 2], index, SIZE, seed).image, NO_SQUARES
    rng = np.random.default_rng((seed, KINDS.index(kind), flips, index))
    width, height = SIZE
    background = float(rng.uniform(120, 230))
    image = np.full((height, width), background, np.float32)
    squares = np.full((height // TILE, width // TILE), -1)
    for row, column in np.ndindex(squares.shape):
        if kind == "random":
            cells = pattern(layout, int(rng.integers(0, 2**layout.nbits)))
        elif kind == "near":
            squares[row, column] = int(rng.integers(layout.ncodes))
            cells = pattern(layout, flip(layout.codes[squares[row, column]], layout.nbits, flips, rng))
        else:
            other = others[int(rng.integers(len(others)))]
            cells = pattern(other, other.codes[int(rng.integers(other.ncodes))])
        black, white = float(rng.uniform(10, 70)), float(rng.uniform(170, 250))
        centre = (column * TILE + (TILE - 1) / 2, row * TILE + (TILE - 1) / 2)
        corners = pm.tag_pose(rng, float(rng.uniform(24, 56)), centre, max_tilt_deg=45)
        pm.render_cells(image, cells, corners, black=black, white=white)
    image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.4, 1.0)))
    image = pm.add_noise(rng, image, float(rng.uniform(1, 4)))
    return pm._to_uint8(image), squares


def run(detector: NapaDetector, frames: Iterator[tuple[np.ndarray, np.ndarray]], start: int = 0) -> dict:
    """Tally candidates and reads over frames. A read counts against the square whose tile holds its centre."""
    totals, reads = Counter(), Counter()
    digest = hashlib.sha256()
    witnesses = []
    for n, (image, squares) in enumerate(frames, start):
        digest.update(image)
        totals.update(frames=1, candidates=squares.size)
        for tag in detector.detect(image):
            x, y = tag.corners.mean(axis=0)
            row, column = int(y // TILE), int(x // TILE)
            planted = 0 <= row < squares.shape[0] and 0 <= column < squares.shape[1]
            outcome = "source" if planted and squares[row, column] == tag.tag_id else "other"
            reads[f"{outcome}/h{tag.hamming}"] += 1
            if outcome == "other" and len(witnesses) < 200:
                witnesses.append({"frame": n, "id": tag.tag_id, "hamming": tag.hamming, "centre": [float(x), float(y)]})
    return {**totals, "reads": dict(sorted(reads.items())), "pixels_sha256": digest.hexdigest(), "witnesses": witnesses}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new JSON result file")
    parser.add_argument("--family", choices=CLASSIC, default="tag36h11")
    parser.add_argument("--kind", choices=(*KINDS, "pack"), default="random")
    parser.add_argument("--flips", type=int, default=0, help="bits flipped in each code, at least 1, for --kind near")
    parser.add_argument("--others", default="tag25h9,tag16h5,tag36h11", help="families for --kind other-family")
    parser.add_argument("--pack", type=Path, help="tag-free master-bench pack directory, for --kind pack")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--start", type=int, default=0, help="first frame index, to split a corpus across runs")
    parser.add_argument("--seed", type=int, default=2468)
    args = parser.parse_args(argv)
    others = [name for name in args.others.split(",") if name != args.family]
    if args.kind == "pack" and args.pack is None:
        parser.error("--kind pack needs --pack")
    if args.kind == "near" and args.flips < 1:
        parser.error("--kind near needs --flips 1 or more: with none, every square is a valid tag")
    if args.kind == "other-family" and (not others or not set(others) <= set(CLASSIC)):
        parser.error(f"--others needs one or more of {', '.join(CLASSIC)} besides --family")
    if args.output.exists():
        parser.error(f"{args.output} exists; give a new result file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    layout = family_layout(args.family)
    if args.kind == "pack":
        pack = pack_frames(Source("tag-free", "pack", policy="negative"), args.pack)
        frames = ((f.image, NO_SQUARES) for f in itertools.islice(pack, args.start, args.start + args.frames))
    else:
        layouts = [family_layout(name) for name in others]
        frames = (
            frame(layout, args.kind, i, args.seed, flips=args.flips, others=layouts)
            for i in range(args.start, args.start + args.frames)
        )
    detector = NapaDetector(family=args.family, max_detections=1024)
    began = time.perf_counter()
    result = run(detector, frames, args.start)
    result.update(
        family=args.family,
        kind=args.kind,
        flips=args.flips,
        others=others if args.kind == "other-family" else None,
        pack=str(args.pack) if args.pack else None,
        seed=args.seed,
        start=args.start,
        max_hamming=detector.max_hamming,
        uniform_rate={h: uniform_rate(layout.ncodes, layout.nbits, h) for h in range(detector.max_hamming + 1)},
        seconds=time.perf_counter() - began,
    )
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "witnesses"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
