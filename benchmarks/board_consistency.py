"""Label-free corner bias on planar multi-tag boards: fit the board to the reads, then compare each read with it.

A board's layout (each tag's corners in the board plane, any units) fixes where every tag must appear once one
homography is known. The homography is the least-squares fit to all the reads' centres, taken as the crossing of
each quad's diagonals, which a uniform inset or swell of the four sides leaves almost in place. Each read is then
compared with the corners that homography predicts for its tag, using the scorer's similarity terms, so a detector
that shrinks every tag shows a negative scale without any corner labels. The scale's spread over reads bounds the
noise.

``python -m benchmarks.board_consistency ROWS.jsonl.gz BACKEND LAYOUT.json`` reads one dataset's rows from a master
run; the layout maps tag IDs to corners. ``--layout-from FRAME`` writes the layout from one labelled frame of those
rows first, which is exact for a render whose labels are the board's own projection.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

from benchmarks.master_scoring import tag_geometry


def centre(quad: np.ndarray) -> np.ndarray:
    """The crossing of a quad's diagonals: the image of the tag's centre under any homography."""
    a, b, c, d = quad
    r, s, w = c - a, d - b, b - a
    return a + (w[0] * s[1] - w[1] * s[0]) / (r[0] * s[1] - r[1] * s[0]) * r


def board_fit(layout: dict[int, np.ndarray], reads: list[tuple[int, np.ndarray]], minimum: int = 6) -> dict | None:
    """Per read of a layout tag, its similarity terms against the board-consistent corners. None below ``minimum``.

    Four centres fix a homography exactly and would leave nothing to measure; the default two more make it a fit.
    """
    pairs = [(i, np.asarray(q, np.float64).reshape(4, 2)) for i, q in reads if i in layout]
    if len(pairs) < minimum:
        return None
    board = np.array([centre(layout[i]) for i, _ in pairs])
    image = np.array([centre(q) for _, q in pairs])
    homography, _ = cv2.findHomography(board, image, 0)
    if homography is None:
        return None
    out = {}
    for i, q in pairs:
        predicted = cv2.perspectiveTransform(layout[i][None], homography)[0]
        out[i] = tag_geometry(q, predicted)
    return out


def layout_from(truth: list[dict]) -> dict[int, list]:
    """A layout from one frame's labels, leaving out labels that enclose no area (a tag seen edge-on or not at all)."""
    return {
        int(t.get("tag_id", t.get("id"))): t["corners"]
        for t in truth
        if cv2.contourArea(np.asarray(t["corners"], np.float32)) > 1
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rows", type=Path, help="a dataset's rows from a master run (NAME.jsonl.gz)")
    parser.add_argument("backend", help="backend name in the rows, such as napa or base")
    parser.add_argument("layout", type=Path, help="JSON layout {tag id: 4 corners}; written with --layout-from")
    parser.add_argument("--layout-from", metavar="FRAME", help="write the layout from this frame's labels first")
    parser.add_argument("--output", type=Path, help="per-tag JSON lines")
    args = parser.parse_args(argv)
    with gzip.open(args.rows, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    backends = {name for row in rows for name in row["backends"]}
    if args.backend not in backends:
        parser.error(f"{args.backend!r} is not a backend in {args.rows.name}; it has {', '.join(sorted(backends))}")
    if args.layout_from:
        frame = next((row for row in rows if row["frame"] == args.layout_from), None)
        if frame is None:
            parser.error(f"{args.rows.name} has no frame {args.layout_from!r}")
        args.layout.write_text(json.dumps(layout_from(frame["truth"])))
    layout = {int(k): np.asarray(v, np.float64) for k, v in json.loads(args.layout.read_text()).items()}
    scales = []
    with args.output.open("w") if args.output else contextlib.nullcontext() as out:
        for row in rows:
            fit = board_fit(layout, row["backends"][args.backend].get("detections", []))
            for tag, terms in (fit or {}).items():
                scales.append(terms.scale_px)
                if out:
                    out.write(json.dumps({"frame": row["frame"], "id": tag, "geometry": terms._asdict()}) + "\n")
    if not scales:
        print(f"no frame of {args.rows.name} has enough {args.backend} reads of layout tags for a board fit")
        return 1
    print(f"{len(scales)} reads: board scale px mean {np.mean(scales):+.4f}, sd {np.std(scales):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
