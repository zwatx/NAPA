"""Replay the November 576-scene metric pose protocol against the current checkout."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from benchmarks.cpu_backends import sha256
from benchmarks.master import NAPA_SETTINGS, WORK, backend_plan, make_napa, provenance
from benchmarks.performance_matrix import _nonnegative_int, _positive_int

PROTOCOL = Path("final-head-rerun-2026-11-17/pose_geometry.py")
NOISE_SIGMAS = (0.05, 0.1, 0.25, 0.5, 1.0)


def pose_protocol(path: Path):
    """Load the trusted local protocol so the same scenes are rendered as in the frozen campaign."""
    spec = importlib.util.spec_from_file_location("historical_pose_protocol", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load pose protocol {path}")
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    geometry.initialize()
    return geometry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=WORK / PROTOCOL, help="trusted local pose_geometry.py")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--backends", default="napa,napa-min16", type=lambda value: value.split(","))
    parser.add_argument("--noise-repetitions", type=_nonnegative_int, default=3)
    parser.add_argument("--limit", type=_positive_int)
    args = parser.parse_args(argv)

    if not args.protocol.is_file():
        parser.error(f"missing protocol {args.protocol}")
    host = provenance(1, any(name in NAPA_SETTINGS or name == "all" for name in args.backends))
    backends, skipped = backend_plan(args.backends, 1)
    geometry = pose_protocol(args.protocol)
    cv2.setNumThreads(1)
    detectors = {}
    configs = {}
    for name, peer in backends.items():
        backend = peer or make_napa(name, "tag36h11", 1)
        detectors[name] = backend.factory()
        configs[name] = backend.config
    args.output.mkdir(parents=True)
    summary = {
        "host": host,
        "protocol_sha256": sha256(args.protocol),
        "limit": args.limit,
        "scenes": 0,
        "camera_matrix": geometry.CAMERA.calibration_matrix.tolist(),
        "tag_size_m": geometry.SIZE,
        "backends": configs,
        "skips": skipped,
        "noise_repetitions": args.noise_repetitions,
    }
    results = defaultdict(list)
    with (args.output / "rows.jsonl").open("x") as stream:
        for spec in itertools.islice(geometry.scene_specs(), args.limit):
            truth, layout, corners = geometry.geometry(spec)
            image = geometry.render(spec, corners)
            digest = hashlib.sha256(image).hexdigest()

            def record(name, values, *, scene=spec, scene_digest=digest, scene_truth=truth, scene_layout=layout):
                result = geometry.solve(values, scene_layout, scene_truth, repetitions=0, functional_only=True)
                results[name].append(result["errors"])
                out = {
                    "scene": scene,
                    "variant": name,
                    "pixel_sha256": scene_digest,
                    "truth_pose": scene_truth.tolist(),
                    "input_corners": [[int(i), q.tolist()] for i, q in values],
                    "estimate": result,
                }
                stream.write(json.dumps(out, allow_nan=False) + "\n")

            record("oracle-all", list(corners.items()))
            rng = np.random.default_rng(490001 + spec["index"])
            for sigma in NOISE_SIGMAS:
                for _ in range(args.noise_repetitions):
                    record(f"noise-{sigma}", [(i, q + rng.normal(0, sigma, q.shape)) for i, q in corners.items()])
            for name, detect in detectors.items():
                observations = detect(image)
                record(name, observations)
                matching = sorted({i for i, _ in observations if i in corners})
                record(f"{name}-oracle-same-ids", [(i, corners[i]) for i in matching])
            summary["scenes"] += 1
    groups = {}
    for name, outcomes in results.items():
        accepted = [r for r in outcomes if r is not None]
        groups[name] = {
            "accepted": len(accepted),
            "total": len(outcomes),
            "flips_over_90_deg": sum(r["rotation_deg"] >= 90 for r in accepted),
            "translation_m_p50_p95": np.percentile([r["camera_translation_m"] for r in accepted], [50, 95]).tolist()
            if accepted
            else None,
            "rotation_deg_p50_p95": np.percentile([r["rotation_deg"] for r in accepted], [50, 95]).tolist()
            if accepted
            else None,
        }
    summary["results"] = groups
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{summary['scenes']} pose scenes; {args.output / 'summary.json'}")
    return int(bool(skipped))


if __name__ == "__main__":
    raise SystemExit(main())
