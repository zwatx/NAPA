"""Compare two master runs on the exact same input frames and labels."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from benchmarks.external import corner_distances
from benchmarks.performance_matrix import _error_summary


def compare_rows(left_path: Path, right_path: Path, left_backend: str, right_backend: str) -> dict:
    import numpy as np

    changed = Counter()
    deltas = []
    worst = None
    with gzip.open(left_path, "rt") as left, gzip.open(right_path, "rt") as right:
        for left_line, right_line in zip_longest(left, right):
            if left_line is None or right_line is None:
                raise ValueError("row files have different lengths")
            a, b = json.loads(left_line), json.loads(right_line)
            if (a["frame"], a["pixel_sha256"]) != (b["frame"], b["pixel_sha256"]):
                raise ValueError(f"row identity mismatch at {a['frame']}")
            ar, br = a["backends"].get(left_backend), b["backends"].get(right_backend)
            if ar is None and br is None:
                changed["frames_without_selected_backend"] += 1
                continue
            if ar is None or br is None:
                raise ValueError(f"backend coverage differs at {a['frame']}")
            adet, bdet = ar["detections"], br["detections"]
            ac, bc = Counter(i for i, _ in adet), Counter(i for i, _ in bdet)
            changed.update(
                frames=1,
                ids_added=sum((bc - ac).values()),
                ids_removed=sum((ac - bc).values()),
                frames_with_id_changes=int(ac != bc),
            )
            if "matched" in ar["score"] and "matched" in br["score"]:
                changed["matched_delta"] += br["score"]["matched"] - ar["score"]["matched"]
            aq = {i: q for i, q in adet if ac[i] == bc[i] == 1}
            bq = dict(bdet)
            for i, q in aq.items():
                delta = float(corner_distances(np.asarray(q), np.asarray(bq[i])).max())
                deltas.append(delta)
                if worst is None or delta > worst["delta_px"]:
                    worst = {"frame": a["frame"], "tag_id": i, "delta_px": delta}
    return {
        **changed,
        "comparable_unique_id_pairs": len(deltas),
        "corner_delta": _error_summary(deltas),
        "largest_corner_delta": worst,
    }


def compare(left: Path, right: Path, left_backend: str, right_backend: str) -> dict:
    a, b = [json.loads((root / "summary.json").read_text()) for root in (left, right)]
    if a["schema_version"] != b["schema_version"]:
        raise ValueError("master run schema versions differ")
    results = {}
    for dataset in sorted(a["datasets"].keys() | b["datasets"].keys()):
        ar, br = a["datasets"].get(dataset, {}), b["datasets"].get(dataset, {})
        if ar.get("status") != "complete" or br.get("status") != "complete":
            results[dataset] = {"status": "unavailable", "baseline": ar.get("status"), "candidate": br.get("status")}
            continue
        if any(ar.get(key) != br.get(key) for key in ("pixel_sequence_sha256", "annotation_sequence_sha256")):
            results[dataset] = {"status": "input-mismatch"}
            continue
        timing = []
        for entry, backend in ((ar, left_backend), (br, right_backend)):
            timing.append(
                next((r["wall"] for r in entry["panels"] if r["panel"] is None and r["backend"] == backend), None)
            )
        if any(t is None for t in timing):
            results[dataset] = {"status": "backend-unavailable"}
            continue
        row = compare_rows(left / ar["rows"], right / br["rows"], left_backend, right_backend)
        row.update(status="compared", baseline_wall=timing[0], candidate_wall=timing[1])
        results[dataset] = row
    timing_config = ("seed", "warmup", "repetitions", "threads_requested", "limit_per_dataset", "stability")
    timing_host = ("system", "architecture", "allowed_cpus", "thread_env", "python", "opencv", "numpy")
    return {
        "schema_version": 1,
        "baseline_backend": left_backend,
        "candidate_backend": right_backend,
        "matching_recorded_timing_config": all(a.get(key) == b.get(key) for key in timing_config)
        and all(a["host"].get(key) == b["host"].get(key) for key in timing_host),
        "datasets": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline-backend", default="napa")
    parser.add_argument("--candidate-backend", default="napa")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(args.baseline, args.candidate, args.baseline_backend, args.candidate_backend)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    statuses = Counter(row["status"] for row in report["datasets"].values())
    print(dict(statuses))
    return int(not statuses["compared"] or bool(statuses["input-mismatch"]))


if __name__ == "__main__":
    raise SystemExit(main())
