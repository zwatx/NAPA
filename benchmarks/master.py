"""Run the NAPA detector bench across generated, public, and local camera inputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from benchmarks import cpu_backends as cb
from benchmarks import master_ab
from benchmarks import performance_matrix as pm
from benchmarks.master_inputs import (
    CATALOG,
    PACK_POLICIES,
    PACKS,
    Source,
    convert_pack,
    fetch_public,
    frames_for,
    input_status,
    prepare_apriltag_bench,
)
from benchmarks.master_scoring import consensus_scores, score_frame
from benchmarks.master_stability import images as perturbed_images
from benchmarks.master_stability import response as perturbation_response
from napa_vision import NapaDetector, __version__
from napa_vision.napa_detector import _library

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
VERSION = 1
SIZES = (16, 20, 24, 32, 48, 64, 96)

# These protocols own their calibration, input preparation, backend workers, or timing.
# Arguments after the suite name go directly to the existing CLI.
SUITES = {
    "wpilib": ("-m", "benchmarks.performance_matrix"),
    "cpu": ("-m", "benchmarks.cpu_comparison"),
    "resources": ("-m", "benchmarks.cpu_comparison", "resources"),
    "external": ("-m", "benchmarks.external"),
    "replay": ("-m", "napa_vision.benchmark"),
    "stereo": ("-m", "benchmarks.stereo_replay"),
    "pose": ("-m", "benchmarks.master_pose"),
    "x4-equirect": ("work/x4-live/eval_synth.py",),
    "compare": ("-m", "benchmarks.master_compare"),
    "aruco3-sequence": ("work/aruco3cuda-2026-11-27/compare.py",),
}


class Totals:
    def __init__(self) -> None:
        self.wall = []
        self.cpu = []
        self.errors = []
        self.counts = Counter()
        self.sizes = defaultdict(Counter)

    def add(self, row: dict) -> None:
        self.counts["attempted_frames"] += 1
        if "error" in row:
            self.counts["backend_errors"] += 1
            return
        self.wall.append(median(row["wall_ns"]))
        self.cpu.append(median(row["cpu_ns"]))
        self.counts.update(frames=1, detections=len(row["detections"]), frames_with_detections=bool(row["detections"]))
        for name, value in row["score"].items():
            if name == "worst_corner_px":
                self.errors.extend(value)
            elif name == "by_side":
                for side, hit in value:
                    index = np.searchsorted(SIZES, side, side="right")
                    label = f"{SIZES[index - 1] if index else 0}-{SIZES[index]}" if index < len(SIZES) else "96+"
                    self.sizes[label].update(expected=1, matched=hit)
            else:
                self.counts[name] += value

    def result(self, policy: str) -> dict:
        result = dict(self.counts)
        if self.wall:
            result.update(wall=pm.summarize_latency(self.wall), cpu=pm.summarize_latency(self.cpu))
        if self.errors:
            result["worst_corner"] = pm._error_summary(self.errors)
        if self.sizes:
            result["by_side_px"] = self.sizes
        if policy == "reference" and "expected" in result:
            for key in ("expected", "matched", "unmatched"):
                result[f"reference_{key}"] = result.pop(key)
            if "worst_corner" in result:
                result["reference_corner_delta"] = result.pop("worst_corner")
        elif "expected" in result:
            expected, matched = result["expected"], result["matched"]
            result["recall"] = matched / expected if expected else None
            if "unmatched" in result:
                denominator = matched + result["unmatched"]
                result["precision"] = matched / denominator if denominator else None
        return result


def make_napa(name: str, family: str, threads: int) -> cb.Backend:
    import inspect

    options = {"family": family, "max_detections": 1024}
    if name.startswith("napa-min"):
        options["min_tag_px"] = int(name.removeprefix("napa-min"))
    if name == "napa-split":
        options["split_touching"] = True
    if "threads" in inspect.signature(NapaDetector).parameters:
        options["threads"] = threads
    probe = NapaDetector(**options)
    config = {
        **options,
        "min_tag_px": probe.min_tag_px,
        "max_hamming": probe.max_hamming,
        "threads": options.get("threads", 1),
    }
    probe.close()

    def factory():
        detector = NapaDetector(**options)
        return lambda image: [(tag.tag_id, tag.corners) for tag in detector.detect(image)]

    return cb.Backend(name, factory, config)


NAPA_SETTINGS = ("napa", "napa-min16", "napa-min22", "napa-min32", "napa-min43", "napa-min64", "napa-split")


def backend_plan(requested: list[str], threads: int) -> tuple[dict, dict]:
    if requested == ["all"]:
        requested = [*NAPA_SETTINGS, *(key for key in cb.registry(threads) if not key.startswith("napa"))]
    peers = [name for name in requested if name not in NAPA_SETTINGS]
    built, skipped = cb.build_backends(peers, threads)
    return {
        name: next((b for b in built if b.name == name), None) for name in requested if name not in skipped
    }, skipped


def run_source(source: Source, args: argparse.Namespace, planned: dict, rows, rng_seed: int) -> dict:
    """Read/decode one frame at a time and retain individual detection and timing records."""
    detectors = {}
    settings = {}
    unsupported = defaultdict(list)
    groups = defaultdict(Totals)
    stability = defaultdict(Counter)
    stability_errors = defaultdict(list)
    seen = set()
    order = random.Random(rng_seed)
    pixels = hashlib.sha256()
    labels = hashlib.sha256()
    nframes = 0
    error_count = 0
    choices = frames_for(source, args.work_root, args.seed, args.generated_cases)
    if args.limit is not None:
        choices = itertools.islice(choices, args.limit)
    for frame in choices:
        if frame.key in seen:
            raise ValueError(f"duplicate frame key {frame.key!r}")
        seen.add(frame.key)
        nframes += 1
        image = np.ascontiguousarray(frame.image)
        digest = hashlib.sha256(image).hexdigest()
        resolution = f"{image.shape[1]}x{image.shape[0]}"
        key = (frame.family, frame.panel, resolution)
        pixels.update(json.dumps([frame.key, resolution, digest]).encode() + b"\n")
        truth = frame.truth
        if frame.policy == "render":
            truth = [
                {"id": tag.tag_id, "corners": tag.corners.tolist()} if isinstance(tag, pm.TagTruth) else tag
                for tag in truth
            ]
        labels.update(
            json.dumps(
                [frame.family, frame.panel, frame.policy, truth, frame.source_frame], sort_keys=True, allow_nan=False
            ).encode()
            + b"\n"
        )
        if frame.family not in detectors:
            active = {}
            for name, peer in planned.items():
                # A peer is one tag36h11 backend. A NAPA setting (None) or a build (a callable) is made per family.
                if isinstance(peer, cb.Backend) and frame.family != "tag36h11":
                    unsupported[frame.family].append(name)
                    continue
                if isinstance(peer, cb.Backend):
                    backend = peer
                elif peer is None:
                    backend = make_napa(name, frame.family, args.threads)
                else:
                    backend = peer(frame.family, args.threads)
                active[name] = backend.factory()
                settings.setdefault(frame.family, {})[name] = backend.config
            detectors[frame.family] = active
        active = detectors[frame.family]
        timings = {name: ([], []) for name in active}
        outputs = {}
        errors = {}
        names = list(active)
        for sample in range(-args.warmup, args.repetitions):
            order.shuffle(names)
            for name in names:
                if name in errors:
                    continue
                detect = active[name]
                try:
                    start_cpu, start_wall = time.process_time_ns(), time.perf_counter_ns()
                    found = detect(image)
                    elapsed_wall, elapsed_cpu = time.perf_counter_ns() - start_wall, time.process_time_ns() - start_cpu
                except Exception as exc:
                    errors[name] = f"{type(exc).__name__}: {exc}"
                    outputs.pop(name, None)
                    continue
                if sample >= 0:
                    wall, cpu = timings[name]
                    wall.append(elapsed_wall)
                    cpu.append(elapsed_cpu)
                    outputs[name] = found
        record = {
            "frame": frame.key,
            "family": frame.family,
            "panel": frame.panel,
            "resolution": resolution,
            "pixel_sha256": digest,
            "source_frame": frame.source_frame,
            "score_policy": frame.policy,
            "truth": truth,
            "backends": {},
        }
        changes = defaultdict(dict)
        if args.stability:
            for perturbation, changed, displacement in perturbed_images(image, args.seed, nframes):
                for name in tuple(outputs):
                    try:
                        result = perturbation_response(outputs[name], active[name], changed, displacement)
                    except Exception as exc:
                        errors[name] = f"stability: {type(exc).__name__}: {exc}"
                        del outputs[name]
                        continue
                    changes[name][perturbation] = result
                    for metric in ("ids_removed", "ids_added", "unique_shared"):
                        stability[name, perturbation][metric] += result[metric]
                    stability_errors[name, perturbation].extend(result["worst_corner_delta_px"])
        error_count += len(errors)
        agreement = consensus_scores(outputs) if frame.policy == "observations" else {}
        for name in active:
            if name in errors:
                row = {"error": errors[name]}
                record["backends"][name] = row
                groups[(*key, name)].add(row)
                groups[(None, None, None, name)].add(row)
                continue
            found = outputs[name]
            wall, cpu = timings[name]
            row = {
                "wall_ns": wall,
                "cpu_ns": cpu,
                "detections": [[i, q.tolist()] for i, q in found],
                "score": {**score_frame(frame, found), **agreement.get(name, {})},
            }
            if changes:
                row["stability"] = changes[name]
            record["backends"][name] = row
            groups[(*key, name)].add(row)
            groups[(None, None, None, name)].add(row)
        rows.write(json.dumps(record, allow_nan=False) + "\n")
    if not nframes or not groups:
        raise ValueError("no replayable frames or compatible backends")
    return {
        "status": "failed" if error_count else "complete",
        "backend_errors": error_count,
        "frames": nframes,
        "pixel_sequence_sha256": pixels.hexdigest(),
        "annotation_sequence_sha256": labels.hexdigest(),
        "stability": [
            {
                "backend": name,
                "perturbation": change,
                **counts,
                "worst_corner_delta": pm._error_summary(stability_errors[name, change]),
            }
            for (name, change), counts in stability.items()
        ],
        "settings": settings,
        "unsupported": dict(unsupported),
        "panels": [
            {"family": family, "panel": panel, "resolution": res, "backend": name, **totals.result(source.policy)}
            for (family, panel, res, name), totals in groups.items()
        ],
    }


def selected_sources(selectors: list[str], include_holdouts: bool) -> dict[str, Source]:
    if not selectors or selectors == ["all"]:
        selectors = list(CATALOG)
    chosen = {}
    for selector in selectors:
        matches = {k: v for k, v in CATALOG.items() if k == selector or v.group == selector}
        if not matches:
            raise ValueError(f"unknown dataset or group {selector!r}; see list")
        chosen.update(matches)
    for name in tuple(chosen):
        if chosen[name].holdout and not include_holdouts:
            del chosen[name]
    if not chosen:
        raise ValueError("no datasets selected; use --include-holdouts to run a reserved dataset")
    return chosen


def provenance(threads: int, uses_napa: bool) -> dict:
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    thread_env = cb.configure_threads(threads, affinity) if affinity else {}
    cv2.setNumThreads(threads)
    core = Path(_library()._name) if uses_napa else None
    wrapper = Path(sys.modules[_library.__module__].__file__).resolve()
    tracked = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    source_files = [
        *Path(__file__).parent.glob("master*.py"),
        ROOT / "benchmarks/master_public.json",
        ROOT / "benchmarks/cpu_backends.py",
        ROOT / "benchmarks/cpu_comparison.py",
        ROOT / "benchmarks/external.py",
        ROOT / "benchmarks/performance_matrix.py",
        *(
            ROOT / "src/napa_vision" / file
            for file in ("napa_detector.py", "solvers.py", "types.py", "geometry.py", "tags.py")
        ),
        ROOT / "benchmarks/results/2026-10-31_split_touching/grid_decoys.py",
        *cb.native_sources(ROOT / "src/napa_vision/_native"),
    ]
    return {
        "system": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "napa": __version__,
        "commit": cb._git_head(ROOT),
        "tracked_changes": bool(tracked.stdout),
        "allowed_cpus": affinity,
        "thread_env": thread_env,
        "sources": {str(p.relative_to(ROOT)): cb.sha256(p) for p in sorted(source_files)},
        "napa_python_wrapper": {"path": cb.public_text(str(wrapper)), "sha256": cb.sha256(wrapper)},
        "napa_library": {
            "loaded_path": cb.public_text(str(core.resolve())),
            "sha256": cb.sha256(core),
            "explicit_override": bool(os.environ.get("NAPA_CORE_LIBRARY")),
        }
        if core is not None
        else None,
    }


def chosen_sources(args: argparse.Namespace) -> dict[str, Source]:
    """The datasets a replay command selects: catalog names and groups, plus custom directories and manifests."""
    chosen = (
        selected_sources(args.datasets, args.include_holdouts)
        if args.datasets or not (args.images or args.corpus)
        else {}
    )
    for adapter, inputs, policy in (("directory", args.images, "observations"), ("corpus", args.corpus, "ids")):
        for value in inputs:
            name, sep, path = value.partition("=")
            if not sep or not path or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) is None:
                raise ValueError(f"invalid custom dataset {value!r}; use NAME=PATH")
            if name in chosen or name in CATALOG:
                raise ValueError(f"duplicate dataset name {name!r}")
            chosen[name] = Source("custom", adapter, Path(path).expanduser().resolve(), policy)
    for name in args.exclude:
        if name not in chosen:
            raise ValueError(f"excluded dataset {name!r} is not selected")
        del chosen[name]
    if not chosen:
        raise ValueError("no datasets selected")
    return chosen


def _run_dataset_worker(name: str, source: Source, worker_args: dict, plan_spec: dict | None) -> tuple[str, dict]:
    """Execute one dataset inside a worker process and write its compressed JSONL rows."""
    cv2.setNumThreads(1)
    ns = argparse.Namespace(**worker_args)
    entry = {"group": source.group, "score_policy": source.policy, "holdout": source.holdout}
    partial = ns.output / f"{name}.jsonl.gz.partial"
    try:
        if plan_spec is not None and "ab_builds" in plan_spec:
            planned = master_ab.load_plan(plan_spec)
        else:
            planned, _ = backend_plan(ns.backends, ns.threads)
        output = ns.output / f"{name}.jsonl.gz"
        with gzip.open(partial, "xt", compresslevel=3) as rows:
            entry.update(run_source(source, ns, planned, rows, ns.seed))
        partial.rename(output)
        entry["rows"] = output.name
    except Exception as exc:
        entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        if partial.exists():
            entry["partial"] = partial.name
    return name, entry


def run(
    args: argparse.Namespace,
    plan: tuple[dict, dict] | None = None,
    into_existing: bool = False,
    worker_plan_spec: dict | None = None,
) -> int:
    """Replay the selected datasets.

    ``plan``, when given, replaces the backends that ``--backends`` names (see ``backend_plan``). ``into_existing``
    lets the caller have made the output directory already.
    """
    chosen = chosen_sources(args)
    if len(set(args.backends)) != len(args.backends):
        raise ValueError("duplicate backend in --backends")
    workers = getattr(args, "workers", 1)
    host = provenance(args.threads, any(name.startswith("napa") or name == "all" for name in args.backends))
    planned, skipped = plan or backend_plan(args.backends, args.threads)
    args.output.mkdir(parents=True, exist_ok=into_existing)
    report = {
        "schema_version": VERSION,
        "host": host,
        "seed": args.seed,
        "repetitions": args.repetitions,
        "warmup": args.warmup,
        "threads_requested": args.threads,
        "workers": workers,
        "generated_cases": args.generated_cases,
        "limit_per_dataset": args.limit,
        "requested_backends": args.backends,
        "skipped_backends": skipped,
        "include_holdouts": args.include_holdouts,
        "reserved_datasets": [name for name, source in CATALOG.items() if source.holdout and name not in chosen],
        "stability": args.stability,
        "complete": False,
        "datasets": {},
    }
    if workers > 1 and len(chosen) > 1 and planned:
        pending = []
        for name, source in chosen.items():
            entry = {"group": source.group, "score_policy": source.policy, "holdout": source.holdout}
            missing = input_status(source, args.work_root)
            if missing:
                print(f"{name}: {missing}", flush=True)
                entry.update(status="skipped", reason=missing)
                report["datasets"][name] = entry
                checkpoint(args.output, report)
            else:
                pending.append((name, source))
        if pending:
            worker_args = {
                "work_root": args.work_root,
                "output": args.output,
                "threads": args.threads,
                "seed": args.seed,
                "repetitions": args.repetitions,
                "warmup": args.warmup,
                "generated_cases": args.generated_cases,
                "limit": args.limit,
                "backends": list(args.backends),
                "stability": args.stability,
            }
            print(f"running {len(pending)} datasets across {min(workers, len(pending))} workers...", flush=True)
            with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                futures = {
                    pool.submit(_run_dataset_worker, name, source, worker_args, worker_plan_spec): (name, source)
                    for name, source in pending
                }
                for fut in as_completed(futures):
                    fallback_name, fallback_source = futures[fut]
                    try:
                        name, entry = fut.result()
                    except Exception as exc:
                        name = fallback_name
                        entry = {
                            "group": fallback_source.group,
                            "score_policy": fallback_source.policy,
                            "holdout": fallback_source.holdout,
                            "status": "failed",
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    if entry.get("status") == "failed":
                        reason = entry.get("reason") or f"{entry.get('backend_errors')} backend/frame errors"
                        print(f"{name}: {reason}", file=sys.stderr, flush=True)
                    else:
                        print(f"{name}: complete ({entry.get('frames', 0)} frames)", flush=True)
                    report["datasets"][name] = entry
                    checkpoint(args.output, report)
            # Preserve canonical chosen-source ordering so parallel and serial outputs match.
            report["datasets"] = {name: report["datasets"][name] for name in chosen if name in report["datasets"]}
    else:
        for name, source in chosen.items():
            entry = {"group": source.group, "score_policy": source.policy, "holdout": source.holdout}
            partial = args.output / f"{name}.jsonl.gz.partial"
            try:
                missing = input_status(source, args.work_root)
                print(f"{name}: {missing or 'running'}", flush=True)
                if missing or not planned:
                    entry.update(status="skipped", reason=missing or "no requested backends available")
                else:
                    output = args.output / f"{name}.jsonl.gz"
                    with gzip.open(partial, "xt", compresslevel=3) as rows:
                        entry.update(run_source(source, args, planned, rows, args.seed))
                    partial.rename(output)
                    entry["rows"] = output.name
                    if entry["status"] == "failed":
                        print(f"{name}: {entry['backend_errors']} backend/frame errors", file=sys.stderr, flush=True)
            except Exception as exc:
                entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                if partial.exists():
                    entry["partial"] = partial.name
                print(f"{name}: {entry['reason']}", file=sys.stderr, flush=True)
            report["datasets"][name] = entry
            checkpoint(args.output, report)
    statuses = [d["status"] for d in report["datasets"].values()]
    report["complete"] = not skipped and all(status == "complete" for status in statuses)
    checkpoint(args.output, report)
    write_panels(args.output / "panels.csv", report["datasets"])
    print(f"{statuses.count('complete')}/{len(statuses)} datasets complete; {args.output / 'summary.json'}")
    return int("failed" in statuses or "complete" not in statuses or (args.strict and not report["complete"]))


def write_panels(path: Path, datasets: dict) -> None:
    columns = ["dataset", "policy", "family", "panel", "resolution", "backend"]
    rows = []
    for dataset, entry in datasets.items():
        for panel in entry.get("panels", []):
            row = {"dataset": dataset, "policy": entry["score_policy"]}
            for key, value in panel.items():
                if key == "by_side_px":
                    row[key] = json.dumps(value, sort_keys=True)
                elif isinstance(value, dict):
                    row.update({f"{key}_{metric}": v for metric, v in value.items()})
                else:
                    row[key] = value
            rows.append(row)
    metrics = sorted({key for row in rows for key in row} - set(columns))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, [*columns, *metrics])
        writer.writeheader()
        writer.writerows(rows)


def checkpoint(directory: Path, report: dict) -> None:
    temp = directory / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(directory / "summary.json")


def replay_options(parser: argparse.ArgumentParser) -> None:
    """The options `run` and `ab` share: which datasets to replay, where to write, and how to time."""
    parser.add_argument("datasets", nargs="*", help="dataset names, groups or all (default)")
    parser.add_argument("--output", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--threads", type=pm._positive_int, default=1)
    parser.add_argument(
        "--workers",
        type=pm._positive_int,
        default=1,
        help="parallel dataset processes for accuracy sweeps (use 1 for clean timing)",
    )
    parser.add_argument("--seed", type=pm._nonnegative_int, default=2468)
    parser.add_argument("--repetitions", type=pm._positive_int, default=3)
    parser.add_argument("--warmup", type=pm._nonnegative_int, default=1)
    parser.add_argument("--generated-cases", type=pm._positive_int, default=2, help="cases per generated scenario")
    parser.add_argument("--limit", type=pm._positive_int, help="replay first N frames per dataset for a smoke run")
    parser.add_argument("--include-holdouts", action="store_true")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="DATASET",
        help="exclude a named dataset from the selected groups",
    )
    parser.add_argument(
        "--images",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="include an unlabelled directory of tag36h11 images",
    )
    parser.add_argument(
        "--corpus",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="include a tag36h11 napa-benchmark ID manifest",
    )
    parser.add_argument("--strict", action="store_true", help="fail also on missing inputs or unavailable peers")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-root", type=Path, default=WORK, help="root for private packs and downloaded public data"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list datasets, availability, and specialized suites")
    execute = sub.add_parser("run", help="stream image packs and generated cases through selected detectors")
    execute.add_argument("--backends", default="napa,napa-min16", type=lambda value: value.split(","))
    execute.add_argument("--stability", action="store_true", help="measure 1-level noise and 1-pixel sampling shifts")
    replay_options(execute)
    compare = sub.add_parser("ab", help="judge a candidate NAPA build against a base build on the same frames")
    master_ab.options(compare)
    replay_options(compare)
    convert = sub.add_parser("import-packs", help="convert the original local November metadata to replay JSONL")
    convert.add_argument("packs", nargs="*", choices=[*PACK_POLICIES, "all"])
    convert.add_argument("--trust-local-pickle", required=True, action="store_true")
    convert.add_argument("--refresh", action="store_true", help="replace normalized metadata after rechecking inputs")
    fetch = sub.add_parser("fetch", help="download the pinned compact public datasets")
    fetch.add_argument("names", nargs="+", choices=["apriltag-swarmathon", "ftc-print"])
    upstream = sub.add_parser("prepare-apriltag-bench", help="verify and import the pinned upstream render generator")
    upstream.add_argument("executable", type=Path)
    suite = sub.add_parser("suite", help="run a specialized benchmark with its original CLI")
    suite.add_argument("name", choices=SUITES)
    suite.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for name, source in CATALOG.items():
                status = input_status(source, args.work_root) or "ready"
                holdout = " [holdout]" if source.holdout else ""
                print(f"{name:26} {source.group:13} {source.policy:14} {status}{holdout}")
            print("Specialized suites:", ", ".join(SUITES))
        elif args.command == "import-packs":
            names = list(PACK_POLICIES) if not args.packs or args.packs == ["all"] else args.packs
            for name in sorted(names, key=lambda name: name == "own"):
                count = convert_pack(args.work_root / PACKS / name, PACK_POLICIES[name], refresh=args.refresh)
                print(f"{name}: {count} frames", flush=True)
        elif args.command == "fetch":
            fetch_public(args.work_root, args.names)
        elif args.command == "prepare-apriltag-bench":
            prepare_apriltag_bench(args.work_root, args.executable)
        elif args.command == "ab":
            return master_ab.main(args)
        elif args.command == "suite":
            command = SUITES[args.name]
            if command[0].startswith("work/"):
                command = (str((args.work_root / command[0].removeprefix("work/")).resolve()), *command[1:])
            return subprocess.run([sys.executable, *command, *args.args], cwd=ROOT, check=False).returncode
        else:
            return run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
