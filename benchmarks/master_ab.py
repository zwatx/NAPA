"""Judge a candidate NAPA build against a base build on the same frames, labels and timing loop.

Each build is a git revision or a checkout directory. Its own Python wrapper drives its own core, compiled here
with one set of flags. Both builds take turns on every frame of one master replay, so the comparison never
depends on two separate runs having seen the same input. The scorecard pairs the builds label by label.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import importlib.util
import inspect
import io
import itertools
import json
import math
import os
import subprocess
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks import cpu_backends as cb
from benchmarks import performance_matrix as pm
from benchmarks.master_inputs import Frame
from benchmarks.master_scoring import (
    TagGeometry,
    evaluated_labels,
    label_corners,
    tag_geometry,
    truth_pairs,
    unmatched_ids,
)

ROOT = Path(__file__).resolve().parents[1]
CORE = "src/napa_vision/_native/napa_core.c"
HASHES = ("core_source_sha256", "wrapper_sha256", "binary_sha256")
CFLAGS = ("-O3", "-std=c99", "-ffp-contract=off", "-fvisibility=hidden", "-fno-wrapv", "-pthread")
SETTINGS = {
    "default": {},
    "min8": {"min_tag_px": 8},
    "min16": {"min_tag_px": 16},
    "min32": {"min_tag_px": 32},
    "edges": {"fit_tag_edges": True},
}
# Per-frame counts the scorers name as wrong output.
WRONG = (
    "false_detections",
    "wrong_ids",
    "duplicates",
    "noncanonical_corner_order",
    "decoy_hits",
    "off_wall_id_sightings",
)
# Renders and ID sheets whose labels hold every tag in the picture: a read that matches no label is wrong too.
# The `corners` labels can leave a real tag out, such as a board tag cut by the image edge, so there a new
# unmatched read is reported, not judged.
COMPLETE = {"vk", "hq", "bd", "aruco-corners", "ids"}
# Another detector's output or no labels at all: a changed read is reported, not judged.
UNJUDGED = {"observations", "reference"}
# The similarity terms whose mean shift between builds is judged.
SHIFTS = ("scale_px", "centre_x_px", "centre_y_px")
# A shift is systematic when its mean over a dataset's shared tags is this many standard errors from zero. A run
# judges about 60 datasets on three terms; at 4, pure noise trips one of those 180 tests once in about 100 runs.
SHIFT_Z = 4.0
_LOADS = itertools.count()


@dataclass(frozen=True)
class Build:
    role: str
    detector: type
    info: dict
    checkout: Path | None = None
    library: Path | None = None


def _output(command: list[str]) -> bytes:
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"{command[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def revision(spec: str) -> str | None:
    """The commit a build names, or None for a checkout directory. Anything without the core's source is an error."""
    if Path(spec).is_dir():
        if not (Path(spec) / CORE).is_file():
            raise ValueError(f"{spec!r} has no {CORE}")
        return None
    git = ["git", "-C", str(ROOT)]
    found = subprocess.run(
        [*git, "rev-parse", "--verify", "--quiet", f"{spec}^{{commit}}"], capture_output=True, text=True, check=False
    )
    if found.returncode:
        raise ValueError(f"{spec!r} is neither a directory nor a git revision")
    commit = found.stdout.strip()
    if subprocess.run([*git, "cat-file", "-e", f"{commit}:{CORE}"], capture_output=True, check=False).returncode:
        raise ValueError(f"{spec!r} has no {CORE}")
    return commit


def _import_build(role: str, checkout: Path, library: Path, info: dict) -> Build:
    """Import one already-compiled build's wrapper under a private module alias."""
    checkout = checkout.resolve()
    library = library.resolve()
    package = checkout / "src/napa_vision"
    alias = f"_napa_ab_{next(_LOADS)}_{role}"
    module_spec = importlib.util.spec_from_file_location(
        alias, package / "__init__.py", submodule_search_locations=[str(package)]
    )
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[alias] = module
    # The wrapper reads the override once, when it first loads its library.
    previous = os.environ.get("NAPA_CORE_LIBRARY")
    os.environ["NAPA_CORE_LIBRARY"] = str(library)
    try:
        module_spec.loader.exec_module(module)
        wrapper = importlib.import_module(f"{alias}.napa_detector")
        loaded = Path(wrapper._library()._name).resolve()
    finally:
        if previous is None:
            del os.environ["NAPA_CORE_LIBRARY"]
        else:
            os.environ["NAPA_CORE_LIBRARY"] = previous
    if loaded != library:
        raise RuntimeError(f"{role} loaded {loaded}, not the core built for it")
    if "version" not in info:
        info = {**info, "version": module.__version__}
    return Build(role, wrapper.NapaDetector, info, checkout=checkout, library=library)


def load_plan(spec: dict) -> dict:
    """Reconstruct a pre-compiled A/B backend plan inside a worker process."""
    builds = [
        _import_build(entry["role"], Path(entry["checkout"]), Path(entry["library"]), entry["info"])
        for entry in spec["ab_builds"]
    ]
    plan = {}
    for setting in spec["settings"]:
        for build in builds:
            name = build.role if setting == "default" else f"{build.role}-{setting}"
            plan[name] = backend(build, name, SETTINGS[setting])
    return plan


def prepare(role: str, spec: str, directory: Path) -> Build:
    """Export one build's Python package, compile its core, and import its wrapper under a private name."""
    commit = revision(spec)
    if commit is None:
        checkout = Path(spec).resolve()
        commit = cb._git_head(checkout)
        changed = subprocess.run(
            ["git", "-C", str(checkout), "status", "--porcelain", "--", "src/napa_vision"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        if commit and changed:
            commit += " with uncommitted changes"
    else:
        checkout = directory / role
        with tarfile.open(
            fileobj=io.BytesIO(_output(["git", "-C", str(ROOT), "archive", commit, "src/napa_vision"]))
        ) as tar:
            tar.extractall(checkout, filter="data")
    package = checkout / "src/napa_vision"
    library = (directory / f"{role}.so").resolve()
    compiler = os.environ.get("CC", "cc")
    _output([compiler, *CFLAGS, "-shared", "-fPIC", str(checkout / CORE), "-lm", "-o", str(library)])
    info = {
        "build": spec,
        "commit": commit,
        "core_source_sha256": cb.core_source_sha256(checkout / "src/napa_vision/_native"),
        "wrapper_sha256": cb.sha256(package / "napa_detector.py"),
        "binary_sha256": cb.sha256(library),
        "compiler": compiler,
        "cflags": " ".join(CFLAGS),
    }
    return _import_build(role, checkout, library, info)


def backend(build: Build, name: str, options: dict):
    """A master-bench backend factory for one build at one setting, made per tag family."""

    def make(family: str, threads: int) -> cb.Backend:
        # The same options and record as master.make_napa, for a detector class that is not the checkout's own.
        kwargs = {"family": family, "max_detections": 1024, **options}
        if family != "tag36h11":
            kwargs.pop("fit_tag_edges", None)  # The detector refuses it for other families; they run without it.
        if "threads" in inspect.signature(build.detector).parameters:
            kwargs["threads"] = threads
        elif threads != 1:
            raise ValueError(f"{build.role} ({build.info['build']}) has no threads option")
        probe = build.detector(**kwargs)
        config = {
            **build.info,
            **kwargs,
            "min_tag_px": probe.min_tag_px,
            "max_hamming": probe.max_hamming,
            "threads": kwargs.get("threads", 1),
        }
        probe.close()

        def factory():
            detector = build.detector(**kwargs)
            return lambda image: [(tag.tag_id, tag.corners) for tag in detector.detect(image)]

        return cb.Backend(name, factory, config)

    return make


def _label_id(policy: str, label) -> int | None:
    if policy == "boxes":
        return None
    if policy == "bd":
        return int(label[0])
    return int(label["tag_id"] if "tag_id" in label else label["id"])


def _wrong(policy: str, score: dict, reads: int) -> dict[str, int]:
    counts = {name: score[name] for name in WRONG if name in score}
    if policy in COMPLETE:
        # Less the reads these scorers already name: a wrong ID on `bd`, a decoy hit on `hq`.
        counts["unmatched"] = reads - score["matched"] - score.get("wrong_ids", 0) - score.get("decoy_hits", 0)
    return counts


def geometry_summary(terms: np.ndarray) -> dict:
    """Distribution of each ``TagGeometry`` term of one build over a dataset's shared tags (one row per tag)."""
    summary = {}
    for name, values in zip(TagGeometry._fields, terms.T, strict=True):
        summary[name] = {
            "mean": float(values.mean()),
            "sd": float(values.std()),
            **{f"p{q}": float(np.percentile(values, q)) for q in (5, 50, 95)},
        }
    return summary


def geometry_shift(base: np.ndarray, candidate: np.ndarray) -> dict:
    """Mean paired change of each judged term, with its standard error (None below two tags)."""
    shift = {}
    for name in SHIFTS:
        k = TagGeometry._fields.index(name)
        delta = candidate[:, k] - base[:, k]
        error = float(delta.std(ddof=1) / math.sqrt(len(delta))) if len(delta) > 1 else None
        shift[name] = {"mean": float(delta.mean()), "se": error}
    return shift


def compare_dataset(rows: Path, base: str, candidate: str, tolerance: float) -> tuple[dict, list[dict]]:
    """Pair the two builds frame by frame and label by label. Returns the dataset's tallies and its witnesses."""
    count = Counter()
    geometry = ([], [])
    wrong = {name: [0, 0, 0] for name in (*WRONG, "unmatched")}  # base total, candidate total, new in the candidate
    times = ([], [])
    errors = ([], [])
    witnesses = []
    with gzip.open(rows, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            a, b = row["backends"].get(base), row["backends"].get(candidate)
            if a is None or b is None:
                raise ValueError(f"{rows.name}: {row['frame']} lacks one of the two builds")
            failed = {role: side["error"] for role, side in (("base", a), ("candidate", b)) if "error" in side}
            if failed:
                count["errors"] += 1
                witnesses.append({"frame": row["frame"], "kind": "error", **failed})
                continue
            policy = row["score_policy"]
            found = [[(i, np.asarray(q, np.float64)) for i, q in side["detections"]] for side in (a, b)]
            ids = [Counter(i for i, _ in side) for side in found]
            count.update(
                frames=1,
                identical_frames=int(a["detections"] == b["detections"]),
                base_reads=len(found[0]),
                candidate_reads=len(found[1]),
            )
            for samples, side in zip(times, (a, b), strict=True):
                samples.append(median(side["wall_ns"]))
            before, after = (_wrong(policy, side["score"], len(side["detections"])) for side in (a, b))
            for name in before:
                totals = wrong[name]
                totals[0] += before[name]
                totals[1] += after[name]
                if after[name] > before[name]:
                    totals[2] += after[name] - before[name]
                    witnesses.append(
                        {"frame": row["frame"], "kind": name, "base": before[name], "candidate": after[name]}
                    )
            frame = Frame(row["frame"], row["panel"], row["family"], None, policy, row["truth"], row["source_frame"])
            if policy == "corners":
                stray = [Counter(unmatched_ids(frame, side)) for side in found]
                new = stray[1] - stray[0]
                if new:
                    count["reads_outside_labels"] += new.total()
                    witnesses.append(
                        {"frame": row["frame"], "kind": "read-outside-labels", "ids": sorted(new.elements())}
                    )
            labels = evaluated_labels(frame)
            matched = [Counter(), Counter()]
            if labels is not None:
                pairs = [truth_pairs(frame, side) for side in found]
                hits = [{k: error for k, (_, error) in pair.items()} for pair in pairs]
                for side, hit in zip((a, b), hits, strict=True):
                    if len(hit) != side["score"]["boxes_matched" if policy == "boxes" else "matched"]:
                        raise ValueError(f"{rows.name}: {row['frame']} pairs differently from its recorded score")
                if policy == "reference":
                    matched = [Counter(_label_id(policy, row["truth"][k]) for k in hit) for hit in hits]
                key = "reference" if policy in UNJUDGED else "labelled"
                count[key] += len(labels)
                for k in labels:
                    before, after = hits[0].get(k), hits[1].get(k)
                    count[f"base_{key}_found"] += before is not None
                    count[f"candidate_{key}_found"] += after is not None
                    if before is None and after is None:
                        continue
                    tag = {"frame": row["frame"], "tag_id": _label_id(policy, row["truth"][k]), "label": k}
                    if after is None:
                        count[f"{key}_lost"] += 1
                        witnesses.append({**tag, "kind": f"{key}-lost"})
                    elif before is None:
                        count[f"{key}_gained"] += 1
                    elif not math.isnan(before) and not math.isnan(after):
                        errors[0].append(before)
                        errors[1].append(after)
                        if policy not in UNJUDGED:
                            label = label_corners(frame.truth[k])
                            for terms, side, pair in zip(geometry, found, pairs, strict=True):
                                terms.append(
                                    tag_geometry(np.asarray(side[pair[k][0]][1], np.float64).reshape(4, 2), label)
                                )
                        if after - before > tolerance:
                            count[f"{key}_corners_worse"] += 1
                            witnesses.append(
                                {**tag, "kind": f"{key}-corners-worse", "base_px": before, "candidate_px": after}
                            )
                        elif before - after > tolerance:
                            count[f"{key}_corners_better"] += 1
            elif policy in {"ids", "wall-ids"}:
                # A printed sheet lists each tag it holds. A wall's surveyed IDs are not all in view, and a second
                # sighting of one is not a second tag.
                expected = Counter(row["truth"]) if policy == "ids" else Counter(set(row["truth"]))
                hits = [expected & side for side in ids]
                if policy == "ids":
                    count["labelled"] += len(row["truth"])
                lost, gained = hits[0] - hits[1], hits[1] - hits[0]
                count.update(
                    base_labelled_found=hits[0].total(),
                    candidate_labelled_found=hits[1].total(),
                    labelled_lost=lost.total(),
                    labelled_gained=gained.total(),
                )
                if lost:
                    witnesses.append({"frame": row["frame"], "kind": "labelled-lost", "ids": sorted(lost.elements())})
            if policy in UNJUDGED:
                # A read matched to a reference label is reported through that label, not again here.
                loose = [side - hit for side, hit in zip(ids, matched, strict=True)]
                removed, added = loose[0] - loose[1], loose[1] - loose[0]
                count.update(reads_removed=removed.total(), reads_added=added.total())
                if removed:
                    witnesses.append({"frame": row["frame"], "kind": "read-removed", "ids": sorted(removed.elements())})
    if not count["frames"]:
        return dict(count), witnesses
    wall = [np.asarray(samples, np.float64) / 1e6 for samples in times]
    result = {
        **count,
        "wrong": wrong,
        "base_ms": {"mean": float(wall[0].mean()), "p99": float(np.percentile(wall[0], 99))},
        "candidate_ms": {"mean": float(wall[1].mean()), "p99": float(np.percentile(wall[1], 99))},
    }
    if errors[0]:
        result["common_corner_p95_px"] = [float(np.percentile(side, 95)) for side in errors]
        result["common_corner_max_px"] = [float(max(side)) for side in errors]
    if geometry[0]:
        terms = [np.asarray(side, np.float64) for side in geometry]
        result["geometry"] = {
            "tags": len(terms[0]),
            "base": geometry_summary(terms[0]),
            "candidate": geometry_summary(terms[1]),
            "shift": geometry_shift(*terms),
        }
    return result, witnesses


def judge(datasets: dict, limits: argparse.Namespace) -> tuple[str, list[str]]:
    """FAIL on what the labels prove worse, REVIEW on changes they cannot judge, otherwise PASS or IDENTICAL."""
    total = Counter()
    slow = []
    shifted = []
    for name, entry in datasets.items():
        if entry["status"] != "compared":
            total[entry["status"]] += 1
            continue
        geometry = entry.get("geometry", {})
        for term, shift in geometry.get("shift", {}).items():
            mean, error = shift["mean"], shift["se"]
            if error is not None and abs(mean) > limits.shift_tolerance and abs(mean) >= SHIFT_Z * error:
                before = geometry["base"][term]["mean"]
                direction = "toward" if abs(before + mean) < abs(before) else "away from"
                shifted.append(f"{name} {term} {mean:+.3f} ({direction} the labels)")
        total.update({key: value for key, value in entry.items() if isinstance(value, int)})
        total["new_wrong"] += sum(new for _, _, new in entry["wrong"].values())
        ratio = entry["candidate_ms"]["mean"] / entry["base_ms"]["mean"]
        if limits.max_slowdown is not None and (ratio - 1) * 100 > limits.max_slowdown:
            slow.append(f"{name} {100 * (ratio - 1):+.1f}%")
    fail = []
    notes = []
    if total["failed"]:
        fail.append(f"datasets that failed: {total['failed']}")
    if total["skipped"]:
        (fail if limits.strict else notes).append(f"datasets skipped for missing inputs: {total['skipped']}")
    if not total["frames"]:
        fail.append("no frame was compared")
    if total["errors"]:
        fail.append(f"frames with a detector error: {total['errors']}")
    if total["labelled_lost"] > limits.allow_lost:
        fail.append(f"labelled tags lost: {total['labelled_lost']}")
    if total["labelled_corners_worse"] > limits.allow_worse:
        fail.append(f"labelled tags with corners worse by more than the tolerance: {total['labelled_corners_worse']}")
    if total["new_wrong"]:
        fail.append(f"new wrong or false detections: {total['new_wrong']}")
    if slow:
        fail.append(f"slower than allowed: {', '.join(slow)}")
    review = []
    if total["reads_outside_labels"]:
        review.append(f"new reads the labels do not cover: {total['reads_outside_labels']}")
    if total["reads_removed"]:
        review.append(f"unlabelled reads removed: {total['reads_removed']}")
    if total["reference_lost"]:
        review.append(f"reference detections no longer matched: {total['reference_lost']}")
    if shifted:
        review.append(f"systematic corner shift beyond {limits.shift_tolerance} px: {', '.join(shifted)}")
    if fail:
        return "FAIL", fail + review + notes
    if review:
        return "REVIEW", review + notes
    if total["identical_frames"] == total["frames"]:
        return "IDENTICAL", [f"all {total['frames']} frames give the same detections", *notes]
    return "PASS", [f"{total['identical_frames']} of {total['frames']} frames give the same detections", *notes]


def _shift(shift: dict) -> str:
    return f"{shift['mean']:+.4f}" + (f" ± {shift['se']:.4f}" if shift["se"] is not None else "")


def _change(entry: dict, key: str = "mean") -> str:
    return f"{100 * (entry['candidate_ms'][key] / entry['base_ms'][key] - 1):+.1f}%"


def markdown(report: dict) -> str:
    lines = ["# A/B scorecard", ""]
    for role, build in report["builds"].items():
        commit = build["commit"] or "no commit"
        commit = commit[:12] + commit[40:] if len(commit) >= 40 else commit
        lines.append(f"- {role}: `{build['build']}` ({commit}, {build['version']})")
    lines += [
        f"- {report['threads']} thread(s), {report['repetitions']} timed calls per frame, "
        f"corner tolerance {report['corner_tolerance_px']} px, shift tolerance {report['shift_tolerance_px']} px",
        "",
    ]
    for setting, part in report["settings"].items():
        lines += [f"## {setting}: {part['verdict']}", "", *(f"- {reason}" for reason in part["reasons"]), ""]
        compared = {name: entry for name, entry in part["datasets"].items() if entry["status"] == "compared"}
        labelled = {
            name: entry for name, entry in compared.items() if entry["score_policy"] not in {*UNJUDGED, "negative"}
        }
        if labelled:
            lines += [
                "| Labelled dataset | Frames | Tags | Base | Candidate | Lost | Gained | Corners worse / better "
                "| Common p95 px | New wrong | New outside labels | Base ms | Time | p99 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for name, e in labelled.items():
                p95 = e.get("common_corner_p95_px")
                lines.append(
                    f"| {name} | {e['frames']} | {e.get('labelled', '')} | {e.get('base_labelled_found', 0)} "
                    f"| {e.get('candidate_labelled_found', 0)} | {e.get('labelled_lost', 0)} "
                    f"| {e.get('labelled_gained', 0)} "
                    f"| {e.get('labelled_corners_worse', 0)} / {e.get('labelled_corners_better', 0)} "
                    f"| {f'{p95[0]:.3f} → {p95[1]:.3f}' if p95 else ''} "
                    f"| {sum(new for _, _, new in e['wrong'].values())} | {e.get('reads_outside_labels', 0)} "
                    f"| {e['base_ms']['mean']:.3f} | {_change(e)} | {_change(e, 'p99')} |"
                )
            lines.append("")
        shaped = {name: entry["geometry"] for name, entry in labelled.items() if "geometry" in entry}
        if shaped:
            lines += [
                "| Geometry | Shared tags | Scale px base → candidate | Base scale sd px | Shift scale px "
                "| Relative scale % | Base centre x / y px | Shift centre x / y px | Base rotation ° |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for name, g in shaped.items():
                a, b, d = g["base"], g["candidate"], g["shift"]
                lines.append(
                    f"| {name} | {g['tags']} | {a['scale_px']['mean']:+.4f} → {b['scale_px']['mean']:+.4f} "
                    f"| {a['scale_px']['sd']:.4f} | {_shift(d['scale_px'])} "
                    f"| {100 * a['scale_rel']['mean']:+.3f} → {100 * b['scale_rel']['mean']:+.3f} "
                    f"| {a['centre_x_px']['mean']:+.4f} / {a['centre_y_px']['mean']:+.4f} "
                    f"| {_shift(d['centre_x_px'])} / {_shift(d['centre_y_px'])} "
                    f"| {a['rotation_deg']['mean']:+.4f} |"
                )
            lines += [
                "",
                "Geometry fits each shared tag's read to its label as one similarity, over the tags both builds found. "
                "Scale px is the mean move of the corners away from the tag centre (+ larger than the label). "
                "A shift is the candidate's mean change, with its standard error.",
                "",
            ]
        other = {name: entry for name, entry in compared.items() if name not in labelled}
        if other:
            lines += [
                "| Other dataset | Frames | Reads base | Reads candidate | Removed | Added | Reference lost / gained "
                "| False base | False candidate | New false | Base ms | Time | p99 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for name, e in other.items():
                false = e["wrong"]["false_detections"]
                lines.append(
                    f"| {name} | {e['frames']} | {e['base_reads']} | {e['candidate_reads']} "
                    f"| {e.get('reads_removed', 0)} | {e.get('reads_added', 0)} "
                    f"| {e.get('reference_lost', 0)} / {e.get('reference_gained', 0)} "
                    f"| {false[0]} | {false[1]} | {false[2]} "
                    f"| {e['base_ms']['mean']:.3f} | {_change(e)} | {_change(e, 'p99')} |"
                )
            lines.append("")
        skipped = [f"{name} ({entry['status']})" for name, entry in part["datasets"].items() if name not in compared]
        if skipped:
            lines += [f"Not compared: {', '.join(skipped)}.", ""]
        if compared:
            ratios = [e["candidate_ms"]["mean"] / e["base_ms"]["mean"] for e in compared.values()]
            lines += [
                "Base ms is the base's mean time per frame. Time is the change in that mean from base to candidate, "
                "and p99 the change in the 99th percentile over frames. The geometric mean of Time over "
                f"{len(ratios)} datasets is {100 * (math.exp(sum(map(math.log, ratios)) / len(ratios)) - 1):+.1f}%.",
                "",
            ]
    return "\n".join(lines)


def scorecard(run: Path, settings: list[str], limits: argparse.Namespace) -> dict:
    """Pair the builds in a finished replay and write scorecard.json, scorecard.md and witnesses.jsonl."""
    summary = json.loads((run / "summary.json").read_text())
    report = {
        "schema_version": 1,
        "threads": summary["threads_requested"],
        "repetitions": summary["repetitions"],
        "corner_tolerance_px": limits.corner_tolerance,
        "shift_tolerance_px": limits.shift_tolerance,
        "builds": {},
        "settings": {},
    }
    with (run / "witnesses.jsonl").open("w") as out:
        for setting in settings:
            suffix = "" if setting == "default" else f"-{setting}"
            datasets = {}
            for name, entry in summary["datasets"].items():
                # A dataset with a frame error is marked failed, and still has every row to pair.
                if "rows" not in entry:
                    datasets[name] = {"status": entry["status"], "reason": entry.get("reason")}
                    continue
                for config in entry["settings"].values():
                    for role in ("base", "candidate"):
                        build = {k: config[role + suffix][k] for k in ("build", "commit", "version", *HASHES)}
                        report["builds"].setdefault(role, build)
                tallies, witnesses = compare_dataset(
                    run / entry["rows"], f"base{suffix}", f"candidate{suffix}", limits.corner_tolerance
                )
                for witness in witnesses:
                    out.write(json.dumps({"setting": setting, "dataset": name, **witness}) + "\n")
                if tallies.get("frames"):
                    datasets[name] = {"status": "compared", "score_policy": entry["score_policy"], **tallies}
                else:
                    datasets[name] = {"status": "failed", "reason": "no frame ran in both builds"}
            verdict, reasons = judge(datasets, limits)
            report["settings"][setting] = {"verdict": verdict, "reasons": reasons, "datasets": datasets}
    (run / "scorecard.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (run / "scorecard.md").write_text(markdown(report))
    return report


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not (math.isfinite(parsed) and parsed >= 0):
        raise argparse.ArgumentTypeError("must be a number, zero or more")
    return parsed


def options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("base", help="git revision or checkout directory of the build to judge against")
    parser.add_argument("candidate", help="git revision or checkout directory of the build being judged")
    parser.add_argument(
        "--settings",
        default=["default"],
        type=lambda value: value.split(","),
        help=f"detector settings to compare, from {', '.join(SETTINGS)} (default: default)",
    )
    parser.add_argument("--corner-tolerance", type=_nonnegative_float, default=0.5, metavar="PX")
    parser.add_argument(
        "--shift-tolerance",
        type=_nonnegative_float,
        default=0.02,
        metavar="PX",
        help=f"review a dataset whose mean tag scale or centre moves by more, beyond {SHIFT_Z:g} standard errors",
    )
    parser.add_argument(
        "--allow-lost", type=pm._nonnegative_int, default=0, metavar="N", help="labelled tags the candidate may lose"
    )
    parser.add_argument(
        "--allow-worse", type=pm._nonnegative_int, default=0, metavar="N", help="labelled tags that may get worse"
    )
    parser.add_argument(
        "--max-slowdown",
        type=_nonnegative_float,
        metavar="PERCENT",
        help="fail when any dataset's mean time rises by more",
    )


def main(args: argparse.Namespace) -> int:
    from benchmarks import master

    unknown = [name for name in args.settings if name not in SETTINGS]
    if unknown or len(set(args.settings)) != len(args.settings):
        raise ValueError(f"--settings takes distinct names from {', '.join(SETTINGS)}")
    for spec in (args.base, args.candidate):
        revision(spec)
    master.chosen_sources(args)
    args.output.mkdir(parents=True)
    builds = [prepare(role, spec, args.output) for role, spec in (("base", args.base), ("candidate", args.candidate))]
    plan = {}
    for setting in args.settings:
        for build in builds:
            name = build.role if setting == "default" else f"{build.role}-{setting}"
            plan[name] = backend(build, name, SETTINGS[setting])
    args.backends = list(plan)
    args.stability = False
    worker_spec = {
        "ab_builds": [
            {"role": b.role, "checkout": str(b.checkout), "library": str(b.library), "info": b.info} for b in builds
        ],
        "settings": list(args.settings),
    }
    status = master.run(args, (plan, {}), into_existing=True, worker_plan_spec=worker_spec)
    report = scorecard(args.output, args.settings, args)
    for setting, part in report["settings"].items():
        print(f"{setting}: {part['verdict']}: {'; '.join(part['reasons'])}")
    print(args.output / "scorecard.md")
    return int(bool(status) or any(part["verdict"] == "FAIL" for part in report["settings"].values()))
