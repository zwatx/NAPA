from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import master, master_ab  # noqa: E402
from benchmarks.master_inputs import Frame  # noqa: E402
from benchmarks.master_scoring import (  # noqa: E402
    evaluated_labels,
    score_frame,
    tag_geometry,
    truth_pairs,
)
from napa_vision import NapaDetector  # noqa: E402
from napa_vision.tags import tag_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIMITS = argparse.Namespace(
    corner_tolerance=0.5, shift_tolerance=0.02, allow_lost=0, allow_worse=0, max_slowdown=None, strict=False
)


def square(x: float, y: float, side: float = 40.0) -> np.ndarray:
    return np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], dtype=float)


def labels(policy: str) -> list:
    """Three tags, 100 px apart, in the label format of one scoring policy."""
    quads = [square(10 + 100 * k, 10).tolist() for k in range(3)]
    if policy == "corners":
        return [{"tag_id": k, "corners": q, "eval_complete": True} for k, q in enumerate(quads)]
    if policy == "bd":
        return [[k, q] for k, q in enumerate(quads)]
    return [{"id": k, "corners": q, "size_px": 40.0, "side_px": 40.0} for k, q in enumerate(quads)]


@pytest.mark.parametrize("policy", ["render", "corners", "vk", "hq", "bd", "aruco-corners", "reference"])
def test_truth_pairs_name_the_labels_and_reads_the_scorer_matched(policy: str) -> None:
    frame = Frame("key", "panel", "tag36h11", None, policy, labels(policy), {"decoys": []})
    # Tag 0 exactly, tag 2 shifted by 0.3 px, tag 1 missed, and one ID the frame does not hold. Tag 0 is read again
    # at read 3, slightly off: every scorer pairs label 0 with read 1, the exact one.
    found = [(2, square(210.3, 10)), (0, square(10, 10)), (9, square(10, 200)), (0, square(10.2, 10))]
    pairs = truth_pairs(frame, found)
    assert {k: j for k, (j, _) in pairs.items()} == {0: 1, 2: 0}
    assert len(pairs) == score_frame(frame, found)["matched"]
    assert evaluated_labels(frame) == [0, 1, 2]
    if policy == "bd":
        assert all(math.isnan(error) for _, error in pairs.values())
    else:
        assert pairs[0][1] == pytest.approx(0.0, abs=1e-9)
        assert pairs[2][1] == pytest.approx(0.3, abs=1e-9)


def test_tag_geometry_splits_scale_centre_and_turn() -> None:
    label = square(100, 100)
    centre = label.mean(axis=0)
    # Every corner 0.2 px nearer the centre, the whole tag 0.1 px right, read from another corner and mirrored.
    toward = (centre - label) / np.linalg.norm(centre - label, axis=1, keepdims=True)
    shrunk = label + 0.2 * toward + [0.1, 0.0]
    geometry = tag_geometry(np.roll(shrunk[::-1], 1, axis=0), label)
    assert geometry.scale_px == pytest.approx(-0.2, abs=1e-12)
    assert (geometry.centre_x_px, geometry.centre_y_px, geometry.rotation_deg) == pytest.approx((0.1, 0, 0), abs=1e-12)
    assert geometry.scale_rel == pytest.approx(-0.2 / (20 * math.sqrt(2)))
    angle = math.radians(0.5)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    turned = (label - centre) @ rotation.T + centre
    assert tag_geometry(turned, label).rotation_deg == pytest.approx(0.5)
    assert tag_geometry(turned, label).scale_px == pytest.approx(0.0, abs=1e-12)


def test_truth_pairs_leave_out_labels_the_scorer_does_not_count() -> None:
    truth = labels("corners")
    truth[0]["eval_complete"] = False
    frame = Frame("key", "panel", "tag36h11", None, "corners", truth)
    found = [(0, square(10, 10)), (1, square(110, 10))]
    assert sorted(truth_pairs(frame, found)) == [1]
    assert evaluated_labels(frame) == [1, 2]
    assert truth_pairs(Frame("key", "panel", "tag36h11", None, "observations"), found) is None
    assert evaluated_labels(Frame("key", "panel", "tag36h11", None, "negative")) is None


def test_truth_pairs_follow_the_scorer_on_boxes_and_repeated_ids() -> None:
    boxes = Frame("key", "panel", "tag36h11", None, "boxes", [[10, 10, 40, 40], [110, 10, 40, 40]])
    found = [(5, square(110, 10))]
    assert truth_pairs(boxes, found).keys() == {1} and truth_pairs(boxes, found)[1][0] == 0
    assert evaluated_labels(boxes) == [0, 1]
    # Two reads that share box 0 and reach one more box each cover the same boxes in either order.
    crowded = Frame("key", "panel", "tag36h11", None, "boxes", [[0, 0, 40, 40], [20, 0, 40, 40], [0, 20, 40, 40]])
    reads = [(1, square(10, 0)), (2, square(0, 10))]
    assert list(truth_pairs(crowded, reads)) == list(truth_pairs(crowded, reads[::-1]))
    # The render scorer keeps the last label of an ID, so that is the one a read can find.
    twice = [{"id": 5, "corners": square(10, 10).tolist()}, {"id": 5, "corners": square(110, 10).tolist()}]
    repeated = Frame("key", "panel", "tag36h11", None, "render", twice)
    assert sorted(truth_pairs(repeated, found)) == [1]
    assert score_frame(repeated, found)["matched"] == 1


BUILDS = ("base", "candidate")


def write_run(
    directory: Path, datasets: dict[str, tuple[str, list[tuple]]], names=BUILDS, skipped=(), wall_ms=None
) -> None:
    """A finished replay: per dataset a policy and, per frame, the labels and what each named backend read.

    A string in place of a backend's reads is the error its detector raised on that frame. ``wall_ms`` gives a
    dataset's timed calls as ``{dataset: {backend: [calls of frame 0, calls of frame 1, ...]}}``; without it every
    frame takes the base 1 ms and the candidate 2 ms, once.
    """
    directory.mkdir()
    config = {"build": "x", "commit": None, "version": "0", **dict.fromkeys(master_ab.HASHES, "0" * 64)}
    summary = {"threads_requested": 1, "repetitions": 1, "datasets": {}}
    for name, (policy, frames) in datasets.items():
        failures = 0
        with gzip.open(directory / f"{name}.jsonl.gz", "wt") as rows:
            for n, (truth, *sides) in enumerate(frames):
                frame = Frame(f"{n}.png", "panel", "tag36h11", None, policy, truth, {"decoys": []})
                record = {
                    "frame": frame.key,
                    "panel": frame.panel,
                    "family": frame.family,
                    "score_policy": policy,
                    "truth": truth,
                    "source_frame": frame.source_frame,
                    "backends": {},
                }
                for backend, found in zip(names, sides, strict=True):
                    if isinstance(found, str):
                        failures += 1
                        record["backends"][backend] = {"error": found}
                        continue
                    calls = wall_ms[name][backend][n] if wall_ms else [1 + backend.startswith("candidate")]
                    record["backends"][backend] = {
                        "wall_ns": [1_000_000 * ms for ms in calls],
                        "detections": [[i, q.tolist()] for i, q in found],
                        "score": score_frame(frame, found),
                    }
                rows.write(json.dumps(record) + "\n")
        summary["datasets"][name] = {
            "status": "failed" if failures else "complete",
            "score_policy": policy,
            "rows": f"{name}.jsonl.gz",
            "settings": {"tag36h11": dict.fromkeys(names, config)},
        }
    for name in skipped:
        summary["datasets"][name] = {"status": "skipped", "score_policy": "render", "reason": "missing"}
    (directory / "summary.json").write_text(json.dumps(summary))


def default(run: Path, limits: argparse.Namespace = LIMITS) -> dict:
    return master_ab.scorecard(run, ["default"], limits)["settings"]["default"]


def test_scorecard_pairs_the_builds_label_by_label(tmp_path: Path) -> None:
    a, b, c = (square(10 + 100 * k, 10) for k in range(3))
    run = tmp_path / "run"
    write_run(
        run,
        {
            # The candidate loses tag 0, gains tag 2, moves tag 1 by 0.8 px, and reads an ID the frame lacks.
            # On the second frame it is the base whose tag 0 is 0.8 px off; tag 1 is the same in both.
            "renders": (
                "render",
                [
                    (labels("render"), [(0, a), (1, b)], [(1, b + 0.8), (2, c), (7, a)]),
                    (labels("render"), [(0, a + 0.8), (1, b)], [(0, a), (1, b)]),
                ],
            ),
            "negatives": ("negative", [(None, [], [(3, a)]), (None, [(4, a)], [])]),
            "camera": ("observations", [(None, [(5, a), (6, b)], [(6, b), (8, c)])]),
            "peer": ("reference", [(labels("reference"), [(0, a), (1, b)], [(1, b)])]),
            # One sheet tag is lost; on the second frame the builds read one tag each, and not the same one.
            "printed": ("ids", [([0, 1], [(0, a), (1, b)], [(0, a)]), ([0, 1], [(0, a)], [(1, b)])]),
        },
    )
    report = default(run)
    renders = report["datasets"]["renders"]
    assert (renders["labelled"], renders["base_labelled_found"], renders["candidate_labelled_found"]) == (6, 4, 4)
    assert (renders["labelled_lost"], renders["labelled_gained"]) == (1, 1)
    assert (renders["labelled_corners_worse"], renders["labelled_corners_better"]) == (1, 1)
    assert renders["wrong"]["wrong_ids"] == [0, 1, 1]
    assert renders["candidate_ms"]["mean"] / renders["base_ms"]["mean"] == pytest.approx(2.0)
    # One false detection went away on another frame: the new one still counts.
    assert report["datasets"]["negatives"]["wrong"]["false_detections"] == [1, 1, 1]
    camera = report["datasets"]["camera"]
    assert (camera["reads_removed"], camera["reads_added"]) == (1, 1)
    assert report["datasets"]["peer"]["reference_lost"] == 1
    printed = report["datasets"]["printed"]
    assert (printed["labelled"], printed["labelled_lost"], printed["labelled_gained"]) == (4, 2, 1)
    assert report["verdict"] == "FAIL"
    assert report["reasons"] == [
        "labelled tags lost: 3",
        "labelled tags with corners worse by more than the tolerance: 1",
        "new wrong or false detections: 2",
        "unlabelled reads removed: 1",
        "reference detections no longer matched: 1",
    ]
    witnesses = [json.loads(line) for line in (run / "witnesses.jsonl").read_text().splitlines()]
    assert {(w["dataset"], w["kind"]) for w in witnesses} == {
        ("renders", "labelled-lost"),
        ("renders", "labelled-corners-worse"),
        ("renders", "wrong_ids"),
        ("negatives", "false_detections"),
        ("camera", "read-removed"),
        ("peer", "reference-lost"),
        ("printed", "labelled-lost"),
    }
    lost = next(w for w in witnesses if w["dataset"] == "renders" and w["kind"] == "labelled-lost")
    assert (lost["frame"], lost["tag_id"]) == ("0.png", 0)
    assert [w["ids"] for w in witnesses if w["dataset"] == "printed"] == [[1], [0]]
    assert "| renders | 2 | 6 | 4 | 4 | 1 | 1 | 1 / 1 |" in (run / "scorecard.md").read_text()


def test_scorecard_counts_a_read_that_matches_no_label(tmp_path: Path) -> None:
    a = square(10, 10)
    verdicts = {}
    for policy in ("vk", "hq", "bd", "aruco-corners", "ids", "corners", "boxes", "reference"):
        truth = {"ids": [0, 1, 2], "boxes": [[10, 10, 40, 40]]}.get(policy) or labels(policy)
        run = tmp_path / policy
        # The `bd` scorer names an ID the frame lacks by itself, so there the stray read repeats a labelled ID.
        stray = (0 if policy == "bd" else 9, square(10, 200))
        write_run(run, {"set": (policy, [(truth, [(0, a)], [(0, a), stray])])})
        report = default(run)
        verdicts[policy] = (report["verdict"], report["reasons"][0])
    wrong = ("FAIL", "new wrong or false detections: 1")
    outside = ("REVIEW", "new reads the labels do not cover: 1")
    unjudged = ("PASS", "0 of 1 frames give the same detections")
    assert verdicts == {
        # Every tag in these renders is labelled.
        "vk": wrong,
        "hq": wrong,
        "bd": wrong,
        "aruco-corners": wrong,
        "ids": wrong,
        # These labels can leave a real tag out.
        "corners": outside,
        # Partly annotated photographs and another detector's output say nothing about an extra read.
        "boxes": unjudged,
        "reference": unjudged,
    }
    # A stray read that goes while another comes is still a new one, and a newly matched tag is not.
    swapped = tmp_path / "swapped"
    b = square(110, 10)
    frame = (labels("corners"), [(0, a), (10, stray[1])], [(0, a), (1, b), (500, stray[1])])
    kept = (labels("corners"), [(0, a), (10, stray[1])], [(0, a), (10, stray[1])])
    write_run(swapped, {"set": ("corners", [frame, kept])})
    assert default(swapped)["reasons"] == ["new reads the labels do not cover: 1"]
    assert json.loads((swapped / "witnesses.jsonl").read_text())["ids"] == [500]
    # An ID the `bd` frame lacks is one wrong read, not two.
    named = tmp_path / "named"
    write_run(named, {"set": ("bd", [(labels("bd"), [(0, a)], [(0, a), (9, stray[1])])])})
    assert default(named)["reasons"] == ["new wrong or false detections: 1"]
    turned = tmp_path / "turned"
    write_run(turned, {"renders": ("render", [(labels("render"), [(0, a)], [(0, np.roll(a, 1, axis=0))])])})
    report = default(turned)
    assert report["datasets"]["renders"]["wrong"]["noncanonical_corner_order"] == [0, 1, 1]
    assert report["verdict"] == "FAIL"
    # A read inside a decoy is one wrong read, not two.
    decoy = tmp_path / "decoy"
    write_run(decoy, {"hq": ("hq", [(labels("hq"), [(0, a)], [(0, a), stray])])})
    rows = decoy / "hq.jsonl.gz"
    record = json.loads(gzip.open(rows, "rt").read())
    record["backends"]["candidate"]["score"].update(decoy_hits=1)
    with gzip.open(rows, "wt") as out:
        out.write(json.dumps(record) + "\n")
    assert default(decoy)["reasons"] == ["new wrong or false detections: 1"]
    # Rows scored under other matching rules are refused, not paired under these.
    record["backends"]["candidate"]["score"].update(matched=0)
    with gzip.open(rows, "wt") as out:
        out.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="pairs differently"):
        default(decoy)


def test_scorecard_pairs_walls_and_boxes_by_label(tmp_path: Path) -> None:
    a, b = square(10, 10), square(110, 10)
    boxes = [[10, 10, 40, 40], [110, 10, 40, 40]]
    run = tmp_path / "run"
    write_run(
        run,
        {
            # The base sights wall tag 0 twice, and the candidate once: nothing is lost.
            "wall": ("wall-ids", [([0, 1, 2], [(0, a), (0, a)], [(0, a)])]),
            # A second sighting of tag 0 does not make up for losing tag 1.
            "swapped-wall": ("wall-ids", [([0, 1, 2], [(0, a), (1, b)], [(0, a), (0, a)])]),
            "swapped-boxes": ("boxes", [(boxes, [(5, a)], [(6, b)])]),
        },
    )
    report = default(run)["datasets"]
    assert (report["wall"]["labelled_lost"], report["wall"]["labelled_gained"]) == (0, 0)
    assert "labelled" not in report["wall"]
    assert (report["swapped-wall"]["labelled_lost"], report["swapped-wall"]["labelled_gained"]) == (1, 0)
    assert (report["swapped-boxes"]["labelled_lost"], report["swapped-boxes"]["labelled_gained"]) == (1, 1)
    witnesses = [json.loads(line) for line in (run / "witnesses.jsonl").read_text().splitlines()]
    assert [(w["dataset"], w.get("ids"), w.get("label")) for w in witnesses if w["kind"] == "labelled-lost"] == [
        ("swapped-wall", [1], None),
        ("swapped-boxes", None, 0),
    ]


def test_scorecard_reports_reads_a_reference_detector_did_not_make(tmp_path: Path) -> None:
    a, b, c = (square(10 + 100 * k, 10) for k in range(3))
    truth = labels("reference")[:2]
    run = tmp_path / "run"
    # The candidate loses reference tag 1 and a read of ID 7 the reference never made.
    write_run(run, {"peer": ("reference", [(truth, [(0, a), (1, b), (7, c)], [(0, a)])])})
    report = default(run)
    peer = report["datasets"]["peer"]
    assert (peer["reference_lost"], peer["reads_removed"]) == (1, 1)
    assert report["verdict"] == "REVIEW"
    assert report["reasons"] == ["unlabelled reads removed: 1", "reference detections no longer matched: 1"]
    removed = [json.loads(line) for line in (run / "witnesses.jsonl").read_text().splitlines()]
    assert [w["ids"] for w in removed if w["kind"] == "read-removed"] == [[7]]
    # Two reference tags share an ID: the candidate swaps which one it matches and drops a third read of that ID.
    twins = [{**truth[0], "id": 0}, {**truth[1], "id": 0}]
    shared = tmp_path / "shared"
    write_run(shared, {"peer": ("reference", [(twins, [(0, a), (0, c)], [(0, b)])])})
    peer = default(shared)["datasets"]["peer"]
    assert (peer["reference_lost"], peer["reference_gained"], peer["reads_removed"]) == (1, 1, 1)


def test_scorecard_keeps_a_detector_error_to_its_own_setting(tmp_path: Path) -> None:
    a = square(10, 10)
    truth = labels("render")
    run = tmp_path / "run"
    names = ("base", "candidate", "base-min8", "candidate-min8")
    frames = [(truth, [(0, a)], [(0, a)], [(0, a)], "RuntimeError: boom"), (truth, [(0, a)], [(0, a)], [(0, a)], [])]
    write_run(run, {"renders": ("render", frames), "broken": ("render", [frames[0]])}, names, skipped=["absent"])
    report = master_ab.scorecard(run, ["default", "min8"], LIMITS)["settings"]
    assert report["default"]["verdict"] == "IDENTICAL"
    assert report["default"]["reasons"] == [
        "all 3 frames give the same detections",
        "datasets skipped for missing inputs: 1",
    ]
    assert report["min8"]["verdict"] == "FAIL"
    assert report["min8"]["reasons"] == [
        "datasets that failed: 1",
        "frames with a detector error: 1",
        "labelled tags lost: 1",
        "datasets skipped for missing inputs: 1",
    ]
    assert report["min8"]["datasets"]["renders"]["frames"] == 1
    assert report["min8"]["datasets"]["broken"] == {"status": "failed", "reason": "no frame ran in both builds"}
    witnesses = [json.loads(line) for line in (run / "witnesses.jsonl").read_text().splitlines()]
    assert [w["candidate"] for w in witnesses if w["kind"] == "error"] == ["RuntimeError: boom"] * 2
    assert "Not compared: broken (failed), absent (skipped)." in (run / "scorecard.md").read_text()

    strict = argparse.Namespace(**{**vars(LIMITS), "strict": True})
    assert master_ab.scorecard(run, ["default"], strict)["settings"]["default"]["verdict"] == "FAIL"
    nothing = tmp_path / "nothing"
    write_run(nothing, {}, skipped=["absent"])
    report = default(nothing)
    assert (report["verdict"], report["reasons"][0]) == ("FAIL", "no frame was compared")
    assert (nothing / "scorecard.md").is_file()


def test_scorecard_verdicts_follow_what_the_labels_can_judge(tmp_path: Path) -> None:
    a, b = square(10, 10), square(110, 10)
    same = tmp_path / "same"
    write_run(same, {"renders": ("render", [(labels("render"), [(0, a)], [(0, a)])])})
    assert default(same)["verdict"] == "IDENTICAL"

    gained = tmp_path / "gained"
    write_run(gained, {"renders": ("render", [(labels("render"), [(0, a)], [(0, a), (1, b)])])})
    assert default(gained)["verdict"] == "PASS"

    unlabelled = tmp_path / "unlabelled"
    write_run(unlabelled, {"camera": ("observations", [(None, [(0, a)], [])])})
    assert default(unlabelled)["verdict"] == "REVIEW"

    slow = argparse.Namespace(**{**vars(LIMITS), "max_slowdown": 50.0})
    report = default(same, slow)
    assert (report["verdict"], report["reasons"]) == ("FAIL", ["slower than allowed: renders +100.0%"])

    allowed = argparse.Namespace(**{**vars(LIMITS), "allow_lost": 1})
    lost = tmp_path / "lost"
    write_run(lost, {"renders": ("render", [(labels("render"), [(0, a)], [])])})
    assert default(lost)["verdict"] == "FAIL"
    assert default(lost, allowed)["verdict"] == "PASS"


def test_scorecard_statistics_and_limits_sit_where_the_report_says(tmp_path: Path) -> None:
    a = square(10, 10)
    shifted = [square(10.5, 10), square(10.75, 10), a]  # worst corners 0.5, 0.75 and 0 px, exact in binary
    run = tmp_path / "run"
    write_run(
        run,
        {
            "renders": ("render", [(labels("render"), [(0, a)], [(0, q)]) for q in shifted]),
            "faster": ("render", [(labels("render"), [(0, a)], [(0, a)])]),
        },
        wall_ms={
            # A frame's time is the median of its calls: 2, 2, 4 ms against 4, 4, 8 ms.
            "renders": {"base": [[1, 2, 9], [2, 2, 2], [3, 4, 5]], "candidate": [[4, 4, 4], [4, 4, 4], [8, 8, 8]]},
            "faster": {"base": [[8]], "candidate": [[4]]},
        },
    )
    at_the_limit = argparse.Namespace(**{**vars(LIMITS), "max_slowdown": 100.0})
    report = default(run, at_the_limit)
    renders = report["datasets"]["renders"]
    assert renders["base_ms"] == {"mean": pytest.approx(8 / 3), "p99": pytest.approx(3.96)}
    assert renders["candidate_ms"] == {"mean": pytest.approx(16 / 3), "p99": pytest.approx(7.92)}
    assert renders["common_corner_p95_px"] == pytest.approx([0.0, 0.725])
    # 0.5 px is the tolerance, not more than it; twice the time is the allowed slowdown, not more than it.
    assert renders["labelled_corners_worse"] == 1
    assert report["reasons"] == ["labelled tags with corners worse by more than the tolerance: 1"]
    under_the_limit = argparse.Namespace(**{**vars(LIMITS), "max_slowdown": 99.0, "allow_worse": 1})
    assert default(run, under_the_limit)["reasons"] == ["slower than allowed: renders +100.0%"]
    # Twice as slow on one dataset and twice as fast on the other: no change in the geometric mean.
    assert "The geometric mean of Time over 2 datasets is +0.0%." in (run / "scorecard.md").read_text()


def shrink(quad: np.ndarray, px: float) -> np.ndarray:
    centre = quad.mean(axis=0)
    return quad + px * (centre - quad) / np.linalg.norm(centre - quad, axis=1, keepdims=True)


def test_scorecard_reviews_a_systematic_shrink_the_corner_tolerance_passes(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    frames = []
    for _ in range(40):
        quads = [square(10 + 100 * k, 10) + rng.normal(0, 0.05, (4, 2)) for k in range(3)]
        frames.append(
            (
                labels("render"),
                [(k, q) for k, q in enumerate(quads)],
                [(k, shrink(q, 0.2)) for k, q in enumerate(quads)],
            )
        )
    run = tmp_path / "shrunk"
    write_run(run, {"renders": ("render", frames)})
    report = default(run)
    geometry = report["datasets"]["renders"]["geometry"]
    assert geometry["tags"] == 120
    assert geometry["shift"]["scale_px"]["mean"] == pytest.approx(-0.2)
    assert geometry["base"]["scale_px"]["sd"] > 0.01
    assert "labelled_corners_worse" not in report["datasets"]["renders"]
    assert report["verdict"] == "REVIEW"
    assert report["reasons"] == [
        "systematic corner shift beyond 0.02 px: renders scale_px -0.200 (away from the labels)"
    ]
    assert "| renders | 120 |" in (run / "scorecard.md").read_text()

    # Undoing the same shrink is just as systematic, but it brings the reads back to the labels.
    fixed = tmp_path / "fixed"
    write_run(fixed, {"renders": ("render", [(truth, shrunk, base) for truth, base, shrunk in frames])})
    assert default(fixed)["reasons"] == [
        "systematic corner shift beyond 0.02 px: renders scale_px +0.200 (toward the labels)"
    ]

    # The same tags read again: no shift.
    same = tmp_path / "same"
    write_run(same, {"renders": ("render", [(truth, base, base) for truth, base, _ in frames])})
    assert default(same)["verdict"] == "IDENTICAL"
    assert default(same)["datasets"]["renders"]["geometry"]["shift"]["scale_px"] == {"mean": 0.0, "se": 0.0}
    loose = argparse.Namespace(**{**vars(LIMITS), "shift_tolerance": 0.25})
    assert default(run, loose)["verdict"] == "PASS"


def test_scorecard_reviews_a_shift_past_the_tolerance_only_beyond_four_standard_errors(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    base = [(k, square(10 + 100 * k, 10)) for k in range(3)]
    for name, scatter, verdict in (("scattered", 0.1, "PASS"), ("tight", 0.002, "REVIEW")):
        frames = [
            (labels("render"), base, [(k, shrink(q, 0.04) + rng.normal(0, scatter, (4, 2))) for k, q in base])
            for _ in range(2)
        ]
        write_run(tmp_path / name, {"renders": ("render", frames)})
        report = default(tmp_path / name)
        shift = report["datasets"]["renders"]["geometry"]["shift"]["scale_px"]
        assert abs(shift["mean"]) > LIMITS.shift_tolerance, name
        assert (abs(shift["mean"]) >= master_ab.SHIFT_Z * shift["se"]) == (verdict == "REVIEW"), name
        assert report["verdict"] == verdict, name


def tag_corpus(directory: Path) -> Path:
    """A one-frame ID manifest: tag 42 on a plain background."""
    image = np.full((240, 320), 220, np.uint8)
    image[40:120, 80:160] = tag_image(42, cell_px=8)
    assert cv2.imwrite(str(directory / "tag.png"), image)
    corpus = directory / "manifest.json"
    corpus.write_text(
        json.dumps({"schema_version": 1, "name": "camera", "frames": [{"path": "tag.png", "expected_tag_ids": [42]}]})
    )
    return corpus


# An unoptimised core compiles in seconds and detects the same tag.
QUICK = ("-O0", "-std=c99", "-ffp-contract=off", "-pthread")
needs_compiler = pytest.mark.skipif(
    os.name != "posix" or shutil.which(os.environ.get("CC", "cc")) is None, reason="needs a POSIX C compiler"
)


@needs_compiler
def test_ab_builds_each_side_and_finds_one_source_identical(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(master_ab, "CFLAGS", QUICK)
    out = tmp_path / "ab"
    command = ["ab", str(ROOT), "HEAD", "--corpus", f"camera={tag_corpus(tmp_path)}", "--warmup", "0"]
    assert master.main([*command, "--repetitions", "1", "--settings", "default,min16", "--output", str(out)]) == 0
    report = json.loads((out / "scorecard.json").read_text())
    assert report["builds"]["base"]["build"] == str(ROOT)
    assert len(report["builds"]["candidate"]["commit"]) == 40
    for setting in ("default", "min16"):
        assert report["settings"][setting]["verdict"] == "IDENTICAL"
        camera = report["settings"][setting]["datasets"]["camera"]
        assert (camera["labelled"], camera["base_labelled_found"], camera["candidate_labelled_found"]) == (1, 1, 1)
    settings = json.loads((out / "summary.json").read_text())["datasets"]["camera"]["settings"]["tag36h11"]
    assert settings["candidate-min16"]["min_tag_px"] == 16 and settings["base"]["min_tag_px"] != 16


@needs_compiler
def test_ab_runs_each_build_on_its_own_wrapper_and_core(tmp_path: Path, monkeypatch) -> None:
    changed = tmp_path / "changed"
    package = changed / "src/napa_vision"
    shutil.copytree(ROOT / "src/napa_vision", package, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    with (package / "_native/core/api.c").open("a") as core:
        core.write("\nint napa_ab_marker(void) { return 1; }\n")
    # This wrapper reads nothing, and fails at one setting, but only on the core built from the source beside it.
    with (package / "napa_detector.py").open("a") as wrapper:
        wrapper.write(
            "\n_plain = NapaDetector.detect\n\n"
            "def _marked(self, image):\n"
            "    if not hasattr(_library(), 'napa_ab_marker'):\n"
            "        return _plain(self, image)\n"
            "    if self.min_tag_px == 16:\n"
            "        raise RuntimeError('marked core')\n"
            "    return []\n\n"
            "NapaDetector.detect = _marked\n"
        )
    monkeypatch.setattr(master_ab, "CFLAGS", QUICK)
    out = tmp_path / "ab"
    command = ["ab", "HEAD", str(changed), "--corpus", f"camera={tag_corpus(tmp_path)}", "--warmup", "0"]
    assert master.main([*command, "--repetitions", "1", "--settings", "default,min16", "--output", str(out)]) == 1
    builds = json.loads((out / "scorecard.json").read_text())["builds"]
    for name in master_ab.HASHES:
        assert builds["base"][name] != builds["candidate"][name], name
    report = json.loads((out / "scorecard.json").read_text())["settings"]
    camera = report["default"]["datasets"]["camera"]
    assert (camera["base_labelled_found"], camera["candidate_labelled_found"]) == (1, 0)
    assert report["default"]["reasons"] == ["labelled tags lost: 1"]
    # The replay marks the dataset failed for the error at the other setting. This setting is still judged.
    assert json.loads((out / "summary.json").read_text())["datasets"]["camera"]["status"] == "failed"
    assert report["min16"]["reasons"] == ["datasets that failed: 1", "no frame was compared"]
    errors = [json.loads(line) for line in (out / "witnesses.jsonl").read_text().splitlines()]
    assert [w.get("candidate") for w in errors if w["setting"] == "min16"] == ["RuntimeError: marked core"]


def test_ab_fits_tag_edges_only_on_the_family_that_has_it() -> None:
    make = master_ab.backend(master_ab.Build("base", NapaDetector, {}), "base-edges", master_ab.SETTINGS["edges"])
    assert make("tag36h11", 1).config["fit_tag_edges"] is True
    assert "fit_tag_edges" not in make("tag16h5", 1).config


def test_ab_refuses_a_bad_request_before_it_builds(tmp_path: Path) -> None:
    for n, request in enumerate(
        (
            ["no-such-revision", "HEAD"],
            ["HEAD", str(tmp_path)],
            ["HEAD", "HEAD", "--settings", "fastest"],
            ["HEAD", "HEAD", "no-such-dataset"],
            ["HEAD", "HEAD", "--corner-tolerance", "nan"],
            ["HEAD", "HEAD", "--allow-lost", "-1"],
        )
    ):
        with pytest.raises(SystemExit) as refused:
            master.main(["ab", *request, "--output", str(tmp_path / str(n))])
        assert refused.value.code == 2 and not (tmp_path / str(n)).exists()
