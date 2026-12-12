"""Keep each dataset's label strength and matching rules in its reported scores."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

from benchmarks import cpu_comparison as cc
from benchmarks import external as ex
from benchmarks import performance_matrix as pm
from benchmarks.cpu_backends import Detection
from benchmarks.master_inputs import Frame


def box_hits(detections: Sequence[Detection], boxes: Sequence) -> dict[int, int]:
    """Each box a maximum one-to-one matching covers, with the read covering it, under the historical 0.25 IoU gate.

    Detections are matched in a fixed order, so the same reads always cover the same boxes.
    """
    order = sorted(range(len(detections)), key=lambda j: detections[j][1].ravel().tolist())
    edges = []
    for quad in (detections[j][1] for j in order):
        lo, hi = quad.min(axis=0), quad.max(axis=0)
        candidates = []
        for j, (x, y, w, h) in enumerate(boxes):
            area = float(np.maximum(0, np.minimum(hi, [x + w, y + h]) - np.maximum(lo, [x, y])).prod())
            union = (hi - lo).prod() + w * h - area
            if union > 0 and area / union >= 0.25:
                candidates.append(j)
        edges.append(candidates)
    matched = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in matched or augment(matched[j], seen):
                    matched[j] = i
                    return True
        return False

    for i in range(len(edges)):
        augment(i, set())
    return {box: order[i] for box, i in sorted(matched.items())}


def gated_corners(frame: Frame, detections: Sequence[Detection]) -> dict:
    """The historical VK/BD/HQ gates and ArUco3-CUDA pixel-coordinate agreement."""
    return _gated(frame, detections)[0]


def _gated(frame: Frame, detections: Sequence[Detection]) -> tuple[dict, list[int]]:
    """``gated_corners`` and, in label order, the read each matched label took."""
    used = set()
    taken = []
    errors = []
    truth = frame.truth
    if frame.policy == "bd":
        truth = [{"id": i, "corners": q} for i, q in truth]
    side_results = []
    for tag in truth:
        target = np.asarray(tag["corners"], dtype=float).reshape(4, 2)
        sides = np.linalg.norm(target - np.roll(target, 1, axis=0), axis=1)
        side = float(sides.mean())
        candidates = []
        for j, (i, q) in enumerate(detections):
            if i != tag["id"] or j in used:
                continue
            if frame.policy == "bd":
                distance = np.linalg.norm(q.mean(0) - target.mean(0))
                if distance <= 0.75 * sides[[1, 2]].mean():
                    candidates.append((distance, j))
                continue
            error = (
                min(
                    float(np.linalg.norm(np.roll(order, shift, axis=0) - target, axis=1).max())
                    for order in (q, q[::-1])
                    for shift in range(4)
                )
                if frame.policy in {"vk", "hq"}
                else float(ex.corner_distances(q, target).max())
            )
            if frame.policy == "vk":
                match = error < 0.25 * tag["size_px"]
            elif frame.policy == "hq":
                match = np.linalg.norm(q.mean(0) - target.mean(0)) < 0.5 * tag["side_px"] + 2
            else:
                match = ex.overlap(q, target) >= 0.5
            if match:
                candidates.append((error, j))
        side_results.append((side, bool(candidates)))
        if candidates:
            error, j = candidates[0] if frame.policy == "hq" else min(candidates)
            used.add(j)
            taken.append(j)
            if frame.policy != "bd":
                errors.append(error)
    result = {"expected": len(truth), "matched": len(used), "by_side": side_results}
    if frame.policy == "bd":
        known = {tag["id"] for tag in truth}
        result["wrong_ids"] = sum(i not in known for i, _ in detections)
    else:
        result.update(unmatched=len(detections) - len(used), worst_corner_px=errors)
    if frame.policy == "hq":
        decoys = [np.asarray(d["corners"], np.float32) for d in (frame.source_frame or {}).get("decoys", [])]
        result["decoy_hits"] = sum(
            any(cv2.pointPolygonTest(decoy, tuple(q.mean(0)), False) >= 0 for decoy in decoys)
            for j, (_, q) in enumerate(detections)
            if j not in used
        )
    return result, taken


def score_frame(frame: Frame, detections: Sequence[Detection]) -> dict:
    policy, truth = frame.policy, frame.truth
    if policy == "observations":
        return {}
    if policy == "negative":
        return {"false_detections": len(detections), "frames_with_false": int(bool(detections))}
    if policy == "ids":
        remaining = list(truth)
        for i, _ in detections:
            if i in remaining:
                remaining.remove(i)
        matched = len(truth) - len(remaining)
        return {"expected": len(truth), "matched": matched, "unmatched": len(detections) - matched}
    if policy == "wall-ids":
        known = set(truth)
        hits = sum(i in known for i, _ in detections)
        return {"wall_id_sightings": hits, "off_wall_id_sightings": len(detections) - hits}
    if policy == "boxes":
        hits = len(box_hits(detections, truth))
        return {"boxes": len(truth), "boxes_matched": hits, "unadjudicated_detections": len(detections) - hits}
    if policy == "corners":
        score = ex.score(truth, detections)
        errors = score["corner_errors_px"]
        return {
            "expected": score["expected"],
            "matched": score["tp"],
            "unmatched": score["fp"],
            "ignored": score["ignored"],
            "within_1px": score["localized_1px"],
            "worst_corner_px": [max(errors[i : i + 4]) for i in range(0, len(errors), 4)],
        }
    if policy == "render":
        tags = [t if isinstance(t, pm.TagTruth) else pm.TagTruth(t["id"], np.asarray(t["corners"])) for t in truth]
        score = cc.score_detail(tags, detections)
        hits = score["matched"]
        return {
            "expected": len(tags),
            "matched": score["true_positive"],
            "unmatched": score["false_id"] + score["duplicate"],
            "wrong_ids": score["false_id"],
            "duplicates": score["duplicate"],
            "noncanonical_corner_order": sum(m["alignment"] != "s0" for m in hits.values()),
            "worst_corner_px": [m["worst_px"] for m in hits.values()],
            "by_side": [(tag.side_px, tag.tag_id in hits) for tag in tags],
        }
    return gated_corners(frame, detections)


# Policies whose labels are not places in the picture, so no read can be paired with one.
UNPLACED = frozenset({"observations", "negative", "ids", "wall-ids"})


def truth_pairs(frame: Frame, detections: Sequence[Detection]) -> dict[int, tuple[int, float]] | None:
    """Each label a detector found, by position in the frame's label list: (the read paired with it, worst-corner px).

    The error is NaN where the scorer measures none (boxes, and the centre-gated ``bd`` labels). Labels left
    unmatched are absent, and so are labels the scorer does not count. Returns None where the labels are not places
    in the picture. The pairing is the scorer's own, so the number of pairs always equals the matched count from
    ``score_frame``.
    """
    policy, truth = frame.policy, frame.truth
    if policy in UNPLACED:
        return None
    if policy == "boxes":
        return {k: (j, float("nan")) for k, j in box_hits(detections, truth).items()}
    if policy == "corners":
        score = ex.score(truth, detections)
        errors = score["corner_errors_px"]
        pairs = zip(score["matched_truth"], score["matched_detections"], strict=True)
        return {k: (j, max(errors[4 * n : 4 * n + 4])) for n, (k, j) in enumerate(pairs)}
    if policy == "render":
        tags = [t if isinstance(t, pm.TagTruth) else pm.TagTruth(t["id"], np.asarray(t["corners"])) for t in truth]
        # The scorer keeps one label per ID: the last.
        position = {tag.tag_id: k for k, tag in enumerate(tags)}
        matched = cc.score_detail(tags, detections)["matched"]
        return {position[i]: (hit["detection"], hit["worst_px"]) for i, hit in matched.items()}
    result, taken = _gated(frame, detections)
    found = [k for k, (_, hit) in enumerate(result["by_side"]) if hit]
    errors = [float("nan")] * len(found) if policy == "bd" else result["worst_corner_px"]
    return dict(zip(found, zip(taken, errors, strict=True), strict=True))


def label_corners(label) -> np.ndarray:
    """A corner label's four corners as a 4x2 array, from a rendered ``TagTruth`` or a stored label."""
    return np.asarray(label.corners if isinstance(label, pm.TagTruth) else label["corners"], np.float64).reshape(4, 2)


class TagGeometry(NamedTuple):
    """A read against its label as one similarity; see ``tag_geometry``."""

    scale_px: float
    scale_rel: float
    centre_x_px: float
    centre_y_px: float
    rotation_deg: float


def tag_geometry(found: np.ndarray, label: np.ndarray) -> TagGeometry:
    """A read against its label as one similarity.

    Corners pair in the cyclic or reflected order closest to the label. Scale is the mean change in the corners'
    distance from their centre: positive means the read is larger than the label, and moving every side of a square
    in by d px gives -d·√2. Relative scale is the read's mean corner radius over the label's, less one. The centre is
    the read's mean corner less the label's. Rotation is the least-squares turn of the centred corners, positive from
    +x toward +y.
    """
    found = min(
        (np.roll(found[::-1] if flip else found, shift, axis=0) for flip in (False, True) for shift in range(4)),
        key=lambda q: float(np.sum((q - label) ** 2)),
    )
    centre = label.mean(axis=0)
    offset = found.mean(axis=0) - centre
    before, after = label - centre, found - found.mean(axis=0)
    radius, reach = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    scale = float(np.mean(reach - radius))
    relative = float(reach.mean() / radius.mean() - 1)
    turn = np.arctan2(np.sum(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]), np.sum(before * after))
    return TagGeometry(scale, relative, float(offset[0]), float(offset[1]), float(np.degrees(turn)))


def unmatched_ids(frame: Frame, detections: Sequence[Detection]) -> list[int]:
    """IDs of the reads that match no label on a ``corners`` frame."""
    return [detections[j][0] for j in ex.score(frame.truth, detections)["unmatched_detections"]]


def evaluated_labels(frame: Frame) -> list[int] | None:
    """Positions in the frame's label list that count toward recall, or None where ``truth_pairs`` gives None."""
    if frame.policy in UNPLACED:
        return None
    if frame.policy == "corners":
        return [k for k, tag in enumerate(frame.truth) if tag["eval_complete"]]
    return list(range(len(frame.truth)))


def consensus_scores(outputs: dict[str, list[Detection]]) -> dict[str, dict]:
    """Leave the measured detector engine out and require three independent peer engines."""
    from collections import Counter, defaultdict

    def engine(name: str) -> str:
        prefix = name.split("-", 1)[0]
        return "apriltag" if prefix in {"apriltag3", "wpilib"} else prefix

    ids_by_engine = defaultdict(set)
    for name, found in outputs.items():
        ids_by_engine[engine(name)].update(i for i, _ in found)
    result = {}
    for name, found in outputs.items():
        peers = [ids for key, ids in ids_by_engine.items() if key != engine(name)]
        if len(peers) < 3:
            continue
        counts = Counter(i for ids in peers for i in ids)
        agreed = {i for i, count in counts.items() if count >= 3}
        actual = {i for i, _ in found}
        result[name] = {
            "consensus_expected_ids": len(agreed),
            "consensus_observed_ids": len(actual & agreed),
            "ids_outside_consensus": len(actual - agreed),
        }
    return result
