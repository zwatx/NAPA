"""Unified comprehensive benchmark suite and regression gate for NAPA.

Orchestrates every accuracy, torture, false-read, metric-pose, photometric-bias, thread-determinism, and
optional remote-host timing check into one repeatable directory layout (``report.json`` + ``report.md``),
and diffs any two runs with ``compare``.

Examples:
    python -m benchmarks.suite run --base v0.6.2 --candidate . --profile quick --output work/suite/quick
    python -m benchmarks.suite run --base v0.6.2 --candidate . --profile standard --workers 8 --output work/suite/std
    python -m benchmarks.suite run --base v0.6.2 --candidate . --profile full \\
        --remote bench-x86,bench-arm --remote-config work/remote-hosts.json --output work/suite/full
    python -m benchmarks.suite compare work/suite/baseline work/suite/after-fix
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks import board_consistency as bc
from benchmarks import false_reads as fr
from benchmarks import master_ab, master_pose
from benchmarks import master_inputs as mi
from benchmarks import master_scoring as ms
from benchmarks import performance_matrix as pm
from napa_vision.tags import family_layout

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
SCHEMA_VERSION = 1

ALL_STAGES = ("ab", "false-reads", "pose", "bias", "threads", "remote-timing")

PROFILES = {
    "quick": {
        "datasets": [
            "torture",
            "synthetic",
            "phototone",
            "basler",
            "public",
            "strix-frc-600",
            "photonvision-frc",
            "youtube-frc",
            "locus",
        ],
        "exclude": [],
        "include_holdouts": False,
        "generated_cases": 6,
        "settings": ["default", "min16", "min8"],
        "false_read_frames": 25,
        "false_read_families": ["tag36h11", "tag16h5"],
        "pose_limit": 120,
        "pose_noise_reps": 1,
        "thread_frames": 80,
    },
    "standard": {
        "datasets": ["all"],
        "exclude": ["hq-test", "strix-frc"],
        "include_holdouts": False,
        "generated_cases": 10,
        "settings": ["default", "min16", "min8"],
        "false_read_frames": 80,
        "false_read_families": ["tag36h11", "tag25h9", "tag16h5"],
        "pose_limit": None,
        "pose_noise_reps": 2,
        "thread_frames": 120,
    },
    "full": {
        "datasets": ["all"],
        "exclude": ["hq-test"],
        "include_holdouts": True,
        "generated_cases": 15,
        "settings": ["default", "min16", "min8", "min32"],
        "false_read_frames": 200,
        "false_read_families": ["tag36h11", "tag25h9", "tag16h5"],
        "pose_limit": None,
        "pose_noise_reps": 3,
        "thread_frames": 160,
    },
}


def _summarize_ab(ab_dir: Path, settings: list[str]) -> dict:
    """Aggregate master_ab outputs by dataset group and rank worst panels & regressions."""
    summary = json.loads((ab_dir / "summary.json").read_text())
    scorecard = json.loads((ab_dir / "scorecard.json").read_text())

    # Group rollups per setting
    groups: dict[str, dict[str, dict]] = {}
    worst_panels: list[dict] = []

    for setting in settings:
        suffix = "" if setting == "default" else f"-{setting}"
        cand_key = f"candidate{suffix}"
        base_key = f"base{suffix}"
        sc_datasets = scorecard["settings"][setting]["datasets"]

        by_group: dict[str, dict] = {}
        for ds_name, ds_entry in summary["datasets"].items():
            if ds_entry.get("status") != "complete":
                continue
            grp = ds_entry["group"]
            policy = ds_entry["score_policy"]
            g = by_group.setdefault(
                grp,
                {
                    "datasets": 0,
                    "frames": 0,
                    "base_matched": 0,
                    "cand_matched": 0,
                    "expected": 0,
                    "base_wrong": 0,
                    "cand_wrong": 0,
                    "base_unmatched": 0,
                    "cand_unmatched": 0,
                    "lost": 0,
                    "gained": 0,
                    "worse_corners": 0,
                    "better_corners": 0,
                    "cand_corner_medians": [],
                    "base_corner_medians": [],
                },
            )
            g["datasets"] += 1
            g["frames"] += ds_entry.get("frames", 0)
            sc = sc_datasets.get(ds_name, {})
            if sc.get("status") == "compared":
                g["lost"] += sc.get("lost", 0)
                g["gained"] += sc.get("gained", 0)
                g["worse_corners"] += sc.get("worse_corners", 0)
                g["better_corners"] += sc.get("better_corners", 0)

            for panel in ds_entry.get("panels", []):
                # Overall dataset rollup rows have family=None, panel=None, resolution=None
                if panel["panel"] is None and panel["family"] is None:
                    bname = panel["backend"]
                    if bname == cand_key:
                        g["cand_matched"] += panel.get("matched", panel.get("reference_matched", 0))
                        g["expected"] += panel.get("expected", panel.get("reference_expected", 0))
                        g["cand_unmatched"] += panel.get("unmatched", panel.get("reference_unmatched", 0))
                        g["cand_wrong"] += sum(panel.get(k, 0) for k in master_ab.WRONG)
                        wc = panel.get("worst_corner") or panel.get("reference_corner_delta")
                        med = wc.get("median_px", wc.get("p50", wc.get("median"))) if wc else None
                        if med is not None:
                            g["cand_corner_medians"].append(med)
                    elif bname == base_key:
                        g["base_matched"] += panel.get("matched", panel.get("reference_matched", 0))
                        g["base_unmatched"] += panel.get("unmatched", panel.get("reference_unmatched", 0))
                        g["base_wrong"] += sum(panel.get(k, 0) for k in master_ab.WRONG)
                        wc = panel.get("worst_corner") or panel.get("reference_corner_delta")
                        med = wc.get("median_px", wc.get("p50", wc.get("median"))) if wc else None
                        if med is not None:
                            g["base_corner_medians"].append(med)
                elif panel["backend"] == cand_key and panel["panel"] is not None:
                    exp = panel.get("expected", 0)
                    matched = panel.get("matched", 0)
                    wc = panel.get("worst_corner")
                    wrong = sum(panel.get(k, 0) for k in master_ab.WRONG)
                    if policy in {"render", "corners", "vk", "hq", "bd", "aruco-corners", "boxes"} and exp >= 3:
                        recall = matched / exp
                        worst_panels.append(
                            {
                                "setting": setting,
                                "dataset": ds_name,
                                "group": grp,
                                "policy": policy,
                                "family": panel["family"],
                                "panel": panel["panel"],
                                "resolution": panel["resolution"],
                                "expected": exp,
                                "matched": matched,
                                "recall": round(recall, 4),
                                "wrong": wrong,
                                "corner_p50": round(wc.get("median_px", wc.get("p50", wc.get("median"))), 4)
                                if wc and any(wc.get(k) is not None for k in ("median_px", "p50", "median"))
                                else None,
                                "corner_p95": round(wc.get("p95_px", wc.get("p95")), 4)
                                if wc and any(wc.get(k) is not None for k in ("p95_px", "p95"))
                                else None,
                            }
                        )
                    elif policy == "negative" and wrong > 0:
                        worst_panels.append(
                            {
                                "setting": setting,
                                "dataset": ds_name,
                                "group": grp,
                                "policy": policy,
                                "family": panel["family"],
                                "panel": panel["panel"],
                                "resolution": panel["resolution"],
                                "expected": 0,
                                "matched": 0,
                                "recall": None,
                                "wrong": wrong,
                                "corner_p50": None,
                                "corner_p95": None,
                            }
                        )

        for _grp, g in by_group.items():
            exp = g["expected"]
            g["base_recall"] = round(g["base_matched"] / exp, 5) if exp else None
            g["cand_recall"] = round(g["cand_matched"] / exp, 5) if exp else None
            g["base_corner_med_avg"] = (
                round(float(np.mean(g["base_corner_medians"])), 4) if g["base_corner_medians"] else None
            )
            g["cand_corner_med_avg"] = (
                round(float(np.mean(g["cand_corner_medians"])), 4) if g["cand_corner_medians"] else None
            )
            del g["base_corner_medians"]
            del g["cand_corner_medians"]
        groups[setting] = by_group

    # Rank worst panels for default setting (or first available)
    focus_setting = "default" if "default" in settings else settings[0]
    focus = [p for p in worst_panels if p["setting"] == focus_setting]
    lowest_recall = sorted(
        [p for p in focus if p["recall"] is not None and p["recall"] < 0.995],
        key=lambda p: (p["recall"], -p["expected"]),
    )[:25]
    highest_corner = sorted(
        [p for p in focus if p["corner_p95"] is not None and p["corner_p95"] > 0.25],
        key=lambda p: -p["corner_p95"],
    )[:20]
    negative_hits = sorted(
        [p for p in worst_panels if p["policy"] == "negative" and p["wrong"] > 0], key=lambda p: -p["wrong"]
    )

    # Count witnesses by reason
    witness_counts: dict[str, int] = defaultdict(int)
    sample_witnesses: list[dict] = []
    wpath = ab_dir / "witnesses.jsonl"
    if wpath.is_file():
        with wpath.open() as stream:
            for line in stream:
                w = json.loads(line)
                key = f"{w.get('setting')}:{w.get('kind', w.get('reason', 'diff'))}"
                witness_counts[key] += 1
                if len(sample_witnesses) < 30:
                    sample_witnesses.append(w)

    verdicts = {s: scorecard["settings"][s]["verdict"] for s in settings}
    reasons = {s: scorecard["settings"][s]["reasons"] for s in settings}
    overall = "FAIL" if "FAIL" in verdicts.values() else "REVIEW" if "REVIEW" in verdicts.values() else "PASS"
    return {
        "verdict": overall,
        "verdicts": verdicts,
        "reasons": reasons,
        "builds": scorecard.get("builds", {}),
        "datasets_complete": sum(1 for d in summary["datasets"].values() if d.get("status") == "complete"),
        "datasets_total": len(summary["datasets"]),
        "total_frames": sum(d.get("frames", 0) for d in summary["datasets"].values() if d.get("status") == "complete"),
        "groups": groups,
        "lowest_recall_panels": lowest_recall,
        "highest_corner_panels": highest_corner,
        "negative_hits": negative_hits,
        "witness_counts": dict(sorted(witness_counts.items())),
        "sample_witnesses": sample_witnesses,
    }


def _run_ab_stage(args: argparse.Namespace, profile: dict, out_dir: Path) -> dict:
    ab_dir = out_dir / "ab"
    datasets = list(args.datasets) if args.datasets else list(profile["datasets"])
    exclude = list(profile["exclude"]) if not args.datasets else []
    settings = list(args.settings) if args.settings else list(profile["settings"])
    ab_args = argparse.Namespace(
        work_root=args.work_root,
        datasets=datasets,
        exclude=exclude,
        images=[],
        corpus=[],
        include_holdouts=args.include_holdouts or profile["include_holdouts"],
        output=ab_dir,
        threads=1,
        workers=args.workers,
        seed=args.seed,
        repetitions=1,
        warmup=0,
        generated_cases=args.generated_cases or profile["generated_cases"],
        limit=args.limit,
        strict=False,
        base=args.base,
        candidate=args.candidate,
        settings=settings,
        corner_tolerance=0.5,
        shift_tolerance=0.02,
        allow_lost=0,
        allow_worse=0,
        max_slowdown=None,
    )
    master_ab.main(ab_args)
    return _summarize_ab(ab_dir, settings)


def _expected_false_read_labels(profile: dict) -> list[str]:
    labels: list[str] = []
    for fam in profile["false_read_families"]:
        layout = family_layout(fam)
        for kind, flips in (("random", None), ("near", 3), ("near", 4), ("other-family", None), ("clutter", None)):
            if kind == "near" and flips >= layout.min_distance:
                continue
            labels.append(f"{fam}-{kind}" + (f"-k{flips}" if flips is not None else ""))
    return labels


def _summarize_false_reads(cases: list[dict]) -> dict:
    # Check false-read gate: zero unexpected reads on tag36h11 random/other-family/clutter/near-k4.
    hard_fp = [
        c
        for c in cases
        if c["family"] == "tag36h11" and c["kind"] in {"random", "other-family", "clutter"} and c["total_reads"] > 0
    ]
    near_hits = [c for c in cases if c["kind"] == "near" and c["total_reads"] > 0]
    verdict = "FAIL" if hard_fp else "REVIEW" if near_hits else "PASS"
    return {
        "verdict": verdict,
        "cases": [{k: v for k, v in c.items() if k != "witnesses"} for c in cases],
        "hard_fp_labels": [c["label"] for c in hard_fp],
        "near_hit_labels": [f"{c['label']} ({c['total_reads']})" for c in near_hits],
    }


def _summarize_pose(summary: dict) -> dict:
    napa_res = summary["results"].get("napa", {})
    flips = napa_res.get("flips_over_90_deg", 0)
    return {
        "verdict": "REVIEW" if flips > 5 else "PASS",
        "scenes": summary["scenes"],
        "results": summary["results"],
    }


def _run_false_reads_stage(args: argparse.Namespace, profile: dict, out_dir: Path, cand_build: master_ab.Build) -> dict:
    fr_dir = out_dir / "false-reads"
    fr_dir.mkdir(parents=True, exist_ok=True)
    n_frames = profile["false_read_frames"]
    if args.limit is not None:
        n_frames = min(n_frames, args.limit)
    fams = profile["false_read_families"]
    cases = []
    for fam in fams:
        layout = family_layout(fam)
        others = [family_layout(other) for other in fr.CLASSIC if other != fam]
        for kind, flips in (("random", None), ("near", 3), ("near", 4), ("other-family", None), ("clutter", None)):
            if kind == "near" and flips >= layout.min_distance:
                continue
            label = f"{fam}-{kind}" + (f"-k{flips}" if flips is not None else "")
            print(f"[false-reads] {label} ({n_frames} frames)...", flush=True)
            detector = cand_build.detector(family=fam, max_detections=1024)
            try:
                frames_it = (
                    fr.frame(layout, kind, i, args.seed, flips=flips or 0, others=others) for i in range(n_frames)
                )
                began = time.perf_counter()
                res = fr.run(detector, frames_it, 0)
                elapsed = time.perf_counter() - began
            finally:
                detector.close()
            # Count total unexpected detections: for random/other-family/clutter/near-k>=3, any read is notable.
            total_reads = sum(res.get("counts", {}).values())
            candidates = res.get("candidates", 0)
            rate = total_reads / candidates if candidates else None
            entry = {
                "label": label,
                "family": fam,
                "kind": kind,
                "flips": flips,
                "frames": res.get("frames", 0),
                "candidates": candidates,
                "total_reads": total_reads,
                "reads_per_candidate": rate,
                "counts": res.get("counts", {}),
                "seconds": round(elapsed, 2),
                "witnesses": res.get("witnesses", [])[:10],
            }
            (fr_dir / f"{label}.json").write_text(json.dumps(entry, indent=2) + "\n")
            cases.append(entry)

    return _summarize_false_reads(cases)


def _run_pose_stage(args: argparse.Namespace, profile: dict, out_dir: Path, cand_build: master_ab.Build) -> dict:
    protocol = args.work_root / master_pose.PROTOCOL
    if not protocol.is_file():
        return {"verdict": "SKIPPED", "reason": f"missing {protocol}"}
    pose_dir = out_dir / "pose"
    if pose_dir.exists():
        shutil.rmtree(pose_dir)
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.master_pose",
        "--protocol",
        str(protocol),
        "--output",
        str(pose_dir),
        "--backends",
        "napa,napa-min16",
        "--noise-repetitions",
        str(profile["pose_noise_reps"]),
    ]
    limit = args.limit or profile["pose_limit"]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    env = dict(os.environ)
    if cand_build.library is not None:
        env["NAPA_CORE_LIBRARY"] = str(cand_build.library)
    cand_src = cand_build.checkout / "src"
    if cand_src.is_dir():
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{cand_src}{os.pathsep}{existing_pp}" if existing_pp else str(cand_src)
    print(f"[pose] running master_pose (limit={limit or 'all 576'})...", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"verdict": "FAIL", "reason": proc.stderr.strip() or proc.stdout.strip()}
    summary = json.loads((pose_dir / "summary.json").read_text())
    return _summarize_pose(summary)


def _run_bias_stage(ab_dir: Path) -> dict:
    """Compute per-tone-curve radial corner bias from phototone rows and board-consistency scale bias from locus."""
    out: dict[str, object] = {}

    # 1. Phototone per-tone radial scale bias
    photo_path = ab_dir / "phototone.jsonl.gz"
    if photo_path.is_file():
        by_tone: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
            lambda: defaultdict(lambda: {"scale": [], "worst": []})
        )
        with gzip.open(photo_path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                tone = row["panel"].split("/", 1)[0]
                truth = row.get("truth") or []
                for role in ("base", "candidate"):
                    if role not in row["backends"] or "error" in row["backends"][role]:
                        continue
                    dets = [(int(i), np.asarray(q, float)) for i, q in row["backends"][role]["detections"]]
                    frame = mi.Frame(
                        row["frame"], row["panel"], row["family"], np.empty((0, 0)), row["score_policy"], truth
                    )
                    pairs = ms.truth_pairs(frame, dets) or {}
                    for idx, (det_idx, worst) in pairs.items():
                        gt = np.asarray(truth[idx]["corners"], float)
                        det_q = dets[det_idx][1]
                        geom = ms.tag_geometry(det_q, gt)
                        by_tone[tone][role]["scale"].append(geom.scale_px)
                        by_tone[tone][role]["worst"].append(float(worst))
        photo_summary = {}
        for tone, roles in sorted(by_tone.items()):
            photo_summary[tone] = {}
            for role, vals in roles.items():
                sc = vals["scale"]
                wc = vals["worst"]
                photo_summary[tone][role] = {
                    "n": len(sc),
                    "scale_mean_px": round(float(np.mean(sc)), 4) if sc else None,
                    "scale_median_px": round(float(np.median(sc)), 4) if sc else None,
                    "worst_p50_px": round(float(np.median(wc)), 4) if wc else None,
                    "worst_p95_px": round(float(np.percentile(wc, 95)), 4) if wc else None,
                }
        out["phototone"] = photo_summary

    # 2. Label-free planar board consistency on Locus aprilgrid_golden frames
    locus_path = ab_dir / "locus.jsonl.gz"
    if locus_path.is_file():
        rows = []
        with gzip.open(locus_path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if "aprilgrid_golden" in row.get("panel", ""):
                    rows.append(row)
        if rows:
            # Build layout from the frame with the most complete truth tags.
            best_frame = max(rows, key=lambda r: len(r.get("truth") or []))
            layout = {
                int(k): np.asarray(v, np.float64) for k, v in bc.layout_from(best_frame.get("truth") or []).items()
            }
            board_summary = {}
            for role in ("base", "candidate"):
                scales = []
                for row in rows:
                    b = row["backends"].get(role)
                    if not b or "error" in b:
                        continue
                    fit = bc.board_fit(layout, b.get("detections", []))
                    if fit:
                        scales.extend(t.scale_px for t in fit.values())
                if scales:
                    board_summary[role] = {
                        "n_reads": len(scales),
                        "scale_mean_px": round(float(np.mean(scales)), 4),
                        "scale_sd_px": round(float(np.std(scales)), 4),
                    }
            if board_summary:
                out["locus_board_consistency"] = board_summary
    if not out:
        return {"verdict": "SKIPPED", "reason": "no phototone or locus rows in ab/"}
    out["verdict"] = "INFO"
    return out


def _run_threads_stage(args: argparse.Namespace, profile: dict, cand_build: master_ab.Build) -> dict:
    """Verify exact detection determinism across threads=1, 2, 4 and report local scaling."""
    limit = min(args.limit or profile["thread_frames"], profile["thread_frames"])
    # Gather a deterministic multi-resolution mix of frames.
    frames: list[tuple[str, np.ndarray]] = []
    sources = ["torture-geometry", "torture-optical", "strix-frc-600", "basler-test", "locus"]
    per_src = max(4, limit // len(sources))
    for name in sources:
        src = mi.CATALOG[name]
        if mi.input_status(src, args.work_root):
            continue
        taken = 0
        for f in mi.frames_for(src, args.work_root, args.seed, max(4, per_src // 6)):
            if f.family != "tag36h11":
                continue
            frames.append((f"{name}:{f.key}", np.ascontiguousarray(f.image)))
            taken += 1
            if taken >= per_src:
                break
    if not frames:
        return {"verdict": "SKIPPED", "reason": "no frames available"}

    print(f"[threads] checking determinism & scaling across {len(frames)} frames (threads 1, 2, 4)...", flush=True)
    results_by_t: dict[int, list[list[tuple[int, np.ndarray]]]] = {}
    times_by_t: dict[int, list[float]] = {}
    for threads in (1, 2, 4):
        det = cand_build.detector(family="tag36h11", min_tag_px=16, max_detections=1024, threads=threads)
        outs = []
        ts = []
        try:
            # Warmup
            for _, img in frames[: min(5, len(frames))]:
                det.detect(img)
            for _, img in frames:
                t0 = time.perf_counter()
                found = det.detect(img)
                ts.append((time.perf_counter() - t0) * 1000.0)
                outs.append(
                    sorted(
                        [(t.tag_id, np.asarray(t.corners, dtype=np.float64)) for t in found],
                        key=lambda x: (x[0], round(float(x[1][0, 0]), 2), round(float(x[1][0, 1]), 2)),
                    )
                )
        finally:
            det.close()
        results_by_t[threads] = outs
        times_by_t[threads] = ts

    mismatches = []
    max_corner_delta = 0.0
    ref = results_by_t[1]
    for threads in (2, 4):
        cur = results_by_t[threads]
        for (fkey, _), a, b in zip(frames, ref, cur, strict=True):
            ids_a = [x[0] for x in a]
            ids_b = [x[0] for x in b]
            if ids_a != ids_b:
                mismatches.append({"threads": threads, "frame": fkey, "t1_ids": ids_a, "tn_ids": ids_b})
                continue
            for (_, qa), (_, qb) in zip(a, b, strict=True):
                delta = float(np.linalg.norm(qa - qb, axis=1).max())
                max_corner_delta = max(max_corner_delta, delta)
                if delta > 1e-4:
                    mismatches.append({"threads": threads, "frame": fkey, "corner_delta_px": round(delta, 6)})

    stats = {
        str(t): {
            "mean_ms": round(float(np.mean(ts)), 3),
            "median_ms": round(float(np.median(ts)), 3),
            "p95_ms": round(float(np.percentile(ts, 95)), 3),
        }
        for t, ts in times_by_t.items()
    }
    speedup_4 = round(float(np.mean(times_by_t[1]) / max(float(np.mean(times_by_t[4])), 1e-9)), 3)
    return {
        "verdict": "FAIL" if mismatches else "PASS",
        "frames": len(frames),
        "mismatches_count": len(mismatches),
        "mismatches": mismatches[:10],
        "max_corner_delta_px": round(max_corner_delta, 7),
        "timing": stats,
        "speedup_4t": speedup_4,
    }


def _pack_source_tarball(spec: str, dest: Path) -> None:
    """Export src/napa_vision from a git commit or working checkout into a gzipped tarball."""
    commit = master_ab.revision(spec)
    if commit is None:
        checkout = Path(spec).resolve()
        with tarfile.open(dest, "w:gz") as tar:
            tar.add(checkout / "src/napa_vision", arcname="src/napa_vision")
    else:
        raw = master_ab._output(["git", "-C", str(ROOT), "archive", "--format=tar.gz", commit, "src/napa_vision"])
        dest.write_bytes(raw)


_REMOTE_TIMING_SCRIPT = r"""
import ctypes, json, os, statistics, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np

work = Path(sys.argv[1])
host_tag = sys.argv[2]
frames_root = Path(sys.argv[3]).expanduser()
t1_cores = {int(c) for c in sys.argv[4].split(",") if c.strip()}
t4_cores = {int(c) for c in sys.argv[5].split(",") if c.strip()}
mode = sys.argv[6]  # "idle" or "memhog"

# Build base.so and candidate.so with identical flags
cflags = ["-O3", "-std=c99", "-ffp-contract=off", "-fvisibility=hidden", "-fno-wrapv", "-pthread", "-shared", "-fPIC"]
for role in ("base", "candidate"):
    src = work / role / "src/napa_vision/_native/napa_core.c"
    so = work / f"{role}.so"
    subprocess.run(["cc", *cflags, str(src), "-lm", "-o", str(so)], check=True)

import hashlib, importlib.util
def load_det(role):
    pkg = work / role / "src/napa_vision"
    so = (work / f"{role}.so").resolve()
    alias = f"_rem_{role}"
    spec = importlib.util.spec_from_file_location(alias, pkg / "__init__.py", submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    os.environ["NAPA_CORE_LIBRARY"] = str(so)
    spec.loader.exec_module(mod)
    w = importlib.import_module(f"{alias}.napa_detector")
    loaded = Path(w._library()._name).resolve()
    if loaded != so:
        raise RuntimeError(f"{role} loaded {loaded}, expected {so}")
    return w.NapaDetector, mod.__version__, hashlib.sha256(so.read_bytes()).hexdigest()[:12]

det_base, ver_base, sha_base = load_det("base")
det_cand, ver_cand, sha_cand = load_det("candidate")

# Load frames from the configured remote timing directory (timing_frames.txt + timing_img/).
img_dir = frames_root / "timing_img"
names = (frames_root / "timing_frames.txt").read_text().splitlines()
frames_1080 = []
frames_all = []
for n in names:
    p = img_dir / n
    if not p.is_file():
        continue
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        continue
    im = np.ascontiguousarray(im)
    frames_all.append(im)
    if im.shape == (1080, 1920):
        frames_1080.append(im)

def time_pair(frames, min_px, threads, reps=3):
    import inspect
    kw_b = {"family": "tag36h11", "min_tag_px": min_px, "max_detections": 1024}
    kw_c = dict(kw_b)
    if "threads" in inspect.signature(det_base).parameters:
        kw_b["threads"] = threads
    if "threads" in inspect.signature(det_cand).parameters:
        kw_c["threads"] = threads
    db = det_base(**kw_b)
    dc = det_cand(**kw_c)
    tb, tc = [], []
    try:
        for im in frames[:min(10, len(frames))]:
            db.detect(im); dc.detect(im)
        for idx, im in enumerate(frames):
            rb, rc = [], []
            for r in range(reps):
                if (idx + r) % 2 == 0:
                    t0 = time.perf_counter_ns(); db.detect(im); rb.append((time.perf_counter_ns() - t0) / 1e6)
                    t0 = time.perf_counter_ns(); dc.detect(im); rc.append((time.perf_counter_ns() - t0) / 1e6)
                else:
                    t0 = time.perf_counter_ns(); dc.detect(im); rc.append((time.perf_counter_ns() - t0) / 1e6)
                    t0 = time.perf_counter_ns(); db.detect(im); rb.append((time.perf_counter_ns() - t0) / 1e6)
            tb.append(statistics.median(rb))
            tc.append(statistics.median(rc))
    finally:
        db.close(); dc.close()
    def stats(xs):
        a = np.asarray(xs)
        return {
            "n": len(xs),
            "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
        }
    sb, sc = stats(tb), stats(tc)
    delta_mean = round((sc["mean_ms"] - sb["mean_ms"]) / max(sb["mean_ms"], 1e-9) * 100.0, 2)
    delta_p95 = round((sc["p95_ms"] - sb["p95_ms"]) / max(sb["p95_ms"], 1e-9) * 100.0, 2)
    return {"base": sb, "candidate": sc, "delta_mean_pct": delta_mean, "delta_p95_pct": delta_p95}

out = {
    "host": host_tag,
    "mode": mode,
    "base_version": ver_base,
    "candidate_version": ver_cand,
    "base_sha256": sha_base,
    "candidate_sha256": sha_cand,
    "frames_all": len(frames_all),
    "frames_1080p": len(frames_1080),
    "benchmarks": {},
}
# Pin 1-thread benchmarks to the configured single core; allow 4-thread benchmarks to span configured cores.
for label, frs, min_px, th in [
    ("strix-all-default-t1", frames_all, 22, 1),
    ("strix-all-min16-t1", frames_all, 16, 1),
    ("strix-1080p-min16-t1", frames_1080, 16, 1),
    ("strix-all-min16-t4", frames_all, 16, 4),
]:
    if mode == "memhog" and th > 1:
        continue
    if hasattr(os, "sched_setaffinity"):
        cores = t1_cores if th == 1 else t4_cores
        if cores:
            os.sched_setaffinity(0, cores)
    if frs:
        out["benchmarks"][label] = time_pair(frs, min_px, th, reps=3)
print(json.dumps(out))
"""


def _parse_remote_hosts(raw_specs: str, config_path: Path | None, default_jump: str | None) -> list[dict]:
    """Resolve --remote host specs from an optional local JSON config or inline HOST[:python[:frames_dir]] entries."""
    cfg: dict[str, dict] = {}
    if config_path is not None:
        cfg = json.loads(config_path.read_text())
    resolved: list[dict] = []
    for item in (h.strip() for h in raw_specs.split(",") if h.strip()):
        if item in cfg:
            entry = dict(cfg[item])
            entry.setdefault("label", item)
            entry.setdefault("ssh_target", item)
            entry.setdefault("python", "python3")
            entry.setdefault("frames_dir", "~/strix-bench")
            entry.setdefault("t1_cores", [0])
            entry.setdefault("t4_cores", [0, 1, 2, 3])
            if default_jump and not entry.get("jump_host"):
                entry["jump_host"] = default_jump
            resolved.append(entry)
        else:
            parts = item.split(":")
            ssh_target = parts[0]
            python_bin = parts[1] if len(parts) > 1 and parts[1] else "python3"
            frames_dir = parts[2] if len(parts) > 2 and parts[2] else "~/strix-bench"
            resolved.append(
                {
                    "label": ssh_target,
                    "ssh_target": ssh_target,
                    "jump_host": default_jump,
                    "python": python_bin,
                    "frames_dir": frames_dir,
                    "t1_cores": [0],
                    "t4_cores": [0, 1, 2, 3],
                }
            )
    return resolved


def _run_remote_timing_stage(args: argparse.Namespace, out_dir: Path) -> dict:
    if not (args.remote or "").strip():
        return {"verdict": "SKIPPED", "reason": "no --remote hosts requested"}
    hosts = _parse_remote_hosts(args.remote, args.remote_config, args.remote_jump)
    results = {}
    with tempfile.TemporaryDirectory(prefix="napa-rem-") as tmp:
        tmp_path = Path(tmp)
        base_tar = tmp_path / "base.tar.gz"
        cand_tar = tmp_path / "candidate.tar.gz"
        script_path = tmp_path / "remote_bench.py"
        _pack_source_tarball(args.base, base_tar)
        _pack_source_tarball(args.candidate, cand_tar)
        script_path.write_text(_REMOTE_TIMING_SCRIPT)

        ssh_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=yes"]
        for spec in hosts:
            label = spec["label"]
            ssh_target = spec["ssh_target"]
            jump_host = spec.get("jump_host")
            t1_csv = ",".join(str(c) for c in spec.get("t1_cores", [0]))
            t4_csv = ",".join(str(c) for c in spec.get("t4_cores", [0, 1, 2, 3]))
            py_bin = spec["python"]
            frames_dir = spec["frames_dir"]
            print(f"[remote-timing] deploying and timing on {label}...", flush=True)
            try:
                rdir = "/tmp/napa-suite-timing"
                host_opts = list(ssh_opts)
                if jump_host:
                    host_opts.extend(["-J", jump_host])
                subprocess.run(
                    ["ssh", *host_opts, ssh_target, f"rm -rf {rdir} && mkdir -p {rdir}/base {rdir}/candidate"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                subprocess.run(
                    ["scp", *host_opts, str(base_tar), str(cand_tar), str(script_path), f"{ssh_target}:{rdir}/"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                remote_cmd = (
                    f"tar -xzf {rdir}/base.tar.gz -C {rdir}/base && "
                    f"tar -xzf {rdir}/candidate.tar.gz -C {rdir}/candidate && "
                    f"OPENBLAS_NUM_THREADS=1 {py_bin} {rdir}/remote_bench.py "
                    f"{shlex.quote(rdir)} {shlex.quote(label)} {shlex.quote(frames_dir)} "
                    f"{shlex.quote(t1_csv)} {shlex.quote(t4_csv)} idle"
                )
                proc = subprocess.run(
                    ["ssh", *host_opts, ssh_target, remote_cmd],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                results[label] = json.loads(proc.stdout.strip().splitlines()[-1])
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or exc.stdout or "").strip()
                results[label] = {"error": f"{exc}" + (f": {detail}" if detail else "")}
            except Exception as exc:
                results[label] = {"error": str(exc)}
    (out_dir / "remote_timing.json").write_text(json.dumps(results, indent=2) + "\n")
    has_err = any("error" in v for v in results.values())
    slowdown = any(
        b.get("delta_mean_pct", 0) > 5.0
        for v in results.values()
        if "benchmarks" in v
        for b in v["benchmarks"].values()
    )
    verdict = "FAIL" if has_err else "REVIEW" if slowdown else "PASS"
    return {"verdict": verdict, "hosts": results}


def render_markdown(report: dict) -> str:
    """Render a standardized Markdown summary from a suite report."""
    lines = [
        f"# NAPA Comprehensive Benchmark Report (`{report['profile']}`)",
        "",
        f"- **Overall Verdict**: **{report['verdict']}**",
        f"- **Base**: `{report['base']}` | **Candidate**: `{report['candidate']}`",
        f"- **Duration**: {report['elapsed_seconds']:.1f} s | **Seed**: {report['seed']} "
        f"| **Workers**: {report['workers']}",
        "",
        "## Stage Verdicts",
        "",
        "| Stage | Verdict | Key Notes |",
        "| --- | --- | --- |",
    ]
    for stage, info in report["stages"].items():
        v = info.get("verdict", "SKIPPED")
        note = ""
        if stage == "ab" and "verdicts" in info:
            note = (
                f"{info['datasets_complete']}/{info['datasets_total']} datasets, {info['total_frames']} frames; "
                + ", ".join(f"{k}={val}" for k, val in info["verdicts"].items())
            )
        elif stage == "false-reads" and "cases" in info:
            tot = sum(c["total_reads"] for c in info["cases"])
            note = f"{len(info['cases'])} sweeps, {tot} total reads"
            if info.get("near_hit_labels"):
                note += f" (near: {', '.join(info['near_hit_labels'])})"
        elif stage == "pose" and "results" in info:
            napa = info["results"].get("napa", {})
            t = napa.get("translation_m_p50_p95") or [0, 0]
            r = napa.get("rotation_deg_p50_p95") or [0, 0]
            note = (
                f"{info['scenes']} scenes; trans p50/p95={t[0] * 1000:.1f}/{t[1] * 1000:.1f} mm, "
                f"rot={r[0]:.2f}/{r[1]:.2f} deg, flips={napa.get('flips_over_90_deg', 0)}"
            )
        elif stage == "threads" and "frames" in info:
            note = (
                f"{info['frames']} frames, mismatches={info['mismatches_count']}, "
                f"max_delta={info['max_corner_delta_px']} px, 4T speedup={info['speedup_4t']}x"
            )
        elif stage == "remote-timing" and "hosts" in info:
            parts = []
            for h, hinfo in info["hosts"].items():
                if "error" in hinfo:
                    parts.append(f"{h}: ERROR")
                else:
                    b = hinfo.get("benchmarks", {}).get("strix-1080p-min16-t1")
                    if b:
                        parts.append(
                            f"{h}: 1080p min16 p50 {b['candidate']['p50_ms']:.2f}ms ({b['delta_mean_pct']:+.1f}% mean)"
                        )
            note = "; ".join(parts)
        elif "reason" in info:
            note = info["reason"]
        lines.append(f"| `{stage}` | **{v}** | {note} |")

    ab = report["stages"].get("ab", {})
    if "groups" in ab:
        focus = "default" if "default" in ab["groups"] else next(iter(ab["groups"]))
        lines.extend(["", f"## Dataset Group Scorecard (`{focus}`)", ""])
        lines.append(
            "| Group | Datasets | Frames | Base Recall | Cand Recall | Lost | Gained "
            "| Cand Wrong | Base Corner Med | Cand Corner Med |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for grp, g in sorted(ab["groups"][focus].items()):
            br = f"{g['base_recall'] * 100:.2f}%" if g["base_recall"] is not None else "—"
            cr = f"{g['cand_recall'] * 100:.2f}%" if g["cand_recall"] is not None else "—"
            bc_m = f"{g['base_corner_med_avg']:.3f} px" if g["base_corner_med_avg"] is not None else "—"
            cc_m = f"{g['cand_corner_med_avg']:.3f} px" if g["cand_corner_med_avg"] is not None else "—"
            lines.append(
                f"| `{grp}` | {g['datasets']} | {g['frames']} | {br} | {cr} | {g['lost']} | {g['gained']} "
                f"| {g['cand_wrong']} | {bc_m} | {cc_m} |"
            )

        if ab.get("lowest_recall_panels"):
            lines.extend(["", "## Top Lowest-Recall Panels (Fix Candidates)", ""])
            lines.append("| Dataset | Panel | Family | Res | Matched/Exp | Recall | Corner p50 | Corner p95 |")
            lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: |")
            for p in ab["lowest_recall_panels"][:15]:
                c50 = f"{p['corner_p50']:.3f}" if p["corner_p50"] is not None else "—"
                c95 = f"{p['corner_p95']:.3f}" if p["corner_p95"] is not None else "—"
                lines.append(
                    f"| `{p['dataset']}` | `{p['panel']}` | {p['family']} | {p['resolution']} "
                    f"| {p['matched']}/{p['expected']} | {p['recall'] * 100:.1f}% | {c50} | {c95} |"
                )

        if ab.get("highest_corner_panels"):
            lines.extend(["", "## Top Highest Corner-Error Panels (p95)", ""])
            lines.append("| Dataset | Panel | Family | Res | Recall | Corner p50 | Corner p95 |")
            lines.append("| --- | --- | --- | --- | ---: | ---: | ---: |")
            for p in ab["highest_corner_panels"][:12]:
                lines.append(
                    f"| `{p['dataset']}` | `{p['panel']}` | {p['family']} | {p['resolution']} "
                    f"| {p['recall'] * 100:.1f}% | {p['corner_p50']:.3f} px | {p['corner_p95']:.3f} px |"
                )

        if ab.get("negative_hits"):
            lines.extend(["", "## Negative / False-Positive Hits", ""])
            for p in ab["negative_hits"][:15]:
                lines.append(f"- `{p['setting']}` `{p['dataset']}` / `{p['panel']}`: **{p['wrong']}** hits")

    bias = report["stages"].get("bias", {})
    if bias.get("phototone"):
        lines.extend(["", "## Photometric Tone-Curve Radial Scale Bias (`phototone`)", ""])
        lines.append("| Tone | Base Scale Mean | Cand Scale Mean | Base Worst p50 | Cand Worst p50 |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for tone, roles in bias["phototone"].items():
            b = roles.get("base") or {}
            c = roles.get("candidate") or {}
            bs = f"{b['scale_mean_px']:+.4f} px" if "scale_mean_px" in b else "—"
            cs = f"{c['scale_mean_px']:+.4f} px" if "scale_mean_px" in c else "—"
            bw = f"{b['worst_p50_px']:.4f} px" if "worst_p50_px" in b else "—"
            cw = f"{c['worst_p50_px']:.4f} px" if "worst_p50_px" in c else "—"
            lines.append(f"| `{tone}` | {bs} | {cs} | {bw} | {cw} |")

    rem = report["stages"].get("remote-timing", {})
    if rem.get("hosts"):
        lines.extend(["", "## Remote Pinned Timing", ""])
        lines.append("| Host | Benchmark | Base p50 | Cand p50 | Base p95 | Cand p95 | Mean Delta |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for h, hinfo in rem["hosts"].items():
            for bname, b in hinfo.get("benchmarks", {}).items():
                lines.append(
                    f"| `{h}` | `{bname}` | {b['base']['p50_ms']:.2f} ms | {b['candidate']['p50_ms']:.2f} ms "
                    f"| {b['base']['p95_ms']:.2f} ms | {b['candidate']['p95_ms']:.2f} ms "
                    f"| {b['delta_mean_pct']:+.1f}% |"
                )
    return "\n".join(lines) + "\n"


def compare_runs(path_a: Path, path_b: Path) -> str:
    """Produce a concise side-by-side comparison of two suite report.json files."""
    ra = json.loads((path_a / "report.json" if path_a.is_dir() else path_a).read_text())
    rb = json.loads((path_b / "report.json" if path_b.is_dir() else path_b).read_text())
    lines = [
        f"# Suite Comparison: `{path_a.name}` -> `{path_b.name}`",
        "",
        f"- Verdict: **{ra['verdict']}** -> **{rb['verdict']}**",
        f"- Candidate: `{ra['candidate']}` -> `{rb['candidate']}`",
        "",
        "## Stage Verdicts",
        "",
        "| Stage | Run A | Run B |",
        "| --- | --- | --- |",
    ]
    all_stages = sorted(set(ra.get("stages", {})) | set(rb.get("stages", {})))
    for st in all_stages:
        va = ra.get("stages", {}).get(st, {}).get("verdict", "—")
        vb = rb.get("stages", {}).get(st, {}).get("verdict", "—")
        lines.append(f"| `{st}` | **{va}** | **{vb}** |")
    lines.append("")
    aba, abb = ra["stages"].get("ab", {}), rb["stages"].get("ab", {})
    if "groups" in aba and "groups" in abb:
        focus = "default" if "default" in abb["groups"] else next(iter(abb["groups"]))
        lines.append(f"## Group Recall & Corner Delta (`{focus}`)")
        lines.append("")
        lines.append(
            "| Group | Run A Recall | Run B Recall | Delta | Run A Wrong | Run B Wrong | Run A Corner | Run B Corner |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        all_grps = sorted(set(aba["groups"].get(focus, {})) | set(abb["groups"].get(focus, {})))
        for grp in all_grps:
            ga = aba["groups"].get(focus, {}).get(grp, {})
            gb = abb["groups"].get(focus, {}).get(grp, {})
            ra_v, rb_v = ga.get("cand_recall"), gb.get("cand_recall")
            s_a = f"{ra_v * 100:.2f}%" if ra_v is not None else "—"
            s_b = f"{rb_v * 100:.2f}%" if rb_v is not None else "—"
            s_d = f"{(rb_v - ra_v) * 100:+.2f}%" if (ra_v is not None and rb_v is not None) else "—"
            ca, cb_v = ga.get("cand_corner_med_avg"), gb.get("cand_corner_med_avg")
            sc_a = f"{ca:.3f}" if ca is not None else "—"
            sc_b = f"{cb_v:.3f}" if cb_v is not None else "—"
            lines.append(
                f"| `{grp}` | {s_a} | {s_b} | {s_d} | {ga.get('cand_wrong', 0)} | {gb.get('cand_wrong', 0)} "
                f"| {sc_a} | {sc_b} |"
            )
    return "\n".join(lines) + "\n"


def _validate_resume_target(out_dir: Path, run_cfg_path: Path, current_cfg: dict) -> None:
    """Ensure --resume does not reuse artifacts built for a different base, candidate, or settings set."""
    if run_cfg_path.is_file():
        prev = json.loads(run_cfg_path.read_text())
        for key in ("base", "candidate", "settings"):
            if prev.get(key) != current_cfg.get(key):
                raise SystemExit(
                    f"--resume mismatch on {key}: existing run has {prev.get(key)!r}, "
                    f"requested {current_cfg.get(key)!r}"
                )
        return
    sc_path = out_dir / "ab/scorecard.json"
    if sc_path.is_file():
        sc = json.loads(sc_path.read_text())
        builds = sc.get("builds", {})
        for role in ("base", "candidate"):
            prev_spec = builds.get(role, {}).get("spec")
            if prev_spec is not None and prev_spec != current_cfg.get(role):
                raise SystemExit(
                    f"--resume mismatch on {role}: existing scorecard has {prev_spec!r}, "
                    f"requested {current_cfg.get(role)!r}"
                )
        prev_settings = sorted(sc.get("settings", {}))
        if prev_settings and prev_settings != sorted(current_cfg["settings"]):
            raise SystemExit(
                f"--resume mismatch on settings: existing scorecard has {prev_settings!r}, "
                f"requested {sorted(current_cfg['settings'])!r}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run the unified benchmark suite")
    run_p.add_argument("--base", default="v0.6.2", help="base git revision or checkout (default: v0.6.2)")
    run_p.add_argument("--candidate", default=".", help="candidate git revision or checkout (default: .)")
    run_p.add_argument("--profile", choices=tuple(PROFILES), default="standard")
    run_p.add_argument("--stages", default="ab,false-reads,pose,bias,threads", help="comma-separated stages to run")
    run_p.add_argument("--datasets", nargs="*", help="override profile dataset selectors for the ab stage")
    run_p.add_argument("--settings", type=lambda s: s.split(","), help="override profile A/B settings")
    run_p.add_argument("--generated-cases", type=pm._positive_int, help="override generated cases per scenario")
    run_p.add_argument("--limit", type=pm._positive_int, help="cap frames per dataset (smoke mode)")
    run_p.add_argument("--include-holdouts", action="store_true")
    run_p.add_argument("--workers", type=pm._positive_int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    run_p.add_argument("--seed", type=pm._nonnegative_int, default=2468)
    run_p.add_argument("--work-root", type=Path, default=WORK)
    run_p.add_argument(
        "--remote",
        default="",
        help="comma-separated remote timing host names (from --remote-config) or inline HOST[:python[:frames_dir]]",
    )
    run_p.add_argument(
        "--remote-config",
        type=Path,
        default=None,
        help="optional JSON file mapping remote host labels to ssh_target, jump_host, python, frames_dir, cores",
    )
    run_p.add_argument(
        "--remote-jump",
        default=None,
        help="optional SSH jump host (-J) applied to inline --remote hosts",
    )
    run_p.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed ab/false-reads/pose subdirectories in --output if they match current arguments",
    )
    run_p.add_argument("--output", required=True, type=Path)

    cmp_p = sub.add_parser("compare", help="compare two completed suite runs")
    cmp_p.add_argument("run_a", type=Path)
    cmp_p.add_argument("run_b", type=Path)

    args = parser.parse_args(argv)
    if args.command == "compare":
        print(compare_runs(args.run_a, args.run_b))
        return 0

    t0 = time.perf_counter()
    profile = PROFILES[args.profile]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if args.remote and "remote-timing" not in stages:
        stages.append("remote-timing")
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        parser.error(f"unknown stages: {', '.join(unknown)}")

    settings = list(args.settings) if args.settings else list(profile["settings"])
    args.output.mkdir(parents=True, exist_ok=True)
    run_cfg_path = args.output / "run_config.json"
    current_cfg = {
        "profile": args.profile,
        "base": args.base,
        "candidate": args.candidate,
        "settings": settings,
        "seed": args.seed,
        "include_holdouts": args.include_holdouts,
        "datasets": args.datasets,
        "limit": args.limit,
    }
    if args.resume:
        _validate_resume_target(args.output, run_cfg_path, current_cfg)
    run_cfg_path.write_text(json.dumps(current_cfg, indent=2) + "\n")

    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "profile": args.profile,
        "base": args.base,
        "candidate": args.candidate,
        "seed": args.seed,
        "workers": args.workers,
        "stages": {},
    }

    cand_build = None
    if "ab" in stages:
        ab_dir = args.output / "ab"
        ab_summary = ab_dir / "summary.json"
        ab_scorecard = ab_dir / "scorecard.json"
        if args.resume and ab_summary.is_file() and ab_scorecard.is_file():
            print("=== STAGE: ab (resumed from existing output) ===", flush=True)
            report["stages"]["ab"] = _summarize_ab(ab_dir, settings)
        else:
            if ab_dir.exists():
                shutil.rmtree(ab_dir)
            print(f"=== STAGE: ab ({args.profile}, workers={args.workers}) ===", flush=True)
            report["stages"]["ab"] = _run_ab_stage(args, profile, args.output)
        # Reuse the already-compiled candidate .so from ab/.
        ab_cand_so = ab_dir / "candidate.so"
        if ab_cand_so.is_file():
            cand_checkout = (
                Path(args.candidate).resolve() if master_ab.revision(args.candidate) is None else ab_dir / "candidate"
            )
            cand_build = master_ab._import_build("candidate", cand_checkout, ab_cand_so, {})

    if cand_build is None and any(s in stages for s in ("false-reads", "pose", "threads")):
        prep_dir = args.output / "build"
        prep_dir.mkdir(exist_ok=True)
        cand_build = master_ab.prepare("candidate", args.candidate, prep_dir)

    if "false-reads" in stages:
        fr_dir = args.output / "false-reads"
        expected_labels = _expected_false_read_labels(profile)
        if args.resume and fr_dir.is_dir() and all((fr_dir / f"{lbl}.json").is_file() for lbl in expected_labels):
            print("=== STAGE: false-reads (resumed from existing output) ===", flush=True)
            cases = [json.loads((fr_dir / f"{lbl}.json").read_text()) for lbl in expected_labels]
            report["stages"]["false-reads"] = _summarize_false_reads(cases)
        else:
            print("=== STAGE: false-reads ===", flush=True)
            report["stages"]["false-reads"] = _run_false_reads_stage(args, profile, args.output, cand_build)

    if "pose" in stages:
        pose_summary = args.output / "pose/summary.json"
        if args.resume and pose_summary.is_file():
            print("=== STAGE: pose (resumed from existing output) ===", flush=True)
            report["stages"]["pose"] = _summarize_pose(json.loads(pose_summary.read_text()))
        else:
            print("=== STAGE: pose ===", flush=True)
            report["stages"]["pose"] = _run_pose_stage(args, profile, args.output, cand_build)

    if "bias" in stages:
        print("=== STAGE: bias ===", flush=True)
        report["stages"]["bias"] = _run_bias_stage(args.output / "ab")

    if "threads" in stages:
        print("=== STAGE: threads ===", flush=True)
        report["stages"]["threads"] = _run_threads_stage(args, profile, cand_build)

    if "remote-timing" in stages:
        print("=== STAGE: remote-timing ===", flush=True)
        report["stages"]["remote-timing"] = _run_remote_timing_stage(args, args.output)

    verdicts = [
        v.get("verdict", "PASS") for v in report["stages"].values() if v.get("verdict") not in {"SKIPPED", "INFO"}
    ]
    report["verdict"] = "FAIL" if "FAIL" in verdicts else "REVIEW" if "REVIEW" in verdicts else "PASS"
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    md = render_markdown(report)
    (args.output / "report.md").write_text(md)
    print("\n" + md)
    print(f"Report written to {args.output / 'report.md'}")
    return int(report["verdict"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
