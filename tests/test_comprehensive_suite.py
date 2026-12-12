"""Tests for torture synthetic generators, parallel master workers, and the unified suite runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import master, suite, torture
from benchmarks import master_inputs as mi
from napa_vision import NapaDetector, families


def test_torture_generators_are_deterministic_and_valid():
    optical_a = list(torture.iter_optical(cases=1, seed=123))
    optical_b = list(torture.iter_optical(cases=1, seed=123))
    assert len(optical_a) == len(torture.OPTICAL_SCENARIOS)
    for a, b in zip(optical_a, optical_b, strict=True):
        assert a[0] == b[0] and a[1] == b[1] and a[2] == "tag36h11"
        assert np.array_equal(a[3], b[3])
        assert a[3].dtype == np.uint8 and a[3].ndim == 2

    geom = list(torture.iter_geometry(cases=1, seed=123))
    assert len(geom) == len(torture.GEOMETRY_SCENARIOS)
    for _key, _panel, fam, img, tags, _ in geom:
        assert fam == "tag36h11" and img.dtype == np.uint8 and len(tags) >= 1

    fams = list(torture.iter_families(cases=1, seed=123))
    assert len(fams) == len(families()) * len(torture.FAMILY_SCENARIOS)
    seen_fams = {row[2] for row in fams}
    assert seen_fams == set(families())

    negs = list(torture.iter_negatives(cases=1, seed=123))
    assert len(negs) == len(torture.NEGATIVE_SCENARIOS)
    for _, _, fam, img, truth, _ in negs:
        assert fam == "tag36h11" and truth is None and img.dtype == np.uint8


def test_torture_families_exact_subpixel_corners_for_all_families():
    # Every family (classic and reversed-border) must decode in canonical corner order with subpixel accuracy.
    for key, panel, fam, img, tags, _ in torture.iter_families(cases=1, seed=42):
        if panel != "oblique":
            continue
        det = NapaDetector(family=fam, min_tag_px=12)
        try:
            found = det.detect(img)
        finally:
            det.close()
        gt = tags[0]
        match = [t for t in found if t.tag_id == gt.tag_id]
        assert match, f"{fam} missed {key}"
        q = np.asarray(match[0].corners, float)
        err = float(np.linalg.norm(q - gt.corners, axis=1).max())
        assert err < 0.5, f"{fam} canonical corner error {err:.3f} px >= 0.5 px"


def test_catalog_registers_torture_and_frc_sources_and_degrades_cleanly(tmp_path: Path):
    for name in (
        "torture-optical",
        "torture-geometry",
        "torture-families",
        "torture-negatives",
        "strix-frc",
        "strix-frc-600",
        "youtube-frc",
        "photonvision-frc",
    ):
        assert name in mi.CATALOG
    # Optional FRC archives must report a skip reason rather than crashing when work/ is empty.
    for name in ("strix-frc", "strix-frc-600", "youtube-frc", "photonvision-frc"):
        reason = mi.input_status(mi.CATALOG[name], tmp_path)
        assert reason is not None and "missing" in reason


def test_parallel_master_workers_match_serial_order_and_results(tmp_path: Path):
    def _run(workers: int, out_dir: Path) -> dict:
        ns = argparse.Namespace(
            datasets=["torture-geometry", "torture-negatives", "families"],
            exclude=[],
            images=[],
            corpus=[],
            include_holdouts=False,
            work_root=tmp_path,
            output=out_dir,
            backends=["napa"],
            threads=1,
            workers=workers,
            seed=7,
            repetitions=1,
            warmup=0,
            generated_cases=1,
            limit=2,
            stability=False,
            strict=False,
        )
        rc = master.run(ns)
        assert rc == 0
        return json.loads((out_dir / "summary.json").read_text())

    serial = _run(1, tmp_path / "serial")
    parallel = _run(2, tmp_path / "parallel")
    assert list(serial["datasets"]) == list(parallel["datasets"])
    assert list(serial["datasets"]) == ["torture-geometry", "torture-negatives", "families"]
    for ds_name in serial["datasets"]:
        s_ds, p_ds = serial["datasets"][ds_name], parallel["datasets"][ds_name]
        assert s_ds["status"] == p_ds["status"] == "complete"
        assert s_ds["frames"] == p_ds["frames"]
        assert [(p["panel"], p["family"], p["resolution"]) for p in s_ds["panels"]] == [
            (p["panel"], p["family"], p["resolution"]) for p in p_ds["panels"]
        ]


def test_summarize_ab_and_bias_skipped_and_resume_validation(tmp_path: Path):
    ab_dir = tmp_path / "ab"
    ab_dir.mkdir()
    summary = {
        "datasets": {
            "torture-optical": {
                "group": "torture",
                "score_policy": "render",
                "status": "complete",
                "frames": 10,
                "panels": [
                    {
                        "panel": None,
                        "family": None,
                        "resolution": None,
                        "backend": "base",
                        "expected": 10,
                        "matched": 8,
                        "worst_corner": {"median_px": 1.2, "p95_px": 2.4},
                    },
                    {
                        "panel": None,
                        "family": None,
                        "resolution": None,
                        "backend": "candidate",
                        "expected": 10,
                        "matched": 9,
                        "worst_corner": {"median_px": 0.9, "p95_px": 1.8},
                    },
                    {
                        "panel": "heavy-motion-blur",
                        "family": "tag36h11",
                        "resolution": "640x480",
                        "backend": "candidate",
                        "expected": 10,
                        "matched": 9,
                        "worst_corner": {"median_px": 0.9, "p95_px": 1.8},
                    },
                ],
            }
        }
    }
    scorecard = {
        "builds": {"base": {"spec": "v0.6.2"}, "candidate": {"spec": "."}},
        "settings": {
            "default": {
                "verdict": "PASS",
                "reasons": [],
                "datasets": {
                    "torture-optical": {
                        "status": "compared",
                        "lost": 0,
                        "gained": 1,
                        "base_matched": 8,
                        "candidate_matched": 9,
                    },
                },
            }
        },
    }
    (ab_dir / "summary.json").write_text(json.dumps(summary))
    (ab_dir / "scorecard.json").write_text(json.dumps(scorecard))

    ab_rep = suite._summarize_ab(ab_dir, ["default"])
    assert ab_rep["verdict"] == "PASS"
    assert ab_rep["datasets_complete"] == 1
    assert ab_rep["groups"]["default"]["torture"]["cand_recall"] == pytest.approx(0.9)
    assert ab_rep["lowest_recall_panels"][0]["corner_p50"] == pytest.approx(0.9)

    bias_rep = suite._run_bias_stage(ab_dir)
    assert bias_rep["verdict"] == "SKIPPED"

    # Resume validation catches mismatched base/candidate/settings.
    cfg_path = tmp_path / "run_config.json"
    cfg_path.write_text(json.dumps({"base": "v0.6.2", "candidate": ".", "settings": ["default"]}))
    suite._validate_resume_target(tmp_path, cfg_path, {"base": "v0.6.2", "candidate": ".", "settings": ["default"]})
    with pytest.raises(SystemExit, match="mismatch on candidate"):
        suite._validate_resume_target(
            tmp_path, cfg_path, {"base": "v0.6.2", "candidate": "HEAD", "settings": ["default"]}
        )

    # Partial false-reads directory is not treated as complete.
    expected = suite._expected_false_read_labels(suite.PROFILES["quick"])
    assert len(expected) >= 2
    fr_dir = tmp_path / "false-reads"
    fr_dir.mkdir()
    (fr_dir / f"{expected[0]}.json").write_text("{}")
    assert not all((fr_dir / f"{lbl}.json").is_file() for lbl in expected)


def test_suite_compare_and_markdown(tmp_path: Path):
    base_rep = {
        "schema_version": 1,
        "profile": "quick",
        "base": "v0.6.2",
        "candidate": "revA",
        "verdict": "PASS",
        "elapsed_seconds": 12.3,
        "seed": 2468,
        "workers": 4,
        "stages": {
            "ab": {
                "verdict": "PASS",
                "verdicts": {"default": "PASS"},
                "datasets_complete": 2,
                "datasets_total": 2,
                "total_frames": 20,
                "groups": {
                    "default": {
                        "torture": {
                            "datasets": 2,
                            "frames": 20,
                            "base_recall": 0.90,
                            "cand_recall": 0.92,
                            "lost": 0,
                            "gained": 2,
                            "cand_wrong": 0,
                            "base_corner_med_avg": 0.12,
                            "cand_corner_med_avg": 0.10,
                        }
                    }
                },
                "lowest_recall_panels": [],
                "highest_corner_panels": [],
                "negative_hits": [],
            },
            "bias": {"verdict": "INFO", "phototone": {"srgb": {"base": {"scale_mean_px": -0.2, "worst_p50_px": 0.1}}}},
        },
    }
    rep_b = json.loads(json.dumps(base_rep))
    rep_b["candidate"] = "revB"
    rep_b["stages"]["ab"]["groups"]["default"]["torture"]["cand_recall"] = 0.96
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a/report.json").write_text(json.dumps(base_rep))
    (tmp_path / "b/report.json").write_text(json.dumps(rep_b))

    md = suite.render_markdown(base_rep)
    assert "NAPA Comprehensive Benchmark Report" in md
    assert "`torture`" in md
    # Missing candidate role in bias prints em-dash rather than +0.0000 px.
    assert "| `srgb` | -0.2000 px | — | 0.1000 px | — |" in md
    diff = suite.compare_runs(tmp_path / "a", tmp_path / "b")
    assert "## Stage Verdicts" in diff
    assert "+4.00%" in diff
