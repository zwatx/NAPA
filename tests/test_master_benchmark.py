from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import master  # noqa: E402
from benchmarks.master_compare import compare  # noqa: E402
from benchmarks.master_inputs import Frame, mjpeg_frames  # noqa: E402
from benchmarks.master_scoring import score_frame  # noqa: E402
from napa_vision.tags import tag_image  # noqa: E402


def write_frame(path: Path) -> None:
    img = np.full((240, 320), 220, np.uint8)
    tag = tag_image(42, cell_px=8)
    img[40:120, 80:160] = tag
    assert cv2.imwrite(str(path), img)


def test_master_id_corpus_replays_and_detects_input_changes(tmp_path: Path) -> None:
    image = tmp_path / "tag.png"
    write_frame(image)
    corpus = tmp_path / "manifest.json"
    options = {
        "schema_version": 1,
        "name": "camera",
        "frames": [{"path": image.name, "expected_tag_ids": [42]}],
    }
    corpus.write_text(json.dumps(options))
    run = [
        "run",
        "--corpus",
        f"camera={corpus}",
        "--backends",
        "napa",
        "--warmup",
        "0",
        "--repetitions",
        "1",
        "--strict",
    ]
    first, second = tmp_path / "first", tmp_path / "second"
    assert master.main([*run, "--output", str(first), "--stability"]) == 0
    report = json.loads((first / "summary.json").read_text())
    assert report["complete"] and report["datasets"]["camera"]["frames"] == 1
    with gzip.open(first / "camera.jsonl.gz", "rt") as stream:
        row = json.loads(stream.read())
    assert row["backends"]["napa"]["score"] == {"expected": 1, "matched": 1, "unmatched": 0}
    assert len(row["backends"]["napa"]["stability"]) == 5
    exact = compare(first, first, "napa", "napa")["datasets"]["camera"]
    assert exact["ids_added"] == exact["ids_removed"] == 0
    assert exact["corner_delta"]["max_px"] == 0.0

    options["frames"][0]["expected_tag_ids"] = []
    corpus.write_text(json.dumps(options))
    assert master.main([*run, "--output", str(second)]) == 0
    assert compare(first, second, "napa", "napa")["datasets"]["camera"]["status"] == "input-mismatch"


def test_reference_and_observation_scores_preserve_label_strength() -> None:
    q = np.array([[1, 1], [20, 1], [20, 20], [1, 20]], dtype=float)
    image = np.zeros((32, 32), np.uint8)
    unlabeled = Frame("key", "panel", "tag36h11", image, "observations")
    reference = Frame("key", "panel", "tag36h11", image, "reference", [{"id": 7, "corners": q.tolist()}])
    assert score_frame(unlabeled, [(7, q)]) == {}
    result = score_frame(reference, [(7, q), (7, q + 30)])
    assert (result["matched"], result["unmatched"]) == (1, 1)
    total = master.Totals()
    total.add({"wall_ns": [10], "cpu_ns": [10], "detections": [[7, q.tolist()]], "score": result})
    assert total.result("reference")["reference_matched"] == 1
    assert "recall" not in total.result("reference")


def test_strict_and_failed_sources_keep_receipts(tmp_path: Path) -> None:
    directory = tmp_path / "frames"
    directory.mkdir()
    (directory / "bad.png").write_bytes(b"not a png")
    output = tmp_path / "failed"
    assert master.main(["run", "--images", f"broken={directory}", "--output", str(output)]) == 1
    entry = json.loads((output / "summary.json").read_text())["datasets"]["broken"]
    assert entry["status"] == "failed" and "could not decode" in entry["reason"]
    assert not (output / "broken.jsonl.gz").exists()
    assert (output / entry["partial"]).is_file()

    write_frame(directory / "bad.png")
    output = tmp_path / "skipped"
    assert (
        master.main(
            [
                "run",
                "--images",
                f"ok={directory}",
                "--images",
                f"unavailable={tmp_path / 'absent'}",
                "--strict",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["datasets"]["ok"]["status"] == "complete"
    assert report["datasets"]["unavailable"]["status"] == "skipped"
    assert not report["complete"]


def test_mjpeg_keeps_capture_order_and_rejects_unexpected_truncation(tmp_path: Path) -> None:
    path = tmp_path / "capture.mjpg"
    a = cv2.imencode(".jpg", np.full((40, 40), 11, np.uint8))[1].tobytes()
    b = cv2.imencode(".jpg", np.full((40, 40), 90, np.uint8))[1].tobytes()
    path.write_bytes(a + b)
    assert [int(frame.image[0, 0]) for frame in mjpeg_frames(path)] == [11, 90]
    path.write_bytes(a + b[:-2])
    with pytest.raises(ValueError, match="incomplete MJPEG packet 1"):
        list(mjpeg_frames(path))


def test_holdout_is_opt_in() -> None:
    assert "basler-heldback" not in master.selected_sources(["basler"], False)
    assert "basler-heldback" in master.selected_sources(["basler"], True)


def test_consensus_excludes_variants_and_the_target_engine() -> None:
    from benchmarks.master_scoring import consensus_scores

    q = np.zeros((4, 2))
    outputs = {"napa": [(1, q), (2, q)], "napa-min16": [(1, q)], "apriltag3-d1": [(1, q)], "wpilib-d2": [(1, q)]}
    assert consensus_scores(outputs) == {}
    outputs.update(opencv=[(1, q)], locus=[(1, q)])
    assert consensus_scores(outputs)["napa"] == {
        "consensus_expected_ids": 1,
        "consensus_observed_ids": 1,
        "ids_outside_consensus": 1,
    }


def test_arbitrary_backend_error_does_not_hide_other_backend_rows(tmp_path: Path, monkeypatch) -> None:
    from benchmarks.cpu_backends import Backend

    def broken(image):
        raise KeyError("test corner failure")

    monkeypatch.setattr(
        master,
        "backend_plan",
        lambda *_: (
            {
                "napa": None,
                "broken": Backend(
                    "broken",
                    lambda: broken,
                    {},
                ),
            },
            {},
        ),
    )
    images = tmp_path / "frames"
    images.mkdir()
    write_frame(images / "tag.png")
    folder = tmp_path / "run"
    assert master.main(["run", "--images", f"camera={images}", "--output", str(folder)]) == 1
    report = json.loads((folder / "summary.json").read_text())
    assert report["datasets"]["camera"]["backend_errors"] == 1
    with gzip.open(folder / "camera.jsonl.gz", "rt") as stream:
        row = json.loads(stream.read())
    assert row["backends"]["broken"]["error"].startswith("KeyError")
    assert row["backends"]["napa"]["detections"][0][0] == 42


def test_legacy_import_drops_large_pixel_buffers_but_keeps_corner_arrays() -> None:
    import io
    import pickle

    from benchmarks.master_pack_import import MetadataUnpickler
    from benchmarks.performance_matrix import Frame as Render
    from benchmarks.performance_matrix import TagTruth

    corners = np.array([[1, 1], [20, 1], [20, 20], [1, 20]], dtype=float)
    render = Render("test", 0, (640, 480), np.zeros((480, 640), np.uint8), [TagTruth(1, corners)])
    restored = MetadataUnpickler(io.BytesIO(pickle.dumps([render], protocol=5))).load()[0]
    assert restored.image is None
    np.testing.assert_array_equal(restored.tags[0].corners, corners)


def test_prepared_aruco_icra_uses_pixel_centres_and_partial_truth(tmp_path: Path) -> None:
    from benchmarks.master_inputs import CATALOG, manifest_frames

    write_frame(tmp_path / "frame.png")
    valid = [1.5, 1.5, 20.5, 1.5, 20.5, 20.5, 1.5, 20.5]
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "dictionary": "tag36h11",
                "scenes": [
                    {
                        "name": "frame",
                        "path": "frame.png",
                        "markers": [{"id": 7, "corners_px": valid}, {"id": 8, "corners_px": [-2, *valid[1:]]}],
                    }
                ],
            }
        )
    )
    frame = next(manifest_frames(CATALOG["aruco3-icra-forward"], path))
    assert frame.policy == "corners"
    assert frame.truth[0]["corners"][0] == [1.0, 1.0]
    assert frame.truth[0]["eval_complete"] and not frame.truth[1]["eval_complete"]
