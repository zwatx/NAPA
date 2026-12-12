from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from benchmarks import board_consistency
from benchmarks import false_reads as fr
from benchmarks import performance_matrix as pm
from benchmarks import photometric as ph
from benchmarks.board_consistency import board_fit, centre
from benchmarks.master_inputs import CATALOG, pack_frames
from napa_vision import NapaDetector
from napa_vision.tags import family_layout, tag_cells

# 18% grey under each curve's definition: x^(1/1.8), x^(1/2.2), IEC 61966-2-1 sRGB and ITU-R BT.709.
EIGHTEEN_PERCENT_GREY = {"linear": 0.18, "gamma1.8": 0.38571, "gamma2.2": 0.45866, "srgb": 0.46135, "rec709": 0.40901}


@pytest.mark.parametrize("tone", list(ph.TONES))
def test_tone_curves_follow_their_definitions_and_invert(tone: str) -> None:
    encode, decode = ph.TONES[tone]
    assert float(encode(np.array(0.18))) == pytest.approx(EIGHTEEN_PERCENT_GREY[tone], abs=5e-5)
    x = np.linspace(0, 1, 1001)
    assert decode(encode(x)) == pytest.approx(x, abs=1e-9)
    assert encode(np.array([0.0, 1.0])) == pytest.approx([0.0, 1.0], abs=1e-12)
    assert np.all(np.diff(encode(x)) > 0)


def test_motion_kernel_is_a_centred_box_along_its_angle() -> None:
    kernel = ph.motion_kernel(9.0, 30.0)
    assert kernel.sum() == pytest.approx(1.0, abs=1e-6)
    ys, xs = np.mgrid[: kernel.shape[0], : kernel.shape[1]] - (kernel.shape[0] - 1) / 2
    assert (kernel * xs).sum() == pytest.approx(0.0, abs=1e-5)
    assert (kernel * ys).sum() == pytest.approx(0.0, abs=1e-5)
    along = xs * math.cos(math.radians(30)) + ys * math.sin(math.radians(30))
    across = -xs * math.sin(math.radians(30)) + ys * math.cos(math.radians(30))
    # A box of length L has variance L²/12; the bilinear splat adds at most a sixth of a pixel² either way.
    assert (kernel * along**2).sum() == pytest.approx(81 / 12, abs=0.2)
    assert (kernel * across**2).sum() < 0.2


def test_tone_curves_see_the_same_scene_and_differ_only_at_edges() -> None:
    frames = {tone: ph.render("blur", 5, tone) for tone in ph.TONES}
    linear = frames["linear"]
    assert linear.details["background"] == "uniform"
    for frame in frames.values():
        assert [t.tag_id for t in frame.tags] == [t.tag_id for t in linear.tags]
        assert all(np.array_equal(a.corners, b.corners) for a, b in zip(frame.tags, linear.tags, strict=True))
        assert frame.details["levels"] == linear.details["levels"]
    # Away from the tags the flat background reads the same under every curve, up to rounding.
    mask = np.ones(linear.image.shape, bool)
    for tag in linear.tags:
        x0, y0 = np.floor(tag.corners.min(0)).astype(int) - 30
        x1, y1 = np.ceil(tag.corners.max(0)).astype(int) + 30
        mask[max(0, y0) : y1, max(0, x0) : x1] = False
    for tone, frame in frames.items():
        assert np.abs(frame.image.astype(int) - linear.image.astype(int))[mask].max() <= 1, tone
    assert not np.array_equal(frames["srgb"].image, linear.image)
    assert np.array_equal(ph.render("blur", 5, "srgb").image, frames["srgb"].image)


def test_a_gamma_camera_pulls_a_blurred_edge_into_the_dark_side() -> None:
    # One vertical step in linear light, blurred, then encoded: its encoded midpoint lies on the dark side.
    radiance = np.full((32, 64), 0.8, np.float32)
    radiance[:, :32] = 0.01
    optics = ph.Optics(blur_sigma=1.5)

    def crossing(tone: str) -> float:
        row = ph.expose(radiance, optics, tone)[16]
        middle = (row[2] + row[-3]) / 2
        k = int(np.argmax(row >= middle))
        return k - 1 + (middle - row[k - 1]) / (row[k] - row[k - 1]) - 31.5

    assert crossing("linear") == pytest.approx(0.0, abs=0.01)
    assert crossing("gamma2.2") == pytest.approx(-0.86, abs=0.02)  # measured -0.860


def test_the_photometric_pack_is_registered_and_reads_back(tmp_path: Path) -> None:
    source = CATALOG["phototone"]
    assert (source.adapter, source.policy) == ("pack", "render")
    pack = tmp_path / "pack"
    assert ph.export(pack, 1, 2468) == len(ph.KINDS) * len(ph.TONES)
    frames = list(pack_frames(source, pack))
    assert len(frames) == 20 and frames[0].key == "linear/sharp-000.png"
    assert frames[0].source_frame["tone"] == "linear" and frames[0].truth
    sums = dict(line.split("  ")[::-1] for line in (pack / "SHA256SUMS").read_text().splitlines())
    rows = [json.loads(line) for line in (pack / "master-truth.jsonl").read_text().splitlines()]
    assert all(sums[row["path"]] == row["file_sha256"] for row in rows)


@pytest.mark.parametrize("family", fr.CLASSIC)
def test_hard_negative_squares_carry_the_payload_they_name(family: str) -> None:
    layout = family_layout(family)
    # An arbitrary word in the classic layout draws like the real tag of that code, in the core's orientation.
    official = 255 * np.rot90(tag_cells(7, family=family), 2).astype(np.uint8)
    assert np.array_equal(fr.pattern(layout, layout.codes[7]), official)
    flipped = fr.flip(layout.codes[7], layout.nbits, 4, np.random.default_rng(1))
    assert bin(flipped ^ layout.codes[7]).count("1") == 4


def test_render_cells_puts_the_black_square_on_its_corners_at_any_pattern_size() -> None:
    # tag16h5 is 8 cells with its quiet zone, tag36h11 10: either way the black square's edge runs through the
    # given corners, so the pixel centred on the edge is half black and its neighbours are fully white or black.
    for family in ("tag16h5", "tag36h11"):
        image = np.full((100, 100), 235.0, np.float32)
        pm.render_cells(image, fr.pattern(family_layout(family), 0), np.array([[20, 20], [80, 20], [80, 80], [20, 80]]))
        assert image[50, [19, 20, 21]] == pytest.approx([235, 132.5, 30]), family


def test_one_flipped_bit_reads_back_as_its_source_and_random_words_do_not_read() -> None:
    layout = family_layout("tag36h11")
    detector = NapaDetector(family="tag36h11", max_detections=1024)
    near = fr.run(detector, (fr.frame(layout, "near", i, 2468, flips=1) for i in range(2)))
    assert near["candidates"] == 260 and near["reads"] == {"source/h1": 260}
    noise = fr.run(detector, (fr.frame(layout, "random", i, 2468) for i in range(2)))
    assert noise["candidates"] == 260 and noise["reads"] == {}
    again = fr.run(detector, (fr.frame(layout, "random", i, 2468) for i in range(2)))
    other_seed = fr.run(detector, (fr.frame(layout, "random", i, 1357) for i in range(2)))
    assert again["pixels_sha256"] == noise["pixels_sha256"] != other_seed["pixels_sha256"]
    # Over every distance, the model counts each of the 4 turns of each code once.
    assert sum(fr.uniform_rate(587, 36, h) for h in range(37)) == pytest.approx(4 * 587)


def test_a_read_off_the_planted_grid_counts_as_other() -> None:
    read = SimpleNamespace(tag_id=3, hamming=0, corners=np.array([[1250, 890], [1270, 890], [1270, 910], [1250, 910]]))
    detector = SimpleNamespace(detect=lambda image: [read])
    squares = np.full((10, 13), 3)  # 13 columns of 96 px end at x = 1248; the read is centred past them
    result = fr.run(detector, [(np.zeros((960, 1280), np.uint8), squares)], start=40)
    assert result["reads"] == {"other/h0": 1}
    assert result["witnesses"][0]["frame"] == 40


BOARD_VIEW = np.array([[60.0, 8.0, 200.0], [-5.0, 55.0, 150.0], [0.02, 0.03, 1.0]])  # a homography with perspective


def shrunk_board() -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[tuple[int, np.ndarray]]]:
    """A 6 x 5 board through BOARD_VIEW: its layout, each tag's image, and reads with every side 0.2 px in."""
    layout = {
        6 * r + c: np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) + [1.5 * c, 1.5 * r] for r, c in np.ndindex(5, 6)
    }
    image = {tag: cv2.perspectiveTransform(square[None], BOARD_VIEW)[0] for tag, square in layout.items()}
    reads = []
    for tag, quad in image.items():
        middle = centre(quad)
        reads.append((tag, quad + 0.2 * (middle - quad) / np.linalg.norm(middle - quad, axis=1, keepdims=True)))
    return layout, image, reads


def test_board_fit_finds_a_uniform_shrink_without_labels() -> None:
    layout, image, reads = shrunk_board()
    # The diagonals' crossing is the image of the tag's centre, which the shrink leaves in place.
    for tag, quad in image.items():
        assert centre(quad) == pytest.approx(
            cv2.perspectiveTransform(layout[tag].mean(0)[None, None], BOARD_VIEW)[0, 0]
        )
    fit = board_fit(layout, reads)
    assert len(fit) == 30
    assert np.mean([terms.scale_px for terms in fit.values()]) == pytest.approx(-0.2, abs=0.01)
    assert board_fit(layout, reads[:5]) is None


def test_board_consistency_reads_a_run_and_refuses_what_it_cannot_measure(tmp_path: Path, capsys) -> None:
    _, image, reads = shrunk_board()
    row = {
        "frame": "0.png",
        "truth": [{"id": tag, "corners": quad.tolist()} for tag, quad in image.items()],
        "backends": {"base": {"detections": [[tag, quad.tolist()] for tag, quad in reads]}},
    }
    rows = tmp_path / "board.jsonl.gz"
    with gzip.open(rows, "wt") as stream:
        stream.write(json.dumps(row) + "\n")
    layout = tmp_path / "layout.json"
    assert board_consistency.main([str(rows), "base", str(layout), "--layout-from", "0.png"]) == 0
    assert capsys.readouterr().out.startswith("30 reads: board scale px mean -0.2")
    with pytest.raises(SystemExit):
        board_consistency.main([str(rows), "napa", str(layout)])
    assert "'napa' is not a backend in board.jsonl.gz; it has base" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        board_consistency.main([str(rows), "base", str(layout), "--layout-from", "1.png"])
    assert "has no frame '1.png'" in capsys.readouterr().err
