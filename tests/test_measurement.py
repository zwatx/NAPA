from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks import photometric as ph
from benchmarks.master_inputs import CATALOG, pack_frames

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
