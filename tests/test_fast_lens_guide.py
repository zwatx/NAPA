from pathlib import Path

import cv2
import numpy as np
import pytest

from napa_vision import NapaDetector
from napa_vision.tags import tag_image


@pytest.mark.parametrize("threads", [1, 4])
def test_guide_returns_bowed_tag_in_frame_coordinates(threads: int) -> None:
    with np.load(Path(__file__).parent / "fixtures" / "radial-tag23-0.2.npz") as fixture:
        crop, expected = fixture["image"], fixture["corners"]
    frame = np.full((1081, 1921), crop[0, 0], np.uint8)
    x, y = 984, 332
    frame[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
    # A 14 px tag with its one sampled row blanked, as in the blind-spot test below: only an uncropped search reads it.
    frame[160:174, 128:142] = cv2.resize(
        tag_image(0, quiet_zone_cells=0, cell_px=12), (14, 14), interpolation=cv2.INTER_AREA
    )
    frame[160, 128:142] = crop[0, 0]
    assert sorted(o.tag_id for o in NapaDetector(threads=threads).detect(frame)) == [0, 23]
    detector = NapaDetector(fast_lens_guide=True, threads=threads)
    assert detector.detect(np.full_like(frame, 128)) == []
    (tag,) = detector.detect(frame)
    assert tag.tag_id == 23
    error = min(
        np.linalg.norm(tag.corners - np.roll(expected + [x, y], shift, axis=0), axis=1).max() for shift in range(4)
    )
    assert error < 0.3  # measured 0.254 px (identical without the guide)


def test_guide_blind_spot_requires_opt_in() -> None:
    # A 14 px tag remains readable when glare washes out just the rows used by the guide.
    frame = np.full((1080, 1920), 255, np.uint8)
    art = cv2.resize(tag_image(0, quiet_zone_cells=0, cell_px=12), (14, 14), interpolation=cv2.INTER_AREA)
    frame[160:174, 128:142] = art
    frame[::16] = 255
    (ordinary,) = NapaDetector().detect(frame)
    assert ordinary.tag_id == 0
    assert NapaDetector(fast_lens_guide=True).detect(frame) == []


def test_fast_lens_guide_requires_bool() -> None:
    with pytest.raises(ValueError, match="fast_lens_guide"):
        NapaDetector(fast_lens_guide=1)


@pytest.mark.filterwarnings("ignore:a frame filled all:RuntimeWarning")
def test_shadow_recovery_preserves_capped_guide_prefix() -> None:
    frame = np.full((1080, 1920), 255, np.uint8)
    damaged = tag_image(0, quiet_zone_cells=0, cell_px=12).copy()
    damaged[24:36, 24:36] = 255 - damaged[24:36, 24:36]
    frame[160:192, 128:160] = cv2.resize(damaged, (32, 32), interpolation=cv2.INTER_AREA)
    frame[::16, ::8] = 255
    frame[520:544, 1400:1424] = cv2.resize(
        tag_image(3, quiet_zone_cells=0, cell_px=12), (24, 24), interpolation=cv2.INTER_AREA
    )
    prefix = []
    for recovery in (False, True):
        detector = NapaDetector(fast_lens_guide=True, recover_shadows=recovery, max_detections=1)
        (hit,) = detector.detect(frame)
        assert (hit.tag_id, hit.hamming) == (3, 0)
        prefix.append((hit.decision_margin, hit.corners.tobytes()))
    assert prefix[0] == prefix[1]

    # Restore the damaged bit. With a free slot, the full-frame shadow search
    # can append the exact tag outside the guide crop.
    frame[160:192, 128:160] = cv2.resize(
        tag_image(0, quiet_zone_cells=0, cell_px=12), (32, 32), interpolation=cv2.INTER_AREA
    )
    frame[160:192:16, 128:160:8] = 255
    hits = NapaDetector(fast_lens_guide=True, recover_shadows=True, max_detections=2).detect(frame)
    assert [(hit.tag_id, hit.hamming) for hit in hits] == [(3, 0), (0, 0)]
