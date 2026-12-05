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
    detector = NapaDetector(fast_lens_guide=True, threads=threads)
    assert detector.detect(np.full_like(frame, 128)) == []
    (tag,) = detector.detect(frame)
    assert tag.tag_id == 23
    error = min(
        np.linalg.norm(tag.corners - np.roll(expected + [x, y], shift, axis=0), axis=1).max() for shift in range(4)
    )
    assert error < 1.0


def test_guide_blind_spot_requires_opt_in() -> None:
    # A 14 px tag remains readable when glare washes out just the rows used by the guide.
    frame = np.full((1080, 1920), 255, np.uint8)
    art = cv2.resize(tag_image(0, quiet_zone_cells=0, cell_px=12), (14, 14), interpolation=cv2.INTER_AREA)
    frame[160:174, 128:142] = art
    frame[::16] = 255
    (ordinary,) = NapaDetector().detect(frame)
    (unguided,) = NapaDetector(fast_lens_guide=False).detect(frame)
    assert ordinary.tag_id == unguided.tag_id == 0
    assert ordinary.hamming == unguided.hamming and ordinary.decision_margin == unguided.decision_margin
    assert ordinary.corners.tobytes() == unguided.corners.tobytes()
    assert NapaDetector(fast_lens_guide=True).detect(frame) == []


def test_fast_lens_guide_requires_bool() -> None:
    with pytest.raises(ValueError, match="fast_lens_guide"):
        NapaDetector(fast_lens_guide=1)
