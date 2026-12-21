"""NapaDetector(work_budget=...): a level stops verifying candidates once enough of them have failed, most tag-like
first, so clutter cannot run a frame's time up; frames where no level stops are unchanged."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from napa_vision import NapaDetector, NativeLibraryError, napa_detector
from napa_vision.tags import tag_image
from tests._helpers import scene


def _squares(seed: int, count: int, size: tuple[int, int] = (960, 1280)) -> np.ndarray:
    """Dark squares on white: each has a clean quiet zone and four straight sides, and none decodes."""

    rng = np.random.default_rng(seed)
    image = np.full(size, 255, np.uint8)
    for _ in range(count):
        side = int(rng.integers(14, 30))
        y, x = int(rng.integers(0, size[0] - side)), int(rng.integers(0, size[1] - side))
        image[y : y + side, x : x + side] = int(rng.integers(0, 40))
    return image


def _grid(count: int, size: tuple[int, int] = (960, 1280)) -> np.ndarray:
    image = np.full(size, 255, np.uint8)
    slots = [(y, x) for y in range(8, size[0] - 40, 40) for x in range(8, size[1] - 40, 40)]
    for y, x in slots[:count]:
        image[y : y + 24, x : x + 24] = 0
    return image


def _put(image: np.ndarray, tag_id: int, cell_px: int, x: int, y: int, contrast: float = 1.0) -> None:
    tile = tag_image(tag_id, cell_px=cell_px).astype(np.int16)
    tile = 128 + ((tile - 128) * contrast).astype(np.int16)
    image[y : y + tile.shape[0], x : x + tile.shape[1]] = tile.astype(np.uint8)


def _tags_in_clutter(squares: int) -> np.ndarray:
    image = _squares(4, squares)
    _put(image, 5, 6, 100, 100)
    _put(image, 77, 4, 700, 500)
    _put(image, 300, 3, 1000, 800)
    return image


def _results(detector: NapaDetector, image: np.ndarray) -> list[tuple]:
    return [(o.tag_id, o.hamming, o.decision_margin, o.corners.tobytes()) for o in detector.detect(image)]


@pytest.mark.parametrize("min_tag_px", [22, 8])
def test_a_frame_where_no_level_stops_is_unchanged(min_tag_px: int) -> None:
    image, _ = scene(42, 120)
    bounded = NapaDetector(min_tag_px=min_tag_px, work_budget=16)
    assert _results(bounded, image) == _results(NapaDetector(min_tag_px=min_tag_px), image)
    assert bounded.work_budget_cut == 0


@pytest.mark.parametrize(("min_tag_px", "budget"), [(22, 16), (8, 128)])
def test_clutter_stops_a_level_and_clear_tags_are_still_read(min_tag_px: int, budget: int) -> None:
    image = _tags_in_clutter(1500)
    bounded = NapaDetector(min_tag_px=min_tag_px, work_budget=budget)
    found = _results(bounded, image)
    assert bounded.work_budget_cut > 0
    assert sorted(row[0] for row in found) == [5, 77, 300]
    assert found == _results(NapaDetector(min_tag_px=min_tag_px), image)


@pytest.mark.parametrize(("min_tag_px", "budget"), [(22, 16), (8, 16), (8, 128)])
def test_results_and_the_count_left_out_are_the_same_at_every_thread_count(min_tag_px: int, budget: int) -> None:
    image = _tags_in_clutter(1500)
    runs = []
    for threads in (1, 2, 3, 4, 8):
        detector = NapaDetector(min_tag_px=min_tag_px, work_budget=budget, threads=threads)
        try:
            for _ in range(2):
                runs.append((_results(detector, image), detector.work_budget_cut))
        finally:
            detector.close()
    assert runs[0][1] > 0
    assert all(run == runs[0] for run in runs)


def test_decoded_tags_extend_the_allowance() -> None:
    """A board's tags each leave a few undecodable blobs inside them: more than the smallest budget in total."""

    image = _squares(9, 1200)
    ids = list(range(36))
    for index in ids:
        _put(image, index, 3, 300 + 36 * (index % 6), 200 + 36 * (index // 6))
    bounded = NapaDetector(min_tag_px=8, work_budget=16, max_detections=128)
    assert sorted(o.tag_id for o in bounded.detect(image)) == ids
    assert bounded.work_budget_cut > 0


def test_a_tag_that_clutter_outranks_is_left_out_and_reported() -> None:
    """The cost: a half-contrast tag among a hundred crisp black squares scores below them all."""

    image = _grid(100)
    _put(image, 9, 3, 1232, 880, contrast=0.5)
    assert [o.tag_id for o in NapaDetector().detect(image)] == [9]
    bounded = NapaDetector(work_budget=128)
    assert bounded.detect(image) == []
    assert bounded.work_budget_cut > 0


@pytest.mark.parametrize(
    "options",
    [
        {"split_touching": True},
        {"regrow_small_tags": True},
        {"tag_shape": "tall"},
        {"camera_gamma": 2.2},
        {"soft_decode": True},
    ],
)
def test_passes_the_budget_does_not_cover_verify_everything(options: dict) -> None:
    image = _tags_in_clutter(1500)
    bounded = NapaDetector(min_tag_px=16, work_budget=16, **options)
    assert _results(bounded, image) == _results(NapaDetector(min_tag_px=16, **options), image)
    assert bounded.work_budget_cut == 0


def test_the_shadow_pass_leaves_the_ordinary_pass_count() -> None:
    image = _tags_in_clutter(1500)
    ordinary = NapaDetector(min_tag_px=16, work_budget=16)
    ordinary.detect(image)
    assert ordinary.work_budget_cut > 0
    shadows = NapaDetector(min_tag_px=16, work_budget=16, recover_shadows=True)
    shadows.detect(image)
    assert shadows.work_budget_cut == ordinary.work_budget_cut


@pytest.mark.parametrize("value", [True, 0, 15, 65536, 128.0, "128"])
def test_work_budget_must_be_an_integer_in_range(value: object) -> None:
    with pytest.raises(ValueError, match="work_budget"):
        NapaDetector(work_budget=value)


def test_work_budget_is_tag36h11_only() -> None:
    with pytest.raises(ValueError, match="work_budget"):
        NapaDetector(family="tag16h5", work_budget=128)
    library = napa_detector._library()
    handle = library.napa_create_family(b"tag16h5")
    try:
        assert library.napa_set_work_budget(handle, 128) == -1
        assert library.napa_set_work_budget(handle, 0) == 0
    finally:
        library.napa_destroy(handle)


def test_partial_work_budget_library_does_not_leak_attribute_error(monkeypatch) -> None:
    real_lib = napa_detector._library()

    class PartialBudgetLib:
        def __getattr__(self, name: str):
            if name == "napa_work_budget_cut":
                raise AttributeError(name)
            return getattr(real_lib, name)

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: PartialBudgetLib())
    napa_detector._library.cache_clear()
    try:
        lib = napa_detector._library()
        assert hasattr(lib, "napa_set_work_budget")
        assert not hasattr(lib, "napa_work_budget_cut")
        with pytest.raises(NativeLibraryError, match="work_budget"):
            NapaDetector(work_budget=128)
    finally:
        napa_detector._library.cache_clear()
