# NAPA

NAPA is an AprilTag detector. It samples a sparse grid of pixels to find likely tags, then does full-resolution work
only on the tags themselves. Give it a frame and it returns tag IDs and sub-pixel corners. Give it a camera
calibration and it also returns poses, each with a covariance.

NAPA reads all nine AprilTag families. The default is tag36h11, the family FRC has used since 2024. Detection needs
only NumPy. Poses and calibration need OpenCV.

```bash
python -m pip install napa-vision          # detection
python -m pip install "napa-vision[headless]"  # detection + poses
```

Requires Python 3.11 or newer.

## Quick start

```python
from napa_vision import NapaDetector

detector = NapaDetector()
for tag in detector.detect(frame):  # uint8 greyscale, BGR, or BGRA
    print(tag.tag_id, tag.corners)
```

For poses:

```python
from napa_vision import VisionProcessor, load_calibration_data

processor = VisionProcessor(
    calibration=load_calibration_data("camera.json"),
    tag_size_m=0.1651,
    tag_layout=layout,  # {tag_id: field_to_tag}, for a camera pose on the field
)
result = processor.process(frame, timestamp=capture_time)
```

Code written for `pupil_apriltags` or `dt-apriltags` keeps working with one import changed:

```python
from napa_vision.compat import Detector  # was: from pupil_apriltags import Detector
```

## How it compares

Single-core performance on one P-core of an Intel i7-12700H (v1.0.0, 5 timing rounds; median over images of each
frame's median across rounds). NAPA builds are timed as native calls; AprilTag 3 and ArUco Nano through Python bindings,
which adds a few microseconds. The `fit_tag_edges` row is NAPA 1.1, from a later run.

| Detector | Range (900 tags) | bd-cudatag Hard (2,389 tags) | Basler consensus (1,259 tags) |
| --- | ---: | ---: | ---: |
| NAPA 1.0 defaults (`min_tag_px=22`) | 894 (0.0329 ms) | 2,360 (0.1418 ms) | 1,250 (0.4743 ms) |
| NAPA 1.0, `min_tag_px=16` | 900 (0.0471 ms) | 2,365 (0.2859 ms) | 1,253 (1.140 ms) |
| NAPA 1.1, `fit_tag_edges=True` | 894 (0.0751 ms) | 2,360 (0.3245 ms) | 1,250 (0.6890 ms) |
| NAPA 0.6.2 defaults (`min_tag_px=22`) | 893 (0.0441 ms) | 2,350 (0.1891 ms) | 1,244 (0.6191 ms) |
| AprilTag 3, full resolution | 899 (24.14 ms) | 2,317 (33.56 ms) | 1,246 (30.62 ms) |
| ArUco Nano | 882 (0.3196 ms) | 2,298 (1.977 ms) | 1,239 (6.948 ms) |

Every row above had 0 false detections on `range` (900 frames) and `bd-cudatag Hard` (780 frames). The Basler pack
(585 robot-camera frames) has no ground truth and scores 2-of-3 consensus of AprilTag 3, ArUco Nano, and OpenCV ArUco
subpixel. On `vkapriltag` (9,991 tags across 4,113 frames), NAPA 1.0 defaults found 9,847 tags (98.56%) in 0.1104 ms per
frame.

On matched tags, NAPA 1.0 defaults had a median/p95 worst-corner error of 0.0294/0.1074 px on `range` and
0.0188/0.0794 px on `vkapriltag` (AprilTag 3 full resolution: 0.0504/0.2693 px and 0.0383/0.1413 px; ArUco Nano:
0.0488/0.2403 px and 0.0391/0.1979 px). Corner error uses the best of 8 corner orderings and counts only matched tags.
The [v1.0.0 benchmark report](https://github.com/zwatx/NAPA/blob/master/benchmarks/results/2026-12-20_v1_release/report.md) has the figures, Locus, hard-frame
corner error, and timing caveats.

NAPA 1.1 improves the opt-in [`fit_tag_edges`](docs/detection.md#tag-edge-fit) option, which trades time for
tighter corners. On `vkapriltag` it cuts median/p95 worst-corner error to 0.0092/0.0424 px. On rendered overexposed
frames p95 falls from 0.2708 to 0.0312 px. Real footage has no exact corners to score against, so no gain is shown
there. The [edge fit report](https://github.com/zwatx/NAPA/blob/master/benchmarks/results/2026-12-22_tag_edge_fit/report.md) has every scenario and the Raspberry
Pi 5 cost, which is high on frames full of tags.

On a Raspberry Pi 5 across 26 datasets of camera footage and rendered frames, v1.0.0 cuts geometric-mean frame time by
20.3% on one core and 46.1% with four threads compared to v0.6.2 at default settings (`min_tag_px=22`), and by 24.5%
(one core) and 40.2% (four threads) at `min_tag_px=8`. Across all labelled datasets it lost 0 tags and added 0 wrong
IDs, gaining 1,396 tags at `min_tag_px=22` and 2,179 at `min_tag_px=8`. The
[Pi report](https://github.com/zwatx/NAPA/blob/master/benchmarks/results/2026-12-20_pi_v1_release_ab/report.md) has both settings, thread counts, and scorecards.

The [benchmark guide](https://github.com/zwatx/NAPA/blob/master/benchmarks/README.md#latest-results) has the full method.
For results on your camera and hardware, [measure your own footage](docs/measuring.md).

## How it works

![NAPA on one frame, stage by stage: it samples a sparse grid, skips flat tiles, groups dark samples into blobs, drops shapes that cannot be tags, then fits edges and decodes only the tags, at full resolution.](https://raw.githubusercontent.com/zwatx/NAPA/master/docs/napa-pipeline.webp)

[How NAPA works](docs/how-it-works.md) walks through each stage, plus what blocks it: a hidden border, a missing
quiet zone, and motion blur longer than one cell.

## Documentation

- [Examples](examples/README.md). Runnable scripts. Start with the one that needs no camera.
- [Detection](docs/detection.md). Choosing settings, tuning, families, printing tags, and switching from
  `pupil_apriltags`.
- [Poses and filters](docs/poses.md). Metric poses, covariances, WPILib pose estimators, and rolling-shutter cameras.
- [Camera calibration](docs/calibration.md). Measuring a camera with a checkerboard.
- [Stereo rigs](docs/stereo.md). One pose from two calibrated cameras.
- [Platforms](docs/platforms.md). The C and C++ API, Android and Meta Quest, and building from source.
- [Measuring on your own footage](docs/measuring.md). Scoring NAPA on images you label yourself.
- [How NAPA works](docs/how-it-works.md). The pipeline, obstructions, and limits.
- [API reference](docs/api.md). Every class, method, and field.
- [Benchmarks](https://github.com/zwatx/NAPA/blob/master/benchmarks/README.md). How the comparison above was built, and every result.

## Command-line tools

| Command | Purpose |
| --- | --- |
| `napa-tag` | Write tags to print, as SVG at an exact printed size or as PNG |
| `napa-calibrate` | Measure camera intrinsics from checkerboard photographs |
| `napa-benchmark` | Score NAPA on your own labelled images, with optional recall, precision, and latency gates |

## Development

```bash
python -m pip install -e ".[headless,dev,benchmark]"
ruff format --check . && ruff check .
pytest --cov=napa_vision
```

## License

Copyright 2026 Zachary Wilson. NAPA is open source under the [GNU General Public License v3.0](LICENSE). Anyone can
use, modify, and share it, including in other GPL projects such as PhotonVision. Software that includes NAPA and is
shared with others must also be released under the GPL and must credit Zachary Wilson as NAPA's author
([NOTICE](NOTICE)). For a closed-source product, ask about a commercial license through
[the repository](https://github.com/zwatx/NAPA). QuestNav can also use NAPA under the
[NAPA QuestNav Integration License](LICENSE-QUESTNAV), which keeps QuestNav's own code MIT.

The tag families' codewords come from [AprilTag](https://github.com/AprilRobotics/apriltag) under its BSD license.
See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
