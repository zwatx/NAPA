# Master test bench

The master bench runs several detectors on the same decoded frames and saves both the raw results and a summary.
Run it from the repository root. The catalog recognizes the local research archives under `work/`. A fresh checkout
can run the generated suites and retrieve the compact public samples. Use `--work-root` before the subcommand to
point to a copied archive.

```bash
python -m pip install -e ".[headless,benchmark]"
python -m pip install pyarrow  # only for the Locus Parquet input

python -m benchmarks.master list
python -m benchmarks.master fetch apriltag-swarmathon ftc-print
python -m benchmarks.master run basler insta --limit 4 --repetitions 1 --strict \
  --output work/master-bench/cameras-smoke
```

The November metadata originally used pickle. Convert it once from your own trusted archive. This writes
`master-truth.jsonl` beside each pack's existing frame list. Replay uses the normalized JSONL. The importer skips the large
embedded render buffers in bounded chunks, checks the legacy labels, and records encoded image hashes. Use `--refresh` to replace an earlier conversion explicitly. The original `own` pickle
embeds roughly 4 GB of pixels, so import may take time even on a workstation.

```bash
python -m benchmarks.master import-packs all --trust-local-pickle
OPENBLAS_NUM_THREADS=1 taskset -c 2 python -m benchmarks.master run all \
  --backends napa,napa-min16,apriltag3-d2,opencv-subpix --repetitions 3 \
  --output work/master-bench/local-full
```

Choose an appropriate idle core for the host. `--backends all` requests the whole existing CPU registry, including
WPILib, upstream AprilTag, Locus, RapidTag, OpenCV and ArUco Nano. See the [CPU backend setup](../benchmarks/README.md#other-cpu-detectors)
for optional libraries and shims. The NAPA rows use the checkout's public defaults and explicit minimum-size
variants. Override the core with `NAPA_CORE_LIBRARY` for builds compatible with the Python wrapper. Each run
records the actual loaded library digest, requested settings, and effective thread settings. Where the checkout
has no NAPA internal thread option, the NAPA row records one internal thread.

`run` without dataset names selects the catalog. Select a dataset or group from `list` to narrow it.
`--limit` takes the first N frames from each selected dataset and is intended for smoke testing.
Use `--exclude DATASET` for a known unavailable input if you want to enforce `--strict` on the rest.
`--generated-cases` sets the number of new draws per scenario. Frozen packs always use their archived
membership unless `--limit` is set. Holdouts are reserved by default. A deliberate final evaluation can use
`--include-holdouts` to include the 288 held-back Basler frames, FRC large-tag holdout, and November 24
photometric holdouts. Add more personal footage using `--images NAME=DIR` for a directory of tag36h11 images or
`--corpus NAME=JSON` using the [existing replay manifest](../benchmarks/corpus.example.json) when IDs are labeled.
A custom-only invocation runs only the custom sources.

## Coverage

| Group | Inputs |
| --- | --- |
| Basler | 297 robot test frames at 1280×960, their centered 1280×800 crop, 300 verified-background frames, and the separately gated 288-frame holdout |
| Insta360 X4 | 384 frozen original-lens field frames from three clips, the recorded turn sequence, field photos, seam webcam MJPEG, and the complete JPEGs in the dual-head capture. The known dual-head recording ends in one partial JPEG. |
| November image packs | All 26 original entries, including the Basler originals, FRC collections, Roboflow and Drive splits, PennCOSYVIO GoPro and three other viewpoints, ICRA forward/circle/random/rotation, Locus, VK, BD, Indoor67, fresh negatives, and the frozen synthetic/range/stress sets |
| Generated | Current matrix, range, stress, occlusion, all nine NAPA families, and the archived tag-shaped grid/checker decoys |
| Photometric | Pinhole, fisheye and equirectangular high-fidelity renders, plus their reserved holdouts. The catalog retains the historical pilot entry and reports missing frames if that archive is incomplete. `phototone` holds 960 frames blurred, moved and clipped in linear light, each scene under five tone curves (see below). |
| ArUco3-CUDA | 640p/720p/1080p/4K generated and balanced packs, ICRA subsets, four FRC reference packs, and the original sequence runner |
| Public | ViSP regression references, Locus and Vulkan tag16h5, NASA Swarmathon detector references, official FTC print samples, and the independent 25-scene AprilTag generator |

The [recorded results](../benchmarks/README.md) and work archives retain the older run settings. The key
archives are `work/full-benchmark-2026-11-11`, `work/full-rerun-2026-11-16`,
`work/final-head-rerun-2026-11-17`, `work/x4-field-2026-11-20`, and `work/aruco3cuda-2026-11-27`.
The original score files remain useful for reproducing historical results with the original code and runtime. A master replay uses current drivers and reports its own protocol. It can share inputs and label
conventions with a historical result even when timing or matching rules differ.

## Accuracy, agreement and timing

- **Independent corners** support spatial recall, precision and corner error. ICRA and Locus use same-ID
  intersection-over-union matching. Generators with unique IDs also report size bands, wrong IDs and duplicates.
  The master converts the upstream Swarmathon and ICRA source annotations to integer pixel centres. The ArUco3
  ICRA subsets overlap the original ICRA packs, so their denominators cannot be pooled. Some scoring gates and
  size bands differ from the previous reports and the original peer scorer remains available under `suite`.
  Cyclic/reflected corner alignment is used for pure geometric error. The generated matrix also reports
  noncanonical order separately.
- **Bounding boxes** measure one-to-one box matches. Unmatched sightings in these partially annotated
  datasets remain unadjudicated. The surveyed Penn wall IDs support sightings and off-wall ID counts.
- **Detector references** report reference agreement. The Swarmathon reference uses upstream AprilTag 3 output.
  ViSP and the FRC peer packs likewise carry reference detections. Real Basler positives and Insta360 footage
  report observed detections and latency. With at least three other detector engines they also report ID
  consensus. Variants of the same detector count as one engine. Accuracy requires independent annotation. The
  background packs report false detections directly.
- **Latency** times each backend on the same decoded grayscale image. It excludes file IO, image decoding and
  scoring. Backends take turns in a seeded shuffled order. p50/p95/p99 are computed across per-frame medians.
  Raw rows include every wall and process-CPU sample. Control host load, affinity, clock and OpenCV/NumPy versions
  for performance claims. `--stability` adds three ±1 gray-level perturbations and one-pixel sampling shifts in
  each direction. These calls are outside the timed samples, and the report gives lost/gained observations plus
  corner displacement on shared unique IDs.
- **Artifacts** include `summary.json`, `panels.csv`, and compressed per-frame rows. Output requires a new
  directory. Missing inputs and dependencies are listed explicitly. Use `--strict` to fail on skips too.
  An input failure retains a partial file. Detector-call errors are recorded per frame and backend, and mark the
  dataset failed while other backend results remain available for inspection. The input sequence and annotation fingerprints
  let the comparator check that two runs used the same frames and labels.

```bash
python -m benchmarks.master suite compare work/master-bench/base work/master-bench/candidate \
  --output work/master-bench/comparison.json
```

Select the baseline and candidate backend names with `--baseline-backend` and `--candidate-backend`.
The comparator reports ID additions, removals and corner displacement. Timing comparability still depends on
the host and its load. Compare a checkout against a released wheel by running each with its own compatible
Python/native environment and identical input packs.

## Judging a change

`ab` answers one question: is the candidate build worse than the base build anywhere the labels can tell? Each side
is a git revision or a checkout directory (a directory includes its uncommitted changes). Each side's own Python
wrapper drives its own core, compiled here with one set of flags. Both builds take turns on every frame of a single
replay, so they always see the same pixels and labels and their timings share the same conditions.

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 2 python -m benchmarks.master ab master . \
  --settings default,min8 --output work/master-bench/my-change
```

It takes the same dataset and timing options as `run`, needs a C compiler (`CC`, default `cc`), and writes the
replay plus three files:

- `scorecard.md` and `scorecard.json`: one section per setting, one row per dataset. `scorecard.json` records each
  build's commit and file hashes; the `host` block of the replay's `summary.json` describes the checkout the bench
  ran from, not either build.
- `witnesses.jsonl`: every frame behind a count that went the wrong way, with the tag ID where the labels name one.

Each labelled dataset with corner labels also gets a geometry row. Every tag both builds found is fitted to its
label as one similarity: scale (the mean change in the corners' distance from the tag centre, positive when the read
is larger), relative scale, centre offset and rotation. The row gives the base's distribution and the candidate's
mean change with its standard error. The worst-corner tolerance cannot see a change that moves every corner of every
tag by 0.3 px; the mean change can.

Labels are paired one by one with the scorer's own matching, so a tag one build finds and the other misses shows as
lost or gained even when the totals agree. The verdict for each setting is the strongest of:

| Verdict | Meaning |
| --- | --- |
| `FAIL` | A labelled tag was lost, or a shared tag's worst corner moved more than `--corner-tolerance` (0.5 px) further from its label. `--allow-lost` and `--allow-worse` set how many are accepted. Also: a tag-free frame gained a detection, a wrong ID, duplicate, decoy hit or turned corner order appeared, a fully labelled render or ID sheet gained a read that matches no label, a detector call failed, or a dataset failed. |
| `REVIEW` | Something changed where nothing can judge it. A read disappeared from unlabelled footage, a tag another detector reported is no longer matched, or a new read matches no label in a dataset whose labels can leave a real tag out (a board tag cut by the image edge, for one). Look at the witnesses. Also: a dataset's mean tag scale or centre moved by more than `--shift-tolerance` (0.02 px) and by at least four standard errors. |
| `PASS` | None of the above, and some detections differ. |
| `IDENTICAL` | Every frame gives the same IDs and corners, as a refactor should. |

The command exits non-zero on `FAIL`. New wrong detections count per frame, so one that appears on one frame is not
cancelled by one that disappears on another. A dataset whose inputs are missing is skipped and listed in the
scorecard, and `--strict` turns that into a failure. Time is the candidate's mean per frame against the base's,
through the Python wrapper on this host. It is reported, not judged, unless `--max-slowdown PERCENT` is given: judge
speed on the target hardware with a controlled run.

## Measuring corner bias and false reads

The matrix renderer blurs encoded 8-bit values, as only a linear camera would. `benchmarks.photometric` composes,
blurs, moves and clips in linear light and then applies a tone curve (`linear`, `gamma1.8`, `gamma2.2`, `srgb`,
`rec709`), adding noise after encoding. Each scene is rendered once per curve from the same seed, so a difference
between curves is the curve's alone. The frozen `phototone` pack is its output. To check a regeneration, compare
each row's `pixel_sha256` in `master-truth.jsonl`; `SHA256SUMS` hashes the PNG files, whose bytes can differ
between OpenCV builds.

```bash
python -m benchmarks.photometric work/synth-phototone-2026-12-09 --cases 48
python -m benchmarks.master ab master . phototone --settings default,min8 --output work/master-bench/tone
```

`benchmarks.false_reads` counts reads of tags that are not there: on tag-free frames (master-bench packs and the
matrix's clutter and decoy scenes), and on generated grids of tag-shaped squares whose payloads are random words,
valid codes with `k` bits flipped, or another family's tags. Reads are tallied by outcome and corrected bits. On the
grids every square reaches the decoder, so the candidates are known, and reads per candidate bound the detector's
false reads per code lookup from above, the rate the uniform model in the result predicts. Frames are regenerated
from their seed and the result records a digest of their pixels.

```bash
python -m benchmarks.false_reads work/fp/random.json --kind random --frames 14000
```

`benchmarks.board_consistency` estimates corner scale without labels on planar multi-tag boards: it fits the board
to the reads' centres and compares each read with the corners the fit predicts.

```bash
python -m benchmarks.board_consistency RUN/icra.jsonl.gz base icra-layout.json --layout-from frames/00000.png
```

## Specialized protocols

The master command also exposes the original WPILib matrix, CPU matrix, resource and throughput worker, original
Locus/ICRA evaluation, ID-manifest gate, and calibrated stereo replay under `suite`. The local pose driver
replays the November metric pose protocol with all-corner and same-ID oracle rows, and controlled corner noise.
The ArUco3 sequence and X4 equirectangular suites require their original local tools and inputs. Run stereo on an
actual synchronized pair manifest and its calibration. Use separate executions for isolated resource work.

```bash
python -m benchmarks.master suite pose --output work/master-bench/pose
python -m benchmarks.master suite resources --help
python -m benchmarks.master suite stereo --help
python -m benchmarks.master suite aruco3-sequence --help
python -m benchmarks.master suite x4-equirect work/synth-hq-2026-11-20/set-equi work/master-bench/x4-seam.json
```

## Additional sources

`fetch` retrieves the committed revisions of the upstream regression photographs and the FTC tag print images.
It checks the original file digests and keeps the assets in `work/`. Printable FTC fixtures give known tag IDs. The bench restores a one-cell white print margin around each tag.
The NASA photographs have detector reference coordinates. [AprilTag detection test](https://github.com/AprilRobotics/apriltag/blob/b7c0ebe9aa20f82ec7a828579004f9e706bfecd9/test/test_detection.c),
[Swarmathon image attribution](https://github.com/AprilRobotics/apriltag/blob/b7c0ebe9aa20f82ec7a828579004f9e706bfecd9/test/data/README.md),
[FIRST Tech Challenge samples](https://github.com/FIRST-Tech-Challenge/ftcdocs/blob/2543498e463d44a09ccfed49cc362c31ff36f186/docs/source/apriltag/opmode_test_images/opmode-test-images.rst).

The independent render adapter expects the `apriltag_bench` binary built from
`a8db612aa8f334e8d33cfd8611154aab791b2da1`. Build that revision in a separate checkout using its CMake
project, then import the scenes. The importer verifies the pinned list of 25 reference hashes, exports path,
family, SHA-256 and corner metadata, and shifts the renderer's coordinate origin by −0.5 px. [Upstream benchmark proposal](https://github.com/AprilRobotics/apriltag/pull/449).

```bash
python -m benchmarks.master prepare-apriltag-bench /path/to/apriltag_bench
python -m benchmarks.master run apriltag-bench --strict --output work/master-bench/upstream-render
```

TUM VI provides another useful real fisheye source with 16-bit linear pixels and stereo calibration. A checked
calib-cam7 frame uses a two-cell black border. It needs compatible decoding and a specified 16-to-8-bit
conversion before its tag sightings can be benchmarked. EuRoC calibration has similar format issues. YorkTag
has no independent tag labels, and DeepTag has a large download with different labeling and use terms.
[TUM VI dataset](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset),
[EuRoC calibration](https://projects.asl.ethz.ch/datasets/euroc-mav/),
[YorkTag](https://github.com/York-SDCNLab/Ghost-DeblurGAN), [DeepTag](https://herohuyongtao.github.io/research/publications/deep-tag/).
