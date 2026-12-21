# NAPA v1.0.0 single-core x86 benchmark report, 20 December

This report compares NAPA v1.0.0 against earlier NAPA releases (v0.6.2, v0.5.1) and other CPU AprilTag detectors on one
pinned performance core of an Intel i7-12700H. Raw data for the packs and checks sits in
[`summary.json.gz`](summary.json.gz). For Raspberry Pi 5 timings, see the
[20 December Pi 5 A/B report](../2026-12-20_pi_v1_release_ab/report.md).

## What was benched

- **NAPA v1.0.0:** tag `2671c57`. The timed run benched commit `78a0f5edc37b104327e89c1fec3b4d03a945e0b9`
  (`napa_core.c` sha256 `8569a17a499e61438169203a5658a704e27370032e00a2776f47ac34b881e33f`; all 42 native `.c`/`.h`
  sources under `src/napa_vision/_native` sha256 `ffdbfe891c5d84b83bcc6b0202a3672eb2addc1dbf6621e2e24ae59ea146d8be`;
  built library sha256 `49c4f175879d45d404cb1b8471aa98c88249eedbc932079bb94ad4272721114b`). The tagged 1.0.0 core
  differs only in comments and one equivalent preprocessor guard, and compiles to identical machine code (`.text`
  sha256 equal) on x86-64 and on the Raspberry Pi 5; these numbers are v1.0.0's.
- **NAPA v0.6.2:** commit `a9311ea76d1be809c56e2d3ad3807a34e593317d` (`napa_core.c` sha256
  `8e284d27c01ae959d53bbb7513187082f012e9290da5a79d8e748f29b705152e`, all native sources
  `8c29cbacd3cb8117890f091df367c4ad56b16120f4264b8398a8760ebb51e8ba`, library
  `4b6d770c4362b788535c5581fa9302698ac2755e6f9e23865c4342e6a21c107c`).
- **NAPA v0.5.1:** commit `3424f56dc8c5e59084facf5d90e4cdd147c9a237` (`napa_core.c` sha256
  `3f338405e51f7f2012639f2515fc25cd46a256f21183bfb969e8c30893d89350`, all native sources
  `c146eca7ad283c24bba8afd26b403483decbb2b70af9cbfb30eb7add0e12ab08`, library
  `a8d18cfa4a6c759b8bc6396636f5a3613f2636dfdd103fe84a9145b8999b42ca`).
- **Eidos v1.0.0:** commit `590c1bf98c25fe424b66c2a01256126beb8880ea`, bench binary sha256
  `67b71bc08dc4e84d5d24ae15c167e9930624e6750f1483ee347e3f4f11992d1b` (x86 build, `RUSTFLAGS="-C target-cpu=native"`,
  features `graph,simd`, Rust 1.100.1).
- **Peers:** AprilTag 3 (full resolution, decimate 1), ArUco Nano, Locus, and OpenCV ArUco subpixel (used for the
  Basler consensus).
- **Host and compiler:** 12th Gen Intel(R) Core(TM) i7-12700H, timing pinned to CPU 2 only;
  `x86_64-linux-gnu-gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0`. Each NAPA release was built from a `git archive` copy with
  its own `setup.py` flags.

All native source digests hash sorted lines of `<relative path>\0<file sha256>\n` over every `.c` and `.h` file under
`src/napa_vision/_native`.

## Figure 1: tags found vs. detection time

![Scatter plot across three panels (small-tag range test with 900 tags, bd-cudatag Hard with 2,389 tags, and robot-mounted Basler with 585 real frames) comparing percentage of tags found against median detection time per frame on a logarithmic scale for NAPA 1.0, NAPA v0.6.2, NAPA v0.5.1, Eidos v1.0.0, AprilTag full resolution, ArUco Nano, and Locus.](mintag-tradeoff.png)

Times are the median over images of the per-image median across 5 rounds. Absolute times drifted between rounds; see
[Caveats](#caveats) for the three pairs whose order flipped between rounds.

### Small-tag range test: 900 tags, 900 frames

| Series | Found | Recall | False | ms/frame (median) |
| --- | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 826 / 900 | 91.78% | 0 | 0.0299 |
| NAPA 1.0 · min 22 (default) | 894 / 900 | 99.33% | 0 | 0.0329 |
| NAPA 1.0 · min 16 | 900 / 900 | 100.00% | 0 | 0.0471 |
| NAPA v0.6.2 · min 22 (default) | 893 / 900 | 99.22% | 0 | 0.0441 |
| NAPA v0.5.1 · min 22 | 880 / 900 | 97.78% | 0 | 0.0362 |
| NAPA v0.5.1 · min 32 (default) | 748 / 900 | 83.11% | 0 | 0.0303 |
| Eidos v1.0.0 (default full search) | 861 / 900 | 95.67% | 0 | 0.1947 |
| AprilTag 3 · full res. (decimate 1) | 899 / 900 | 99.89% | 0 | 24.14 |
| ArUco Nano | 882 / 900 | 98.00% | 0 | 0.3196 |
| Locus | 887 / 900 | 98.56% | 0 | 2.807 |
| OpenCV ArUco subpix (Basler consensus only) | 882 / 900 | 98.00% | 0 | 1.549 |

### bd-cudatag Hard: 2,389 tags, 780 frames

| Series | Found | Recall | False | ms/frame (median) |
| --- | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 2,318 / 2,389 | 97.03% | 0 | 0.1252 |
| NAPA 1.0 · min 22 (default) | 2,360 / 2,389 | 98.79% | 0 | 0.1418 |
| NAPA 1.0 · min 16 | 2,365 / 2,389 | 99.00% | 0 | 0.2859 |
| NAPA v0.6.2 · min 22 (default) | 2,350 / 2,389 | 98.37% | 0 | 0.1891 |
| NAPA v0.5.1 · min 22 | 2,340 / 2,389 | 97.95% | 0 | 0.3437 |
| NAPA v0.5.1 · min 32 (default) | 2,267 / 2,389 | 94.89% | 0 | 0.2121 |
| Eidos v1.0.0 (default full search) | 2,310 / 2,389 | 96.69% | 0 | 0.6607 |
| AprilTag 3 · full res. (decimate 1) | 2,317 / 2,389 | 96.99% | 0 | 33.56 |
| ArUco Nano | 2,298 / 2,389 | 96.19% | 0 | 1.977 |
| Locus | 2,036 / 2,389 | 85.22% | 1 | 5.812 |
| OpenCV ArUco subpix (Basler consensus only) | 2,249 / 2,389 | 94.14% | 0 | 7.566 |

### Robot-mounted Basler (2-of-3 consensus): 1,259 tags, 585 frames

Consensus tags are IDs reported by at least 2 of AprilTag 3, ArUco Nano, and OpenCV ArUco subpix on the same frame.

| Series | Found | Recall | False | ms/frame (median) |
| --- | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 1,176 / 1,259 | 93.41% | — | 0.2736 |
| NAPA 1.0 · min 22 (default) | 1,250 / 1,259 | 99.29% | — | 0.4743 |
| NAPA 1.0 · min 16 | 1,253 / 1,259 | 99.52% | — | 1.140 |
| NAPA v0.6.2 · min 22 (default) | 1,244 / 1,259 | 98.81% | — | 0.6191 |
| NAPA v0.5.1 · min 22 | 1,243 / 1,259 | 98.73% | — | 0.8479 |
| NAPA v0.5.1 · min 32 (default) | 1,171 / 1,259 | 93.01% | — | 0.4139 |
| Eidos v1.0.0 (default full search) | 1,245 / 1,259 | 98.89% | — | 3.515 |
| AprilTag 3 · full res. (decimate 1) | 1,246 / 1,259 | 98.97% | — | 30.62 |
| ArUco Nano | 1,239 / 1,259 | 98.41% | — | 6.948 |
| Locus | 0 / 1,259 | 0.00% | — | 5.518 |
| OpenCV ArUco subpix (Basler consensus only) | 1,220 / 1,259 | 96.90% | — | 26.62 |

## Figure 2: corner error

![Dumbbell chart of worst-corner error in pixels per matched tag, showing median and 95th percentile on the small-tag range test (900 tags) and vkapriltag (9,991 tags) for NAPA 1.0, NAPA v0.6.2, NAPA v0.5.1, Eidos v1.0.0, AprilTag full resolution, ArUco Nano, and Locus.](detector-corner-error.png)

Worst-corner error per matched tag in pixels. `range` aligns corners over the best of 8 orderings; `vk` matches by ID
with worst corner under 0.25 × tag size, removing the closest match first.

### range: 900 tags, 900 frames

| Series | Recall | ms/frame | matched | median | p95 | mean | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 91.78% | 0.0299 | 826 | 0.0274 | 0.0965 | 0.0386 | 0.413 |
| NAPA 1.0 · min 22 (default) | 99.33% | 0.0329 | 894 | 0.0294 | 0.1074 | 0.0422 | 0.447 |
| NAPA 1.0 · min 16 | 100.00% | 0.0471 | 900 | 0.0294 | 0.1133 | 0.0426 | 0.451 |
| NAPA v0.6.2 · min 22 (default) | 99.22% | 0.0441 | 893 | 0.0294 | 0.1074 | 0.0422 | 0.447 |
| NAPA v0.5.1 · min 22 | 97.78% | 0.0362 | 880 | 0.0340 | 0.1551 | 0.0513 | 0.507 |
| NAPA v0.5.1 · min 32 (default) | 83.11% | 0.0303 | 748 | 0.0288 | 0.0954 | 0.0372 | 0.239 |
| Eidos v1.0.0 (default full search) | 95.67% | 0.1947 | 861 | 0.0314 | 0.1430 | 0.0497 | 0.425 |
| AprilTag 3 · full res. (decimate 1) | 99.89% | 24.14 | 899 | 0.0504 | 0.2693 | 0.0832 | 0.687 |
| ArUco Nano | 98.00% | 0.3196 | 882 | 0.0488 | 0.2403 | 0.0935 | 14.665 |
| Locus | 98.56% | 2.807 | 887 | 0.0678 | 0.9326 | 0.2767 | 1.445 |
| OpenCV ArUco subpix (Basler consensus only) | 98.00% | 1.549 | 882 | 0.3989 | 1.1789 | 0.5299 | 1.719 |

### vk: 9,991 tags, 4,113 frames

| Series | Recall | ms/frame | matched | median | p95 | mean | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 98.27% | 0.0854 | 9,818 | 0.0189 | 0.0798 | 0.0321 | 33.320 |
| NAPA 1.0 · min 22 (default) | 98.56% | 0.1104 | 9,847 | 0.0188 | 0.0794 | 0.0287 | 0.358 |
| NAPA 1.0 · min 16 | 98.66% | 0.1759 | 9,857 | 0.0190 | 0.0799 | 0.0289 | 0.358 |
| NAPA v0.6.2 · min 22 (default) | 98.28% | 0.1345 | 9,819 | 0.0188 | 0.0813 | 0.0295 | 1.428 |
| NAPA v0.5.1 · min 22 | 98.21% | 0.1325 | 9,812 | 0.0228 | 0.0940 | 0.0353 | 12.142 |
| NAPA v0.5.1 · min 32 (default) | 97.95% | 0.0982 | 9,786 | 0.0227 | 0.0946 | 0.0372 | 33.261 |
| Eidos v1.0.0 (default full search) | 99.11% | 0.6949 | 9,902 | 0.0215 | 0.0816 | 0.0668 | 56.347 |
| AprilTag 3 · full res. (decimate 1) | 96.85% | 65.81 | 9,676 | 0.0383 | 0.1413 | 0.0609 | 5.038 |
| ArUco Nano | 95.54% | 1.240 | 9,545 | 0.0391 | 0.1979 | 0.2084 | 16.764 |
| Locus | 93.63% | 8.409 | 9,355 | 0.0426 | 0.2326 | 0.1577 | 25.471 |
| OpenCV ArUco subpix (Basler consensus only) | 94.63% | 7.121 | 9,454 | 0.3179 | 0.9865 | 0.6049 | 55.811 |

## Figure 3: corner error on hard frames

![Dumbbell chart of worst-corner error in pixels per matched tag on the overexposed (312 tags) and motion-blur (299 tags) subsets of the public synthetic benchmark, showing median and 95th percentile for NAPA 1.0, NAPA v0.6.2, NAPA v0.5.1, Eidos v1.0.0, AprilTag full resolution, ArUco Nano, and Locus, with ArUco Nano and Locus 95th percentiles off scale on motion blur.](hard-frame-corner-error.png)

Frames come from the public synthetic benchmark (`zwatx/napa-apriltag-benchmark`, revision
`5d096f731fbdda63db6208d9c38d4350f3728c65`, split `main`), using the overexposed and motion-blur scenarios (frames with
tags). Scoring uses the same worst-corner metric as Figure 2: match by tag ID (first detection of an ID wins), worst
corner over the best of 8 corner orders. The figure plots each detector's own matched tags, so rows cover slightly
different tag sets; the last column scores only the tags every plotted detector matched. All detectors use their Figure
1–2 settings.

### overexposed: 312 tags on 150 frames (286 matched by every detector)

| Series | matched | false | median | p95 | max | common tags: median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 312 / 312 | 0 | 0.0595 | 0.2681 | 0.422 | 0.0580 / 0.2650 |
| NAPA 1.0 · min 22 (default) | 312 / 312 | 0 | 0.0613 | 0.2708 | 0.434 | 0.0606 / 0.2661 |
| NAPA 1.0 · min 16 | 312 / 312 | 0 | 0.0605 | 0.2692 | 0.420 | 0.0575 / 0.2617 |
| NAPA v0.6.2 · min 22 (default) | 312 / 312 | 0 | 0.0738 | 0.3443 | 0.434 | 0.0735 / 0.3304 |
| NAPA v0.5.1 · min 22 | 312 / 312 | 0 | 0.0880 | 0.3712 | 0.667 | 0.0874 / 0.3620 |
| NAPA v0.5.1 · min 32 (default) | 312 / 312 | 0 | 0.0894 | 0.3721 | 0.673 | 0.0881 / 0.3634 |
| Eidos v1.0.0 (default full search) | 312 / 312 | 0 | 0.0347 | 0.1202 | 0.283 | 0.0337 / 0.1216 |
| AprilTag 3 · full res. (decimate 1) | 312 / 312 | 0 | 0.3163 | 0.4694 | 0.595 | 0.3071 / 0.4537 |
| ArUco Nano | 312 / 312 | 0 | 0.3177 | 0.4709 | 0.599 | 0.3065 / 0.4638 |
| Locus | 286 / 312 | 0 | 0.0667 | 0.3326 | 0.489 | 0.0667 / 0.3326 |

### motion-blur: 299 tags on 150 frames (295 matched by every detector)

| Series | matched | false | median | p95 | max | common tags: median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NAPA 1.0 · min 32 | 299 / 299 | 0 | 0.0165 | 0.1124 | 0.965 | 0.0162 / 0.0975 |
| NAPA 1.0 · min 22 (default) | 299 / 299 | 0 | 0.0160 | 0.1058 | 0.928 | 0.0158 / 0.0906 |
| NAPA 1.0 · min 16 | 299 / 299 | 0 | 0.0164 | 0.1058 | 0.873 | 0.0163 / 0.0916 |
| NAPA v0.6.2 · min 22 (default) | 299 / 299 | 0 | 0.0163 | 0.1360 | 0.764 | 0.0162 / 0.1257 |
| NAPA v0.5.1 · min 22 | 298 / 299 | 0 | 0.0193 | 0.3180 | 2.860 | 0.0192 / 0.2904 |
| NAPA v0.5.1 · min 32 (default) | 298 / 299 | 0 | 0.0189 | 0.2393 | 3.391 | 0.0185 / 0.1860 |
| Eidos v1.0.0 (default full search) | 297 / 299 | 0 | 0.0175 | 0.2338 | 5.559 | 0.0175 / 0.2031 |
| AprilTag 3 · full res. (decimate 1) | 299 / 299 | 0 | 0.0542 | 0.3390 | 2.349 | 0.0535 / 0.3024 |
| ArUco Nano | 297 / 299 | 0 | 0.1605 | 0.9973 | 3.366 | 0.1553 / 0.9689 |
| Locus | 296 / 299 | 0 | 0.4844 | 3.4498 | 8.669 | 0.4776 / 3.4513 |

## Method

### Timing

- **Native calls (NAPA releases and Eidos):** one native detect call on a greyscale frame already in memory, timed with
  `CLOCK_MONOTONIC` around the call alone. Copying the frame into a reused buffer sits outside the timer, and no Python
  is involved. Each NAPA release loads its own built library and replays the exact native calls made by that release's
  Python `Detector` for the given settings. Both read the same raw frame streams, so they time identical pixels.
- **Warm call:** every stream runs each frame twice in a row. The second call is reported. Detections from the first and
  second calls are identical for every runner.
- **Peers (AprilTag 3, ArUco Nano, Locus, OpenCV subpix):** timed through Python bindings using the same protocol as the
  November runs. In one Python process, backends alternate per frame, each runs twice per frame, and the warm call's
  `perf_counter_ns` wall time is recorded. This adds a few microseconds of Python/ctypes overhead that the native runs
  do not pay.
- **Process isolation and rounds:** each NAPA release and Eidos runs in its own process on CPU 2 over the same frames
  (frame SHA-256 verified against the pack labels before each run). Each of the 5 rounds runs every runner over every
  pack, reversing runner order on odd rounds and rotating order per 300-frame chunk. The reported figure is the median
  over images of the per-image median across rounds. For Figure 3, detections come from the warm call and were checked
  across 1 to 5 rounds per series.

### Scoring

- **range, vk, bd-hard:** scored with the November rules, verified by re-scoring the November outputs with exact
  reproduction for all NAPA (`min_tag_px` 16, 22, 32) and peer rows.
  - `range` (900 frames, 900 tags, including 450 frames from `zwatx/napa-apriltag-benchmark` v1.1.0 range split matched
    by SHA-256): match by tag ID; worst-corner error over the best of 8 corner orderings.
  - `vk` (4,113 frames, 9,991 tags): match by tag ID with worst corner under 0.25 × tag size, closest match removed
    first.
  - `bd-hard` (780 frames, 2,389 tags): a detection matches a truth tag when its centre is within 0.75 tag sides (recall
    only).
- **Basler (585 frames: 297 test + 288 held-back):** no ground truth. A consensus tag is an ID reported by at least 2 of
  AprilTag 3, ArUco Nano, and OpenCV ArUco subpix on that frame; "Found" counts whether the series reports that ID.
  Consensus is not truth: tags all three miss cannot count, and those three peers are favoured by construction.

## Checks that ran

- Native replay matches each NAPA release's Python package exactly (same IDs and bit-identical corners) for every
  configuration and pack.
- Peer detections are bit-identical to the November run on every frame of every pack.
- Detections are identical between first and warm calls and across every round on disk (5 rounds for Figures 1–2;
  1–5 rounds for Figure 3) for every runner and pack.

## Caveats

- **Single-core x86 timing:** all numbers here come from one pinned laptop core. See the
  [Raspberry Pi 5 v1.0.0 A/B report](../2026-12-20_pi_v1_release_ab/report.md) for Raspberry Pi 5 measurements.
- **Round-to-round drift and tied pairs:** timing was pinned to CPU 2 with nothing else pinned there, but other work ran
  on the host, so absolute times drifted between rounds while within-round ratios stayed stable to about 5%. Pairs whose
  per-round median order flipped between rounds should be treated as tied:
  - `range`: NAPA 1.0 · min 32 vs. NAPA v0.5.1 · min 32, and NAPA 1.0 · min 16 vs. NAPA v0.6.2 · min 22.
  - `vk`: NAPA v0.6.2 · min 22 vs. NAPA v0.5.1 · min 22.
  Every other plotted pair kept the same order in all 5 rounds on every pack. Range frames take about 0.03 ms, where
  round-to-round spread is 19–28%.
- **Locus on Basler:** Locus finds 0 Basler consensus tags (0.00%); it is plotted at the bottom edge of Figure 1 and
  marked off scale.
