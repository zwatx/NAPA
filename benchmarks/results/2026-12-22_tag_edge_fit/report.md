# Tag edge fit benchmark report, 22 December

This report measures `fit_tag_edges=True` at commit `c360a33`, merged to master after v1.0.0 and not yet released. The
option is experimental, tag36h11 only and off by default. With it off, detections and corners are identical to v1.0.0
on every laptop frame here. Raw data is in [`summary.json.gz`](summary.json.gz).

- It finds the same tags with the same IDs, and only changes corners.
- On rendered frames, median and p95 corner error drop in all 17 scenarios of the public benchmark. Overexposed and
  motion-blurred tags have the largest p95 drops.
- It costs time for every tag. On a Raspberry Pi 5 core, FRC footage (`real`) takes 16% longer and robot-camera footage
  (`basler-test`) 43% longer. Frames full of tags can take 4 to 6 times as long.
- Real footage has no exact corners to score against, so no gain is shown there.

Everything uses `min_tag_px=22`, the default, unless a row says otherwise.

## Corner error on hard frames

![Dumbbell chart of median and 95th percentile worst-corner error on overexposed (312 tags) and motion-blurred (299 tags) synthetic frames for NAPA with the edge fit, NAPA 1.0, NAPA v0.6.2, AprilTag full resolution, ArUco Nano, and Locus.](hard-frame-corner-error.png)

## Corner error by scenario

Public synthetic benchmark (`zwatx/napa-apriltag-benchmark` v1.1.0, `main` split, its 2,550 frames with tags).
Worst-corner error per matched tag, median / p95 / max in px. Both settings found the same 5,520 of 5,521 tags with no
false detections.

| Scenario | Tags | NAPA 1.0 | Edge fit |
| --- | ---: | ---: | ---: |
| all | 5,521 | 0.0165 / 0.0739 / 0.928 | 0.0075 / 0.0305 / 0.190 |
| blur | 282 | 0.0172 / 0.0643 / 0.315 | 0.0081 / 0.0286 / 0.090 |
| busy-background | 286 | 0.0112 / 0.0491 / 0.167 | 0.0047 / 0.0227 / 0.167 |
| dark-background | 308 | 0.0125 / 0.0510 / 0.129 | 0.0058 / 0.0215 / 0.121 |
| frame-edge | 295 | 0.0124 / 0.0535 / 0.091 | 0.0053 / 0.0229 / 0.074 |
| jpeg | 304 | 0.0305 / 0.0635 / 0.109 | 0.0137 / 0.0339 / 0.066 |
| large-tags | 150 | 0.0114 / 0.0479 / 0.097 | 0.0028 / 0.0100 / 0.065 |
| low-contrast | 309 | 0.0177 / 0.0543 / 0.115 | 0.0083 / 0.0227 / 0.082 |
| many-tags | 906 | 0.0118 / 0.0546 / 0.179 | 0.0053 / 0.0242 / 0.179 |
| motion-blur | 299 | 0.0160 / 0.1058 / 0.928 | 0.0109 / 0.0390 / 0.068 |
| noise | 314 | 0.0320 / 0.0716 / 0.133 | 0.0142 / 0.0440 / 0.123 |
| noise-free | 310 | 0.0102 / 0.0511 / 0.124 | 0.0035 / 0.0180 / 0.109 |
| one-tag | 150 | 0.0112 / 0.0433 / 0.127 | 0.0045 / 0.0123 / 0.092 |
| overexposed | 312 | 0.0613 / 0.2708 / 0.434 | 0.0081 / 0.0312 / 0.150 |
| small-tags | 373 | 0.0212 / 0.0809 / 0.171 | 0.0107 / 0.0472 / 0.110 |
| steep-angle | 317 | 0.0149 / 0.0534 / 0.190 | 0.0066 / 0.0198 / 0.190 |
| underexposed | 304 | 0.0333 / 0.0792 / 0.167 | 0.0152 / 0.0343 / 0.126 |
| uneven-light | 302 | 0.0133 / 0.0439 / 0.117 | 0.0073 / 0.0218 / 0.064 |

## Corner error on ordinary frames

![Dumbbell chart of median and 95th percentile worst-corner error on the small-tag range test (900 tags) and vkapriltag (9,991 tags) for NAPA with the edge fit, NAPA 1.0, NAPA v0.6.2, AprilTag full resolution, ArUco Nano, and Locus.](detector-corner-error.png)

The fit roughly halves median and p95 error on `vkapriltag`. On the small-tag range test it lowers the median but barely
moves p95.

## Tags found and time on one laptop core

![Scatter plot of tags found against median detection time on the small-tag range test, bd-cudatag Hard, and robot-mounted Basler frames for NAPA with the edge fit, NAPA 1.0, NAPA v0.6.2, AprilTag full resolution, ArUco Nano, and Locus.](mintag-tradeoff.png)

One pinned core of an Intel i7-12700H. The tables below report NAPA 1.0 and the edge fit from the same run. The figure
takes every other series, including NAPA 1.0, from the [20 December run](../2026-12-20_v1_release/report.md), where
NAPA 1.0 ran 3 to 6% faster than in this run.

Small-tag range test:

| Series | Found | Recall | ms/frame | median px | p95 px | max px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NAPA 1.0 | 894 / 900 | 99.33% | 0.0338 | 0.0294 | 0.1074 | 0.447 |
| Edge fit | 894 / 900 | 99.33% | 0.0751 | 0.0165 | 0.0998 | 0.447 |
| Edge fit, `min_tag_px=16` | 900 / 900 | 100.00% | 0.0887 | 0.0169 | 0.1007 | 0.451 |

`bd-cudatag Hard`:

| Series | Found | Recall | ms/frame |
| --- | ---: | ---: | ---: |
| NAPA 1.0 | 2,360 / 2,389 | 98.79% | 0.1500 |
| Edge fit | 2,360 / 2,389 | 98.79% | 0.3245 |
| Edge fit, `min_tag_px=16` | 2,365 / 2,389 | 99.00% | 0.5080 |

`vkapriltag`:

| Series | Found | Recall | ms/frame | median px | p95 px | max px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NAPA 1.0 | 9,847 / 9,991 | 98.56% | 0.1159 | 0.0188 | 0.0794 | 0.358 |
| Edge fit | 9,847 / 9,991 | 98.56% | 0.2263 | 0.0092 | 0.0424 | 0.287 |
| Edge fit, `min_tag_px=16` | 9,857 / 9,991 | 98.66% | 0.3040 | 0.0092 | 0.0426 | 0.263 |

Robot-mounted Basler, 2-of-3 consensus tags:

| Series | Found | Recall | ms/frame |
| --- | ---: | ---: | ---: |
| NAPA 1.0 | 1,250 / 1,259 | 99.29% | 0.4963 |
| Edge fit | 1,250 / 1,259 | 99.29% | 0.6890 |
| Edge fit, `min_tag_px=16` | 1,253 / 1,259 | 99.52% | 1.4151 |

## Raspberry Pi 5

Mean ms per frame with the option off and on, from one run of the A/B scorecard over 26 datasets. Over the 23 datasets
with tags, frame time rises by a geometric mean of 81% on one core and 59% with four threads.

| Dataset | Frames | Tags read | 1 core, off | 1 core, on | 4 threads, off | 4 threads, on | Corner p95 px, off → on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `own` | 1,500 | 3,707 | 0.754 | 1.141 (+51%) | 0.467 | 0.665 (+42%) | 0.086 → 0.051 |
| `range` | 450 | 446 | 0.118 | 0.196 (+66%) | 0.148 | 0.230 (+55%) | 0.101 → 0.096 |
| `stress` | 300 | 2,260 | 1.485 | 2.449 (+65%) | 0.763 | 1.068 (+40%) | 0.090 → 0.062 |
| `bd-hard` | 390 | 1,190 | 0.475 | 0.934 (+96%) | 0.329 | 0.575 (+75%) | |
| `bd-scenes` | 128 | 1,024 | 0.774 | 3.641 (+370%) | 0.473 | 1.275 (+169%) | |
| `drive-test` | 194 | 430 | 0.601 | 0.881 (+47%) | 0.409 | 0.572 (+40%) | |
| `drive-valid` | 549 | 1,211 | 0.598 | 0.867 (+45%) | 0.408 | 0.569 (+40%) | |
| `rf-test` | 258 | 444 | 0.470 | 0.656 (+39%) | 0.299 | 0.422 (+41%) | |
| `rf-valid` | 259 | 389 | 0.437 | 0.608 (+39%) | 0.280 | 0.398 (+42%) | |
| `fresh` | 120 | 0 | 0.333 | 0.334 (+0%) | 0.198 | 0.201 (+1%) | |
| `indoor` | 268 | 0 | 0.294 | 0.296 (+1%) | 0.202 | 0.205 (+2%) | |
| `real` | 188 | 356 | 1.492 | 1.732 (+16%) | 0.910 | 1.102 (+21%) | |
| `frc-more` | 500 | 987 | 1.472 | 1.714 (+16%) | 0.894 | 1.081 (+21%) | |
| `gopro` | 520 | 2,579 | 2.475 | 3.021 (+22%) | 1.378 | 1.650 (+20%) | |
| `penn-tango-top` | 521 | 244 | 0.215 | 0.231 (+7%) | 0.167 | 0.184 (+10%) | |
| `penn-tango-bottom` | 391 | 1,636 | 1.777 | 2.486 (+40%) | 1.080 | 1.419 (+31%) | |
| `penn-visensor` | 745 | 513 | 0.353 | 0.420 (+19%) | 0.241 | 0.299 (+24%) | |
| `icra` | 50 | 4,787 | 8.553 | 18.138 (+112%) | 5.267 | 7.716 (+47%) | 0.286 → 0.292 |
| `icra-circle` | 61 | 7,934 | 7.903 | 46.093 (+483%) | 3.602 | 13.371 (+271%) | 0.275 → 0.294 |
| `icra-random` | 67 | 6,934 | 7.572 | 36.807 (+386%) | 3.453 | 10.987 (+218%) | 0.065 → 0.066 |
| `icra-rotation` | 61 | 9,394 | 8.950 | 51.021 (+470%) | 3.915 | 14.626 (+274%) | 0.064 → 0.064 |
| `locus` | 200 | 2,892 | 5.859 | 8.121 (+39%) | 3.941 | 4.677 (+19%) | 0.333 → 0.334 |
| `vk` | 1,029 | 2,487 | 0.428 | 0.815 (+91%) | 0.356 | 0.570 (+60%) | 0.076 → 0.042 |
| `basler-test` | 297 | 694 | 1.091 | 1.559 (+43%) | 0.694 | 0.954 (+37%) | |
| `basler-bg` | 300 | 0 | 0.581 | 0.591 (+2%) | 0.463 | 0.462 (-0%) | |
| `basler-test-crop` | 297 | 695 | 0.963 | 1.422 (+48%) | 0.610 | 0.863 (+41%) | |

The cost follows the number of tags. FRC, robot-camera and GoPro frames pay 0.1 to 0.2 ms per tag on one core. The
largest slowdowns are on `icra-circle`, `icra-random` and `icra-rotation`, with 100 to 155 tags per frame, and
`bd-scenes`, with 8 per frame. Even when a tag's fit is refused, the attempt still costs time. Corner p95 gets slightly
worse on `icra` and `icra-circle`, whose tag artwork has uneven cells.

## Method

- **Laptop:** the same frames, scoring, native timing and warm-call protocol as the
  [v1.0.0 report](../2026-12-20_v1_release/report.md#method), with 5 rounds for the timed datasets and 2 for the public
  benchmark. Library built from `c360a33` with gcc 15.2.0 (`napa_core.c` sha256
  `f980018948887187953b5ec6fb7d0874a269f0761e374114b61e0ea8a2fa322c`).
- **Raspberry Pi 5:** `python -m benchmarks.master ab ... --settings default,edges`, 3 timed calls per frame, 1 and 4
  threads, 9,643 frames. Each corner p95 is over the labelled tags found.
- **Checks:** first and warm calls, and every laptop round, gave identical detections. The native replay matched the
  Python package exactly on every frame. With the option off, laptop corners matched v1.0.0
  bit for bit.

## Limits

- One laptop core and one Raspberry Pi 5. Other work ran on the laptop, so its absolute times drift by a few percent.
- The corner results are all on rendered frames.
- Corner error can get worse on tags with uneven cells. See [Tag edge fit](../../../docs/detection.md#tag-edge-fit) for
  this and the lens limits.
