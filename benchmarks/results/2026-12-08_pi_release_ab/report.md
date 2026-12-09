# Raspberry Pi 5: release 0.6.2 against `e6e1ddb`, 8 December

Both builds ran on the same Raspberry Pi 5 in one paired run. Each frame goes through both builds in a fresh random
order per call: one warm-up call and 3 timed calls each, and a frame counts the median of its 3. One run pins one core
with 1 worker thread, the other uses 4 threads on 4 cores. Settings are `tag36h11`, `split_touching="auto"`,
`max_detections=1024` and the other public defaults, at `min_tag_px` 22 (default) and 8. `ed3d268`, the next commit,
refactors `e6e1ddb` without changing its output: a second paired run found identical detections on every frame, with
geometric-mean time within 0.5%. `summary.json.gz` has every dataset, its means, 99th percentiles and detection
counts.

| Setting | Threads | Datasets | Mean time against 0.6.2, geometric mean | Faster on mean | Faster on p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `min_tag_px` 22 | 1 | 26 | -13.3% | 26/26 | 26/26 |
| `min_tag_px` 8 | 1 | 26 | -14.8% | 26/26 | 26/26 |
| `min_tag_px` 22 | 4 | 26 | -44.6% | 26/26 | 26/26 |
| `min_tag_px` 8 | 4 | 26 | -37.2% | 26/26 | 26/26 |

Four datasets at the default setting, median ms per frame:

| Dataset | Frames | Matched tags / labels, or outputs | 0.6.2, 1 thread | `e6e1ddb`, 1 thread | 0.6.2, 4 threads | `e6e1ddb`, 4 threads |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Robot-camera captures | 297 | 690 outputs (0.6.2: 684) | 1.276 | 1.186 | 1.092 | 0.684 |
| FRC footage | 188 | 351 outputs (0.6.2: 346) | 1.805 | 1.698 | 1.482 | 0.993 |
| Locus AprilGrid renders | 200 | 2,767 / 2,916 (0.6.2: 2,767) | 5.837 | 5.134 | 4.393 | 2.662 |
| ICRA forward renders | 50 | 4,391 / 7,700 (0.6.2: 4,256) | 10.628 | 8.446 | 9.828 | 3.495 |

The footage rows have no hand labels, so they count outputs. The board renders are subsets of the laptop
sets (200 and 50 frames).
