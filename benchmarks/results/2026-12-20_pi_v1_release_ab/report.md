# Raspberry Pi 5: release 0.6.2 against 1.0.0, 20 December

Both builds — release v0.6.2 (`a9311ea`) and v1.0.0 (`2671c57`) — ran on the same Raspberry Pi 5 in one paired run
(`benchmarks.master ab`). Each frame goes through both builds in a fresh random order per call: one warm-up call and 3
timed calls each, and a frame counts the median of its 3. One run pins one core (CPU 3) with 1 worker thread; the other
uses 4 threads on 4 cores (CPUs 0–3). Settings are `tag36h11`, `split_touching="auto"`, `max_detections=1024`, and the
other public defaults, at `min_tag_px` 22 (default) and 8. Full per-dataset tables sit in
[`scorecard-t1.md`](scorecard-t1.md) (1 thread) and [`scorecard-t4.md`](scorecard-t4.md) (4 threads); raw data sits in
[`summary.json.gz`](summary.json.gz).

| Setting | Threads | Datasets | Mean time against 0.6.2, geometric mean | Faster on mean | Faster on p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `min_tag_px` 22 | 1 | 26 | -20.3% | 26/26 | 25/26 |
| `min_tag_px` 8 | 1 | 26 | -24.5% | 26/26 | 26/26 |
| `min_tag_px` 22 | 4 | 26 | -46.1% | 26/26 | 26/26 |
| `min_tag_px` 8 | 4 | 26 | -40.2% | 26/26 | 26/26 |

At `min_tag_px=22` on 1 thread, the single p99 regression is `rf-valid` (+0.4%; its mean time is -5.9%). Across all
labelled datasets in all four cases, v1.0.0 lost 0 tags and added 0 new wrong IDs, gaining 1,396 tags at `min_tag_px=22`
and 2,179 tags at `min_tag_px=8`.

Four datasets at the default setting (`min_tag_px=22`), mean ms per frame (base mean ms and v1.0.0 change from the
scorecards; v1.0.0 mean ms from `summary.json.gz`):

| Dataset | Frames | Matched tags / labels, or outputs | 0.6.2, 1 thread | 1.0.0, 1 thread | 0.6.2, 4 threads | 1.0.0, 4 threads |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Robot-camera captures (`basler-test`) | 297 | 694 outputs (0.6.2: 684) | 1.345 | 1.108 (-17.6%) | 1.173 | 0.674 (-42.5%) |
| FRC footage (`real`) | 188 | 356 outputs (0.6.2: 346) | 1.688 | 1.468 (-13.0%) | 1.412 | 0.879 (-37.7%) |
| Locus AprilGrid renders (`locus`) | 200 | 2,875 / 2,916 (0.6.2: 2,767) | 9.333 | 5.881 (-37.0%) | 8.154 | 3.928 (-51.8%) |
| ICRA forward renders (`icra`) | 50 | 4,787 / 7,700 (0.6.2: 4,256) | 12.336 | 8.499 (-31.1%) | 11.504 | 5.245 (-54.4%) |

The footage rows have no hand labels, so they count outputs. The board renders are subsets of the full sets (200 and 50
frames).

At `min_tag_px=8`, both scorecards flag `REVIEW` for 25 new reads in 16 Locus frames that the labels do not cover. Locus
labels omit board tags cut by the frame edge, so these are reported for review rather than as wrong IDs.
