# CPU comparison — 2026-12-08

2026-12-08: 3,000 main frames, 600 stress frames and 900 range frames, shared by all 16 configurations. Each frame has 1 warm-up and 10 timed calls per detector, seed/order seed 2468/2468, single-threaded on CPU2 of 12th Gen Intel(R) Core(TM) i7-12700H. Timing includes detector calls and adapter conversion, excluding construction, rendering and scoring. Latency percentiles pool timed calls; quality counts each frame once. Speedup is the median of paired per-frame median WPILib time divided by detector time. Found counts match IDs without a geometric gate. Corner order is aligned over cyclic shifts and reflections before measuring error. Corner error is the worst corner per matched tag; its distribution conditions on detection. NAPA's current default is min_tag_px=22, split_touching=auto.

## Main: 3,000 frames

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.301 | 1.823 | 2.555 | 5519/5521 | 1 | 0 |
| NAPA, min_tag_px=16 | 0.490 | 3.209 | 4.053 | 5521/5521 | 1 | 0 |
| NAPA, min_tag_px=32 | 0.239 | 1.360 | 1.972 | 5513/5521 | 1 | 0 |
| AprilTag, WPILib defaults | 10.592 | 38.662 | 43.926 | 4759/5521 | 0 | 0 |
| AprilTag, decimate 2 | 13.915 | 47.833 | 55.099 | 5503/5521 | 3 | 0 |
| AprilTag, full resolution | 54.030 | 191.283 | 210.255 | 5517/5521 | 3 | 0 |
| Locus standard | 8.253 | 23.505 | 31.629 | 5393/5521 | 1 | 0 |
| Locus, decimate 2 | 3.994 | 10.837 | 12.359 | 5419/5521 | 1 | 0 |
| OpenCV ArUco | 13.870 | 83.907 | 137.455 | 5486/5521 | 1 | 0 |
| OpenCV ArUco, subpixel | 13.886 | 84.042 | 137.500 | 5486/5521 | 1 | 0 |
| ArUco3 full | 7.524 | 28.595 | 63.367 | 5402/5521 | 1 | 0 |
| ArUco3, minimum ≈64 px | 2.595 | 9.160 | 14.101 | 4415/5521 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.488 | 13.457 | 19.529 | 5308/5521 | 1 | 0 |
| ArUco Nano | 1.779 | 7.924 | 12.924 | 5517/5521 | 0 | 0 |
| RapidTag | 4.343 | 19.077 | 36.695 | 4167/5521 | 19 | 0 |
| RapidTag, subpixel | 4.334 | 19.089 | 36.437 | 4167/5521 | 19 | 0 |

| Detector | Median paired speedup vs WPILib | Corner median / p95 / max px |
| --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 23.74× | 0.017 / 0.075 / 0.764 |
| NAPA, min_tag_px=16 | 15.04× | 0.017 / 0.074 / 0.678 |
| NAPA, min_tag_px=32 | 28.90× | 0.017 / 0.074 / 0.578 |
| AprilTag, WPILib defaults | 1.00× | 0.099 / 0.303 / 7.551 |
| AprilTag, decimate 2 | 0.80× | 0.043 / 0.305 / 2.034 |
| AprilTag, full resolution | 0.21× | 0.042 / 0.246 / 2.349 |
| Locus standard | 1.28× | 0.044 / 0.288 / 16.575 |
| Locus, decimate 2 | 2.40× | 0.044 / 0.281 / 20.826 |
| OpenCV ArUco | 0.55× | 0.987 / 1.601 / 13.631 |
| OpenCV ArUco, subpixel | 0.55× | 0.289 / 0.740 / 13.631 |
| ArUco3 full | 1.15× | 0.986 / 1.616 / 13.631 |
| ArUco3, minimum ≈64 px | 3.14× | 0.282 / 0.681 / 17.448 |
| ArUco3, minimum ≈32 px | 2.22× | 0.284 / 1.014 / 21.118 |
| ArUco Nano | 4.83× | 0.044 / 0.316 / 15.893 |
| RapidTag | 1.97× | 1.000 / 1.770 / 13.631 |
| RapidTag, subpixel | 1.97× | 0.294 / 0.814 / 10.630 |

## Stress: 600 frames

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.647 | 2.598 | 3.028 | 4540/4577 | 0 | 0 |
| NAPA, min_tag_px=16 | 1.163 | 4.451 | 5.739 | 4577/4577 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.529 | 2.068 | 2.529 | 4441/4577 | 0 | 0 |
| AprilTag, WPILib defaults | 10.411 | 37.994 | 41.018 | 3011/4577 | 0 | 0 |
| AprilTag, decimate 2 | 14.947 | 50.034 | 58.580 | 4443/4577 | 1 | 0 |
| AprilTag, full resolution | 53.494 | 194.370 | 209.632 | 4577/4577 | 1 | 0 |
| Locus standard | 12.710 | 32.390 | 35.446 | 4525/4577 | 0 | 0 |
| Locus, decimate 2 | 5.792 | 17.185 | 19.691 | 4402/4577 | 0 | 0 |
| OpenCV ArUco | 32.604 | 116.458 | 125.330 | 4533/4577 | 0 | 0 |
| OpenCV ArUco, subpixel | 32.710 | 116.258 | 125.328 | 4533/4577 | 0 | 0 |
| ArUco3 full | 20.026 | 104.546 | 111.060 | 4070/4577 | 0 | 0 |
| ArUco3, minimum ≈64 px | 4.776 | 21.243 | 23.252 | 2330/4577 | 0 | 0 |
| ArUco3, minimum ≈32 px | 7.892 | 23.520 | 27.883 | 4043/4577 | 0 | 0 |
| ArUco Nano | 4.437 | 17.883 | 19.078 | 4561/4577 | 0 | 0 |
| RapidTag | 10.856 | 79.935 | 87.836 | 3354/4577 | 26 | 0 |
| RapidTag, subpixel | 10.957 | 79.976 | 88.028 | 3354/4577 | 26 | 0 |

| Detector | Median paired speedup vs WPILib | Corner median / p95 / max px |
| --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 13.18× | 0.017 / 0.090 / 1.587 |
| NAPA, min_tag_px=16 | 6.39× | 0.017 / 0.090 / 0.341 |
| NAPA, min_tag_px=32 | 18.07× | 0.017 / 0.090 / 0.549 |
| AprilTag, WPILib defaults | 1.00× | 0.113 / 0.226 / 0.472 |
| AprilTag, decimate 2 | 0.75× | 0.041 / 0.128 / 2.534 |
| AprilTag, full resolution | 0.20× | 0.042 / 0.136 / 0.595 |
| Locus standard | 0.87× | 0.043 / 0.483 / 9.694 |
| Locus, decimate 2 | 1.75× | 0.042 / 0.308 / 9.500 |
| OpenCV ArUco | 0.30× | 0.936 / 1.290 / 37.062 |
| OpenCV ArUco, subpixel | 0.30× | 0.294 / 0.820 / 39.242 |
| ArUco3 full | 0.41× | 0.934 / 1.286 / 37.062 |
| ArUco3, minimum ≈64 px | 1.99× | 0.268 / 0.446 / 17.000 |
| ArUco3, minimum ≈32 px | 1.62× | 0.268 / 0.489 / 17.000 |
| ArUco Nano | 1.93× | 0.042 / 0.135 / 18.688 |
| RapidTag | 0.73× | 0.937 / 1.293 / 37.062 |
| RapidTag, subpixel | 0.73× | 0.287 / 0.698 / 39.242 |

## Range: 900 frames

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.089 | 0.149 | 0.180 | 894/900 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.110 | 0.170 | 0.201 | 900/900 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.081 | 0.143 | 0.175 | 826/900 | 0 | 0 |
| AprilTag, WPILib defaults | 4.873 | 5.738 | 6.128 | 263/900 | 0 | 0 |
| AprilTag, decimate 2 | 6.084 | 7.353 | 7.930 | 719/900 | 0 | 0 |
| AprilTag, full resolution | 23.200 | 27.552 | 28.780 | 899/900 | 0 | 0 |
| Locus standard | 2.783 | 3.037 | 3.149 | 887/900 | 0 | 0 |
| Locus, decimate 2 | 1.236 | 1.448 | 1.519 | 688/900 | 0 | 0 |
| OpenCV ArUco | 1.522 | 3.418 | 5.118 | 882/900 | 0 | 0 |
| OpenCV ArUco, subpixel | 1.525 | 3.404 | 5.109 | 882/900 | 0 | 0 |
| ArUco3 full | 0.941 | 1.858 | 1.973 | 420/900 | 0 | 0 |
| ArUco3, minimum ≈64 px | 0.331 | 1.089 | 1.295 | 173/900 | 0 | 0 |
| ArUco3, minimum ≈32 px | 0.359 | 1.251 | 1.383 | 416/900 | 0 | 0 |
| ArUco Nano | 0.374 | 0.478 | 0.560 | 882/900 | 0 | 0 |
| RapidTag | 0.801 | 0.941 | 0.993 | 247/900 | 0 | 0 |
| RapidTag, subpixel | 0.802 | 0.941 | 0.992 | 247/900 | 0 | 0 |

| Detector | Median paired speedup vs WPILib | Corner median / p95 / max px |
| --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 54.84× | 0.029 / 0.107 / 0.448 |
| NAPA, min_tag_px=16 | 44.61× | 0.029 / 0.113 / 0.451 |
| NAPA, min_tag_px=32 | 60.37× | 0.027 / 0.096 / 0.413 |
| AprilTag, WPILib defaults | 1.00× | 0.103 / 0.210 / 0.280 |
| AprilTag, decimate 2 | 0.80× | 0.042 / 0.203 / 2.152 |
| AprilTag, full resolution | 0.21× | 0.050 / 0.269 / 0.687 |
| Locus standard | 1.77× | 0.068 / 0.933 / 1.446 |
| Locus, decimate 2 | 3.94× | 0.050 / 1.199 / 2.209 |
| OpenCV ArUco | 3.20× | 0.918 / 1.241 / 1.494 |
| OpenCV ArUco, subpixel | 3.20× | 0.399 / 1.179 / 1.719 |
| ArUco3 full | 4.86× | 0.916 / 1.235 / 1.493 |
| ArUco3, minimum ≈64 px | 14.84× | 0.273 / 0.368 / 0.420 |
| ArUco3, minimum ≈32 px | 13.12× | 0.265 / 0.369 / 5.149 |
| ArUco Nano | 12.91× | 0.049 / 0.240 / 14.665 |
| RapidTag | 6.03× | 0.904 / 1.233 / 1.493 |
| RapidTag, subpixel | 6.03× | 0.304 / 0.891 / 1.468 |

## Range by size

| Detector / black-square px | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 28 | 32 | 36 | 40 | 48 | 56 | 64 | 72 | 80 | 88 | 96 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 46/50 | 48/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| NAPA, min_tag_px=16 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| NAPA, min_tag_px=32 | 9/50 | 36/50 | 40/50 | 44/50 | 48/50 | 49/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| AprilTag, WPILib defaults | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 26/50 | 39/50 | 48/50 | 50/50 | 50/50 | 50/50 |
| AprilTag, decimate 2 | 4/50 | 8/50 | 9/50 | 20/50 | 33/50 | 45/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| AprilTag, full resolution | 49/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| Locus standard | 44/50 | 48/50 | 46/50 | 49/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| Locus, decimate 2 | 0/50 | 0/50 | 10/50 | 15/50 | 29/50 | 37/50 | 50/50 | 50/50 | 50/50 | 49/50 | 50/50 | 49/50 | 50/50 | 50/50 | 50/50 | 49/50 | 50/50 | 50/50 |
| OpenCV ArUco | 40/50 | 44/50 | 49/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 49/50 |
| OpenCV ArUco, subpixel | 40/50 | 44/50 | 49/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 49/50 |
| ArUco3 full | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 31/50 | 40/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 49/50 |
| ArUco3, minimum ≈64 px | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 32/50 | 44/50 | 48/50 | 49/50 |
| ArUco3, minimum ≈32 px | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 30/50 | 40/50 | 50/50 | 49/50 | 50/50 | 50/50 | 50/50 | 49/50 | 48/50 |
| ArUco Nano | 36/50 | 46/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |
| RapidTag | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 21/50 | 25/50 | 35/50 | 29/50 | 30/50 | 31/50 | 26/50 | 24/50 | 26/50 |
| RapidTag, subpixel | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 21/50 | 25/50 | 35/50 | 29/50 | 30/50 | 31/50 | 26/50 | 24/50 | 26/50 |

## Per-scene main results

### empty, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.028 | 0.052 | 0.071 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.045 | 0.074 | 0.098 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.023 | 0.046 | 0.060 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 5.192 | 6.404 | 6.536 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 6.755 | 8.233 | 8.454 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 27.158 | 30.440 | 31.749 | 0/0 | 0 | 0 |
| Locus standard | 2.533 | 2.783 | 2.984 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 1.003 | 1.113 | 1.183 | 0/0 | 0 | 0 |
| OpenCV ArUco | 0.824 | 1.296 | 1.381 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 0.827 | 1.299 | 1.403 | 0/0 | 0 | 0 |
| ArUco3 full | 0.884 | 1.349 | 1.472 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 0.292 | 0.347 | 0.370 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 0.290 | 0.358 | 0.392 | 0/0 | 0 | 0 |
| ArUco Nano | 0.403 | 0.715 | 0.790 | 0/0 | 0 | 0 |
| RapidTag | 0.743 | 0.984 | 1.021 | 0/0 | 0 | 0 |
| RapidTag, subpixel | 0.742 | 0.964 | 1.036 | 0/0 | 0 | 0 |

### clutter-only, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.189 | 0.385 | 0.433 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.370 | 0.586 | 0.645 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.124 | 0.315 | 0.368 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 3.621 | 4.807 | 4.997 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 5.162 | 7.165 | 7.613 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 18.713 | 24.767 | 25.256 | 0/0 | 0 | 0 |
| Locus standard | 2.947 | 5.323 | 5.528 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 1.461 | 1.946 | 2.060 | 0/0 | 0 | 0 |
| OpenCV ArUco | 13.313 | 89.747 | 122.065 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 13.379 | 89.840 | 121.827 | 0/0 | 0 | 0 |
| ArUco3 full | 2.750 | 21.264 | 27.990 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 0.838 | 2.578 | 9.093 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.185 | 11.705 | 12.837 | 0/0 | 0 | 0 |
| ArUco Nano | 0.823 | 1.452 | 1.521 | 0/0 | 0 | 0 |
| RapidTag | 2.242 | 3.339 | 3.726 | 0/0 | 0 | 0 |
| RapidTag, subpixel | 2.261 | 3.329 | 3.771 | 0/0 | 0 | 0 |

### decoys, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.124 | 0.181 | 0.210 | 0/0 | 1 | 0 |
| NAPA, min_tag_px=16 | 0.212 | 0.291 | 0.323 | 0/0 | 1 | 0 |
| NAPA, min_tag_px=32 | 0.111 | 0.170 | 0.209 | 0/0 | 1 | 0 |
| AprilTag, WPILib defaults | 3.704 | 5.026 | 5.261 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 4.847 | 6.415 | 6.629 | 0/0 | 1 | 0 |
| AprilTag, full resolution | 18.948 | 24.152 | 27.125 | 0/0 | 1 | 0 |
| Locus standard | 2.416 | 2.864 | 3.118 | 0/0 | 1 | 0 |
| Locus, decimate 2 | 1.159 | 1.492 | 1.579 | 0/0 | 1 | 0 |
| OpenCV ArUco | 12.905 | 20.622 | 22.415 | 0/0 | 1 | 0 |
| OpenCV ArUco, subpixel | 12.920 | 20.610 | 22.351 | 0/0 | 1 | 0 |
| ArUco3 full | 6.891 | 11.179 | 13.563 | 0/0 | 1 | 0 |
| ArUco3, minimum ≈64 px | 4.309 | 6.476 | 8.216 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 5.453 | 10.070 | 10.994 | 0/0 | 1 | 0 |
| ArUco Nano | 1.757 | 2.687 | 3.494 | 0/0 | 0 | 0 |
| RapidTag | 1.807 | 2.273 | 2.488 | 0/0 | 1 | 0 |
| RapidTag, subpixel | 1.811 | 2.273 | 2.414 | 0/0 | 1 | 0 |

### one-tag, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.096 | 0.148 | 0.174 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.126 | 0.193 | 0.216 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.090 | 0.137 | 0.160 | 50/50 | 0 | 0 |
| AprilTag, WPILib defaults | 4.505 | 5.519 | 5.806 | 46/50 | 0 | 0 |
| AprilTag, decimate 2 | 5.497 | 6.849 | 7.063 | 50/50 | 0 | 0 |
| AprilTag, full resolution | 21.552 | 26.684 | 28.098 | 50/50 | 0 | 0 |
| Locus standard | 2.927 | 3.165 | 3.416 | 50/50 | 0 | 0 |
| Locus, decimate 2 | 1.408 | 1.553 | 1.644 | 50/50 | 0 | 0 |
| OpenCV ArUco | 2.474 | 5.725 | 6.557 | 50/50 | 0 | 0 |
| OpenCV ArUco, subpixel | 2.452 | 5.729 | 6.537 | 50/50 | 0 | 0 |
| ArUco3 full | 1.622 | 2.667 | 3.188 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈64 px | 0.822 | 1.360 | 1.417 | 39/50 | 0 | 0 |
| ArUco3, minimum ≈32 px | 0.935 | 1.434 | 2.016 | 50/50 | 0 | 0 |
| ArUco Nano | 0.444 | 0.745 | 0.846 | 50/50 | 0 | 0 |
| RapidTag | 0.966 | 1.108 | 1.155 | 27/50 | 0 | 0 |
| RapidTag, subpixel | 0.974 | 1.123 | 1.167 | 27/50 | 0 | 0 |

### many-tags, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.288 | 0.569 | 0.621 | 249/249 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.399 | 0.761 | 0.836 | 249/249 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.269 | 0.449 | 0.489 | 249/249 | 0 | 0 |
| AprilTag, WPILib defaults | 3.450 | 4.902 | 5.288 | 178/249 | 0 | 0 |
| AprilTag, decimate 2 | 4.876 | 6.405 | 7.250 | 249/249 | 0 | 0 |
| AprilTag, full resolution | 17.047 | 22.880 | 25.938 | 249/249 | 0 | 0 |
| Locus standard | 4.058 | 5.394 | 5.767 | 249/249 | 0 | 0 |
| Locus, decimate 2 | 2.813 | 3.750 | 3.968 | 249/249 | 0 | 0 |
| OpenCV ArUco | 16.782 | 73.368 | 106.035 | 248/249 | 0 | 0 |
| OpenCV ArUco, subpixel | 16.812 | 73.585 | 105.849 | 248/249 | 0 | 0 |
| ArUco3 full | 4.672 | 9.631 | 22.346 | 247/249 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.955 | 3.204 | 3.579 | 125/249 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.438 | 6.297 | 12.928 | 246/249 | 0 | 0 |
| ArUco Nano | 0.962 | 1.802 | 1.916 | 249/249 | 0 | 0 |
| RapidTag | 2.113 | 3.257 | 3.392 | 200/249 | 0 | 0 |
| RapidTag, subpixel | 2.132 | 3.255 | 3.359 | 200/249 | 0 | 0 |

### small-tags, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.247 | 0.464 | 0.533 | 131/131 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.374 | 0.667 | 0.729 | 131/131 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.195 | 0.382 | 0.429 | 131/131 | 0 | 0 |
| AprilTag, WPILib defaults | 3.806 | 5.036 | 5.266 | 0/131 | 0 | 0 |
| AprilTag, decimate 2 | 5.898 | 7.067 | 7.674 | 131/131 | 0 | 0 |
| AprilTag, full resolution | 18.477 | 24.849 | 26.541 | 131/131 | 0 | 0 |
| Locus standard | 3.357 | 5.145 | 5.663 | 131/131 | 0 | 0 |
| Locus, decimate 2 | 1.948 | 2.819 | 3.143 | 131/131 | 0 | 0 |
| OpenCV ArUco | 14.445 | 100.298 | 110.321 | 131/131 | 0 | 0 |
| OpenCV ArUco, subpixel | 14.603 | 100.376 | 110.444 | 131/131 | 0 | 0 |
| ArUco3 full | 3.340 | 9.276 | 27.381 | 106/131 | 0 | 0 |
| ArUco3, minimum ≈64 px | 0.811 | 1.840 | 4.232 | 0/131 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.030 | 4.693 | 7.629 | 100/131 | 0 | 0 |
| ArUco Nano | 0.795 | 1.639 | 1.726 | 131/131 | 0 | 0 |
| RapidTag | 2.176 | 3.165 | 3.253 | 84/131 | 0 | 0 |
| RapidTag, subpixel | 2.189 | 3.139 | 3.241 | 84/131 | 0 | 0 |

### large-tags, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.188 | 0.434 | 0.475 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.285 | 0.611 | 0.725 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.153 | 0.362 | 0.398 | 50/50 | 0 | 0 |
| AprilTag, WPILib defaults | 3.397 | 4.404 | 4.931 | 50/50 | 0 | 0 |
| AprilTag, decimate 2 | 4.814 | 6.272 | 6.583 | 50/50 | 0 | 0 |
| AprilTag, full resolution | 18.124 | 22.833 | 24.036 | 50/50 | 0 | 0 |
| Locus standard | 3.103 | 4.448 | 4.619 | 50/50 | 0 | 0 |
| Locus, decimate 2 | 1.861 | 2.400 | 2.900 | 50/50 | 0 | 0 |
| OpenCV ArUco | 10.063 | 69.903 | 123.389 | 50/50 | 0 | 0 |
| OpenCV ArUco, subpixel | 10.141 | 69.829 | 123.310 | 50/50 | 0 | 0 |
| ArUco3 full | 2.809 | 10.690 | 18.693 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.192 | 2.952 | 6.183 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.538 | 8.088 | 11.317 | 50/50 | 0 | 0 |
| ArUco Nano | 0.806 | 1.624 | 1.712 | 50/50 | 0 | 0 |
| RapidTag | 1.949 | 2.931 | 3.034 | 43/50 | 0 | 0 |
| RapidTag, subpixel | 1.948 | 2.949 | 3.040 | 43/50 | 0 | 0 |

### steep-angle, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.216 | 0.466 | 0.543 | 108/109 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.312 | 0.669 | 0.773 | 109/109 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.184 | 0.369 | 0.428 | 106/109 | 0 | 0 |
| AprilTag, WPILib defaults | 3.845 | 4.817 | 5.131 | 71/109 | 0 | 0 |
| AprilTag, decimate 2 | 5.430 | 7.011 | 7.393 | 109/109 | 0 | 0 |
| AprilTag, full resolution | 18.319 | 22.832 | 25.536 | 109/109 | 0 | 0 |
| Locus standard | 3.375 | 5.213 | 5.306 | 109/109 | 0 | 0 |
| Locus, decimate 2 | 1.954 | 3.197 | 3.453 | 106/109 | 0 | 0 |
| OpenCV ArUco | 14.151 | 90.017 | 120.340 | 109/109 | 0 | 0 |
| OpenCV ArUco, subpixel | 14.192 | 89.999 | 120.757 | 109/109 | 0 | 0 |
| ArUco3 full | 3.490 | 16.241 | 24.625 | 109/109 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.431 | 3.958 | 5.759 | 66/109 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.976 | 6.683 | 16.623 | 109/109 | 0 | 0 |
| ArUco Nano | 0.805 | 1.602 | 1.699 | 109/109 | 0 | 0 |
| RapidTag | 2.134 | 3.185 | 3.303 | 97/109 | 0 | 0 |
| RapidTag, subpixel | 2.168 | 3.194 | 3.273 | 97/109 | 0 | 0 |

### blur, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.298 | 0.624 | 0.721 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.410 | 0.847 | 0.927 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.243 | 0.561 | 0.615 | 96/96 | 0 | 0 |
| AprilTag, WPILib defaults | 3.358 | 4.345 | 4.770 | 82/96 | 0 | 0 |
| AprilTag, decimate 2 | 4.714 | 6.021 | 6.264 | 96/96 | 0 | 0 |
| AprilTag, full resolution | 16.578 | 21.513 | 22.756 | 96/96 | 0 | 0 |
| Locus standard | 3.624 | 4.740 | 5.013 | 96/96 | 0 | 0 |
| Locus, decimate 2 | 2.274 | 2.927 | 3.063 | 96/96 | 0 | 0 |
| OpenCV ArUco | 6.174 | 45.701 | 169.585 | 96/96 | 0 | 0 |
| OpenCV ArUco, subpixel | 6.160 | 45.793 | 169.405 | 96/96 | 0 | 0 |
| ArUco3 full | 3.030 | 7.770 | 14.680 | 96/96 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.343 | 2.734 | 3.457 | 69/96 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.873 | 4.531 | 5.489 | 94/96 | 0 | 0 |
| ArUco Nano | 0.906 | 1.558 | 1.789 | 96/96 | 0 | 0 |
| RapidTag | 1.952 | 2.677 | 2.842 | 84/96 | 0 | 0 |
| RapidTag, subpixel | 1.964 | 2.698 | 2.884 | 84/96 | 0 | 0 |

### motion-blur, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.299 | 0.552 | 0.655 | 110/110 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.430 | 0.739 | 0.831 | 110/110 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.261 | 0.495 | 0.730 | 110/110 | 0 | 0 |
| AprilTag, WPILib defaults | 3.621 | 4.759 | 5.001 | 86/110 | 0 | 0 |
| AprilTag, decimate 2 | 4.738 | 6.254 | 6.478 | 110/110 | 0 | 0 |
| AprilTag, full resolution | 16.637 | 22.136 | 23.969 | 110/110 | 0 | 0 |
| Locus standard | 3.666 | 4.953 | 5.090 | 107/110 | 0 | 0 |
| Locus, decimate 2 | 2.251 | 2.921 | 3.096 | 106/110 | 0 | 0 |
| OpenCV ArUco | 8.168 | 35.186 | 62.665 | 101/110 | 0 | 0 |
| OpenCV ArUco, subpixel | 8.553 | 35.438 | 62.700 | 101/110 | 0 | 0 |
| ArUco3 full | 3.479 | 8.812 | 12.473 | 103/110 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.425 | 2.475 | 2.641 | 67/110 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.094 | 5.234 | 7.014 | 104/110 | 0 | 0 |
| ArUco Nano | 0.903 | 1.454 | 1.570 | 108/110 | 0 | 0 |
| RapidTag | 2.078 | 2.844 | 2.990 | 95/110 | 0 | 0 |
| RapidTag, subpixel | 2.124 | 2.823 | 3.008 | 95/110 | 0 | 0 |

### noise, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.243 | 0.533 | 0.610 | 110/110 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.406 | 0.903 | 0.936 | 110/110 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.232 | 0.483 | 0.587 | 110/110 | 0 | 0 |
| AprilTag, WPILib defaults | 3.853 | 5.292 | 5.626 | 94/110 | 0 | 0 |
| AprilTag, decimate 2 | 5.976 | 7.660 | 8.389 | 110/110 | 0 | 0 |
| AprilTag, full resolution | 22.176 | 28.410 | 29.851 | 110/110 | 0 | 0 |
| Locus standard | 3.099 | 5.161 | 5.325 | 110/110 | 0 | 0 |
| Locus, decimate 2 | 2.087 | 2.884 | 3.119 | 110/110 | 0 | 0 |
| OpenCV ArUco | 16.443 | 23.663 | 41.065 | 109/110 | 0 | 0 |
| OpenCV ArUco, subpixel | 16.443 | 23.679 | 41.069 | 109/110 | 0 | 0 |
| ArUco3 full | 10.051 | 13.438 | 14.508 | 106/110 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.029 | 3.585 | 4.391 | 72/110 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.583 | 4.449 | 9.804 | 103/110 | 0 | 0 |
| ArUco Nano | 2.167 | 2.619 | 2.716 | 110/110 | 0 | 0 |
| RapidTag | 6.640 | 9.545 | 10.056 | 87/110 | 1 | 0 |
| RapidTag, subpixel | 6.707 | 9.507 | 10.002 | 87/110 | 1 | 0 |

### uneven-light, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.206 | 0.410 | 0.477 | 98/98 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.292 | 0.597 | 0.666 | 98/98 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.170 | 0.343 | 0.398 | 98/98 | 0 | 0 |
| AprilTag, WPILib defaults | 3.678 | 4.832 | 5.609 | 82/98 | 0 | 0 |
| AprilTag, decimate 2 | 5.234 | 6.704 | 6.960 | 98/98 | 0 | 0 |
| AprilTag, full resolution | 19.992 | 24.064 | 25.147 | 98/98 | 0 | 0 |
| Locus standard | 3.535 | 4.592 | 4.739 | 96/98 | 0 | 0 |
| Locus, decimate 2 | 1.834 | 2.533 | 2.760 | 95/98 | 0 | 0 |
| OpenCV ArUco | 10.978 | 106.632 | 143.434 | 98/98 | 0 | 0 |
| OpenCV ArUco, subpixel | 11.000 | 106.669 | 143.698 | 98/98 | 0 | 0 |
| ArUco3 full | 3.171 | 8.520 | 28.862 | 98/98 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.484 | 2.485 | 3.056 | 73/98 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.817 | 3.973 | 12.009 | 98/98 | 0 | 0 |
| ArUco Nano | 0.791 | 1.296 | 1.384 | 98/98 | 0 | 0 |
| RapidTag | 1.952 | 2.548 | 2.670 | 94/98 | 0 | 0 |
| RapidTag, subpixel | 1.964 | 2.566 | 2.697 | 94/98 | 0 | 0 |

### low-contrast, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.127 | 0.191 | 0.220 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.161 | 0.247 | 0.274 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.115 | 0.176 | 0.207 | 96/96 | 0 | 0 |
| AprilTag, WPILib defaults | 4.738 | 5.633 | 5.844 | 70/96 | 0 | 0 |
| AprilTag, decimate 2 | 5.994 | 7.316 | 7.901 | 88/96 | 0 | 0 |
| AprilTag, full resolution | 22.121 | 26.825 | 27.565 | 92/96 | 0 | 0 |
| Locus standard | 3.132 | 3.591 | 3.703 | 91/96 | 0 | 0 |
| Locus, decimate 2 | 1.664 | 2.065 | 2.181 | 92/96 | 0 | 0 |
| OpenCV ArUco | 3.645 | 6.350 | 7.224 | 96/96 | 0 | 0 |
| OpenCV ArUco, subpixel | 3.647 | 6.408 | 7.236 | 96/96 | 0 | 0 |
| ArUco3 full | 2.040 | 3.811 | 4.538 | 96/96 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.050 | 1.930 | 2.120 | 65/96 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.368 | 4.163 | 4.858 | 87/96 | 0 | 0 |
| ArUco Nano | 0.536 | 0.915 | 1.033 | 94/96 | 0 | 0 |
| RapidTag | 1.086 | 1.363 | 1.470 | 47/96 | 0 | 0 |
| RapidTag, subpixel | 1.092 | 1.365 | 1.489 | 47/96 | 0 | 0 |

### underexposed, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.187 | 0.365 | 0.441 | 110/110 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.294 | 0.561 | 0.646 | 110/110 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.168 | 0.327 | 0.373 | 109/110 | 0 | 0 |
| AprilTag, WPILib defaults | 3.845 | 5.120 | 5.721 | 96/110 | 0 | 0 |
| AprilTag, decimate 2 | 5.575 | 6.918 | 7.156 | 110/110 | 0 | 0 |
| AprilTag, full resolution | 20.541 | 25.330 | 27.058 | 110/110 | 0 | 0 |
| Locus standard | 4.071 | 4.714 | 4.868 | 79/110 | 0 | 0 |
| Locus, decimate 2 | 1.988 | 2.374 | 2.453 | 89/110 | 0 | 0 |
| OpenCV ArUco | 9.012 | 57.438 | 113.494 | 110/110 | 0 | 0 |
| OpenCV ArUco, subpixel | 9.059 | 57.587 | 113.403 | 110/110 | 0 | 0 |
| ArUco3 full | 3.243 | 11.916 | 12.812 | 110/110 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.395 | 3.221 | 3.613 | 78/110 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.781 | 5.090 | 8.611 | 110/110 | 0 | 0 |
| ArUco Nano | 0.905 | 1.272 | 1.458 | 110/110 | 0 | 0 |
| RapidTag | 1.682 | 2.646 | 2.775 | 110/110 | 0 | 0 |
| RapidTag, subpixel | 1.687 | 2.657 | 2.798 | 110/110 | 0 | 0 |

### overexposed, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.235 | 0.451 | 0.514 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.368 | 0.699 | 0.750 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.198 | 0.407 | 0.481 | 100/100 | 0 | 0 |
| AprilTag, WPILib defaults | 1.303 | 2.713 | 3.695 | 82/100 | 0 | 0 |
| AprilTag, decimate 2 | 2.247 | 3.988 | 4.467 | 100/100 | 0 | 0 |
| AprilTag, full resolution | 5.088 | 10.985 | 17.116 | 100/100 | 0 | 0 |
| Locus standard | 2.165 | 4.240 | 4.366 | 92/100 | 0 | 0 |
| Locus, decimate 2 | 1.632 | 2.489 | 3.155 | 92/100 | 0 | 0 |
| OpenCV ArUco | 10.673 | 93.766 | 127.798 | 100/100 | 0 | 0 |
| OpenCV ArUco, subpixel | 10.614 | 94.003 | 128.197 | 100/100 | 0 | 0 |
| ArUco3 full | 2.825 | 11.378 | 42.431 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.407 | 2.663 | 3.129 | 67/100 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.821 | 4.691 | 16.802 | 100/100 | 0 | 0 |
| ArUco Nano | 0.714 | 1.472 | 1.565 | 100/100 | 0 | 0 |
| RapidTag | 2.017 | 3.076 | 3.187 | 100/100 | 0 | 0 |
| RapidTag, subpixel | 2.021 | 3.072 | 3.192 | 100/100 | 0 | 0 |

### jpeg, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.224 | 0.408 | 0.512 | 104/104 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.337 | 0.628 | 0.737 | 104/104 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.184 | 0.349 | 0.391 | 104/104 | 0 | 0 |
| AprilTag, WPILib defaults | 1.328 | 2.642 | 2.874 | 92/104 | 0 | 0 |
| AprilTag, decimate 2 | 2.319 | 3.427 | 3.727 | 104/104 | 0 | 0 |
| AprilTag, full resolution | 5.303 | 9.901 | 10.141 | 104/104 | 0 | 0 |
| Locus standard | 2.427 | 4.275 | 4.823 | 104/104 | 0 | 0 |
| Locus, decimate 2 | 1.857 | 2.565 | 2.745 | 104/104 | 0 | 0 |
| OpenCV ArUco | 8.705 | 58.267 | 64.091 | 104/104 | 0 | 0 |
| OpenCV ArUco, subpixel | 8.661 | 58.223 | 64.116 | 104/104 | 0 | 0 |
| ArUco3 full | 3.755 | 14.683 | 21.252 | 103/104 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.520 | 3.306 | 3.729 | 78/104 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.083 | 7.141 | 11.213 | 102/104 | 0 | 0 |
| ArUco Nano | 0.832 | 1.613 | 1.990 | 104/104 | 0 | 0 |
| RapidTag | 2.468 | 3.207 | 3.315 | 91/104 | 0 | 0 |
| RapidTag, subpixel | 2.497 | 3.259 | 3.340 | 91/104 | 0 | 0 |

### busy-background, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.222 | 0.483 | 0.545 | 102/102 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.329 | 0.670 | 0.738 | 102/102 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.199 | 0.392 | 0.444 | 102/102 | 0 | 0 |
| AprilTag, WPILib defaults | 3.648 | 4.588 | 4.783 | 89/102 | 0 | 0 |
| AprilTag, decimate 2 | 5.238 | 6.520 | 8.159 | 102/102 | 0 | 0 |
| AprilTag, full resolution | 18.381 | 23.731 | 24.047 | 102/102 | 0 | 0 |
| Locus standard | 3.354 | 4.087 | 4.187 | 102/102 | 0 | 0 |
| Locus, decimate 2 | 2.045 | 2.576 | 3.005 | 102/102 | 0 | 0 |
| OpenCV ArUco | 20.505 | 83.535 | 103.760 | 102/102 | 0 | 0 |
| OpenCV ArUco, subpixel | 20.571 | 83.423 | 103.742 | 102/102 | 0 | 0 |
| ArUco3 full | 3.098 | 8.639 | 18.116 | 102/102 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.421 | 2.746 | 4.144 | 71/102 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.826 | 4.991 | 6.534 | 102/102 | 0 | 0 |
| ArUco Nano | 0.782 | 1.075 | 1.446 | 102/102 | 0 | 0 |
| RapidTag | 2.079 | 2.631 | 2.721 | 96/102 | 1 | 0 |
| RapidTag, subpixel | 2.098 | 2.626 | 2.798 | 96/102 | 1 | 0 |

### frame-edge, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.199 | 0.460 | 0.493 | 102/102 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.298 | 0.641 | 0.729 | 102/102 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.169 | 0.377 | 0.415 | 102/102 | 0 | 0 |
| AprilTag, WPILib defaults | 3.516 | 4.827 | 6.054 | 74/102 | 0 | 0 |
| AprilTag, decimate 2 | 5.221 | 6.465 | 7.166 | 102/102 | 0 | 0 |
| AprilTag, full resolution | 18.181 | 23.912 | 25.164 | 102/102 | 0 | 0 |
| Locus standard | 3.319 | 5.112 | 5.289 | 102/102 | 0 | 0 |
| Locus, decimate 2 | 1.914 | 2.614 | 2.776 | 102/102 | 0 | 0 |
| OpenCV ArUco | 9.604 | 81.546 | 112.179 | 97/102 | 0 | 0 |
| OpenCV ArUco, subpixel | 9.600 | 81.568 | 112.285 | 97/102 | 0 | 0 |
| ArUco3 full | 3.178 | 7.737 | 14.666 | 96/102 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.434 | 3.165 | 4.217 | 58/102 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.983 | 6.545 | 12.630 | 96/102 | 0 | 0 |
| ArUco Nano | 0.775 | 1.553 | 1.645 | 102/102 | 0 | 0 |
| RapidTag | 2.118 | 3.154 | 3.282 | 89/102 | 0 | 0 |
| RapidTag, subpixel | 2.121 | 3.168 | 3.292 | 89/102 | 0 | 0 |

### noise-free, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.119 | 0.173 | 0.201 | 98/98 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.158 | 0.223 | 0.265 | 98/98 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.114 | 0.164 | 0.186 | 98/98 | 0 | 0 |
| AprilTag, WPILib defaults | 0.641 | 0.814 | 0.849 | 83/98 | 0 | 0 |
| AprilTag, decimate 2 | 0.682 | 0.856 | 0.889 | 98/98 | 0 | 0 |
| AprilTag, full resolution | 1.753 | 2.127 | 2.215 | 98/98 | 0 | 0 |
| Locus standard | 1.343 | 1.800 | 1.864 | 98/98 | 0 | 0 |
| Locus, decimate 2 | 1.287 | 1.690 | 1.782 | 98/98 | 0 | 0 |
| OpenCV ArUco | 4.335 | 10.180 | 10.339 | 97/98 | 0 | 0 |
| OpenCV ArUco, subpixel | 4.320 | 10.193 | 10.367 | 97/98 | 0 | 0 |
| ArUco3 full | 1.927 | 3.077 | 3.490 | 97/98 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.009 | 2.006 | 2.151 | 71/98 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.230 | 2.279 | 2.471 | 97/98 | 0 | 0 |
| ArUco Nano | 0.458 | 1.068 | 1.171 | 98/98 | 0 | 0 |
| RapidTag | 1.048 | 1.323 | 1.401 | 41/98 | 0 | 0 |
| RapidTag, subpixel | 1.051 | 1.318 | 1.403 | 41/98 | 0 | 0 |

### dark-background, 640x480

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.158 | 0.266 | 0.311 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.232 | 0.404 | 0.502 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.139 | 0.207 | 0.254 | 96/96 | 0 | 0 |
| AprilTag, WPILib defaults | 3.065 | 4.755 | 5.122 | 71/96 | 0 | 0 |
| AprilTag, decimate 2 | 4.051 | 6.347 | 6.677 | 96/96 | 0 | 0 |
| AprilTag, full resolution | 16.547 | 25.207 | 25.852 | 96/96 | 0 | 0 |
| Locus standard | 3.344 | 4.748 | 5.008 | 96/96 | 0 | 0 |
| Locus, decimate 2 | 1.713 | 2.200 | 2.423 | 96/96 | 0 | 0 |
| OpenCV ArUco | 7.363 | 30.120 | 34.994 | 96/96 | 0 | 0 |
| OpenCV ArUco, subpixel | 7.362 | 30.171 | 35.161 | 96/96 | 0 | 0 |
| ArUco3 full | 3.881 | 9.746 | 13.371 | 95/96 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.642 | 4.569 | 5.314 | 48/96 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.170 | 8.009 | 11.712 | 86/96 | 0 | 0 |
| ArUco Nano | 0.822 | 1.502 | 1.634 | 96/96 | 0 | 0 |
| RapidTag | 1.699 | 2.829 | 3.132 | 13/96 | 0 | 0 |
| RapidTag, subpixel | 1.684 | 2.798 | 3.140 | 13/96 | 0 | 0 |

### empty, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.066 | 0.107 | 0.137 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.111 | 0.167 | 0.199 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.049 | 0.084 | 0.101 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 16.631 | 19.639 | 20.375 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 20.474 | 24.847 | 25.341 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 84.733 | 94.318 | 95.211 | 0/0 | 0 | 0 |
| Locus standard | 7.907 | 8.538 | 8.686 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 3.055 | 3.587 | 4.323 | 0/0 | 0 | 0 |
| OpenCV ArUco | 2.524 | 3.577 | 4.481 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 2.523 | 3.643 | 4.643 | 0/0 | 0 | 0 |
| ArUco3 full | 2.691 | 3.805 | 4.771 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 0.818 | 0.914 | 0.958 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 0.823 | 0.912 | 0.955 | 0/0 | 0 | 0 |
| ArUco Nano | 0.822 | 1.778 | 2.132 | 0/0 | 0 | 0 |
| RapidTag | 2.212 | 2.706 | 3.023 | 0/0 | 0 | 0 |
| RapidTag, subpixel | 2.193 | 2.690 | 3.088 | 0/0 | 0 | 0 |

### clutter-only, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.475 | 1.079 | 1.148 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.880 | 1.667 | 1.772 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.246 | 0.812 | 0.886 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 10.692 | 17.301 | 18.428 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 14.344 | 23.879 | 24.494 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 60.253 | 88.293 | 90.793 | 0/0 | 0 | 0 |
| Locus standard | 8.416 | 15.978 | 16.378 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 4.196 | 5.647 | 5.884 | 0/0 | 0 | 0 |
| OpenCV ArUco | 21.672 | 129.643 | 158.982 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 21.712 | 129.888 | 159.363 | 0/0 | 0 | 0 |
| ArUco3 full | 8.629 | 16.526 | 34.490 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.748 | 6.552 | 8.396 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.513 | 12.555 | 34.607 | 0/0 | 0 | 0 |
| ArUco Nano | 2.331 | 4.293 | 4.385 | 0/0 | 0 | 0 |
| RapidTag | 6.632 | 10.692 | 11.264 | 0/0 | 1 | 0 |
| RapidTag, subpixel | 6.566 | 10.665 | 11.232 | 0/0 | 1 | 0 |

### decoys, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.237 | 0.332 | 0.398 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.399 | 0.517 | 0.582 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.166 | 0.237 | 0.294 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 14.387 | 17.841 | 18.404 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 18.276 | 22.836 | 23.746 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 74.356 | 89.187 | 90.511 | 0/0 | 0 | 0 |
| Locus standard | 7.500 | 8.371 | 8.550 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 3.172 | 3.800 | 4.193 | 0/0 | 0 | 0 |
| OpenCV ArUco | 17.761 | 29.084 | 30.450 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 17.782 | 29.232 | 30.387 | 0/0 | 0 | 0 |
| ArUco3 full | 13.379 | 17.655 | 19.232 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.935 | 12.695 | 13.451 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 9.903 | 14.269 | 17.177 | 0/0 | 0 | 0 |
| ArUco Nano | 3.404 | 4.527 | 4.852 | 0/0 | 0 | 0 |
| RapidTag | 3.615 | 4.626 | 5.138 | 0/0 | 0 | 0 |
| RapidTag, subpixel | 3.604 | 4.612 | 5.179 | 0/0 | 0 | 0 |

### one-tag, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.168 | 0.236 | 0.265 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.241 | 0.328 | 0.361 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.143 | 0.212 | 0.253 | 50/50 | 0 | 0 |
| AprilTag, WPILib defaults | 14.610 | 17.547 | 18.184 | 50/50 | 0 | 0 |
| AprilTag, decimate 2 | 17.341 | 21.381 | 22.539 | 50/50 | 0 | 0 |
| AprilTag, full resolution | 71.260 | 85.169 | 86.391 | 50/50 | 0 | 0 |
| Locus standard | 8.336 | 8.733 | 8.854 | 50/50 | 0 | 0 |
| Locus, decimate 2 | 3.530 | 3.796 | 4.035 | 50/50 | 0 | 0 |
| OpenCV ArUco | 4.377 | 8.681 | 10.811 | 50/50 | 0 | 0 |
| OpenCV ArUco, subpixel | 4.340 | 8.781 | 10.795 | 50/50 | 0 | 0 |
| ArUco3 full | 3.669 | 5.367 | 6.899 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.482 | 1.934 | 2.826 | 48/50 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.618 | 2.856 | 3.810 | 48/50 | 0 | 0 |
| ArUco Nano | 1.009 | 1.357 | 1.663 | 50/50 | 0 | 0 |
| RapidTag | 2.550 | 2.874 | 3.077 | 26/50 | 0 | 0 |
| RapidTag, subpixel | 2.555 | 2.890 | 3.049 | 26/50 | 0 | 0 |

### many-tags, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.568 | 1.322 | 1.527 | 354/354 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.804 | 1.975 | 2.132 | 354/354 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.480 | 1.088 | 1.196 | 354/354 | 0 | 0 |
| AprilTag, WPILib defaults | 10.805 | 14.130 | 15.692 | 354/354 | 0 | 0 |
| AprilTag, decimate 2 | 14.324 | 18.021 | 18.937 | 354/354 | 0 | 0 |
| AprilTag, full resolution | 54.446 | 70.935 | 76.925 | 354/354 | 0 | 0 |
| Locus standard | 10.096 | 14.071 | 14.735 | 354/354 | 0 | 0 |
| Locus, decimate 2 | 6.158 | 8.066 | 8.351 | 354/354 | 0 | 0 |
| OpenCV ArUco | 24.001 | 106.149 | 109.048 | 354/354 | 0 | 0 |
| OpenCV ArUco, subpixel | 24.068 | 105.821 | 108.845 | 354/354 | 0 | 0 |
| ArUco3 full | 11.337 | 18.873 | 35.491 | 354/354 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.230 | 7.856 | 8.665 | 335/354 | 0 | 0 |
| ArUco3, minimum ≈32 px | 6.418 | 12.963 | 15.672 | 353/354 | 0 | 0 |
| ArUco Nano | 2.545 | 4.709 | 5.054 | 354/354 | 0 | 0 |
| RapidTag | 5.680 | 9.120 | 9.465 | 299/354 | 0 | 0 |
| RapidTag, subpixel | 5.626 | 9.140 | 9.484 | 299/354 | 0 | 0 |

### small-tags, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.313 | 1.149 | 1.228 | 120/120 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.491 | 1.709 | 1.864 | 120/120 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.244 | 0.881 | 1.026 | 120/120 | 0 | 0 |
| AprilTag, WPILib defaults | 12.600 | 16.977 | 17.847 | 0/120 | 0 | 0 |
| AprilTag, decimate 2 | 17.116 | 21.031 | 21.461 | 120/120 | 0 | 0 |
| AprilTag, full resolution | 61.728 | 84.038 | 87.116 | 120/120 | 0 | 0 |
| Locus standard | 8.568 | 14.838 | 15.067 | 120/120 | 0 | 0 |
| Locus, decimate 2 | 3.760 | 5.800 | 6.062 | 120/120 | 0 | 0 |
| OpenCV ArUco | 11.822 | 104.985 | 126.889 | 120/120 | 0 | 0 |
| OpenCV ArUco, subpixel | 11.843 | 104.876 | 126.784 | 120/120 | 0 | 0 |
| ArUco3 full | 7.489 | 15.098 | 19.526 | 93/120 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.021 | 6.929 | 9.769 | 0/120 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.668 | 11.194 | 12.265 | 92/120 | 0 | 0 |
| ArUco Nano | 1.534 | 4.440 | 4.554 | 120/120 | 0 | 0 |
| RapidTag | 4.229 | 9.153 | 9.372 | 68/120 | 0 | 0 |
| RapidTag, subpixel | 4.188 | 9.169 | 9.344 | 68/120 | 0 | 0 |

### large-tags, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.338 | 1.046 | 1.086 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.531 | 1.566 | 1.667 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.272 | 0.781 | 0.848 | 50/50 | 0 | 0 |
| AprilTag, WPILib defaults | 11.609 | 15.123 | 16.148 | 50/50 | 0 | 0 |
| AprilTag, decimate 2 | 16.036 | 19.521 | 20.170 | 50/50 | 0 | 0 |
| AprilTag, full resolution | 60.184 | 77.110 | 79.794 | 50/50 | 0 | 0 |
| Locus standard | 8.746 | 13.634 | 14.039 | 50/50 | 0 | 0 |
| Locus, decimate 2 | 4.436 | 5.435 | 6.093 | 50/50 | 0 | 0 |
| OpenCV ArUco | 15.299 | 77.801 | 90.347 | 49/50 | 0 | 0 |
| OpenCV ArUco, subpixel | 15.510 | 77.785 | 89.986 | 49/50 | 0 | 0 |
| ArUco3 full | 8.500 | 15.119 | 27.457 | 49/50 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.694 | 4.421 | 5.158 | 49/50 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.953 | 7.983 | 12.820 | 49/50 | 0 | 0 |
| ArUco Nano | 1.780 | 4.070 | 4.523 | 50/50 | 0 | 0 |
| RapidTag | 4.810 | 8.426 | 8.773 | 46/50 | 0 | 0 |
| RapidTag, subpixel | 4.875 | 8.493 | 8.756 | 46/50 | 0 | 0 |

### steep-angle, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.388 | 1.207 | 1.305 | 112/112 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.601 | 1.776 | 1.863 | 112/112 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.322 | 0.924 | 0.972 | 111/112 | 0 | 0 |
| AprilTag, WPILib defaults | 11.751 | 15.945 | 16.653 | 109/112 | 0 | 0 |
| AprilTag, decimate 2 | 16.337 | 20.457 | 21.274 | 112/112 | 0 | 0 |
| AprilTag, full resolution | 58.519 | 76.887 | 81.867 | 112/112 | 0 | 0 |
| Locus standard | 9.010 | 14.309 | 14.589 | 112/112 | 0 | 0 |
| Locus, decimate 2 | 4.887 | 6.137 | 6.388 | 112/112 | 0 | 0 |
| OpenCV ArUco | 23.314 | 147.325 | 153.749 | 112/112 | 0 | 0 |
| OpenCV ArUco, subpixel | 23.282 | 147.026 | 153.414 | 112/112 | 0 | 0 |
| ArUco3 full | 9.223 | 27.827 | 39.433 | 111/112 | 0 | 0 |
| ArUco3, minimum ≈64 px | 3.384 | 5.267 | 11.525 | 98/112 | 0 | 0 |
| ArUco3, minimum ≈32 px | 4.155 | 18.210 | 36.888 | 110/112 | 0 | 0 |
| ArUco Nano | 1.821 | 4.397 | 4.507 | 112/112 | 0 | 0 |
| RapidTag | 5.121 | 9.103 | 9.312 | 101/112 | 1 | 0 |
| RapidTag, subpixel | 5.106 | 9.112 | 9.453 | 101/112 | 1 | 0 |

### blur, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.425 | 1.356 | 1.494 | 89/89 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.596 | 1.999 | 2.144 | 89/89 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.316 | 1.075 | 1.167 | 89/89 | 0 | 0 |
| AprilTag, WPILib defaults | 11.324 | 17.270 | 17.767 | 89/89 | 0 | 0 |
| AprilTag, decimate 2 | 14.852 | 21.248 | 22.646 | 89/89 | 0 | 0 |
| AprilTag, full resolution | 56.806 | 84.844 | 89.109 | 89/89 | 0 | 0 |
| Locus standard | 9.285 | 12.695 | 12.978 | 89/89 | 0 | 0 |
| Locus, decimate 2 | 4.649 | 6.436 | 6.981 | 89/89 | 0 | 0 |
| OpenCV ArUco | 11.821 | 74.083 | 116.773 | 89/89 | 0 | 0 |
| OpenCV ArUco, subpixel | 11.831 | 74.126 | 116.665 | 89/89 | 0 | 0 |
| ArUco3 full | 7.911 | 14.428 | 24.327 | 89/89 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.824 | 6.544 | 9.185 | 86/89 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.649 | 13.130 | 26.865 | 86/89 | 0 | 0 |
| ArUco Nano | 2.258 | 3.813 | 4.029 | 89/89 | 0 | 0 |
| RapidTag | 4.839 | 7.821 | 8.119 | 77/89 | 0 | 0 |
| RapidTag, subpixel | 4.853 | 7.834 | 8.253 | 77/89 | 0 | 0 |

### motion-blur, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.541 | 1.514 | 1.616 | 94/94 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.986 | 2.182 | 2.308 | 94/94 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.325 | 1.148 | 1.236 | 94/94 | 0 | 0 |
| AprilTag, WPILib defaults | 11.057 | 17.096 | 17.675 | 94/94 | 0 | 0 |
| AprilTag, decimate 2 | 16.049 | 21.171 | 21.879 | 94/94 | 0 | 0 |
| AprilTag, full resolution | 54.001 | 80.002 | 83.770 | 94/94 | 0 | 0 |
| Locus standard | 9.222 | 13.526 | 14.046 | 94/94 | 0 | 0 |
| Locus, decimate 2 | 4.730 | 6.289 | 7.744 | 92/94 | 0 | 0 |
| OpenCV ArUco | 16.382 | 54.219 | 86.263 | 93/94 | 0 | 0 |
| OpenCV ArUco, subpixel | 16.476 | 54.282 | 86.101 | 93/94 | 0 | 0 |
| ArUco3 full | 7.969 | 13.232 | 23.460 | 93/94 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.941 | 5.030 | 8.518 | 92/94 | 0 | 0 |
| ArUco3, minimum ≈32 px | 4.031 | 7.205 | 15.262 | 92/94 | 0 | 0 |
| ArUco Nano | 2.353 | 4.270 | 4.566 | 94/94 | 0 | 0 |
| RapidTag | 6.262 | 8.614 | 8.943 | 83/94 | 0 | 0 |
| RapidTag, subpixel | 6.388 | 8.653 | 8.864 | 83/94 | 0 | 0 |

### noise, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.429 | 1.285 | 1.432 | 104/104 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.929 | 2.433 | 2.617 | 104/104 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.404 | 1.134 | 1.225 | 104/104 | 0 | 0 |
| AprilTag, WPILib defaults | 10.713 | 17.460 | 18.525 | 104/104 | 0 | 0 |
| AprilTag, decimate 2 | 16.246 | 24.880 | 25.975 | 104/104 | 0 | 0 |
| AprilTag, full resolution | 64.459 | 89.580 | 92.122 | 104/104 | 0 | 0 |
| Locus standard | 7.902 | 13.154 | 13.638 | 104/104 | 0 | 0 |
| Locus, decimate 2 | 4.292 | 6.844 | 7.053 | 104/104 | 0 | 0 |
| OpenCV ArUco | 38.412 | 50.576 | 58.870 | 104/104 | 0 | 0 |
| OpenCV ArUco, subpixel | 38.673 | 50.156 | 59.017 | 104/104 | 0 | 0 |
| ArUco3 full | 30.030 | 40.342 | 51.706 | 102/104 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.335 | 10.222 | 13.486 | 103/104 | 0 | 0 |
| ArUco3, minimum ≈32 px | 6.613 | 15.240 | 21.004 | 100/104 | 0 | 0 |
| ArUco Nano | 5.937 | 7.368 | 7.800 | 104/104 | 0 | 0 |
| RapidTag | 18.928 | 28.869 | 29.293 | 93/104 | 5 | 0 |
| RapidTag, subpixel | 18.906 | 28.891 | 29.364 | 93/104 | 5 | 0 |

### uneven-light, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.390 | 1.104 | 1.209 | 103/103 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.614 | 1.622 | 1.781 | 103/103 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.297 | 0.862 | 0.948 | 103/103 | 0 | 0 |
| AprilTag, WPILib defaults | 12.185 | 16.465 | 17.030 | 103/103 | 0 | 0 |
| AprilTag, decimate 2 | 16.823 | 20.072 | 20.591 | 103/103 | 0 | 0 |
| AprilTag, full resolution | 64.760 | 76.236 | 76.943 | 103/103 | 0 | 0 |
| Locus standard | 9.465 | 12.578 | 12.811 | 102/103 | 0 | 0 |
| Locus, decimate 2 | 4.455 | 5.627 | 6.003 | 101/103 | 0 | 0 |
| OpenCV ArUco | 16.788 | 91.614 | 151.325 | 103/103 | 0 | 0 |
| OpenCV ArUco, subpixel | 16.802 | 91.663 | 150.969 | 103/103 | 0 | 0 |
| ArUco3 full | 8.008 | 13.668 | 23.177 | 103/103 | 0 | 0 |
| ArUco3, minimum ≈64 px | 3.077 | 5.548 | 8.384 | 99/103 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.661 | 10.325 | 15.018 | 102/103 | 0 | 0 |
| ArUco Nano | 1.835 | 3.782 | 4.005 | 103/103 | 0 | 0 |
| RapidTag | 5.368 | 7.649 | 8.132 | 91/103 | 0 | 0 |
| RapidTag, subpixel | 5.379 | 7.524 | 8.073 | 91/103 | 0 | 0 |

### low-contrast, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.215 | 0.321 | 0.379 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.312 | 0.437 | 0.477 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.181 | 0.275 | 0.307 | 100/100 | 0 | 0 |
| AprilTag, WPILib defaults | 15.127 | 17.934 | 20.821 | 95/100 | 0 | 0 |
| AprilTag, decimate 2 | 18.279 | 21.930 | 24.160 | 95/100 | 0 | 0 |
| AprilTag, full resolution | 73.740 | 88.006 | 92.183 | 100/100 | 0 | 0 |
| Locus standard | 8.650 | 9.415 | 9.629 | 93/100 | 0 | 0 |
| Locus, decimate 2 | 3.875 | 4.582 | 4.785 | 93/100 | 0 | 0 |
| OpenCV ArUco | 5.701 | 11.220 | 13.033 | 100/100 | 0 | 0 |
| OpenCV ArUco, subpixel | 5.662 | 11.229 | 13.049 | 100/100 | 0 | 0 |
| ArUco3 full | 4.208 | 6.595 | 10.406 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.915 | 3.106 | 3.346 | 97/100 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.089 | 3.633 | 4.002 | 99/100 | 0 | 0 |
| ArUco Nano | 1.180 | 1.699 | 1.862 | 100/100 | 0 | 0 |
| RapidTag | 2.853 | 3.457 | 3.701 | 57/100 | 0 | 0 |
| RapidTag, subpixel | 2.842 | 3.507 | 3.739 | 57/100 | 0 | 0 |

### underexposed, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.275 | 0.922 | 1.016 | 98/99 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.478 | 1.389 | 1.483 | 99/99 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.236 | 0.747 | 0.833 | 99/99 | 0 | 0 |
| AprilTag, WPILib defaults | 12.235 | 17.817 | 18.486 | 99/99 | 0 | 0 |
| AprilTag, decimate 2 | 18.338 | 22.109 | 24.013 | 99/99 | 0 | 0 |
| AprilTag, full resolution | 66.686 | 87.205 | 89.618 | 99/99 | 0 | 0 |
| Locus standard | 10.178 | 12.758 | 13.147 | 69/99 | 0 | 0 |
| Locus, decimate 2 | 4.320 | 5.250 | 5.477 | 79/99 | 0 | 0 |
| OpenCV ArUco | 13.916 | 52.654 | 89.100 | 99/99 | 0 | 0 |
| OpenCV ArUco, subpixel | 13.916 | 52.727 | 89.100 | 99/99 | 0 | 0 |
| ArUco3 full | 7.294 | 14.771 | 51.043 | 99/99 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.615 | 5.467 | 9.359 | 95/99 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.562 | 14.732 | 16.543 | 99/99 | 0 | 0 |
| ArUco Nano | 1.952 | 3.125 | 3.233 | 99/99 | 0 | 0 |
| RapidTag | 3.802 | 7.538 | 7.995 | 99/99 | 0 | 0 |
| RapidTag, subpixel | 3.769 | 7.457 | 7.790 | 99/99 | 0 | 0 |

### overexposed, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.304 | 1.160 | 1.372 | 112/112 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.510 | 1.941 | 2.178 | 112/112 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.248 | 0.888 | 1.052 | 112/112 | 0 | 0 |
| AprilTag, WPILib defaults | 2.182 | 7.543 | 8.069 | 112/112 | 0 | 0 |
| AprilTag, decimate 2 | 3.807 | 10.362 | 11.513 | 112/112 | 0 | 0 |
| AprilTag, full resolution | 9.120 | 31.819 | 32.463 | 112/112 | 0 | 0 |
| Locus standard | 4.185 | 9.922 | 12.791 | 107/112 | 0 | 0 |
| Locus, decimate 2 | 3.489 | 5.221 | 5.800 | 112/112 | 0 | 0 |
| OpenCV ArUco | 17.078 | 137.500 | 206.099 | 112/112 | 0 | 0 |
| OpenCV ArUco, subpixel | 17.084 | 137.505 | 206.286 | 112/112 | 0 | 0 |
| ArUco3 full | 6.398 | 12.717 | 25.447 | 112/112 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.619 | 4.396 | 4.899 | 111/112 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.493 | 7.203 | 18.662 | 112/112 | 0 | 0 |
| ArUco Nano | 1.263 | 3.766 | 4.505 | 112/112 | 0 | 0 |
| RapidTag | 3.528 | 8.618 | 9.552 | 112/112 | 0 | 0 |
| RapidTag, subpixel | 3.517 | 8.663 | 9.652 | 112/112 | 0 | 0 |

### jpeg, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.316 | 1.154 | 1.260 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.506 | 1.767 | 1.991 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.248 | 0.859 | 1.009 | 100/100 | 0 | 0 |
| AprilTag, WPILib defaults | 2.993 | 7.619 | 8.545 | 100/100 | 0 | 0 |
| AprilTag, decimate 2 | 3.952 | 9.857 | 10.546 | 100/100 | 0 | 0 |
| AprilTag, full resolution | 9.834 | 30.523 | 31.406 | 100/100 | 0 | 0 |
| Locus standard | 4.940 | 11.133 | 11.536 | 100/100 | 0 | 0 |
| Locus, decimate 2 | 3.534 | 5.504 | 6.177 | 100/100 | 0 | 0 |
| OpenCV ArUco | 16.625 | 85.204 | 167.355 | 100/100 | 0 | 0 |
| OpenCV ArUco, subpixel | 16.607 | 85.471 | 167.697 | 100/100 | 0 | 0 |
| ArUco3 full | 9.143 | 26.228 | 74.902 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.919 | 5.003 | 9.061 | 97/100 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.856 | 12.965 | 28.973 | 99/100 | 0 | 0 |
| ArUco Nano | 1.517 | 4.420 | 4.931 | 100/100 | 0 | 0 |
| RapidTag | 4.988 | 8.909 | 9.585 | 83/100 | 0 | 0 |
| RapidTag, subpixel | 4.994 | 8.962 | 9.646 | 83/100 | 0 | 0 |

### busy-background, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.354 | 1.197 | 1.300 | 87/87 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.555 | 1.768 | 1.945 | 87/87 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.282 | 0.931 | 1.012 | 87/87 | 0 | 0 |
| AprilTag, WPILib defaults | 11.862 | 15.875 | 17.538 | 87/87 | 0 | 0 |
| AprilTag, decimate 2 | 16.659 | 20.827 | 21.736 | 87/87 | 1 | 0 |
| AprilTag, full resolution | 60.133 | 81.400 | 83.764 | 87/87 | 0 | 0 |
| Locus standard | 8.823 | 9.799 | 10.315 | 87/87 | 0 | 0 |
| Locus, decimate 2 | 4.421 | 5.922 | 6.115 | 86/87 | 0 | 0 |
| OpenCV ArUco | 36.135 | 133.860 | 197.397 | 87/87 | 0 | 0 |
| OpenCV ArUco, subpixel | 36.193 | 133.451 | 197.478 | 87/87 | 0 | 0 |
| ArUco3 full | 8.809 | 23.750 | 42.072 | 87/87 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.865 | 7.852 | 10.681 | 83/87 | 0 | 0 |
| ArUco3, minimum ≈32 px | 4.464 | 14.555 | 21.660 | 86/87 | 0 | 0 |
| ArUco Nano | 1.767 | 2.780 | 3.098 | 87/87 | 0 | 0 |
| RapidTag | 4.827 | 7.734 | 8.098 | 74/87 | 0 | 0 |
| RapidTag, subpixel | 4.909 | 7.738 | 8.091 | 74/87 | 0 | 0 |

### frame-edge, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.367 | 1.114 | 1.186 | 105/105 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.567 | 1.649 | 1.749 | 105/105 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.296 | 0.885 | 1.000 | 105/105 | 0 | 0 |
| AprilTag, WPILib defaults | 11.961 | 15.957 | 16.448 | 103/105 | 0 | 0 |
| AprilTag, decimate 2 | 16.399 | 19.735 | 20.120 | 105/105 | 0 | 0 |
| AprilTag, full resolution | 58.716 | 78.066 | 83.775 | 105/105 | 0 | 0 |
| Locus standard | 8.660 | 14.512 | 14.797 | 105/105 | 0 | 0 |
| Locus, decimate 2 | 4.296 | 5.843 | 6.027 | 105/105 | 0 | 0 |
| OpenCV ArUco | 15.002 | 96.204 | 171.565 | 96/105 | 0 | 0 |
| OpenCV ArUco, subpixel | 14.995 | 96.225 | 172.135 | 96/105 | 0 | 0 |
| ArUco3 full | 8.575 | 17.349 | 39.988 | 95/105 | 0 | 0 |
| ArUco3, minimum ≈64 px | 3.067 | 6.887 | 11.827 | 79/105 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.852 | 10.624 | 12.609 | 94/105 | 0 | 0 |
| ArUco Nano | 1.873 | 4.717 | 5.088 | 105/105 | 0 | 0 |
| RapidTag | 4.822 | 9.247 | 9.461 | 81/105 | 2 | 0 |
| RapidTag, subpixel | 4.906 | 9.212 | 9.534 | 81/105 | 2 | 0 |

### noise-free, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.194 | 0.283 | 0.311 | 104/104 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.290 | 0.404 | 0.439 | 104/104 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.168 | 0.233 | 0.256 | 104/104 | 0 | 0 |
| AprilTag, WPILib defaults | 1.592 | 1.958 | 2.072 | 104/104 | 0 | 0 |
| AprilTag, decimate 2 | 1.570 | 1.992 | 2.120 | 104/104 | 0 | 0 |
| AprilTag, full resolution | 4.543 | 5.393 | 5.605 | 104/104 | 0 | 0 |
| Locus standard | 2.807 | 3.475 | 3.582 | 104/104 | 0 | 0 |
| Locus, decimate 2 | 2.538 | 3.188 | 3.334 | 104/104 | 0 | 0 |
| OpenCV ArUco | 6.477 | 13.686 | 14.013 | 104/104 | 0 | 0 |
| OpenCV ArUco, subpixel | 6.498 | 13.697 | 13.990 | 104/104 | 0 | 0 |
| ArUco3 full | 4.428 | 7.756 | 8.361 | 104/104 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.854 | 2.907 | 3.419 | 100/104 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.110 | 3.698 | 6.551 | 103/104 | 0 | 0 |
| ArUco Nano | 1.004 | 1.876 | 2.706 | 104/104 | 0 | 0 |
| RapidTag | 2.715 | 3.225 | 3.363 | 39/104 | 0 | 0 |
| RapidTag, subpixel | 2.698 | 3.205 | 3.367 | 39/104 | 0 | 0 |

### dark-background, 1280x720

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.265 | 0.607 | 0.663 | 105/105 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.420 | 0.953 | 1.085 | 105/105 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.228 | 0.378 | 0.418 | 105/105 | 0 | 0 |
| AprilTag, WPILib defaults | 11.673 | 16.720 | 17.612 | 91/105 | 0 | 0 |
| AprilTag, decimate 2 | 14.626 | 20.137 | 20.950 | 105/105 | 0 | 0 |
| AprilTag, full resolution | 59.920 | 82.537 | 85.153 | 105/105 | 0 | 0 |
| Locus standard | 9.363 | 13.459 | 13.949 | 105/105 | 0 | 0 |
| Locus, decimate 2 | 3.989 | 5.193 | 5.605 | 105/105 | 0 | 0 |
| OpenCV ArUco | 7.967 | 26.206 | 44.066 | 105/105 | 0 | 0 |
| OpenCV ArUco, subpixel | 7.972 | 26.378 | 43.955 | 105/105 | 0 | 0 |
| ArUco3 full | 6.802 | 17.869 | 28.227 | 104/105 | 0 | 0 |
| ArUco3, minimum ≈64 px | 3.060 | 10.746 | 15.673 | 80/105 | 0 | 0 |
| ArUco3, minimum ≈32 px | 3.708 | 14.033 | 26.057 | 92/105 | 0 | 0 |
| ArUco Nano | 1.594 | 3.843 | 4.086 | 105/105 | 0 | 0 |
| RapidTag | 3.400 | 7.697 | 8.283 | 7/105 | 0 | 0 |
| RapidTag, subpixel | 3.361 | 7.820 | 8.427 | 7/105 | 0 | 0 |

### empty, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.135 | 0.215 | 0.262 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.253 | 0.385 | 0.451 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.094 | 0.149 | 0.172 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 42.497 | 47.106 | 53.813 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 51.956 | 58.831 | 62.181 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 207.403 | 219.070 | 223.887 | 0/0 | 0 | 0 |
| Locus standard | 17.811 | 19.206 | 21.002 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 6.848 | 8.075 | 9.058 | 0/0 | 0 | 0 |
| OpenCV ArUco | 5.740 | 10.025 | 11.423 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 5.744 | 9.778 | 11.144 | 0/0 | 0 | 0 |
| ArUco3 full | 6.121 | 10.328 | 11.101 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 1.839 | 2.007 | 2.106 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 1.838 | 2.017 | 2.064 | 0/0 | 0 | 0 |
| ArUco Nano | 1.925 | 4.582 | 4.869 | 0/0 | 0 | 0 |
| RapidTag | 4.992 | 6.624 | 7.500 | 0/0 | 0 | 0 |
| RapidTag, subpixel | 5.002 | 6.791 | 7.336 | 0/0 | 0 | 0 |

### clutter-only, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.418 | 2.325 | 2.429 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.858 | 3.673 | 3.850 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.288 | 1.783 | 1.935 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 28.163 | 44.629 | 45.490 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 41.162 | 55.837 | 60.485 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 146.265 | 211.665 | 216.073 | 0/0 | 0 | 0 |
| Locus standard | 18.565 | 35.805 | 36.514 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 8.297 | 11.650 | 12.657 | 0/0 | 0 | 0 |
| OpenCV ArUco | 48.957 | 134.666 | 196.440 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 49.111 | 135.069 | 196.689 | 0/0 | 0 | 0 |
| ArUco3 full | 18.123 | 26.423 | 34.138 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.018 | 7.956 | 11.507 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 7.664 | 11.572 | 27.480 | 0/0 | 0 | 0 |
| ArUco Nano | 4.741 | 9.649 | 9.908 | 0/0 | 0 | 0 |
| RapidTag | 9.990 | 23.333 | 24.386 | 0/0 | 1 | 0 |
| RapidTag, subpixel | 10.156 | 23.253 | 24.485 | 0/0 | 1 | 0 |

### decoys, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.347 | 0.507 | 0.577 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.626 | 0.880 | 0.951 | 0/0 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.260 | 0.378 | 0.437 | 0/0 | 0 | 0 |
| AprilTag, WPILib defaults | 37.351 | 43.955 | 45.026 | 0/0 | 0 | 0 |
| AprilTag, decimate 2 | 46.409 | 54.888 | 56.146 | 0/0 | 0 | 0 |
| AprilTag, full resolution | 185.880 | 206.647 | 215.021 | 0/0 | 0 | 0 |
| Locus standard | 17.944 | 18.923 | 22.783 | 0/0 | 0 | 0 |
| Locus, decimate 2 | 7.119 | 8.133 | 8.300 | 0/0 | 0 | 0 |
| OpenCV ArUco | 19.325 | 32.415 | 33.474 | 0/0 | 0 | 0 |
| OpenCV ArUco, subpixel | 19.453 | 32.420 | 33.616 | 0/0 | 0 | 0 |
| ArUco3 full | 17.939 | 27.102 | 29.116 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈64 px | 8.866 | 16.591 | 17.207 | 0/0 | 0 | 0 |
| ArUco3, minimum ≈32 px | 11.964 | 18.881 | 19.876 | 0/0 | 0 | 0 |
| ArUco Nano | 4.880 | 7.711 | 8.391 | 0/0 | 0 | 0 |
| RapidTag | 6.680 | 9.049 | 9.663 | 0/0 | 0 | 0 |
| RapidTag, subpixel | 6.632 | 8.976 | 9.488 | 0/0 | 0 | 0 |

### one-tag, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.271 | 0.372 | 0.444 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.426 | 0.563 | 0.617 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.211 | 0.296 | 0.356 | 50/50 | 0 | 0 |
| AprilTag, WPILib defaults | 36.296 | 43.303 | 45.662 | 50/50 | 0 | 0 |
| AprilTag, decimate 2 | 41.883 | 53.272 | 54.447 | 50/50 | 0 | 0 |
| AprilTag, full resolution | 174.592 | 208.086 | 210.571 | 50/50 | 0 | 0 |
| Locus standard | 18.592 | 19.231 | 19.578 | 50/50 | 0 | 0 |
| Locus, decimate 2 | 7.523 | 7.965 | 8.202 | 50/50 | 0 | 0 |
| OpenCV ArUco | 8.038 | 11.493 | 13.850 | 50/50 | 0 | 0 |
| OpenCV ArUco, subpixel | 8.090 | 11.575 | 13.703 | 50/50 | 0 | 0 |
| ArUco3 full | 7.282 | 11.239 | 11.838 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈64 px | 2.544 | 3.846 | 4.023 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈32 px | 2.669 | 5.400 | 7.818 | 49/50 | 0 | 0 |
| ArUco Nano | 2.033 | 2.539 | 2.705 | 50/50 | 0 | 0 |
| RapidTag | 5.514 | 6.333 | 6.623 | 28/50 | 0 | 0 |
| RapidTag, subpixel | 5.471 | 6.271 | 6.574 | 28/50 | 0 | 0 |

### many-tags, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.859 | 2.365 | 2.533 | 303/303 | 0 | 0 |
| NAPA, min_tag_px=16 | 1.235 | 3.553 | 3.808 | 303/303 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.670 | 1.864 | 2.005 | 303/303 | 0 | 0 |
| AprilTag, WPILib defaults | 25.706 | 34.468 | 40.331 | 303/303 | 0 | 0 |
| AprilTag, decimate 2 | 33.194 | 43.177 | 48.235 | 303/303 | 0 | 0 |
| AprilTag, full resolution | 130.787 | 179.968 | 192.125 | 303/303 | 0 | 0 |
| Locus standard | 21.062 | 31.854 | 32.388 | 303/303 | 0 | 0 |
| Locus, decimate 2 | 10.705 | 14.030 | 14.369 | 303/303 | 0 | 0 |
| OpenCV ArUco | 28.495 | 76.376 | 158.513 | 300/303 | 0 | 0 |
| OpenCV ArUco, subpixel | 28.642 | 76.550 | 158.730 | 300/303 | 0 | 0 |
| ArUco3 full | 21.630 | 30.598 | 45.419 | 300/303 | 0 | 0 |
| ArUco3, minimum ≈64 px | 7.968 | 12.848 | 14.845 | 300/303 | 0 | 0 |
| ArUco3, minimum ≈32 px | 10.613 | 18.388 | 20.801 | 298/303 | 0 | 0 |
| ArUco Nano | 4.790 | 9.911 | 10.536 | 303/303 | 0 | 0 |
| RapidTag | 10.723 | 20.143 | 20.561 | 219/303 | 0 | 0 |
| RapidTag, subpixel | 10.735 | 20.111 | 20.463 | 219/303 | 0 | 0 |

### small-tags, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.497 | 2.483 | 2.647 | 122/122 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.821 | 3.807 | 4.008 | 122/122 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.355 | 1.870 | 1.986 | 121/122 | 0 | 0 |
| AprilTag, WPILib defaults | 29.179 | 42.820 | 44.926 | 0/122 | 0 | 0 |
| AprilTag, decimate 2 | 40.261 | 53.835 | 55.079 | 122/122 | 0 | 0 |
| AprilTag, full resolution | 146.469 | 203.573 | 215.815 | 122/122 | 0 | 0 |
| Locus standard | 18.836 | 32.794 | 33.131 | 122/122 | 0 | 0 |
| Locus, decimate 2 | 8.100 | 11.934 | 12.755 | 122/122 | 0 | 0 |
| OpenCV ArUco | 23.469 | 90.460 | 128.711 | 122/122 | 0 | 0 |
| OpenCV ArUco, subpixel | 23.425 | 90.433 | 128.638 | 122/122 | 0 | 0 |
| ArUco3 full | 17.386 | 24.436 | 31.106 | 103/122 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.100 | 10.497 | 11.444 | 0/122 | 0 | 0 |
| ArUco3, minimum ≈32 px | 8.292 | 12.731 | 17.286 | 99/122 | 0 | 0 |
| ArUco Nano | 2.956 | 9.850 | 10.102 | 122/122 | 0 | 0 |
| RapidTag | 9.127 | 20.488 | 20.951 | 81/122 | 1 | 0 |
| RapidTag, subpixel | 9.128 | 20.357 | 21.000 | 81/122 | 1 | 0 |

### large-tags, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.478 | 2.073 | 2.213 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.820 | 3.103 | 3.449 | 50/50 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.351 | 1.647 | 1.763 | 50/50 | 0 | 0 |
| AprilTag, WPILib defaults | 29.155 | 36.512 | 39.613 | 50/50 | 0 | 0 |
| AprilTag, decimate 2 | 37.502 | 44.482 | 48.878 | 50/50 | 1 | 0 |
| AprilTag, full resolution | 145.953 | 180.274 | 191.753 | 50/50 | 0 | 0 |
| Locus standard | 19.325 | 30.943 | 31.363 | 50/50 | 0 | 0 |
| Locus, decimate 2 | 8.543 | 11.292 | 12.003 | 50/50 | 0 | 0 |
| OpenCV ArUco | 23.303 | 77.175 | 92.543 | 50/50 | 0 | 0 |
| OpenCV ArUco, subpixel | 23.459 | 77.598 | 92.293 | 50/50 | 0 | 0 |
| ArUco3 full | 17.776 | 30.105 | 34.029 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.940 | 13.580 | 16.844 | 50/50 | 0 | 0 |
| ArUco3, minimum ≈32 px | 7.980 | 16.269 | 19.013 | 50/50 | 0 | 0 |
| ArUco Nano | 2.795 | 8.932 | 9.320 | 50/50 | 0 | 0 |
| RapidTag | 8.623 | 18.997 | 19.455 | 46/50 | 0 | 0 |
| RapidTag, subpixel | 8.563 | 18.940 | 19.293 | 46/50 | 0 | 0 |

### steep-angle, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.529 | 2.391 | 2.655 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.901 | 3.717 | 3.915 | 96/96 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.398 | 1.865 | 2.005 | 96/96 | 0 | 0 |
| AprilTag, WPILib defaults | 29.044 | 40.959 | 41.915 | 88/96 | 0 | 0 |
| AprilTag, decimate 2 | 37.824 | 50.278 | 51.126 | 96/96 | 0 | 0 |
| AprilTag, full resolution | 141.849 | 196.386 | 204.393 | 96/96 | 1 | 0 |
| Locus standard | 19.072 | 32.131 | 32.603 | 96/96 | 0 | 0 |
| Locus, decimate 2 | 8.765 | 12.125 | 12.497 | 96/96 | 0 | 0 |
| OpenCV ArUco | 25.517 | 129.082 | 173.256 | 96/96 | 0 | 0 |
| OpenCV ArUco, subpixel | 25.343 | 128.935 | 172.624 | 96/96 | 0 | 0 |
| ArUco3 full | 18.853 | 34.559 | 40.168 | 96/96 | 0 | 0 |
| ArUco3, minimum ≈64 px | 7.001 | 14.683 | 26.489 | 96/96 | 0 | 0 |
| ArUco3, minimum ≈32 px | 8.377 | 21.134 | 30.448 | 95/96 | 0 | 0 |
| ArUco Nano | 3.215 | 9.689 | 10.206 | 96/96 | 0 | 0 |
| RapidTag | 9.532 | 20.221 | 20.870 | 83/96 | 1 | 0 |
| RapidTag, subpixel | 9.693 | 20.229 | 20.618 | 83/96 | 1 | 0 |

### blur, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.553 | 2.763 | 2.990 | 97/97 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.880 | 4.127 | 4.425 | 97/97 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.423 | 2.137 | 2.280 | 97/97 | 0 | 0 |
| AprilTag, WPILib defaults | 27.228 | 39.579 | 40.694 | 97/97 | 0 | 0 |
| AprilTag, decimate 2 | 36.648 | 47.045 | 48.682 | 97/97 | 0 | 0 |
| AprilTag, full resolution | 139.995 | 186.837 | 190.774 | 97/97 | 0 | 0 |
| Locus standard | 19.604 | 28.975 | 29.637 | 97/97 | 0 | 0 |
| Locus, decimate 2 | 9.338 | 11.796 | 12.900 | 97/97 | 0 | 0 |
| OpenCV ArUco | 20.968 | 76.533 | 181.211 | 97/97 | 0 | 0 |
| OpenCV ArUco, subpixel | 20.732 | 76.576 | 180.887 | 97/97 | 0 | 0 |
| ArUco3 full | 14.909 | 23.869 | 27.703 | 97/97 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.089 | 8.719 | 9.566 | 97/97 | 0 | 0 |
| ArUco3, minimum ≈32 px | 6.808 | 12.119 | 19.993 | 96/97 | 0 | 0 |
| ArUco Nano | 4.035 | 8.858 | 9.741 | 97/97 | 0 | 0 |
| RapidTag | 9.170 | 18.111 | 18.839 | 81/97 | 0 | 0 |
| RapidTag, subpixel | 9.089 | 18.108 | 18.784 | 81/97 | 0 | 0 |

### motion-blur, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.526 | 2.657 | 2.850 | 95/95 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.863 | 3.999 | 4.179 | 95/95 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.402 | 2.138 | 2.418 | 95/95 | 0 | 0 |
| AprilTag, WPILib defaults | 29.995 | 41.707 | 42.883 | 95/95 | 0 | 0 |
| AprilTag, decimate 2 | 37.333 | 51.638 | 52.269 | 95/95 | 0 | 0 |
| AprilTag, full resolution | 141.717 | 199.521 | 208.130 | 95/95 | 0 | 0 |
| Locus standard | 19.169 | 26.876 | 31.008 | 95/95 | 0 | 0 |
| Locus, decimate 2 | 8.942 | 12.036 | 12.882 | 92/95 | 0 | 0 |
| OpenCV ArUco | 21.558 | 52.059 | 58.924 | 95/95 | 0 | 0 |
| OpenCV ArUco, subpixel | 21.527 | 51.756 | 59.267 | 95/95 | 0 | 0 |
| ArUco3 full | 15.071 | 24.384 | 26.730 | 95/95 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.135 | 7.786 | 11.832 | 95/95 | 0 | 0 |
| ArUco3, minimum ≈32 px | 7.482 | 13.068 | 16.417 | 94/95 | 0 | 0 |
| ArUco Nano | 3.419 | 7.695 | 9.149 | 95/95 | 0 | 0 |
| RapidTag | 8.710 | 16.906 | 19.406 | 83/95 | 0 | 0 |
| RapidTag, subpixel | 8.878 | 16.804 | 19.090 | 83/95 | 0 | 0 |

### noise, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.763 | 2.809 | 2.932 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=16 | 1.861 | 5.220 | 5.871 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.708 | 2.314 | 2.478 | 100/100 | 0 | 0 |
| AprilTag, WPILib defaults | 29.225 | 39.966 | 41.474 | 100/100 | 0 | 0 |
| AprilTag, decimate 2 | 42.522 | 57.081 | 58.115 | 100/100 | 0 | 0 |
| AprilTag, full resolution | 171.327 | 208.413 | 212.959 | 100/100 | 0 | 0 |
| Locus standard | 17.182 | 30.654 | 34.498 | 100/100 | 0 | 0 |
| Locus, decimate 2 | 8.783 | 13.332 | 14.139 | 100/100 | 0 | 0 |
| OpenCV ArUco | 76.042 | 103.185 | 164.321 | 100/100 | 0 | 0 |
| OpenCV ArUco, subpixel | 75.968 | 102.915 | 164.921 | 100/100 | 0 | 0 |
| ArUco3 full | 68.691 | 88.334 | 90.492 | 99/100 | 0 | 0 |
| ArUco3, minimum ≈64 px | 10.808 | 15.743 | 16.648 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈32 px | 13.362 | 18.943 | 19.741 | 92/100 | 0 | 0 |
| ArUco Nano | 13.413 | 16.994 | 17.382 | 100/100 | 0 | 0 |
| RapidTag | 40.447 | 60.935 | 66.360 | 80/100 | 2 | 0 |
| RapidTag, subpixel | 40.389 | 60.871 | 66.821 | 80/100 | 2 | 0 |

### uneven-light, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.586 | 2.176 | 2.353 | 101/101 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.960 | 3.341 | 3.462 | 101/101 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.437 | 1.641 | 1.755 | 101/101 | 0 | 0 |
| AprilTag, WPILib defaults | 29.270 | 38.584 | 39.676 | 101/101 | 0 | 0 |
| AprilTag, decimate 2 | 40.409 | 46.150 | 47.807 | 101/101 | 0 | 0 |
| AprilTag, full resolution | 150.345 | 176.823 | 180.798 | 101/101 | 1 | 0 |
| Locus standard | 20.038 | 27.799 | 28.248 | 101/101 | 0 | 0 |
| Locus, decimate 2 | 9.117 | 10.830 | 11.202 | 101/101 | 0 | 0 |
| OpenCV ArUco | 33.530 | 145.497 | 177.936 | 101/101 | 0 | 0 |
| OpenCV ArUco, subpixel | 33.681 | 145.566 | 178.564 | 101/101 | 0 | 0 |
| ArUco3 full | 17.797 | 34.969 | 40.507 | 101/101 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.985 | 9.136 | 12.583 | 101/101 | 0 | 0 |
| ArUco3, minimum ≈32 px | 8.386 | 17.434 | 30.859 | 100/101 | 0 | 0 |
| ArUco Nano | 3.744 | 7.559 | 7.786 | 101/101 | 0 | 0 |
| RapidTag | 9.629 | 16.734 | 17.352 | 96/101 | 0 | 0 |
| RapidTag, subpixel | 9.933 | 16.771 | 17.315 | 96/101 | 0 | 0 |

### low-contrast, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.355 | 0.489 | 0.580 | 113/113 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.565 | 0.750 | 0.839 | 113/113 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.273 | 0.384 | 0.431 | 113/113 | 0 | 0 |
| AprilTag, WPILib defaults | 35.547 | 41.259 | 43.363 | 108/113 | 0 | 0 |
| AprilTag, decimate 2 | 42.479 | 50.852 | 53.274 | 108/113 | 0 | 0 |
| AprilTag, full resolution | 169.211 | 199.920 | 207.877 | 113/113 | 0 | 0 |
| Locus standard | 19.057 | 20.135 | 20.796 | 104/113 | 0 | 0 |
| Locus, decimate 2 | 8.099 | 8.861 | 9.040 | 104/113 | 0 | 0 |
| OpenCV ArUco | 11.026 | 15.592 | 18.931 | 113/113 | 0 | 0 |
| OpenCV ArUco, subpixel | 10.899 | 15.699 | 18.935 | 113/113 | 0 | 0 |
| ArUco3 full | 9.276 | 13.251 | 14.579 | 113/113 | 0 | 0 |
| ArUco3, minimum ≈64 px | 3.523 | 5.239 | 6.008 | 113/113 | 0 | 0 |
| ArUco3, minimum ≈32 px | 4.167 | 7.040 | 8.128 | 113/113 | 0 | 0 |
| ArUco Nano | 2.389 | 2.971 | 3.139 | 113/113 | 0 | 0 |
| RapidTag | 6.296 | 7.218 | 7.641 | 40/113 | 0 | 0 |
| RapidTag, subpixel | 6.349 | 7.328 | 7.719 | 40/113 | 0 | 0 |

### underexposed, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.392 | 1.884 | 2.359 | 95/95 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.710 | 2.955 | 3.565 | 95/95 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.302 | 1.360 | 1.746 | 93/95 | 0 | 0 |
| AprilTag, WPILib defaults | 34.210 | 42.053 | 42.680 | 95/95 | 0 | 0 |
| AprilTag, decimate 2 | 44.364 | 51.253 | 51.871 | 95/95 | 0 | 0 |
| AprilTag, full resolution | 178.027 | 203.658 | 204.991 | 95/95 | 0 | 0 |
| Locus standard | 21.160 | 26.938 | 28.472 | 81/95 | 0 | 0 |
| Locus, decimate 2 | 8.463 | 11.029 | 11.190 | 93/95 | 0 | 0 |
| OpenCV ArUco | 19.316 | 103.244 | 147.622 | 95/95 | 0 | 0 |
| OpenCV ArUco, subpixel | 19.425 | 103.233 | 147.667 | 95/95 | 0 | 0 |
| ArUco3 full | 14.374 | 26.584 | 30.881 | 95/95 | 0 | 0 |
| ArUco3, minimum ≈64 px | 4.195 | 12.152 | 15.887 | 95/95 | 0 | 0 |
| ArUco3, minimum ≈32 px | 6.182 | 15.251 | 22.170 | 95/95 | 0 | 0 |
| ArUco Nano | 3.582 | 6.626 | 6.855 | 95/95 | 0 | 0 |
| RapidTag | 7.898 | 16.475 | 17.138 | 95/95 | 0 | 0 |
| RapidTag, subpixel | 7.865 | 16.432 | 17.017 | 95/95 | 0 | 0 |

### overexposed, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.548 | 2.499 | 2.769 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.954 | 4.119 | 4.282 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.407 | 2.018 | 2.242 | 100/100 | 0 | 0 |
| AprilTag, WPILib defaults | 9.355 | 18.708 | 20.817 | 100/100 | 0 | 0 |
| AprilTag, decimate 2 | 11.206 | 24.619 | 26.023 | 100/100 | 0 | 0 |
| AprilTag, full resolution | 38.293 | 75.825 | 78.327 | 100/100 | 0 | 0 |
| Locus standard | 8.681 | 26.508 | 29.900 | 87/100 | 0 | 0 |
| Locus, decimate 2 | 6.289 | 10.948 | 11.240 | 87/100 | 0 | 0 |
| OpenCV ArUco | 27.248 | 115.151 | 172.330 | 100/100 | 0 | 0 |
| OpenCV ArUco, subpixel | 26.643 | 114.988 | 172.774 | 100/100 | 0 | 0 |
| ArUco3 full | 17.159 | 26.819 | 37.638 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.244 | 9.233 | 11.090 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈32 px | 8.818 | 13.018 | 22.303 | 100/100 | 0 | 0 |
| ArUco Nano | 3.203 | 9.538 | 10.108 | 100/100 | 0 | 0 |
| RapidTag | 10.015 | 21.117 | 28.177 | 100/100 | 0 | 0 |
| RapidTag, subpixel | 9.997 | 21.308 | 28.189 | 100/100 | 0 | 0 |

### jpeg, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.594 | 2.714 | 2.943 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=16 | 1.035 | 4.208 | 4.531 | 100/100 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.438 | 2.079 | 2.246 | 100/100 | 0 | 0 |
| AprilTag, WPILib defaults | 7.833 | 17.463 | 19.885 | 100/100 | 0 | 0 |
| AprilTag, decimate 2 | 9.520 | 22.569 | 24.405 | 100/100 | 0 | 0 |
| AprilTag, full resolution | 27.080 | 65.332 | 68.792 | 100/100 | 0 | 0 |
| Locus standard | 11.415 | 24.325 | 25.058 | 100/100 | 0 | 0 |
| Locus, decimate 2 | 7.199 | 12.070 | 12.645 | 100/100 | 0 | 0 |
| OpenCV ArUco | 29.228 | 83.109 | 104.015 | 100/100 | 0 | 0 |
| OpenCV ArUco, subpixel | 29.361 | 83.361 | 103.884 | 100/100 | 0 | 0 |
| ArUco3 full | 22.025 | 34.585 | 39.968 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.989 | 9.251 | 11.301 | 100/100 | 0 | 0 |
| ArUco3, minimum ≈32 px | 9.000 | 13.889 | 16.120 | 99/100 | 0 | 0 |
| ArUco Nano | 3.650 | 9.845 | 10.346 | 100/100 | 0 | 0 |
| RapidTag | 12.162 | 20.279 | 20.807 | 89/100 | 0 | 0 |
| RapidTag, subpixel | 12.230 | 20.295 | 20.886 | 89/100 | 0 | 0 |

### busy-background, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.532 | 2.455 | 2.617 | 97/97 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.903 | 3.740 | 3.976 | 97/97 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.412 | 1.874 | 1.947 | 97/97 | 0 | 0 |
| AprilTag, WPILib defaults | 29.594 | 39.307 | 41.025 | 97/97 | 0 | 0 |
| AprilTag, decimate 2 | 40.029 | 48.956 | 49.932 | 97/97 | 0 | 0 |
| AprilTag, full resolution | 140.038 | 193.443 | 200.183 | 97/97 | 0 | 0 |
| Locus standard | 19.249 | 21.483 | 22.086 | 97/97 | 0 | 0 |
| Locus, decimate 2 | 9.009 | 12.142 | 12.380 | 97/97 | 0 | 0 |
| OpenCV ArUco | 60.167 | 115.082 | 147.773 | 97/97 | 0 | 0 |
| OpenCV ArUco, subpixel | 60.100 | 114.708 | 147.877 | 97/97 | 0 | 0 |
| ArUco3 full | 20.593 | 46.883 | 54.537 | 97/97 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.751 | 12.667 | 19.362 | 97/97 | 0 | 0 |
| ArUco3, minimum ≈32 px | 9.728 | 28.812 | 32.512 | 97/97 | 0 | 0 |
| ArUco Nano | 3.182 | 5.834 | 6.039 | 97/97 | 0 | 0 |
| RapidTag | 9.208 | 17.383 | 17.865 | 87/97 | 1 | 0 |
| RapidTag, subpixel | 9.427 | 17.295 | 17.604 | 87/97 | 1 | 0 |

### frame-edge, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.489 | 2.360 | 2.606 | 88/88 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.826 | 3.684 | 3.893 | 88/88 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.356 | 1.769 | 1.889 | 88/88 | 0 | 0 |
| AprilTag, WPILib defaults | 30.852 | 40.758 | 44.360 | 88/88 | 0 | 0 |
| AprilTag, decimate 2 | 38.189 | 49.826 | 53.675 | 88/88 | 0 | 0 |
| AprilTag, full resolution | 144.966 | 200.737 | 211.082 | 88/88 | 0 | 0 |
| Locus standard | 19.079 | 31.825 | 36.713 | 88/88 | 0 | 0 |
| Locus, decimate 2 | 8.637 | 12.183 | 14.822 | 88/88 | 0 | 0 |
| OpenCV ArUco | 26.258 | 91.469 | 123.488 | 84/88 | 0 | 0 |
| OpenCV ArUco, subpixel | 26.337 | 91.423 | 123.252 | 84/88 | 0 | 0 |
| ArUco3 full | 15.987 | 29.168 | 34.646 | 84/88 | 0 | 0 |
| ArUco3, minimum ≈64 px | 5.033 | 9.530 | 14.252 | 82/88 | 0 | 0 |
| ArUco3, minimum ≈32 px | 7.470 | 12.179 | 19.067 | 81/88 | 0 | 0 |
| ArUco Nano | 2.939 | 10.243 | 12.075 | 88/88 | 0 | 0 |
| RapidTag | 9.166 | 20.289 | 24.046 | 73/88 | 1 | 0 |
| RapidTag, subpixel | 9.088 | 20.544 | 24.714 | 73/88 | 1 | 0 |

### noise-free, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.333 | 0.437 | 0.479 | 108/108 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.521 | 0.653 | 0.681 | 108/108 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.257 | 0.353 | 0.379 | 108/108 | 0 | 0 |
| AprilTag, WPILib defaults | 3.438 | 4.014 | 4.201 | 108/108 | 0 | 0 |
| AprilTag, decimate 2 | 3.269 | 3.981 | 4.125 | 108/108 | 0 | 0 |
| AprilTag, full resolution | 10.280 | 11.609 | 11.935 | 108/108 | 0 | 0 |
| Locus standard | 5.632 | 6.617 | 6.855 | 108/108 | 0 | 0 |
| Locus, decimate 2 | 4.918 | 5.891 | 6.063 | 108/108 | 0 | 0 |
| OpenCV ArUco | 10.593 | 14.735 | 19.646 | 108/108 | 0 | 0 |
| OpenCV ArUco, subpixel | 10.558 | 14.707 | 19.729 | 108/108 | 0 | 0 |
| ArUco3 full | 9.235 | 12.991 | 20.034 | 108/108 | 0 | 0 |
| ArUco3, minimum ≈64 px | 3.200 | 5.385 | 5.947 | 108/108 | 0 | 0 |
| ArUco3, minimum ≈32 px | 4.282 | 7.438 | 8.853 | 108/108 | 0 | 0 |
| ArUco Nano | 1.844 | 2.506 | 3.304 | 108/108 | 0 | 0 |
| RapidTag | 5.839 | 6.570 | 6.968 | 45/108 | 0 | 0 |
| RapidTag, subpixel | 5.830 | 6.522 | 6.713 | 45/108 | 0 | 0 |

### dark-background, 1920x1080

| Detector | p50 ms | p95 ms | p99 ms | Found / tags | Wrong IDs | Duplicates |
| --- | --- | --- | --- | --- | --- | --- |
| NAPA (default, min_tag_px=22, split_touching=auto) | 0.423 | 1.216 | 1.390 | 107/107 | 0 | 0 |
| NAPA, min_tag_px=16 | 0.758 | 2.008 | 2.165 | 107/107 | 0 | 0 |
| NAPA, min_tag_px=32 | 0.317 | 0.719 | 0.789 | 107/107 | 0 | 0 |
| AprilTag, WPILib defaults | 30.585 | 40.654 | 42.723 | 89/107 | 0 | 0 |
| AprilTag, decimate 2 | 36.921 | 49.435 | 51.622 | 107/107 | 0 | 0 |
| AprilTag, full resolution | 154.042 | 198.585 | 203.620 | 107/107 | 0 | 0 |
| Locus standard | 20.016 | 30.362 | 38.805 | 107/107 | 0 | 0 |
| Locus, decimate 2 | 8.022 | 10.602 | 11.159 | 107/107 | 0 | 0 |
| OpenCV ArUco | 16.685 | 37.414 | 38.311 | 107/107 | 0 | 0 |
| OpenCV ArUco, subpixel | 16.786 | 37.483 | 38.448 | 107/107 | 0 | 0 |
| ArUco3 full | 15.477 | 29.429 | 32.437 | 105/107 | 0 | 0 |
| ArUco3, minimum ≈64 px | 6.281 | 14.282 | 16.023 | 82/107 | 0 | 0 |
| ArUco3, minimum ≈32 px | 7.453 | 18.976 | 21.075 | 92/107 | 0 | 0 |
| ArUco Nano | 3.108 | 8.402 | 8.788 | 107/107 | 0 | 0 |
| RapidTag | 8.027 | 17.521 | 18.381 | 7/107 | 0 | 0 |
| RapidTag, subpixel | 8.121 | 17.653 | 18.232 | 7/107 | 0 | 0 |

## Provenance and limitations

These synthetic images and single-host timings do not establish real-camera accuracy or a universal winner. This run does not measure multicore throughput or isolated RSS. CPU2 ran between 2188 and 4600 MHz and package temperatures reached 97°C; no throttle counters were captured. See the [measurement audit](audit.md) for monitor observations and limits.

Platform: `Linux-7.0.0-38-generic-x86_64-with-glibc2.43`. Full machine metadata and effective backend versions/settings are in matrix.json.gz. Frame pixel-hash prefixes and annotations were also checked against the original fixed run; the hashes cover 64-bit SHA256 prefixes, not full pixel digests.

Source commit: `614d5c991fb76c5fc464718230bb37b8b83fad96`. NAPA binary SHA256: `fef8d0f57313ae7f2dbab8bee6cfa890c72ca3d5c38bb2b18f34915ed232b949`. Maximum truth/NAPA detections: 35/35, below 64. Source hashes and recorded NAPA settings were checked against protocol.json; peer binary hashes are not a complete inventory of loaded native code. Binary available and hash-verified locally: True.

[Protocol](protocol.json), [raw metadata/settings](matrix.json.gz), [per-frame measurements](matrix.csv.gz), [analysis](analysis.json.gz), [commands](commands.md), [adapter validation](validate.json.gz), [monitor](monitor.tsv.gz).
