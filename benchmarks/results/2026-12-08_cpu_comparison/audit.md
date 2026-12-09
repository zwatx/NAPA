# Measurement completion and monitor audit

The measurement runner exited 0, including its final checks of all six recorded source hashes and the NAPA binary.
Both native shims had the same hashes as in the 15 November run, checked before timing. The report generator exited
0 and verified the binary hash against a local copy of the measured build. Timing ran from
2026-12-08T22:59:29.882908+00:00 to 2026-12-09T01:40:32.029573+00:00 (2h 41m 2s).

All 16 configurations completed all 4,500 frames: 3,000 main, 600 stress and 900 range. The raw CSV retains
72,000 rows and 720,000 positive wall-time samples, plus 720,000 positive CPU-time samples. Every row has ten
timed samples and stable outputs across repetitions. No frames or timing outliers were removed. The largest
individual retained wall-time sample is 262.841344 ms. No backend was skipped. All preflight adapters had zero
wrong IDs, duplicates and blank detections; RapidTag variants found 7/11 known tags and the other 14
configurations found 11/11. Those misses were retained, not treated as skips.

All backends received the same pixels and truth per frame. All 4,500 frame pixel-hash prefixes and annotation
identities match the October 30 reference; the stored pixel digests are 64-bit SHA256 prefixes, not full digests.
Maximum truth and NAPA detections are both 35, below the output capacity of 64. NAPA settings were 22/16/32,
auto splitting, one worker, no shadow recovery or small-tag regrowth. All observed process threads were restricted
to CPU2; each backend's configured worker count was one. This does not mean the process contained only one OS
thread.

## Monitor observations

The monitor retained 1,917 samples from Unix timestamp 1796770774 through 1796780427, covering the timed run.

| Signal | Minimum | Median | p95 | Maximum |
| --- | --- | --- | --- | --- |
| CPU2 frequency, MHz | 2188 | 4286 | 4469 | 4600 |
| CPU2 busy, % | 100 | 100 | 100 | 100 |
| CPU3 sibling busy, % | 0 | 0 | 0 | 5 |
| Package temperature, °C | 75 | 91 | 94 | 97 |
| TCPU temperature, °C | 78 | 91 | 91 | 91 |
| System 1-minute load | 0.87 | 2.20 | 3.63 | 5.40 |

No CPU3 sample exceeded 10%. The recorded governor was powersave, EPP balance_performance, and turbo enabled.
Frequency was variable and package temperatures were high, as in November. These samples do not contain throttle
counters, per-call frequency, power or per-process sibling attribution: they cannot establish absence of thermal or
power throttling, nor attribute frequency variation to a particular cause. Five-second snapshots can miss short
excursions. Other system activity was present, and this was not an isolated thermal experiment.

The main NAPA configurations each returned one wrong ID on the same tag-free decoy frame `decoys-640x480-042`, as in
November; no duplicates. Stress and range had zero NAPA wrong IDs or duplicates. Quality counts each frame once.
Timing percentiles pool all timed calls; speed ratios use medians of paired per-frame median WPILib/detector ratios.
Conditional corner errors are not an unconditional accuracy metric.

See [report](report.md), [analysis](analysis.json.gz), [raw CSV](matrix.csv.gz), [raw metadata](matrix.json.gz),
[protocol](protocol.json), [preflight](validate.json.gz) and [monitor](monitor.tsv.gz).
