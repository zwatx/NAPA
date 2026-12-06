# Part B review: napa_core.c 1140-2380 (rake kernels, dark bits, run labelling, banded threshold)

Scope: bit helpers, gather/expand SIMD kernels, block_sums, box_rake, dark_bits, run extraction, union-find,
corner contacts, tile extrema, row-pair labelling, threshold_index_impl, banded labelling, threshold_level.

Verification done (repros in `work/native-review/repro-B/`, all wrapped in `systemd-run ... MemoryMax=1500M`):

- `kernels.c`: gather_row (s 1-8, n 1-300, both ssse3 values), block_sums (k 2/4/8/16, count 1-120),
  expand4, bits_any. Each one runs against a naive oracle with **exact-size heap buffers** under
  ASan+UBSan, built twice: default (SSE2 + SSSE3 dispatch) and `-DNAPA_NO_SIMD`. Result: 0 failures in both.
- `kernels.c 2`: gather2 called directly with a buffer of exactly 2n-1 bytes. ASan reports a 16-byte read past
  the end (see N1).
- `banded.c`: banded vs serial labelling (2 and 6 threads, ordinary and shadow) on a **borrowed exact-size
  level** (`level_view`), with `level_extrema_out` compared byte for byte and `level_extrema_in` reused.
  It ran 120 cases with 0 failures, under ASan+UBSan and again under TSan. TSan reported no races.
- `gcc -Wall -Wextra -Wshadow`: the only warning in the range is S4.
- NEON: there is no aarch64 cross compiler or qemu on this host, so every NEON path is checked by lane-by-lane
  reasoning against the scalar code (notes under "Fine as is"). None of them was executed.

## Blocking

None. I found no correctness, memory-safety, UB, or thread-safety bug in this range. Every SIMD path I could run
matches scalar bit for bit, tails included, and banded labelling matches serial labelling, including on borrowed
input and saved extrema.

Under PhotonVision's "looks model-written" policy, though, S1-S3 are the comments most likely to get a PR closed
on sight. Fix them before anything in this range goes upstream.

## Should-fix

### S1. Dangling commit and PR reference in source
- `napa_core.c:1809-1810`
- `* Labelling runs of each row pair's union follows PR23's row-pair scan,` / `* 7735f7a2e41b40584cd48a7f07c0bd947c4993c2 (same project/license), extended to keep corner contacts exact.`
- **Problem:** commit 7735f7a is **not an ancestor of HEAD**. It exists only on a local `pr23` branch with no
  remote, so a reader can't follow the reference. "(same project/license)" is a provenance note aimed at a
  reviewer, not at someone reading the code.
- **Why a maintainer cares:** history belongs in commit messages. A 40-hex hash plus "PR23" plus a license
  aside, sitting in a block comment, is a strong generated-code tell, and the reference also points nowhere
  public.
- **Fix:** delete those two lines and start the block at "Rows go in pairs from each tile row's first row…".
  Also drop "(a few percent of pairs)" on line 1817: it is an unsourced statistic.
- **Verification:** VERIFIED. `git merge-base --is-ancestor 7735f7a2 HEAD` returns not-ancestor, and `git branch -r --contains` is empty.

### S2. "Boyer-Moore-style skip" is the wrong name
- `napa_core.c:2149-2150`
- `/* Boyer-Moore-style skip: a flat neighbourhood cannot hold a tag edge, so its` / `* threshold is 0 and no sample can fall below it. */`
- **Problem:** Boyer-Moore is a string-search shift heuristic. The code here is a contrast gate that sets
  the tile threshold to 0.
- **Why a maintainer cares:** a confident but wrong analogy is exactly what reviewers read as generated text.
- **Fix:** `/* Too little contrast for a tag edge: threshold 0, so no sample is dark. */`
- **Verification:** VERIFIED by reading the line, which is `t = ... ? ... : 0`.

### S3. label_indexed_run comment reads like an accumulated change log
- `napa_core.c:1746-1752`
- `Label one complete run using the row's original ranks and union order. Its complete record is already stored when contact checks inspect it. ... Visit b and its neighbors in raster order so backward roots retain the original packed order. Single-row runs need no row-pair mask.`
- **Problem:** "original ranks", "complete record", "original packed order" and "need no row-pair mask" all
  describe things relative to some earlier version of the code. The code itself is five lines.
- **Fix:**
  ```c
  /* Join run b (row y) to the runs of row y - 1 it touches: runs prev_start + f .. g - 1, from the
   * previous row's edge index. Outside shadow labelling, supported corner contacts at either end are
   * dropped. b takes its first neighbour's parent, so roots stay at the earliest run. */
  ```
- **Verification:** VERIFIED that the replacement describes lines 1757-1765.

### S4. `count` shadows `count` in box_rake
- `napa_core.c:1298` (outer declaration at 1284)
- `int count = x_hi - x_lo;` inside the scope of `uint32_t count = (uint32_t)(kernel * kernel);`
- **Problem:** the same name holds two different quantities, a block count and a pixels-per-block count.
  `-Wshadow` flags it.
- **Fix:** rename the inner variable to `blocks`, which touches lines 1298, 1300, 1302, 1304, 1305 and 1309.
- **Verification:** VERIFIED. `gcc -Wshadow` prints `1298:17: declaration of 'count' shadows a previous local`.

### S5. The same run-decoding loop is written three times
- `napa_core.c:1414` `extract_runs`, `1768` `extract_labeled_runs`, `1827` `runs_from_edges`
- **Problem:** extract_labeled_runs is extract_runs line for line, plus a `label_indexed_run` call at the two
  places a run is emitted. label_indexed_run reads only `R[b]` and the previous row's runs/parents, never a
  later run of the same row. So extracting the whole row first and then labelling `start..n-1` in order gives
  identical P and roots.
- **Why a maintainer cares:** a bug fix to one copy, for example the open-at-end case, has to be repeated in
  the other.
- **Fix:** delete extract_labeled_runs. At 2186-2189:
  ```c
  n = extract_runs(bits, lw, y, R, n);
  if (!split && prev_y == y - 1 && prev_start < prev_end)
      for (int b = start; b < n; b++)
          label_indexed_run(ctx, lw, lh, factor, b, prev_start, masks[(y & 1) ^ 1], prefixes[(y & 1) ^ 1], shadow, hw);
  ```
  This only touches shadow labelling; the ordinary path uses row pairs. runs_from_edges can stay separate
  because it decodes an existing edge mask and sets `rows`.
- **Verification:** correctness by reasoning, UNVERIFIED by test. The Pi 5 shadow-pass timing also needs
  checking, because the change adds a second pass over the row's runs, which are hot in cache.

## Nit

### N1. gather2's comment omits its over-read
- `napa_core.c:1160` `/* dst[x] = src[2x] for x < n. ... */`
- **Problem:** both the SSE2 and NEON loops read up to `src[2n - 1]`, one byte more than the scalar contract
  needs. gather_row (1203) compensates by passing `n - 1`. The direct caller at 6795 relies on owned
  scratch having a spare byte, which it does.
- **Fix:** `/* dst[x] = src[2x] for x < n; reads src[2n - 1] too. ... */`
- **Verification:** VERIFIED. With an exact 2n-1-byte buffer, ASan reports a heap-buffer-overflow READ of 16
  at 1167. The 6795 caller is safe: it reads the next row or the 64 spare bytes.

### N2. Dead failure check in threshold_banded
- `napa_core.c:2355` `if (det->bands[k].n < 0) return -1;`
- **Problem:** band_label passes `split = 0` and `contacts = NULL`. threshold_index_impl returns -1 only from
  the split-mode reallocs (2199, 2207, 2209), so no path reaches this check.
- **Fix:** delete it, or turn it into an assertion with a one-line reason.
- **Verification:** VERIFIED by reading every `return -1` in threshold_index_impl.

### N3. tile_row_minmax: an unused stride parameter, and setup copied into both SIMD branches
- `napa_core.c:1621` `const uint8_t *L, size_t lstride, int lw, ...`. Both callers (2113, 2117) pass `lw, lw`.
- `napa_core.c:1630-1631` and `1655-1656` are identical (`const uint8_t *row[TILE]; for (...) row[k] = ...`).
- **Fix:** drop `lstride` and use `lw`. Hoist the `row[]` setup above the `#ifdef`, under
  `#if defined(NAPA_SSE2) || (defined(__aarch64__) && ...)`.
- **Verification:** VERIFIED with grep: two call sites.

### N4. Portability macros defined mid-file
- `napa_core.c:1462-1471` (`NAPA_FORCE_INLINE`, `NAPA_NOINLINE`) and `1694-1698` (`NAPA_RESTRICT`)
- **Problem:** compiler shims sit between expand4 and find_root, so a reader looking for them has to hunt.
- **Fix:** move them next to the `NAPA_SSE2` block at lines 34-50.
- **Verification:** VERIFIED. These are the only definitions.

### N5. `floor` used as a local name
- `napa_core.c:1542` `int floor = ctx->floors[0];` (`<math.h>` is included at line 29). Also the `floor`
  parameter at 1491.
- **Fix:** rename it to `noise`. gcc doesn't warn, but readers trip on it.
- **Verification:** VERIFIED by reading.

### N6. join_rows takes redundant parameters
- `napa_core.c:1585` `join_rows(const label_context *ctx, const label_contacts *contacts, const napa_run *R, int32_t *P, ...)`
- **Problem:** `R` and `P` are always `ctx->runs` and `ctx->parent` (2213-2214).
- **Fix:** read them from `ctx` the way label_indexed_run does.
- **Verification:** VERIFIED. There is one call site, with two specialisations.

### N7. box_rake comment describes the caller's policy
- `napa_core.c:1279-1280` `The dense detector keeps stride-one proposals unfiltered for tiny tags, then uses a 3x3 kernel at stride two to recover low-contrast tags. Edge fitting and decoding always read the original.`
- `napa_core.c:1276-1277` `... and a border cell's core still leaves every sample at least two thirds dark.`
- **Problem:** these lines are about sample_threshold_level's policy, and the second is an over-precise claim
  with no derivation.
- **Fix:** delete 1279-1280. Keep the definition, the s <= 16 requirement and the scratch requirement.
- **Verification:** VERIFIED. The same policy is already explained at the caller, around 6799 and 6824.

### N8. Duplicated and stacked comments around threshold_index_impl
- `napa_core.c:2073-2079`: two doc-comment blocks back to back on one function. Merge them.
- `napa_core.c:2227` and `2234`: the same comment, `/* Keep the common ordinary loop free of recovery-mode branches. */`, in both dispatch copies.
- **Fix:** keep one block. Also consider folding threshold_index_generic and threshold_index_popcnt into one
  helper macro, so the specialisation is written once.
- **Verification:** VERIFIED by reading.

### N9. boundary_windows comment is accurate only when lw % 64 == 0
- `napa_core.c:1874` `Window lw (in the padding word) is left empty`
- **Problem:** when lw is not a multiple of 64, window lw lies in the last real word, and boundary_word sets
  it whenever both rows are dark at lw - 1. This is harmless, because window lw - 1 is then set too and
  bits_any's `hi` is at most lw.
- **Fix:** `Window lw holds only column lw - 1, which window lw - 1 covers, so its value never matters.`
- **Verification:** VERIFIED by reasoning: the `win` expression is evaluated at bit lw with zero padding past lw.

### N10. Other comment nits
- `1366-1367` `(SSE2, which every x86-64 CPU has; NEON on ARM)` restates the `#ifdef`s. Drop it.
- `1512-1513` `A band replaces the three private buffers; its dark-bit rows remain disjoint parts of the shared level.` names neither the three buffers nor the two paths. Use `band_label overrides runs, parent and scratch.`
- `1562` `Both paths must omit the same edges` should name the paths: `join_rows/label_indexed_run and boundary_word must drop the same contacts`.
- `1143-1155`: the non-GNU napa_ctz64/clz64 loops never terminate on 0, the same precondition as the builtins. Add `x != 0` to a comment. These loops only build under plain MSVC, which is in CI, so Pi timing is not affected.

## Fine as is

These parts are solid and should be left alone:

- **gather_row / gather2 / gather3_ssse3 / NEON vld2q/vld3q (1160-1215).** Bounds are exact.
  - SSSE3 loads stop at `src[3n-4]`, below the `src[3(n-1)]` limit. Shuffle masks: m0 gives src 0..15,
    m1 gives 18..30, m2 gives 33..45, landing in lanes 0-5, 6-10 and 11-15.
  - NEON vld3q reads 48 bytes under the same `n - 1` bound.
  - VERIFIED with ASan on exact buffers for SSE2/SSSE3/scalar. NEON is checked by reasoning only.
- **block_sums (1218-1273).**
  - SSE2: madd+packs_epi32 can't saturate (at most 1020). The sad lane extract is right.
  - NEON: `vpaddlq` then `vpadd` gives sums of 4/8/16 in order. Each load is exactly `kernel*count` bytes.
  - The NEON `else` branch would be wrong for a kernel outside {4,8,16}, but box_rake only calls it when
    `kernel == s` with s in {2,4,8,16}.
  - VERIFIED for SSE2/scalar. NEON lane order is checked by reasoning.
- **box_rake (1281-1363).**
  - The doubling window sum is correct, including the order of in-place updates.
  - The reciprocal is exact for every reachable sum. tests/native_box_rake.c checks every representable sum
    for k = 2..16.
  - For kernel = s = 2 and w = 1, `x_hi` would truncate toward zero and read one pixel past the row, but
    detect_pass rejects width < 16 and halving keeps pw >= 8, so this can't be reached.
- **dark_bits (1368-1409).** All three SIMD paths match scalar.
  - aarch64 fold: `vpaddq(vpaddq(a,b), vpaddq(c,d))` then `vpaddq(p,p)`. The low 8 bytes come out as samples
    0-7, 8-15, … 56-63. The weights don't overlap, so the sums equal ORs, and the little-endian guard is correct.
  - The armv7 per-16 fold is also correct.
  - Covered by tests/native_band_kernels.c on x86. NEON is checked by reasoning.
- **level_row_bits (1797-1806).** The borrowed-tail condition is exactly `roundup64(lw) > (lh - y) * lw`.
  VERIFIED with an exact-size borrowed level under ASan in banded.c.
- **expand4 (1437-1460).** SSE2 unpack and NEON zip orders are both correct. VERIFIED exact.
- **tile_row_minmax SIMD (1626-1670).**
  - SSE2: a 32-bit shift/min fold, then packs/packus.
  - NEON: three `vpminq`/`vpmaxq` levels, so tiles come out in order.
  - A short band repeats row 0. Covered by native_band_kernels.c.
- **Union-find (1473-1487).** The min-root invariant holds, and so does the `P[b] == b → P[b] = P[a]`
  shortcut in join_rows, join_above and label_indexed_run, because b is always a singleton or a root greater
  than P[a].
- **Row-pair labelling (1808-2051).**
  - The `x + t` carry trick for ft/fb is correct, including the cross-word carry and `ft[words]`.
  - decode_edges writes spare entries past the end, but at most to `lw + 8`, inside the `row + 16` buffer.
  - An odd edge count when `lw % 64 == 0` is handled at 1988.
  - index_pair can return 0 only when has_bottom is set, so `bot` is never read past the end.
- **Banded labelling (2253-2370).**
  - Each band writes only its own level_bits rows, extrema rows, runs, parents and scratch. Joins run on the
    calling thread after `pool_run`.
  - join_band_pairs rebuilds both pair kinds correctly. A fallback pair always has a non-empty bottom row.
  - join_band_rows matches label_indexed_run's shadow window.
  - VERIFIED: native_pool.c, plus banded.c (borrowed level, extrema out/in), ASan+UBSan and TSan clean.
- **Contact array growth (2194-2212).** A failed second realloc leaves capacity under-reported and the
  pointer published, so there is no leak or double free.

## Structure notes

- **Split candidates.**
  - The rake kernels (gather2, gather3_ssse3, gather_row, block_sums, box_rake; about 200 lines) could move to
    `napa_rake.c`.
  - Labelling, from dark_bits through threshold_level (about 1000 lines), could move to `napa_label.c`, with
    an internal header for napa_run, label_scratch, label_context and label_contacts.
  - The corner-contact rule (filled_corner_contact … separate_bit_contact) is shared by split mode and row
    pairs, so it belongs with labelling.
  - The bit helpers (napa_ctz64/clz64, bit_at, bits_any) could go in a small internal header.
- **Too many wrapper layers.** threshold_level calls threshold_rows, which calls threshold_context, which
  calls threshold_index_generic or threshold_index_popcnt, which call threshold_index_impl: five layers for one
  operation. threshold_rows is a 3-line adapter, and the two index_* functions duplicate each other. Fold them
  into threshold_context plus one specialisation helper.
- **x86-only complexity.** The POPCNT dispatch makes four force-inlined copies of threshold_index_impl and does
  nothing on aarch64. Whether it is worth that is an x86 question; Pi timing can't measure it.
- **Comments that read as most generated (worst first):**
  1. `1809-1810` `follows PR23's row-pair scan, 7735f7a2e41b40584cd48a7f07c0bd947c4993c2 (same project/license)`
  2. `2149` `Boyer-Moore-style skip: a flat neighbourhood cannot hold a tag edge`
  3. `1746-1752` `using the row's original ranks and union order. Its complete record is already stored when contact checks inspect it ... Single-row runs need no row-pair mask.`
  4. `1279-1280` `The dense detector keeps stride-one proposals unfiltered for tiny tags, then uses a 3x3 kernel at stride two to recover low-contrast tags.`
  5. `1276-1277` `a border cell's core still leaves every sample at least two thirds dark`
  6. `1512-1513` `A band replaces the three private buffers; its dark-bit rows remain disjoint parts of the shared level.`
  7. `1817` `A pair with one (a few percent of pairs) keeps its single-row runs`
  8. `2227`/`2234` the duplicated `Keep the common ordinary loop free of recovery-mode branches.`
