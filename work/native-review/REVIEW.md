# NAPA native code review (v0.6.1 source)

Scope: `src/napa_vision/_native/napa_core.c` (8491 lines), `napa_core.h`, `families.h`, `families/*.h`, the napa-java
JNI wrapper (`napa-java/src/main/native/napa_jni.cpp`) and the Python ctypes glue (`src/napa_vision/napa_detector.py`)
at their boundary. Line numbers are from `origin/master` (a9311ea), which has the same native source as v0.6.1; they
don't apply to any later branch. The repro programs build from the repository root, for example
`gcc -O1 -g -fsanitize=address,undefined -std=c99 -pthread -Isrc/napa_vision/_native <file>.c -lm`.

Correctness comes first, then anything that reads as model-written.

The per-range detail is in `parts/A.md` to `parts/E.md`, and the repro programs are in `repro-*/`. This file merges
those and keeps only what was checked.

## How it was checked

- **Sanitizer fuzz.** `tests/fuzz/napa_fuzz.c` was built with ASan, UBSan and leak checking (`-fno-sanitize-recover`),
  once with SIMD (SSE2/SSSE3 on this x86-64 host) and once with `-DNAPA_NO_SIMD`. Each build ran 2000 random inputs.
  Both exited 0 with identical counts: 706 detections and 1920 threaded-vs-serial comparisons (255 non-empty).
- **Warnings.** `gcc -Wall -Wextra -Wshadow -Wundef -Wstrict-prototypes -Wmissing-prototypes -Wcast-align` gives only
  8 `-Wshadow` hits (listed under should-fix) plus `-Wdouble-promotion` noise.
- **SIMD and threading.** The x86 SIMD kernels were compared against plain-C oracles on exact-size buffers under ASan.
  Banded vs serial labelling was compared under ASan and TSan.
- **Lens model.** Compared against OpenCV 5.0.0 `projectPoints`, `undistortPoints` and `cv::fisheye`.
- **Public API.** Contract repros in `repro-E/`.
- **Sanitizer gap.** GCC's `-fsanitize=undefined` leaves out `float-cast-overflow`; see should-fix 15.
- **Not run.** NEON was checked by reading only: this host has no aarch64 compiler or qemu, and no Pi was used.
  Nothing here was timed on the Pi.

## Blocking

### 1. `max_hamming = 0` still returns corrected tags for tag16h5, tag25h9, tag36h10 and tagCircle21h7

- **Where:** `napa_core.c:4755` and `napa_core.c:4766`.
- **Current text:**
  ```c
  int soft = L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;
  ...
  if (!exact && bi < 0 && slack == 0 && soft > max_hamming) {
  ```
- **Problem:** `napa_core.h:24` defines `max_hamming` as "corrected payload bits (0-3), capped by the family". For
  families with `soft_hamming > 0`, the soft-decision path ignores that value. With `max_hamming = 0` and one payload
  cell drawn at grey 120 between black 20 and white 235, `napa_detect` returns `[id 3 hamming 1]` for tag16h5, tag25h9,
  tag36h10 and tagCircle21h7. tag36h11 and the other four return nothing.
- **Inconsistency:** the blur-alternative path at `6691` does enforce `q.d.hamming <= policy->params->max_hamming`. So
  whether the same tag is accepted depends on which fit decoded it.
- **Why it matters:** "max error bits 0" is the standard false-positive guard for tag16h5. PhotonVision shows
  that setting to teams and shows a per-target hamming. A setting that says 0 next to a result that says 1 is the
  "misleading users" class of blocker.
- **Fix:** let the soft path extend only a nonzero budget, so 0 means exact codes:
  ```c
  int soft = max_hamming > 0 && L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;
  ```
  Then use the same acceptance rule at 6691 (see should-fix 4).
  - **Recall cost:** this costs recall for families whose `recommended_hamming` is 0 (tag16h5, tag25h9, tagCircle21h7). If that matters,
    make `recommended_hamming` 1 for them instead of hiding the correction under 0.
  - **If the current behaviour is kept:** document it on `napa_params.max_hamming` and expose `soft_hamming` in
    `napa_family_layout`.
- **Verified:** `repro-E/soft_hamming.c` and `repro-D/soft_hamming.c`. I re-ran the first myself.
- **Fixed differently:** #46 makes `max_hamming` cap every corrected bit and raises these families' defaults to
  their soft limit, so default results keep the soft correction and 0 means exact codes.

### 2. A calibrated lens drops tags whose border runs off the frame

- **Where:** `napa_core.c:3384` and `napa_core.c:3617`.
- **Current text:**
  ```c
  const int use_lens = im->lens != NULL && !outermost && capture == NULL && lens_frame_init(im->lens, in, &lens_view, plane,
  ...
  if (use_lens || frame_sides == NULL || !frame_side(im, a, b, r_out, &lx[k], &ly[k], &dx[k], &dy[k])) return 0;
  ```
- **Problem:** without a lens, a side with no edge because the frame cuts it is taken from the frame boundary
  (`frame_side`). With a lens set, `use_lens` is true wherever the lens bows the side, which is strongest at the frame
  edge. The cut side then returns 0 and the tag is lost.
- **Measured** (`repro-C/cut_lens.c`):

  | Frame | No lens | k1 = -0.05 | k1 = -0.3 |
  | --- | --- | --- | --- |
  | Tag cut 4 px into its left border | 1 (id 521) | 0 | 0 |
  | Tilted tag cut at the frame corner | 1 | 0 | 0 |
  | Control: same tag, not cut | 1 | 1 | 1 |

- **Why it matters:** PhotonVision passes every calibrated camera's intrinsics through `napa_set_lens`. Doing
  the right thing, calibrating, silently turns off a NAPA feature that has its own tests:
  `test_measures_tags_whose_border_runs_off_the_frame` and the tilted-corner test. Neither test sets a lens.
- **Fix:** fit a quad in pixels when the first fit, which always runs in pixels, already took a side from the frame
  edge. No retry is needed, because `*frame_sides` is set before refinement:
  ```c
  const int frame_cut = frame_sides != NULL && *frame_sides != 0;
  const int use_lens = im->lens != NULL && !outermost && capture == NULL && !frame_cut && lens_frame_init(im->lens, in, &lens_view, plane,
  ```
  Don't decide it by calling `frame_side` on each side before sampling. That also catches whole tags within a few
  pixels of the edge, where the lens matters most, and costs them about 0.2 px of corner accuracy. Add a lens case to
  both frame-cut tests, with frames rendered through the lens.
- **Verified:** I re-ran the repro on this tree. A first version of this fix (the `frame_side` pre-check) gave 1
  detection on all three frames with every lens; the fix above was checked with lens-rendered frames instead.

### 3. Comments that read as model-written, including a dangling commit hash

One comment per pattern, worst first:

- **`napa_core.c:1809-1810`:** "follows PR23's row-pair scan, 7735f7a2e41b40584cd48a7f07c0bd947c4993c2 (same
  project/license), extended to keep corner contacts exact."
  - The commit is not an ancestor of HEAD; it is not in this repository's history.
  - "(same project/license)" is aimed at a reviewer, not a reader.
  - **Fix:** delete both lines.
- **`napa_core.c:2149`:** "Boyer-Moore-style skip: a flat neighbourhood cannot hold a tag edge".
  - This is a wrong analogy: the code is a contrast gate.
  - **Fix:** `/* Too little contrast for a tag edge: threshold 0, so no sample is dark. */`
- **`napa_core.c:5510-5512`:** "never read a tag ID or introduce a second fit".
  - This is a disclaimer about what the code doesn't do.
  - **Fix:** `/* A small outline's fourth rough pick can fall inside the box: move it to the box corner the other three leave free. */`
- **`napa_core.c:3784-3787`:** "This cold refit uses the same input quad, image, samples and window; it does not rerun
  proposals or add a frame pass."
  - The comment argues the function isn't a retry. It is one (see should-fix 12).
- **Refactor-diary vocabulary.** Words like "original", "existing", "established", "retain", "preserve", "shared-tail"
  and "incoming paths" describe the diff instead of the code. Examples:
  - `1746-1752` "using the row's original ranks and union order. Its complete record is already stored..."
  - `2462-2463` "Confidence detections stay quarantined until established wholes are complete."
  - `3836-3837` "All families, including inverted families, retain the same floating-point values."
  - `7170` "Every value read after refine_candidate is assigned on both incoming paths."
  - `7197` "Confidence entries have no component fate; shared-tail writes stay local."
  - `7319-7321` "Retain the established mostly-outward fit window and final payload validation."
  - `7458` and `7495` "No established fates, coverage, outputs or restart changes."
  - `6680` "Preserve independent-light recovery when ordinary decoding failed."
- **Bookkeeping narration** that justifies a three-line loop:
  - `5254-5255` "Compute each accepted centre once, preserving corner summation order; caches have the same logical
    lengths as their output buffers."
  - `5292-5293` "keeping the common negative search independent of quad loads and the cold footprint calculation."
  - `6283` "It owns no component or queue pointers."
- **Unsourced statistics and over-precise claims:**
  - `1817` "(a few percent of pairs)"
  - `1276-1277` "at least two thirds dark"
  - `3218-3221` "exact to well under a thousandth of a pixel". This is false past about 600 px sides: 2.5e-3 px was
    measured on a 1500 px side through a 4K fisheye (`repro-C/knots_check.c`).
- **Restating the code** (`4577`, `5532`, `1366-1367`, `6720`) and **stacked double comments** on one function
  (`2073-2079`, `4129-4131`, `5650-5653`; the last describes `tone_fit` but sits on `tone_across`).
- **Why it matters:** these are the usual tells of generated code. A reviewer who hits three of them stops reading.
- **Fix:** delete each one, or cut it to a one-line *why*. The lens section's comments (2960-2963, 3022-3023,
  3152-3155) and `errors_connected`'s (4784-4787) are the model to copy.

## Should-fix

### 1. Zero or negative width/height return 0 ("no tags"), not -1

- **Where:** `napa_core.c:7557-7562`.
- **Current text:**
  ```c
  if (stride < width || max_out < 0) return -1;
  ...
  if (width < 16 || height < 16) return 0;
  ```
- **Problem:** `w=0`, `h=0`, `w=-5 stride=-5` and `h=-1` all return 0 from every detect entry point (`repro-E/api_contract.c`).
  The header promises -1 on invalid input. `napa_border_bias_cells` rejects sizes under 2, and the 30000 upper limit is
  enforced but not documented for `napa_detect`.
- **Why it matters:** a JNI caller passing an empty `Mat` gets "no tags" forever instead of an error.
- **Fix:**
  ```c
  if (width < 1 || height < 1 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE || stride < width || max_out < 0) return -1;
  ```
  Return `found`, not 0, for frames under 16 px: today that path is only safe because the shadow caller re-checks the
  size at 7667. Document "width and height 1-30000; frames under 16 px return 0".

### 2. `border_bias` divides by tag36h11's factor for every family

- **Where:** `napa_core.c:4100`, with its comment at 4066-4068.
- **Current text:** `double d = (cell_px - width_px) / 1.75;`
- **Problem:** a bias of δ shrinks the outline by δ per side and the border by 2δ, so `cell - width = δ(2 - 2/cells)`.
  The value 1.75 is correct only for cells = 8. For the other families the correction, and the value returned by
  `napa_border_bias_cells`, comes out 4-9% small: the true divisor is 1.60 for the 5-cell families and 1.667 for the
  6-cell ones.
- **Why it matters:** this is a hard-coded constant in a family-generic function, and the correction goes into
  corners and so into pose.
- **Fix:** `double d = (cell_px - width_px) / (2.0 - 2.0 / L->cells);` and update the comment. It costs nothing.
- **Verified:** I re-derived it. The size of the effect on real frames is unmeasured.

### 3. The tone size correction switches on and off at hard curvature thresholds

- **Where:** `napa_core.c:5836-5848`.
- **Current text:**
  ```c
  const int straight = m->curvature > NAPA_TONE_STRAIGHT_MIN_CURVATURE;
  ...
  if (m->curvature > NAPA_TONE_MAX_CURVATURE && !straight) return 0;
  ```
- **Problem:** this runs by default on blurred tag36h11 tags, not only under the gamma option. At blur 0.6 cell, the side
  shift goes -0.066, then 0, then +0.128 cell across curvature -0.1 and 0. A linear camera's estimate sits near 0.
- **Why it matters:** this is up to about 1.3 px of frame-to-frame corner jitter at 10 px cells. That is pose
  jitter, on by default.
- **Fix:** blend across both edges with the file's own `fade()` (4322), or drop the dead zone. Check on the Pi frame sets.
- **Verified:** the jump was found by evaluating both fitted polynomials. Jitter on real frames is unmeasured.

### 4. Eight re-decode sites decide "may this replace the decode?" with five different predicates

- **Where:** `napa_core.c:6348`, `6392`, `6411`, `6462`, `6480`, `6555`, `6566` and `6568`. The recovery decode at
  `6690` runs only after the ordinary decode failed, so it checks against `fit->early.id` and the policy limits instead.
- **Current text:**
  - `6348` checks only `(!policy->require_exact || d2.hamming == 0) && d2.id == q->d.id`.
  - `6411` also checks the hamming caps, the shadow rule and the piece rule.
- **Problem:** the border refit and the bias grow accept any hamming with the same ID.
  - **Piece case:** a split piece's h≤2 decode can become h3 after the refit, and then the gate at 7464 drops the tag.
  - **Any candidate:** the reported hamming and margin can get worse through a refit chosen on border darkness alone.
  - The code path was traced by reading; no frame was built that triggers it.
- **Why it matters:** copy-pasted multi-clause predicates have already drifted apart (see blocking 1). Losing a
  decoded tag to a cosmetic refit is an accuracy bug.
- **Fix:** one helper used at the eight replacement sites (not at 6690, where `q.d` holds no accepted decode):
  ```c
  /* d may replace now: same tag, no more corrected bits, allowed on this path. */
  static int may_replace(const napa_detector *det, const decode_policy *p, const napa_detection *now, const napa_detection *d) {
      return d->id == now->id && d->hamming <= now->hamming &&
             ((!p->require_exact && !p->shadow) || d->hamming == 0) &&
             (!p->piece || d->hamming <= det->fam.piece_hamming);
  }
  ```

### 5. Fisheye undistortion gives up when Newton overshoots the turning point

- **Where:** `napa_core.c:3044` and `napa_core.c:3053`.
- **Current text:**
  ```c
  double t = td < 3.0 ? td : 3.0, f = 0;
  ...
  if (!(g > 0)) return 0;
  ```
- **Problem:** Newton starts at θ = θd. With a strong positive k1 it can land past the rising branch and return "no ray"
  although a root exists. For k = (0.3, -0.2, 0.1, -0.02), 36 of 300 solvable values failed. Realistic calibrations with
  |k1| < 0.1 were unaffected in the sweep.
- **Fix:** keep a bracket [0, hi] and take the bisection midpoint whenever a Newton step leaves it or g ≤ 0. This costs
  nothing when Newton converges.
- **Verified:** `repro-C/fold_check.py`.

### 6. `-2` can leave partial results in `out`; only `napa_detect_shadows` says so

- **Where:** `napa_core.c:7502` writes `out` as it goes, then `7615-7618` returns -2.
- **Problem:** this applies to every detect call. Detector state does recover: after each injected allocation failure,
  the next call matched a fresh detector (`repro-E/soft_alloc.c`).
- **Fix:** move "on -2, out may hold partial results; discard them" to `napa_detect`'s comment, and have the other entry
  points say "same errors as napa_detect".
- **Check:** confirm `napa_jni.cpp` doesn't copy `out` back on -2 (see the JNI section).

### 7. `max_out` truncation keeps discovery order and hides that it truncated

- **Where:** `napa_core.c:7500-7504` and `7530-7552`.
- **Current text:** `return outputs->found < outputs->max_out ? outputs->found : outputs->max_out;`
- **Problem:** the first `max_out` results are kept in discovery order: finest level first, raster order, then extended
  shapes, pieces, shadows, soft and blocked. The clamped return can't tell "64 tags" from "64 of 90".
- **Fix:** keep the order, because the shadow/soft "ordinary results first" guarantee relies on it. Document it, and say
  "a return equal to max_out may mean more tags were found; pass a larger buffer". JNI uses 1024, so this doesn't affect
  PhotonVision today.

### 8. Experimental side channels inside the core decoder

- **Where:** `napa_core.c:4725-4734` (`det->grid_probe`), `4597-4661` (`soft_capture`, `blocked_capture`) and
  `8259-8265`.
- **Current text:**
  ```c
  det->grid_probe = &probe; decode_quad_impl(det, view, refined, params, 0, &unused, NULL, NULL, 0, NULL); det->grid_probe = NULL;
  ```
- **Problem:** `blocked_pass` calls the whole decoder only to read its sampled grid back through a detector field.
  - It works only because `napa_detect_options` clears `soft_capturing` first (8474). If that line moves, the decoder
    appends to `blocked_candidates` while `blocked_pass` iterates it, and a realloc leaves `e` dangling.
  - The "fill a soft_candidate" block is pasted three times.
- **Fix:** split cell sampling out of `decode_quad_impl` (lines 4672-4734) as
  `sample_cells(L, im, q, params, grid, &black, &white)`. Call it directly from `blocked_pass` and delete `grid_probe`.
  Add a `fill_soft_candidate()` for the three copies.

### 9. Copy-pasted numeric kernels

- **Corner intersection of adjacent sides:** written out 7 times, at `2717-2725`, `2876-2880`, `3688-3701`, `3707-3717`,
  `4426-4432`, `4923-4929` and `5853-5859`.
  - Each copy has an unexplained `fabs(cross) < 0.2` and `4.0 * reach + 2.0`.
  - NaN handling differs: `mv > X` at 3701 lets NaN through, while `!(mv <= X)` at 3717 rejects it.
  - **Fix:** one `intersect_sides(lx, ly, dx, dy, min_sin, out)` with named, explained limits, using the NaN-rejecting
    form.
- **Weighted TLS line fit:** written 3 times (`2490`, `2925`, `2769`). The half-angle block at 2512-2522 and 2947-2952
  is character-for-character identical.
  - `fit_curve_side` (2610-2627) carries its own Gauss-Jordan 120 lines above `solve_3x3` (2743).
  - **Fix:** one `tls_axis()`, and `solve_3x3` everywhere.
- **Run extraction:** `extract_runs` (1414) and `extract_labeled_runs` (1768) are the same loop plus one call. Extract,
  then label `start..n-1`. Measure the shadow pass on the Pi.
- **Positive-winding swap:** written 10 times (6381, 6402, 6429, 6460, 6471, 6684, 7970, 8256, 8443 and others). Use one
  `wind_positive(q)`.
- **Buffer growth:** hand-rolled 11 times, with three different overflow policies, at 4621, 4650, 5092, 5123, 5256, 5444,
  5479, 5965 and elsewhere.
  - None of them leaks: every site keeps the old pointer on failure.
  - **Fix:** one `grow(void **p, size_t *cap, size_t need, size_t elem)` helper.

### 10. Functions too long to review

- **`process_level_candidates`** (7114-7508) is 395 lines. `goto refine_candidate` (7210) jumps past about 230 lines of
  initialised locals to the label at 7441.
  - It also has `-Wshadow` hits at 7163 (`s`), 7164 (`last`) and 7416 (`confidence`).
  - The shadowed `s` is a real hazard, because the `TRACE` macro (1101-1107) captures whatever `s` is in scope.
  - **Fix:** split it into `try_candidate()` and `accept_refined()`. The confidence entry then calls those, with no
    `goto`.
- **`fit_sides_impl`** (3361-3755) is 400 lines with 18 parameters, 7 of them nullable outputs. It has a backward
  `goto retake`, and `NAPA_FORCE_INLINE` stamps it into three wrappers.
  - **Fix:** pass a `side_fit_extras` struct (NULL means none) and an explicit `dense` flag instead of `max_points > 24`.
  - **Fix:** turn `retake` into a two-iteration loop.
  - **Fix:** pull out `profile_edge()` (3466-3563) and `ends_unbroken()` (3625-3654).
  - **Fix:** drop the force-inline unless a Pi measurement says otherwise.
- **`decode_quad_impl`** (4667-4815) has 10 parameters and 4 optional outputs. Split it into `sample_cells`,
  `sharpen_cells`, `match_code` and `fill_detection`.
- **`threshold_level`** passes through five layers to reach `threshold_index_impl`
  (`threshold_rows → threshold_context → threshold_index_{generic,popcnt} → threshold_index_impl`). Fold the adapters.
- **Other `-Wshadow` hits:** 1298 (`count` in `box_rake`), 4225 (`M`), 4513 (`scale`), 6828 (`sigmas`) and 8457
  (`width` shadows a parameter in `napa_border_bias_cells`). Rename them.

### 11. Tuned constants with no provenance

- **Where:** `napa_core.c:989-1043` and `5641-5647`.
- **Examples:** `NAPA_TONE_MIN_FIT 0.94719`, `NAPA_SOFT_MIN_SIDE 8.172`, `NAPA_SOFT_MAX_SIDE 18.933`,
  `NAPA_SOFT_MAX_CONTRAST 238.118`, `NAPA_SOFT_MIN_SPREAD 0.4338`, `NAPA_SOFT_MIN_NCC 0.900182`, and the 10-coefficient
  tone polynomial `-0.00567 + s * (0.09974 + ...)`.
- **Problem:** no script in the repo produces them. Five or six significant figures read as fitted to one dataset.
- **Why it matters:** "Where did this magic number come from?" is the single most common comment in
  these reviewers' history.
- **Fix:** commit the fitting script and cite it in one line above each block. Round the thresholds to the precision
  the data supports. Default-path constants come first (`NAPA_TONE_*` and the curve/lens limits).

### 12. Retry-shaped paths in the default pipeline

- **`fit_independent_alternate`** (3788, called at 6681) refits after a failed final decode. Its comment argues that it
  isn't a retry.
- **Linear-patch re-entry:** `goto refine_candidate` at 6660-6665 and 6700-6705.
- **Neck restart:** `goto start` at 7620-7624.
- **`split_touching = 2`** re-runs the whole detection (`detect_ordinary`, 7634-7645).
- **Problem:** these are the second-pass patterns the project otherwise avoids. They also make one candidate's path hard
  to follow.
- **Not proposing a change** in this review. Before more are added, track each one's recall gain against its Pi cost, and
  fold the gainers into the first pass. That is a design follow-up, not a merge blocker.

### 13. x86-only SIMD on paths the Pi runs as scalar

- **Where:** `napa_core.c:2382-2409` (`profile_fixed` SSE2) and `3841-3879` (`sample_points_impl` SSE2).
- **Problem:** there is no NEON branch, so the Pi always runs the scalar loop. That is 66 lines of x86 tuning,
  including store-forwarding notes, that the project's own speed judge never runs.
  - The x86 SSE2 output is bit-identical to scalar today (`repro-C/misc_check.c`).
  - The POPCNT dispatch's four force-inlined copies of `threshold_index_impl` also do nothing on aarch64.
- **Fix:** delete the SSE2 blocks, or keep them only with a CI parity test against `-DNAPA_NO_SIMD`. If `profile_fixed`
  matters on the Pi, it is the place to measure for NEON.

### 14. `tone_side_visible`: stale bound and dead checks

- **Where:** `napa_core.c:5581`, `5594` and `5596`.
- **Problem:** `offsets` is always 11-21, so `offsets < 8` and `offsets > MAX_OFFSETS` never fire, and `profile[1024]`
  uses 21 entries.
  - `far_offset` assumes a 0.25 step, but the step is `c/8` once c ≥ 2. The corner check then stops up to 0.05 px short
    in 55 of 97k sampled cases.
- **Fix:** `const double far_offset = -1.3 * c + dp * (offsets - 1);`, size the profile array to 21, and drop the dead
  conditions.

### 15. Float-to-int UB in the fixed-point profile step, reachable from `napa_border_bias_cells`

- **Where:** `napa_core.c:3443-3444`. The same pattern is in `lens_profiles` at 3286-3287.
- **Current text:**
  ```c
  double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
  int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
  ```
- **Problem:** the cast runs before `inside` is checked. `napa_border_bias_cells` accepts any finite corners, so large ones
  (around 1e8) push `step * 65536` past `INT32_MAX`. UBSan reports
  `napa_core.c:3444:103: runtime error: 4.38858e+10 is outside the range of representable values of type 'int'`
  (`second-review/verify_bugs3.c`, repro A).
- **Why it was missed:** GCC's `-fsanitize=undefined` doesn't include `float-cast-overflow`, so the CI fuzz job can't see
  this class of bug.
- **Fix:**
  - Range-check before casting, and treat an out-of-range step as not `inside`:
    ```c
    const int fixed_ok = fabs(ixd) < 2e9 && fabs(iyd) < 2e9;
    int32_t ixp = fixed_ok ? (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5) : 0, iyp = fixed_ok ? (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5) : 0;
    ```
  - Also reject corners outside the image by more than a tag width in `napa_border_bias_cells`.
  - Add `-fsanitize=float-cast-overflow` to the fuzz test's `SANITIZE` flags and to the CI sanitizer job.
- **Verified:** I re-ran the repro. JNI doesn't call this function, and the `napa_detect` path can't produce such corners
  because the frame size is capped at 30000.

### 16. `polish_decoded_corners` skips the wrong corner on rotated tags

- **Where:** `napa_core.c:6431` (`select_curve_geometry`) and `napa_core.c:6520`.
- **Current text:**
  ```c
  c->corner_out[k] = !inside_frame(rview, q->finer[k]) || !inside_frame(rview, ordered[k]);
  ...
  if (c->corner_out[k]) continue;
  ```
- **Problem:** `corner_out` is indexed in the observed order (`q->finer`). The corners being refined, `start[k]`, come from
  `q->d.corners`, which `decode_quad_impl` rotated by `rot` (4790-4796): `d.corners[k] = q[(k - rot) & 3]`. For a tag with
  `rot != 0` and one corner off the frame, the in-frame corner is skipped and the off-frame one is refitted. That only
  happens when `near_frame` was cleared because another clear corner showed the bow (6441).
- **Why it matters:** it's a silent corner error on rotated tags at the frame edge, which feeds straight into pose.
- **Fix:** test the corner actually being refined, and make `corner_out` local to `select_curve_geometry`:
  ```c
  if (!inside_frame(rview, start[k])) continue;
  ```
- **Verified:** by reading, and by `second-review/verify_bugs2.c` test 3b, which shows the index mismatch. The pose
  effect on real frames is not measured.

## Nits

- **`napa_core.c:8491`** `NAPA_API void *PyInit__napa_core(void) { return 0; }` is a Python linker placeholder exported
  from the library that napa-java also builds. Guard it with a define that only `setup.py` sets.
- **Unreachable checks:**
  - `2355` `if (det->bands[k].n < 0) return -1;`: `band_label` can't fail.
  - `4101` and `4106`: the `NAPA_BORDER_CELLS_MAX` guards can't fire under `init_layout`'s 16-cell cap; use a static
    assert.
  - `7153`, `7226` and `7432`: `INT32_MAX - ordinary_count` reports a count overflow as an allocation failure.
  - `3665-3679`: `good > INITIAL_SIDE_POINTS`.
- **NaN through `<` checks:**
  - `3403` `if (len < 6.0) return 0;` and `3770` `x * x + y * y < 36.0` let NaN through to an `(int)` cast, which is UB.
  - Use `if (!(len >= 6.0))`. NaN reachability is unverified.
- **Unused or redundant parameters:**
  - `tile_row_minmax`'s `lstride` (1621): both callers pass `lw`.
  - `join_rows`'s `R` and `P` (1585) are always `ctx->runs` and `ctx->parent`.
  - `edge_light_model` takes an image pointer as a boolean (4523).
  - `capture == NULL` at 3384 is redundant.
  - Duplicate state `side_width_sum` and `kept_width_sum` (3431-3448).
- **Single-use and pass-through wrappers:**
  - `decode_quad` (4817): it only fixes `exact = 0`.
  - `detect_ordinary` (7647) and `fit_initial_side_observed` (2559).
  - `napa_detect_shadows` (7678): `= _configured(..., 0)`.
  - `napa_detect_soft` (8483): `= _options(..., SOFT)`.
- **Magic numbers repeated without names:**
  - `0.3 * big_px + 2.0` (6956, 7267, 7268, 7305).
  - The 0.02 px "moved" threshold (6405, 6477, 6690, 7422).
  - `72` in 5120 and 5168, and `22` in 6209.
  - `6.0 : 4.8` (6190).
  - The soft bin width 0.02, at both 8098 and 7838.
  - `white >= 250 || black <= 4` at 6368 vs `white < 250` alone at 6459.
- **Statement style:** comma-expression statement chains (`sum += ..., side_sum[...] += ..., kept++;`) are used
  throughout. The file also has a few unspaced calls (7417, 7426, `capture->count[k]=good;`). Add a
  `.clang-format` and run it once.
- **Misplaced macros and types:**
  - The portability macros `NAPA_FORCE_INLINE`, `NAPA_NOINLINE` and `NAPA_RESTRICT` are defined mid-file (1462, 1694).
    Move them to the top.
  - `struct fine_whole` (2455) sits about 4700 lines from its users.
- **Locals named `floor`** (1491, 1542, 5348) shadow libm's `floor`.
- **Undocumented gather2 over-read:** `gather2` (1160) reads `src[2n-1]`. Its callers are safe, but the comment should
  say so.
- **NaN outputs not written:** `napa_border_bias_cells` (8449-8451) returns 1 without writing the NaN the header promises
  to `*edge_cells`.
- **`colour` flag accepts any value:** `napa_gray_from_pixels` accepts any nonzero `colour`. Restrict it to 0/1, like
  `napa_set_regrow_small_tags`.
- **`square_to_quad` affine fallback:** for a degenerate quad (3808-3818) it silently becomes affine, and then (1,1) no
  longer maps to q2. Say so, or return 0.
- **Typo:** `7666` "nothing of its can be reused".
- **Detached comments:** the comment at 6653 is separated from its call at 6659, and the one at 7072 describes code at
  7090.
- **Per-tag string compare:** `5771` runs `strcmp(det->fam.f->name, "tag36h11")` on every tag. Use a `family_layout`
  flag. Also say in the header that default corner refinement differs for tag36h11.

## Header, JNI and Python boundary (lines 1-1160, `napa_core.h`, families, `napa_jni.cpp`, ctypes)

No blockers. Two repros were clean. `repro-A/fam.c` creates and destroys every family under ASan and UBSan.
`repro-A/pool.c` runs detection under TSan at 1, 4, 16 and 2 threads, with identical results at every count.

### Should-fix A1. A lens turns off the threaded candidate pre-pass

- **Where:** `napa_core.c:326` and `napa_core.c:7142`.
- **Current text:**
  ```c
  lens_memo *memo;     /* the detector's cache ..., updated even through a const napa_lens */
  ...
  if (det->pool != NULL && view.lens == NULL && !redo && ncand >= 2 * MEMO_CHUNK) {
  ```
- **Problem:** there is one lens memo per detector, and it is mutated through a const pointer, so the parallel pre-pass
  (`memo_candidates`) is skipped on every frame once `napa_set_lens` is called. This applies even for lenses too straight
  for the lens path to matter. PhotonVision's `NapaDetector` sets Brown-Conrady whenever the camera is calibrated, so the
  Pi with threads > 1 runs this stage serially.
- **Why it matters:** that is the configuration that ships, and mutable state behind `const` is a review flag on
  its own.
- **Fix:**
  - Remove `memo` from `napa_lens` and carry a `lens_memo *` in `image_view`.
  - Drop `view.lens == NULL` from the condition. `memo_candidates` only runs initial fits, which never use the lens, so
    the jobs don't touch the memo today; give each job its own memo only if the pre-pass later fits through the lens.

  Results stay identical, because the memo is only a cache keyed on corners.
- **Verified:** I checked the gate in the code. The Pi time cost is not measured.

### Should-fix A2. `recommended_hamming` is documented wrong

- **Where:** `napa_core.h:53`, repeated at `napa_core.c:296` and `napa_detector.py:418`.
- **Current text:** "chance matches no likelier than tag36h11's at 3".
- **Problem:** `init_layout` (618-641) actually uses a fixed 1e-4 threshold, and its own comment at 621 says "about three
  times tag36h11's". tag36h11 at 3 is 3.71e-5, while tag36h10 gets 2 at 9.01e-5 (`repro-A/fam.c`).
- **Fix:** correct the docs and keep the behaviour:
  ```c
  /* a default for max_hamming: the most bits whose chance-match rate stays at or under 1e-4 per decode (tag36h11 at 3 is 3.7e-5) */
  ```

### Should-fix A3. Unused trace and profile instrumentation

- **Where:** `napa_core.c:1091-1140` and `25-28`. The exported functions are `napa_trace_read` and `napa_profile_read`.
- **Problem:**
  - Nothing in the tree reads them except archived copies under `benchmarks/results/`.
  - There are 14 `TRACE(` and 18 `PROF_MARK(` call sites, and `TRACE` reads the caller's locals by name.
  - Both use unsynchronised globals that race once threads are on.
- **Fix:** delete both blocks, every call site and `pass_timer`, and profile with `perf` on the Pi. Then renumber the
  `CANDIDATE_*` enum, whose values 2-4 are gaps left by this code.

### Should-fix A4. Python shims for an older native library that ships in the same wheel

- **Where:** `napa_detector.py:125-215` and `385-457`, which hold 23 `hasattr(library, ...)` branches. The header line
  `napa_core.h:58` "Libraries predating this query require a rebuild to use split_touching." goes with them.
- **Problem:** the binding loads the `.so` built from this tree. Only a `NAPA_CORE_LIBRARY` override pointing at an old
  build can reach these branches.
- **Fix:** declare every symbol unconditionally, make the `napa_params_size` check mandatory, and delete the "predating"
  sentence.

### Should-fix A5. Constants defined far from their single use

- **Where:** `napa_core.c:920-1090`, which holds 101 `NAPA_*` macros. 65 of them are used exactly once, for example
  `NAPA_SOFT_MIN_NCC` is defined at 1023 and used at 8107.
- **Fix:** move each one next to its user, or into the file that owns that stage. This goes with should-fix 11 on
  provenance.

### Nits

- **`napa_core.c:302` `int8_t cell[64];`** overflows for grids 12-16, which `init_layout` allows (`L->grid > 16` at 600).
  It is latent: shipped families stop at grid 11, cell 116. Use `uint8_t`.
- **`napa_core.c:188-191`:** the `pool_run` comment defends concurrent use that the header forbids. Use
  `/* Serial if another caller holds the workers. */`
- **`napa_core.c:861`:** the comment says `(row + 63) / 64 + 1` words, but the code allocates `row / 64 + 2`. Fix the
  comment.
- **`napa_core.c:647`** restates the code.
- **`napa_core.c:636`** "the 21h7 families": there is only one 21h7 family.
- **`napa_core.c:1033` `NAPA_SOFT_IDS 587`:** add a compile-time tie to tag36h11's code count.
- **`napa_core.h:30`** "0 (the default): off": both bindings default to 2, so say so.
- **`napa_core.h:26`:** the "out of 28" border-cell count is scaled to other families. Say so.
- **`napa_core.h:15`** has no `dllimport` branch, so on Windows the JNI DLL may re-export every `napa_*` symbol.
  Unverified: no Windows build was run.
- **`napa_core.h:82-83`** "Shadow recovery adds no further napa_params changes. Callers must build against the napa_params
  layout in this header." is filler.
- **`napa_detector.py:489`:** the under-16 px check duplicates the core's own.
- **`napa_jni.cpp:163`:** the `thread_local` 1024-detection buffer is about 90 KB per thread, and truncation at the cap is
  silent. Either is fine under PhotonVision's 127-target cap; note it in the javadoc, or size the buffer at 128.

### Fine as is

- **Thread pool (53-205):** generation counter, drain under lock, and join-on-partial-create.
- **`nearest_code` multi-index hashing:** pigeonhole-sound for the bit budgets it is called with.
- **`build_index`, `init_layout` and `load_family`:** they leak nothing on partial allocation failure.
- **`napa_destroy`:** frees every owned buffer.
- **`scratch_reserve` and `ensure_buffers`:** `size_t` throughout.
- **`sample_bilinear`:** clamps NaN and uses `(size_t)y0 * stride`.
- **`families.h` and `families/*.h`:** generated, with the upstream BSD notice kept and "do not edit".
- **JNI:** `static_assert`s tie the Java constants to the C ones, there is no exception path, and strings and nulls are
  handled correctly.
- **ctypes:** the struct layouts match the header, guarded by `napa_params_size`.

## Second, independent review

A second reviewer went over the same scope without seeing this file (`second-review/REVIEW.md`, repros in
`second-review/`).

- **Agreement:** it found the same blockers and API issues independently:
  - `max_hamming = 0`
  - the frame-size return codes
  - the duplicated intersection and solver code
  - the long functions
  - the tuned constants
  - `PyInit`
  - the worst comments

  It also judged the same areas fine: the thread pool, SIMD parity, lens vs OpenCV, and homography and ctypes.
- **Its two new bugs:** should-fix 15 and 16 above, both checked here.

Its other new items have not been re-checked here:

- **Licence (a question to settle before upstreaming, not a conflict):** `napa_core.{c,h}` are GPL-3.0-only with an
  attribution clause, while `napa_jni.cpp` is GPL-3.0-or-later.
- **JNI** (`napa_jni.cpp:173-189`): -1 and -2 both become `null`, and there is no `static_assert` on
  `kValuesPerDetection == 11`.
- **Python:** `napa_detector.py:413, 430, 434, 440` ignore the return codes of four native setters.
- **Gamma path:** it keeps a full-frame `linear_frame` per detector (6621-6626).
- **Neck-split restart:** deferred outline entries run twice on the restart path (7160, 7169).
- **Soft decode:** `soft_pass` de-duplicates before sorting by lead, which makes the second overlap check dead (8095,
  8137).
- **Blocked pass:** it rounds refined corners through `float` (8266).
- **`stride == INT_MAX`:** `stride + 1` overflows (916, 2416, 3872). This is UB in theory, but it needs a buffer over
  32 GB, so treat it as a nit.

One item is overstated: the `grow_quad` divide by zero (4415-4433) shows up when the function is called directly, but the
public detect path on the same shape returned 0 tags and no NaN reached the output.

## Fine as is: leave these alone

- **Lens model** (`bc_distort`, `lens_project_d`, `lens_ray`, fisheye with skew):
  - It matches OpenCV 5.0.0 to about 1e-13 px for 4, 5, 8, 12 and 14 coefficients, and to 1e-14 for undistortion.
  - The Jacobians pass finite-difference checks.
  - Fold rejection is correct.
  - The lens comments are the best in the file.
- **Homography and corner conventions:**
  - `square_to_quad` and `project` map (0,0)→q0 … (0,1)→q3.
  - There is no stray ±0.5, which is correct with pixel-centre coordinates.
  - `frame_side`'s -0.5 and w-0.5 are the pixel-edge bounds.
  - Rotating an image 90° rotates the reported corners exactly, for four families.
- **SIMD kernels:**
  - `gather_row`/`gather3_ssse3`, `block_sums`, `expand4`, `dark_bits` and `tile_row_minmax` match scalar bit for bit
    on x86, tails included.
  - The NEON lane order was checked by reading.
  - `pair_diffs`' NEON path is fine.
  - `gray_rows`' NEON loops stop before reading past the last pixel (by reading).
- **Threading:**
  - Banded labelling equals serial labelling (ASan and TSan clean).
  - `memo_candidates` writes only its own slot and is disabled with a lens, which matters because the lens memo mutates
    through a const pointer.
  - The fuzz harness compares threaded and single-thread results on every input.
  - `napa_set_threads` builds the new pool before dropping the old one, so -2 really keeps the previous setting.
- **Allocation-failure paths:**
  - Every `realloc` goes through a temporary.
  - Per-call flags are reset on every error path.
  - The next call after a -2 matches a fresh detector.
- **`napa_set_lens` validation:** fx, fy > 0 (NaN-safe), finite intrinsics, coefficient counts per model, and tau = 0,
  all checked before any state changes.
- **`params_valid`** matches every range in `napa_core.h:23-30`.
- **`napa_gray_from_pixels`'s stride check** is exact and can't overflow at 30000.
- **`errors_connected` and its comment:** the 420-of-7140 figure was recomputed. That comment is what a why-comment
  should look like.
- **Decode bit order and rotation mapping, and `nearest_code`'s early exit:** sound, because codes are 2·max_hamming + 1
  apart.
- **Small numeric routines:**
  - `median_even` (200k random arrays), `solve_3x3`, `intersect_curves`, `quad_overlap` and `solve_8x8`.
  - `shared_lens_quad`'s fold limit.
  - The 16.16 fixed-point profile walk: `NAPA_MAX_SIDE` < 32768 keeps it in range.
- **Union-find min-root invariant, row-pair carry trick, contact array growth.**
- **`regrow_small`:** in-pass, bounded at 32 per pass, off by default and cheap. Keep it.

## Overall

**Delete first.** These are features the Java binding never calls, so they only add review surface:

- **Soft decode:** `napa_detect_soft`, `napa_detect_options`, `NAPA_OPTION_SOFT_DECODE` and the `soft_*` code
  (7683-8180). It is tag36h11 only, and "structured non-tags can pass" by its own header.
- **Blocked-payload recovery:** `blocked_*`, `blocked_capture` and `grid_probe`.
- **Align corners:** `NAPA_OPTION_ALIGN_CORNERS`, `tone_aligned_quad` and `tone_picture`. The project already decided
  it is never a default.
- **`napa_detect_shadows`** (an alias).
- **`NAPA_TRACE`/`NAPA_PROFILE` instrumentation** and its exported `napa_trace_read`/`napa_profile_read` (A3).
- **The Python `hasattr` version shims** (A4).

That is roughly 900 lines and two of the four most-flagged comment clusters. If any of it must stay, move it behind
`-DNAPA_EXPERIMENTAL` into its own file with its own header.

**Collapse the public surface.** napa-java calls `napa_detect`, `napa_set_threads`, `napa_set_lens`,
`napa_create_family` and `napa_destroy`. Freeze those, plus `napa_params_size`, the family queries and
`napa_tag36h11_code`.

- Replace `napa_detect_shadows_configured` and `napa_detect_options` with one call that takes a size-versioned extras
  struct, or put those fields into `napa_params` behind the existing `napa_params_size` check.
- Move `napa_set_camera_gamma`, `napa_set_tag_shape`, `napa_set_regrow_small_tags` and `napa_border_bias_cells` into
  `napa_experimental.h`.
- Today there are two configuration models: sticky setters and per-call params. Pick one for the stable API.
- Use one `check_frame()` for every entry point, instead of the four validation copies at 7557, 7656, 8435 and 8467.

**Split the file.** An 8.5k-line single translation unit is the first thing an upstream reviewer will ask about. The
seams are already there:

| File | Contents | Lines |
| --- | --- | --- |
| `pool.c` | thread pool | 100-210 |
| `family.c` | code index, layouts, public family API | 490-730 |
| `rake.c` | gather, block_sums, box_rake | 1160-1365 |
| `label.c` | dark bits through `threshold_level`, with an internal header for `napa_run` and `label_context` | 1368-2378 |
| `lens.c` | lens model | 2960-3290 |
| `fit.c` | profiles, TLS, curves, `fit_sides` | 2380-2960, 3290-3800 |
| `decode.c` | `read_border`, `decode_quad`, `errors_connected`, `inner_edge`, `extend_cut_sides` | |
| `refine.c` | bias, corner refits, tone, `refine_decoded_candidate` | |
| `pass.c` | level sampling, candidate processing, `detect_pass` | |
| `api.c` | public entry points, setters, gray conversion | |

Keep `napa_core.c` as a unity build that `#include`s them if the single-file Python build matters. The tests already
include the `.c` directly.

**Rename.**
- `piece_hamming >= 0` used as "family has long codes" (4758): use a named flag.
- The `straight`/`NAPA_TONE_STRAIGHT_*` branches actually cover curvature 0-0.5: name them by what they model.
- `decoded_` (6675).
- `confidence_quad`, which says neither what it fits nor why its weights are squared (2714).

**What reads most LLM-written:** the refactor-diary comments in `process_level_candidates` and the row-pair labeller
(blocking 3): "established", "retain", "preserve", "shared-tail", "incoming paths", "original ranks", plus the dangling
`PR23 … 7735f7a2 … (same project/license)`. After those come the six-significant-figure constants with no script, and
the comments that argue a function is not a retry. Reading `process_level_candidates` top to bottom hits about a dozen
of these in 400 lines. That function, together with the soft/blocked code, is where most of them are.
