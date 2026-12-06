# Part A: napa_core.c 1-1160, napa_core.h, families, napa_jni.cpp, Python ctypes boundary

Repros: `work/native-review/repro-A/fam.c` (every family created and destroyed under ASan+UBSan, chance-match table recomputed)
and `repro-A/pool.c` (TSan: 1280x960 frame with 300 blob candidates, threads 1/4/16/2 and 3 detects each, then destroy).
Both ran clean: no sanitizer reports, identical counts at every thread count, `napa_set_threads(0|17)` -> -1.

## Blocking

None. I found no memory-safety bug, data race or contract break in this range that a shipped family or a valid call reaches.

## Should-fix

### 1. The public contract misstates what `recommended_hamming` guarantees
- `napa_core.h:53` `int recommended_hamming; /* a default for max_hamming: chance matches no likelier than tag36h11's at 3 */`.
  The same claim appears at `napa_core.c:296` and `napa_detector.py:418` ("keeps chance matches as rare as tag36h11's at 3 bits").
- Problem: `init_layout` (`napa_core.c:618-641`) uses a fixed 1e-4 threshold. Its own comment at :620-622 says correctly that this
  is "about three times tag36h11's". Recomputed values: tag36h11 at h=3 is 3.71e-5, so the threshold is 2.7x that.
  tag36h10 is given recommended 2 at 9.01e-5, which is 2.4x more likely than tag36h11 at 3, against what the header promises.
- Why it matters: this is the API contract that PhotonVision users would rely on when choosing a family. A reviewer who checks
  one number finds the doc wrong.
- Fix: change the doc and keep the behaviour. Header: `/* a default for max_hamming: the most bits whose chance-match rate stays at or under 1e-4 per decode (tag36h11 at 3 is 3.7e-5) */`.
  Make the same edit at c:296 and py:418. Changing the threshold instead would change tag36h10's default; that is a separate decision.
- Verification: VERIFIED. `repro-A/fam.c` output gives tag36h11 `h3=3.71e-05` (rec=3) and tag36h10 `h2=9.01e-05` (rec=2).

### 2. The lens memo hangs off a `const napa_lens`, which turns off the parallel pre-pass whenever a calibration is set
- `napa_core.c:326` `lens_memo *memo;     /* the detector's cache ..., updated even through a const napa_lens */`, together with
  `:7139-7142` `/* ... (A camera's lens memo isn't shared safely.) */ if (det->pool != NULL && view.lens == NULL && ...`.
- Problem: there is one memo per detector, and it is mutated through a pointer the code treats as const. Because of that,
  `memo_candidates`, the threaded rough-quad/screen/first-fit pre-pass, is skipped for every frame once `napa_set_lens` is
  called, including lenses too straight for the lens path to matter (NAPA_LENS_STRAIGHT_PX). PhotonVision's NapaDetector sets
  Brown-Conrady whenever the camera is calibrated (`NapaDetector.java:126,149`). The Pi deployment with threads > 1 therefore
  runs this stage serially.
- Why it matters: Pi 5 timing is the only speed judge, and this is the configuration that ships. Mutable state hidden behind
  const is also a review flag on its own.
- Fix: make the memo per caller. Remove `memo` from `napa_lens`, put `lens_memo *memo` in `image_view` (or pass it explicitly),
  and give each memo job a stack-local or per-chunk `lens_memo`. Then drop `view.lens == NULL` from the :7142 condition. Results
  stay identical because the memo is only a cache keyed on corners (key/`NAPA_LENS_MEMO_NEAR_PX`).
- Verification: VERIFIED by code trace for the gate. The Pi time cost is UNVERIFIED; measure on the Pi.

### 3. Debug trace/profile instrumentation that nothing in the tree uses
- `napa_core.c:1091-1112` (`#ifdef NAPA_TRACE ... NAPA_API int napa_trace_read`, `TRACE(stage)`), `:1114-1140`
  (`NAPA_PROFILE`, `PROF_START`/`PROF_MARK`), `:25-28`, `:7198`, and `:233` `/* Candidate stages retain the trace's numeric values; ... */`.
- Problem: `git grep` finds `napa_trace_read`/`napa_profile_read`/`NAPA_TRACE`/`NAPA_PROFILE` only in this file and in archived
  copies under `benchmarks/results/2026-10-*`, which carry their own napa_core.c. No test, tool or binding reads them. There are
  14 `TRACE(` and 18 `PROF_MARK(` call sites. `TRACE` silently depends on the caller's locals (`s`, `t_minx`, ...). Both use
  unsynchronised globals that the thread pool would race on. The `PROF_MARK` continuation backslashes are misaligned (:1132-1134).
- Why it matters: this is the "leftover experiment" category that maintainers delete on sight. It also explains the gaps in the
  CANDIDATE_* enum (2-4 unused).
- Fix: delete both blocks, all call sites and `pass_timer`. Use `perf` on the Pi for profiling. Renumber CANDIDATE_* densely or
  drop the explicit values.
- Verification: VERIFIED (grep of the tree; the call-site counts came from `git grep`).

### 4. Over-precise, unexplained tuning constants
- `napa_core.c:990` `NAPA_TONE_MIN_FIT 0.94719`, `:1013` `NAPA_SOFT_MIN_SIDE 8.172`, `:1014` `18.933`, `:1016` `238.118`,
  `:1017` `0.4338`, `:1023` `NAPA_SOFT_MIN_NCC 0.900182`, `:1024` `0.626128`, `:1025` `0.606306`, `:1026` `0.058770`.
- Problem: six-significant-figure values with no record of the dataset or script that produced them. They read as optimizer
  output, which in practice means overfit to one benchmark.
- Why it matters: PhotonVision reviewers ask "where does 0.900182 come from?" and close the PR if nobody can say.
- Fix: round each value to what is actually resolved (for example 8.2, 19, 238, 0.43, 0.90, 0.63, 0.61, 0.059, 0.947). Add one
  comment line naming the calibration set and tool. If rounding moves results on the truth sets, that is the overfit showing.
- Verification: VERIFIED that these are single-use literals with no provenance comment. That rounding is neutral is UNVERIFIED.

### 5. Python version-skew shims for a library that ships in the same wheel
- `napa_detector.py:125-215` and `:385-457`: 23 `hasattr(library, ...)` branches, for example
  `raise NativeLibraryError("camera_gamma requires an updated native library; rebuild napa-vision")`. Related header history:
  `napa_core.h:58` `Libraries predating this query require a rebuild to use split_touching.`
- Problem: `_library()` loads `_native/_napa_core*.so`, which is built from this source tree. The only way to hit a missing
  symbol is the `NAPA_CORE_LIBRARY` override pointing at an old build. Every option carries a dead branch and a bespoke error.
- Fix: declare every symbol unconditionally (a missing one fails loudly at load). Keep the single `napa_params_size` layout check
  and make it mandatory. Delete the "predating" sentence from the header.
- Verification: VERIFIED by reading the loader and the call sites.

## Nit

- `napa_core.c:302` `int8_t cell[64];` with the guard at `:600` `L->grid > 16`. A grid of 12-16 gives `gy * grid + gx` up to 255,
  which doesn't fit in int8_t: the value becomes negative, so `cell % grid` and the `grid[L->cell[k]]` reads go wrong. It is
  latent, because the shipped families top out at grid 11 / cell 116 (repro output). Fix: `uint8_t cell[64];` (`is_data[256]` is
  already sized for 16). VERIFIED by reasoning and repro.
- `napa_core.c:188-191` pool_run comment: "but if it is, the second caller runs its job alone rather than taking over the
  workers mid-job, which could otherwise wait forever". The trylock is cheap and harmless. The comment defends a use the header
  forbids (:76 "not thread-safe"). Shorten it to `/* Serial if another caller holds the workers. */`. No nested `pool_run`
  exists (callers: 2350, 2359, 5459, 6813, 7149, 8373, none inside a job).
- `napa_core.c:103` `napa_thread_t thread[NAPA_MAX_THREADS];`: at most `NAPA_MAX_THREADS - 1` workers are ever created
  (napa_set_threads); the array is one slot larger than it needs to be. Harmless.
- `napa_core.c:636-638` "Short codes (tag16h5, the 21h7 families)": only one 21h7 family exists (tagCircle21h7).
- `napa_core.c:647` `/* Allocate and populate the tables only when creating a detector. */` and `:861`
  `/* pixels / row rows of at least (row + 63) / 64 + 1 words. */` restate the code. The second also disagrees with the code:
  it says `(row+63)/64+1` while the code allocates `row/64 + 2`. Delete the first; for the second say "row/64 + 2 words: a spare
  word for the SIMD tail".
- `napa_core.c:1033` `#define NAPA_SOFT_IDS 587` duplicates tag36h11's ncodes and is guarded only by a runtime name check. Add a
  compile-time tie: `typedef char soft_ids_match[sizeof napa_tag36h11_codes / sizeof *napa_tag36h11_codes == NAPA_SOFT_IDS ? 1 : -1];`.
- `napa_core.h:30` "0 (the default): off". Both bindings default to 2 (py `"auto"`, JNI `.split_touching = 2`). Since the C
  struct has no default, say "0: off. The Python and Java bindings use 2."
- `napa_core.h:26` "dark border cells required out of 28 (0-28)": it is scaled to the family's border (`min_border`,
  c:4475). Add "counted as for tag36h11, scaled to other families".
- `napa_core.h:15` `#define NAPA_API __declspec(dllexport)` is applied to consumers as well (no dllimport branch). On Windows the
  JNI DLL, which links the static core, re-exports every `napa_*` symbol; on Linux `--exclude-libs` hides them. UNVERIFIED
  (no Windows build run).
- `napa_core.h:79-128`: five detect entry points, three of which are pure wrappers (`napa_detect_shadows` ->
  `_configured`, `napa_detect_soft` -> `napa_detect_options`; also `napa_tag36h11_code` -> `napa_family_code`). For a PhotonVision
  audience, keep `napa_detect` and `napa_detect_options` and drop the rest (both bindings already use only those or Python
  equivalents). The header also has filler such as `:82-83` "Shadow recovery adds no further napa_params changes. Callers must
  build against the napa_params layout in this header."
- `napa_detector.py:489` `if gray.shape[0] < 16 or gray.shape[1] < 16: return []` duplicates the core's own check
  (`napa_core.c:7562` returns 0 below 16).
- JNI `napa_jni.cpp:163` `thread_local std::unique_ptr<napa_detection[]>`: about 90 KB per calling thread is held until the
  thread exits, and when `count == kMaxDetections` the overflow is silent (the Python side warns). Both are acceptable at
  PhotonVision's 127-target cap; either note the silence in the javadoc or size the buffer at 128.

## Fine as is

- Thread pool (`:53-205`): the generation counter, drain under lock, done/broadcast and the join-on-partial-create path are all
  correct. `fn` and `ctx` are re-read under the lock on every index, so a late worker can't run a stale job. TSan was clean
  across resizes. Keep it.
- `nearest_code` (`:532-564`): multi-index hashing is sound (4 blocks for 3 errors, 6 blocks or 3 probed blocks for 5, by
  pigeonhole). The early return at `d <= max_hamming` is safe because declared min distances hold across rotations (repro
  confirms 11/5/9/7). max_bits never exceeds 5 (slack is 0 or 2, soft at most 3). The stamp wrap reset is correct.
- `build_index`, `init_layout`, `load_family`: partial-allocation failures leak nothing (`napa_destroy` -> `free_family`), and
  fill_limit matches the "54/64" claim for tag36h11 (0.9500).
- `napa_destroy` frees every owned buffer (checked field by field; `grid_probe` is a borrowed stack pointer, `bands` go through
  `band_free`).
- `scratch_reserve` / `ensure_buffers`: size_t throughout; a failed realloc leaves the old capacity so the next call retries.
- `sample_bilinear`: the negated compares clamp NaN/inf, `(size_t)y0 * stride` is used, and callers guarantee w,h >= 16, so
  `p[1]`/`p[stride]` stay in bounds.
- `cpu_features` and the popcount/ctz fallbacks are fine. `napa_family_*` metadata functions are fine.
- families.h and families/*.h: generated, upstream notice kept, "do not edit". Leave them.
- JNI: static_asserts tie the Java constants to the C ones, there is no C++ exception path (`nothrow`), JNI headers are generated
  from the Java source, and string release and null handling are correct. Python ctypes struct layouts match the header, and
  `napa_params_size` guards `_Params`.

## Structure notes

- Split the thread pool (`:53-205`, platform `#if`s included) into `napa_pool.{c,h}`. It is self-contained and is where the
  Windows/POSIX noise lives.
- Split family loading and code lookup (`:493-735`, plus `errors_connected` from :4008) into `napa_family.c`.
- The constant block `:920-1090` holds 101 `NAPA_*` macros, and 65 of them are used exactly once, often thousands of lines
  away (for example `NAPA_SOFT_MIN_NCC` defined at 1023, used at 8107). Move each next to its sole user, or into the file that
  owns that stage (soft decode, tone, lens). Prose comments that enumerate a list of macros ("most samples in a run, the least
  contrast worth trusting, how far ...") then become one trailing comment per macro.
- Delete the NAPA_TRACE/NAPA_PROFILE code (Should-fix 3).
- The comments in this range most likely to read as model-written:
  1. `:326` "the detector's cache of the view it last worked out for a tag, updated even through a const napa_lens"
  2. `:338-340` "A candidate's fits and bias readings each start from the corners the step before returned, so the detector keeps the last tag view it worked out: ..."
  3. `:945-947` "Each correction's decision fades across these widths instead of switching at its limit, so a tag near a limit moves part of the way and noise can't flip it between two answers: the local refit's bias, side width ratio, bow, edge offset and move; ..."
  4. `:931-933` "Short edge runs beside a corner: most samples in a run, the least contrast worth trusting, how far an edge must sit from the straight side to justify a fit, ..."
  5. `:190-191` "...rather than taking over the workers mid-job, which could otherwise wait forever."
  6. `napa_core.h:82-83` "Shadow recovery adds no further napa_params changes. Callers must build against the napa_params layout in this header."
  7. `:584` "Geometry and correction limits need no code tables, including for metadata-only queries."
  8. `napa_core.h:58` "Libraries predating this query require a rebuild to use split_touching."
