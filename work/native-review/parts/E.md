# Part E: napa_core.c 6280-8491 (refinement, pass orchestration, public API, soft/blocked passes)

Review only; no source edits.
Repros: `work/native-review/repro-E/` (`api_contract.c`, `soft_alloc.c`, `soft_hamming.c`), built with
`gcc -O1 -g -fsanitize=address,undefined -std=c99 -pthread` under `systemd-run --user --scope -p MemoryMax=1500M`.
All three ran clean under ASan/UBSan (no sanitizer reports); the findings below are behavioural/contract findings.
x86-64 only: the NEON paths in `gray_rows` (8310-8355) were read, not executed.

## Blocking

None that I could verify as a memory-safety or crash bug in this range. The two items a PhotonVision maintainer
would most likely block on are contract items, listed first under Should-fix (S1, S2), and the public-surface
sprawl in Structure notes.

## Should-fix

### S1. `max_hamming = 0` does not mean exact codes for three families
- `napa_core.c:4755` (decode_quad_impl, part D's range; reached from every refit in this range, e.g. 6675)
- `int soft = L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;`
- Problem: for families with `soft_hamming > 0`, the soft-decision path accepts up to `soft_hamming` wrong bits
  even when the caller set `max_hamming = 0`. Nothing in the refine/accept path (6675-6698, 7453) re-checks
  `d.hamming <= params->max_hamming` for ordinary candidates, so the result reaches `out`.
- Header contract (`napa_core.h:24`): `max_hamming; /* corrected payload bits (0-3), capped by the family */`.
  A caller asking for 0 is asking for exact codes.
- Why a maintainer cares: "max error bits = 0" is the usual false-positive guard for tag16h5 (2023 FRC family) and
  it silently does not hold. PhotonVision's pipeline setting would lie.
- Fix: either honour it (`int soft = max_hamming > 0 && L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;`,
  i.e. soft decisions extend a nonzero budget only), or document in `napa_params` that families listed by
  `recommended_hamming == 0` may return up to `soft_hamming` bits regardless. The first is the honest contract.
- Verification: VERIFIED. `repro-E/soft_hamming.c` draws ID 3 with one payload cell at grey 120 (black 20,
  white 235), `max_hamming = 0`:
  `tag16h5 ... max_hamming=0 -> n=1 [id 3 hamming 1]`, same for `tag25h9` and `tag36h10`; tag36h11 and the
  others return 0 detections.

### S2. Zero or negative width/height return 0, not -1
- `napa_core.c:7558-7562`
- `if (stride < width || max_out < 0) return -1;` ... `if (width < 16 || height < 16) return 0;`
- Problem: `width = 0`, `height = 0`, `width = -5, stride = -5`, `height = -1` all pass validation and return 0
  ("no tags"). Header: "-1 on invalid input". `napa_border_bias_cells` does reject `< 2`, so the API is inconsistent.
  The upper bound (30000) is enforced but undocumented for napa_detect.
- Why a maintainer cares: a JNI caller passing an un-initialised Mat (0x0) gets "no tags" forever instead of an error.
- Fix (keep tiny-but-valid frames returning 0):
  ```c
  if (width < 1 || height < 1 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE || stride < width || max_out < 0) return -1;
  if (!params_valid(params)) return -1;
  det->touching_seen = 0;
  if (width < 16 || height < 16) return found;   /* see N1 */
  ```
  and state "width and height 1-30000; frames under 16 pixels return 0" in `napa_core.h`.
- Verification: VERIFIED (`repro-E/api_contract.c`: `w=0: 0`, `h=0: 0`, `w=-5 stride=-5: 0`, `h=-1: 0`,
  `shadows w=-5: 0`, `soft w=-5: 0`, `w=30001: -1`).

### S3. Refits that replace the decode do not share one acceptance rule
- `napa_core.c:6348-6349`, `6392-6393` vs `6410-6413`, `6462-6464`, `6480-6483`, `6690-6692`, `6555`, `6566`
- `6348: ... && (!policy->require_exact || d2.hamming == 0) && d2.id == q->d.id) {` (no hamming bound, no piece rule)
  vs `6411: ... refined.hamming <= policy->params->max_hamming && refined.hamming <= det->fam.max_hamming && (!policy->shadow || refined.hamming == 0) && (!policy->piece || refined.hamming <= det->fam.piece_hamming)`
- Problem: seven "re-decode and maybe replace q->d" sites, five different predicates. The border refit (d2) and
  the bias grow (d3) accept any hamming with the same ID. For a piece (`decode_params == params`, user
  max_hamming up to 3, but the gate at 7464 is `piece_hamming`, 2 for tag36h11) a refit can turn an acceptable
  h<=2 decode into h3, and 7464 then drops the tag that the unrefined decode would have kept. Same for any
  candidate: the reported hamming/margin can get worse through a refit chosen on border darkness alone.
- Why a maintainer cares: copy-pasted multi-clause predicates that drift are exactly what gets flagged; and losing a
  decoded tag to a cosmetic refit is an accuracy bug.
- Fix: one helper, used at every site:
  ```c
  /* d may replace q->d: same tag, no more corrected bits, and allowed on this path. */
  static int may_replace(const napa_detector *det, const decode_policy *p, const napa_detection *now, const napa_detection *d) {
      return d->id == now->id && d->hamming <= now->hamming &&
             ((!p->require_exact && !p->shadow) || d->hamming == 0) &&
             (!p->piece || d->hamming <= det->fam.piece_hamming);
  }
  ```
  (6691 compares against `fit->early.id` and has no previous `q.d`; give it `now = &fit->early` with hamming
  bound `params->max_hamming`.)
- Verification: code path VERIFIED by reading; a frame that triggers the h-increase was not constructed (UNVERIFIED
  that it happens on real data).

### S4. max_out truncation keeps discovery order, not the best tags, and hides that it truncated
- `napa_core.c:7500-7504`, `7530-7552`, `7667`, `8073`, `8134`, `8237`
- `if (outputs->found < outputs->max_out) { ... outputs->out[outputs->found] = d; } outputs->found++;`
  and `return outputs->found < outputs->max_out ? outputs->found : outputs->max_out;`
- Problem: output order is: ordinary decodes by level (finest first), raster order of each blob's first sample;
  then extended shapes; then confidence entries; then split pieces; then shadow recovery; then soft; then blocked.
  The first `max_out` in that order are kept. A hamming-3 decode in the top-left beats a hamming-0 tag lower down.
  The return value is clamped, so the caller cannot tell 64 tags from "64 of 90". (Internally `found` also counts
  duplicates past `max_out`, since the duplicate check only sees the stored prefix, so it can't simply be returned.)
- Why a maintainer cares: the Python wrapper caps at a fixed buffer; PhotonVision JNI uses 1024 so it's moot
  there, but the C contract is what is reviewed.
- Fix (cheapest, no algorithm change): document the order and that a return equal to `max_out` may mean
  truncation. Better: keep the ordering (it is deterministic and the prefix property is tested) and add the
  sentence "pass a larger buffer if the return equals max_out". Do not sort by margin; it would break the
  "ordinary results first and untouched" guarantee that shadows/soft rely on.
- Verification: VERIFIED by reading; `api_contract.c` shows `max_out=2` returns exactly the first two of the
  four-tag result (prefix equal: 1).

### S5. -2 leaves partial results in `out`; only napa_detect_shadows documents it
- `napa_core.c:7502` (writes `out` immediately), `7615-7618` (later `return -2`), `8479-8480`
- Problem: every detect entry point can return -2 after writing some `out` entries. The header says
  "on -2 the output is incomplete and must not be used" only for `napa_detect_shadows`.
- Detector state after -2 is fine: I checked every per-call flag (`split_from_necks`, `extrema_wanted`,
  `level_view`, `soft_capturing`, `align_corners`, `grid_probe`, `touching_seen`) is reset on the error path, and
  `repro-E/soft_alloc.c` fails each of `soft_prepare`, `soft_prepare_fit`, `soft_pass`, `blocked_prepare` once,
  then calls again: every next call returns 8 detections identical to a fresh detector.
- Fix: move the sentence to the napa_detect comment ("on -2, out may hold partial results; discard them") and say
  the other entry points have "the same errors as napa_detect".
- Verification: VERIFIED (reading + `soft_alloc.c` output).

### S6. `process_level_candidates` is a 395-line loop body with a `goto` into its middle
- `napa_core.c:7114-7508`, `7210` `goto refine_candidate;`, label `7441` `refine_candidate:;`
- Problem: confidence entries jump past ~230 lines of declarations-with-initialisers (`screen_mode`,
  `initial_samples`, `first_fit`, `regrown`, `decoded`...) into the shared tail. It is legal C99 (no VLAs), but the
  code needs a comment to defend it: `7170: /* These locals are shared with the predecoded confidence entry
  below. Every value read after refine_candidate is assigned on both incoming paths. */` Plus `-Wshadow` hits in
  this function: `7163 const int s` and `7164 const int last` shadow the function-level `s`/`last` (kept alive as
  `level_stride`/`terminal_level` at 7137), and `7416 vec2 confidence[4]` shadows `const int confidence`.
- Why a maintainer cares: nobody can review a candidate's path through this function in one sitting; shadowed `s`
  inside the loop is a real hazard because TRACE (1101-1107) silently captures whichever `s` is in scope.
- Fix: split the loop body into `try_candidate()` (rough quad -> screen -> first fit -> early decode, returns a
  `candidate_fit` or a fate) and `accept_refined()` (piece/shape/ordinary output bookkeeping, 7453-7504). The
  confidence entry then calls `refine_decoded_candidate` + `accept_refined` directly; no goto. Rename the inner
  `s`/`last` to `cand_stride`/`cand_terminal`, the inner array to `confidence_fit`.
- Verification: VERIFIED (gcc `-Wshadow`: warnings at 7163, 7164, 7416; also 6828 `sigmas`, 8457 `width`
  shadowing the parameter in napa_border_bias_cells).

### S7. `blocked_pass` calls the decoder only for its side effect through `det->grid_probe`
- `napa_core.c:8259-8265`
- `det->grid_probe = &probe; decode_quad_impl(det, view, refined, params, 0, &unused, NULL, NULL, 0, NULL); det->grid_probe = NULL; if (!probe.order) continue;`
- Problem: a hidden out-parameter on the detector, set and cleared around a call whose return value is ignored.
  It also only works because `napa_detect_options` clears `soft_capturing` before this pass (8474); if that line
  moves, decode_quad_impl appends to `blocked_candidates` while `blocked_pass` iterates it, and a realloc leaves
  `e` dangling.
- Fix: split the grid read out of decode_quad_impl (`read_tag_grid(det, view, q, params, grid, &black, &white)`,
  the first ~50 lines of 4667-4730) and call it here; delete `grid_probe` from the struct.
- Verification: VERIFIED by reading.

### S8. Public entry points: five detect functions, four copies of validation
- `napa_core.c:7647-7681`, `8464-8487`, validation at `7557-7560`, `7656-7659`, `8467-8468`, `8435-8436`
- `napa_detect` -> `detect_ordinary` (pure pass-through, 7647-7650); `napa_detect_shadows` ->
  `napa_detect_shadows_configured(..., 0)` (7678-7681); `napa_detect_soft` -> `napa_detect_options(...,
  NAPA_OPTION_SOFT_DECODE)` (8483-8487).
- Problem: one detector, five entry points, two of them one-line aliases; each re-validates a different subset
  (`shadows_configured` checks `params`, `out`, `det` in a third order; `options` checks family before anything
  else, so `napa_detect_options(..., 0, 0, 0)` is not napa_detect for non-36h11 families). `shadow_min_tag_px`
  is ignored, not validated, when `recover_shadows == 0` in options.
- Why a maintainer cares: napa-java's JNI (`~/code/napa-java/src/main/native/napa_jni.cpp`) calls only
  `napa_detect`, `napa_set_threads`, `napa_set_lens`, `napa_create_family`, `napa_destroy`. Everything else is
  surface PhotonVision would ship, export and have to keep ABI-stable without using.
- Fix: see Structure notes. Minimum before Java depends on it: delete `napa_detect_soft` and `napa_detect_shadows`
  (aliases), fold `detect_ordinary` into `napa_detect`, one `static int check_frame(det, img, w, h, stride, params,
  out, max_out)` used by every entry point.
- Verification: VERIFIED by reading + grep of napa_jni.cpp and napa_detector.py.

## Nit

- N1 `napa_core.c:7562` `if (width < 16 || height < 16) return 0;` — called with `found = n` from shadow recovery,
  this would drop the ordinary results; only safe because the caller re-checks size at 7667. Return `found`.
  VERIFIED by reading.
- N2 `napa_core.c:7153`, `7226`, `7432` `... > (size_t)(INT32_MAX - ordinary_count)) return -2;` — count overflow
  reported as "allocation failed", and unreachable (each entry is a heap allocation of a component). Delete, or
  return -1. Likewise `7486` `if (cap < det->shape_out_capacity || cap > SIZE_MAX / sizeof(napa_detection)) return -2;`
  exists for `shape_out` but not the identical `piece_out` growth at 7465-7471: pick one. VERIFIED by reading.
- N3 Repeated literals without names: coverage radius `0.3 * big_px + 2.0` (6956, 7267, 7268, 7305); "moved"
  threshold `0.02` px (6405, 6477, 6690, 7422); clipping `white >= 250 || black <= 4` (6368, 6405) but only
  `white < 250` at 6459 and 6509 (intentional? say so); refine schedule `2.0 * fit->reach / 14.0`, `pass < 5`,
  `0.35`, `0.9` (6640-6647); soft bin `0.7 * 8 / side / 0.02 + 0.5` (8098) where `0.02` must equal the bin width in
  `soft_prepare` (7838) and is not tied to it. Name them (`NAPA_SOFT_BIN_WIDTH`, `coverage_radius()`,
  `levels_clipped()`). VERIFIED by grep.
- N4 Positive-winding swap `if (signed_area(q) < 0) { vec2 t = q[1]; q[1] = q[3]; q[3] = t; }` is written out 10
  times in the file, 8 in this range (6381, 6402, 6429, 6460, 6471, 6684, 7970, 8256, 8443). One `wind_positive(q)`.
- N5 `napa_core.c:6425` bare `{ ... }` block in select_curve_geometry with no declarations needing scope;
  `6492`/`6557` two consecutive `if (!q->cut) { ... }` blocks in polish_decoded_corners: merge.
- N6 `napa_core.c:6653-6655` `/* One more pass at the converged window, re-centred on the last estimate, with every
  edge sample. */` followed by a blank line and unrelated `q.lens_ok = 0;` — detached from the
  `fit_sides_alternate` call it describes (6659).
- N7 `napa_core.c:7072-7075` the "grey card on a bright wall" rescue comment sits above the regrow block
  (7076-7089); the rescue it describes is at 7090-7110.
- N8 `napa_core.c:6675` `int decoded_ = ...` trailing-underscore local; `6720` `/* cut extension failed without
  changing the component fate */` restates the enum name.
- N9 `napa_core.c:7417`, `7426-7427` `confidence_quad(&initial_samples,rough,fit.reach,confidence)` and
  `decode_quad_impl(det,&view,confidence,decode_params,2,&trial,NULL,&trial_lv,1, NULL) && trial.hamming==0`
  — the only unspaced calls in the range; no `.clang-format` in the repo to catch it.
- N10 `napa_core.c:7198-7209` 12 lines of `#ifdef NAPA_TRACE` bounding-box code inside the hot loop, existing only
  so the TRACE macro (1101-1107), which reads `s`, `t_minx`... from whatever scope it expands in, compiles. Debug
  tracing that depends on local variable names is fragile; pass the values to a function or drop TRACE.
- N11 `napa_core.c:6763-6771`, `6868-6876`, `7116-7128` each function opens by copying 8-13 fields of `pass_config`
  into locals (`int base = config->base; int lo = config->lo; ...`) — the signature of a mechanically split
  function. Use `config->base` directly or pass the few values needed.
- N12 `napa_core.c:7666` `/* A shaped ordinary pass sampled other places than the recovery levels will: nothing of
  its can be reused. */` — "nothing of its" is a typo; also the comma-expression statement
  `det->extrema_ready = ..., det->extrema_wanted = 0;` is two statements.
- N13 `napa_core.c:8364-8374` napa_gray_from_pixels accepts any nonzero `colour` (`colour=7` returns 0); header says
  "with colour set". Fine, but `colour != 0` should be documented or `colour` restricted to 0/1 like
  `napa_set_regrow_small_tags`. VERIFIED (`api_contract.c`: `gray colour=7 pb=3: 0`).
- N14 `napa_core.c:8449-8451` napa_border_bias_cells returns 1 without touching `*edge_cells`; the header says
  `edge_cells` "receives ... NaN if they could not be fitted". Write NaN to both outputs on the return-1 paths.
  VERIFIED (`bias huge/same/line: 1 -7 -7`, sentinels untouched).
- N15 `napa_core.c:8406-8419` napa_set_lens accepts `fx = 1e-300` and `cx = 1e300` (finite, positive). No crash or
  sanitizer report and detection unchanged in `api_contract.c`, so harmless; a sanity range (e.g. fx, fy in
  (0, 1e6], |cx|, |cy| <= 1e6, matching the coefficient limit at 8418) would make the "-1 for invalid input"
  promise meaningful. VERIFIED (returns 0, no UB reported).
- N16 `napa_core.c:8491` `NAPA_API void *PyInit__napa_core(void) { return 0; }` — a Python linker placeholder
  exported from the C library that napa-java builds from the same source (`~/code/napa-java/NAPA/`). Guard with
  `#ifdef NAPA_PYTHON_PLACEHOLDER` set only by setup.py.
- N17 `napa_core.c:6283` `/* Geometry passed from the early decode into final fitting. It owns no component or queue
  pointers. */` — the second sentence documents an absence; delete.
- N18 soft_pass dedupe is O(n^2) (`8096` loops `accepted[0..count)` with `quad_overlap` per candidate) and
  blocked_pass scans all 2348 rotated codes per candidate (8204); both run only under the experimental options.
  Not a Pi concern for the default path. UNVERIFIED cost.

## Fine as is

- `napa_set_threads` (8377-8385): validates 1-16, creates the new pool before destroying the old one, so -2 keeps the
  previous setting as documented; `pool_create` joins partially started threads on failure (165-186).
- `napa_set_tag_shape`, `napa_set_regrow_small_tags`, `napa_set_camera_gamma` (8387-8404): validate before mutating;
  gamma rejects NaN/inf and non-36h11 families. `napa_set_lens` validates everything before touching `det->lens`,
  checks `fx`/`fy > 0` with `!(x > 0)` (rejects NaN), all intrinsics finite, coefficient count per model, tau = 0.
- `napa_gray_from_pixels` stride check `stride < (width - 1) * pixel_bytes + (colour ? 3 : 1)` is exact (BGRA's
  last pixel needs 3 bytes) and cannot overflow int at the 30000 limit; the NEON loops stop at `w - 1` so a
  16-pixel vector load never reads past the last pixel's needed bytes (read, not executed).
- `max_out = 0` with `out = NULL` works for all five entry points (VERIFIED: `cap0 detect 0 shadows 0 configured 0
  soft 0 options 0`); covered_footprint is never handed `NULL + n`.
- Degenerate sizes under ASan/UBSan: 30000x16, 16x30000, 16x16 with soft+align+shadows, `min_tag_px = 30000` —
  all return 0 with no reports.
- -2 recovery: per-call flags are reset on every error path (S5); linear-frame `free`+`calloc` drops capacity to 0
  on failure; every `realloc` in the range uses a temporary.
- Thread use in this range: the only pool job is `memo_candidates` (7149), which reads `det->cands` and writes its
  own `det->memo[ci]`, skips lens views (lens memo not shared), and falls back to serial if the memo realloc fails.
  The existing fuzz harness compares threaded vs single-thread outputs bit-for-bit; I did not find a shared write.
- `refine_decoded_candidate`'s linearized patch keeps frame coordinates and fills only the tag's rectangle plus
  2.5 cells + 10 px; every read I traced (fits, border bias, tone samples at -1..9 cells, corners_touch at 0.85
  cells) stays inside that margin, so stale pixels from earlier tags/frames are not read. Fragile but correct.
- `soft_prepare`/`soft_prepare_fit` free on failure; the ~700 KB figure in the header matches the struct sizes.
- `quad_overlap` (Sutherland-Hodgman, max 8 vertices from two convex quads, buffer 12) and `solve_8x8` are correct
  and small; leave them.
- `regrow_and_fit` has two callers (7080, 7380) and `decode_initial_candidate` is a meaningful unit: keep both.

## Structure notes

Split (one translation unit is the first thing a PhotonVision reviewer will ask about):
- `api.c` — public entry points, `check_frame()`, setters, napa_gray_from_pixels (7647-7681, 8293-8487). ~300 lines.
- `pass.c` — `pass_config`/`pass_outputs`, sample/assemble/process level, detect_pass (6734-7629). ~900 lines, of
  which process_level_candidates should become 3 functions (S6).
- `refine.c` — correct_border_geometry, select_curve_geometry, polish_decoded_corners, refine_decoded_candidate
  (6283-6732).
- `experimental_soft.c` — 7683-8291 (soft templates, soft_pass, blocked_pass, ~610 lines) plus soft_capture /
  blocked_capture, compiled only with `-DNAPA_EXPERIMENTAL`. Its thresholds are tuned to six significant figures
  (`NAPA_SOFT_MIN_NCC 0.900182`, `NAPA_SOFT_MIN_LEAD 0.626128`, `NAPA_SOFT_MAX_SIDE 18.933`,
  `NAPA_SOFT_MAX_CONTRAST 238.118`, 1013-1043): a maintainer will read that as fitted to one dataset.

Public surface, what to collapse before Java depends on it:
- Keep and freeze: `napa_detect`, `napa_create(_family)`, `napa_destroy`, `napa_set_threads`, `napa_set_lens`,
  `napa_params_size`, family queries, `napa_tag36h11_code`.
- Delete: `napa_detect_soft` (= options with one flag), `napa_detect_shadows` (= configured with 0).
- Replace `napa_detect_shadows_configured` + `napa_detect_options` with one
  `napa_detect_ex(det, img, w, h, stride, params, const napa_extra *extra, out, max_out)` where `napa_extra` starts
  with a `size` field (same versioning idea as `napa_params_size`) and holds `recover_shadows`,
  `shadow_min_tag_px`, `flags`. Or move them into `napa_params` behind the existing size check.
- Move `napa_set_camera_gamma`, `napa_set_tag_shape`, `napa_set_regrow_small_tags`, `napa_border_bias_cells`,
  `NAPA_OPTION_*` into `napa_experimental.h`. Sticky setters plus per-call params is two configuration models for
  one detector; the experimental ones should not be in the header PhotonVision vendors.
- Existing second-pass machinery in this range (noted as complexity, not to extend): split_touching=2 re-runs the
  whole detection (`detect_ordinary`, 7634-7645); neck restart `goto start` (7620-7624); shadow recovery as a second
  `detect_pass` (7675); linear-patch retry `goto refine_candidate` inside refine (6660-6665, 6700-6705); soft and
  blocked post-passes. That is five re-run paths around one detector.

Most model-sounding comments in the range (refactor-diary vocabulary: "established", "retain", "preserve",
"shared-tail", "incoming paths", describing the diff rather than the code):
1. `7170` "These locals are shared with the predecoded confidence entry below. Every value read after refine_candidate is assigned on both incoming paths."
2. `7319-7321` "Ordinary rough corners are dark samples. A completed small corner is a geometric hypothesis from the same component bounds, not a new dark sample. Retain the established mostly-outward fit window and final payload validation." (refers to code 40 lines later)
3. `7197` "Confidence entries have no component fate; shared-tail writes stay local."
4. `7185-7186` "Mark rejected before refinement: each failure continue keeps that state. No pointer into the deferred buffer survives an append/reallocation."
5. `6680` "Preserve independent-light recovery when ordinary decoding failed."
6. `7262-7263` "The earlier check ruled out the initial unsplit prefix; only appended centres can cover this box now. The count guard also keeps pointer arithmetic off NULL."
7. `7458` `continue; /* No established fates, coverage, outputs or restart changes. */` and `7495` `/* No ordinary coverage, output count or restart decision changes. */`
8. `7301-7302` "Extended wholes retain rough rejection so their additional fitting does not change split-piece eligibility."
