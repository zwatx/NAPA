# Part D review: napa_core.c 4000-6280

Scope: errors_connected through params_valid. Repros are in `work/native-review/repro-D/` (`families.c`, `soft_hamming.c`,
`early_gate.c`). Each includes `napa_core.c` and was built with
`systemd-run --user --scope -q -p MemoryMax=1500M gcc -O1 -g -fsanitize=address,undefined -std=c99 -pthread`
(early_gate at -O2, no sanitizers). All ran clean under ASan/UBSan.

## Blocking

### B1. `max_hamming = 0` still returns corrected tags for four families
- `napa_core.c:4755`, `4766`
- `int soft = L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;` / `if (!exact && bi < 0 && slack == 0 && soft > max_hamming) {`
- Problem: napa_core.h:24 says `max_hamming` is the number of "corrected payload bits (0-3), capped by the family". For
  families with `soft_hamming > 0`, the soft path accepts up to `soft_hamming` wrong bits regardless of what the caller
  asked: tag16h5 (soft 2), tag25h9 (3), tag36h10 (3) and tagCircle21h7 (3). The caller cannot get exact-only decoding for
  these families. The behaviour is also inconsistent: the main decode (6675-6676) accepts soft corrections, but the
  blur-alternative path at 6691 rejects them with `q.d.hamming <= policy->params->max_hamming`, so the same tag is
  accepted or rejected depending on which fit decoded it.
- Why a maintainer cares: PhotonVision exposes a max-hamming setting and shows hamming per target. A user who sets 0
  sees hamming-2 tag16h5 detections. That misleads users, which blocks a merge. docs/api.md:167 describes the soft path,
  but the API contract in the header does not mention it, and `napa_family_layout` does not expose `soft_hamming`.
- Fix (minimal): document it in the header and expose the limit, then make 6691 accept the same set as 6675.
  ```c
  int max_hamming; /* hard-corrected payload bits (0-3), capped by the family. Families with soft_hamming > 0
                    * (napa_family_layout) also accept up to soft_hamming bits when they are the least certain ones */
  ```
  Add `int soft_hamming;` to `napa_family_layout`. At 6691, use the same acceptance condition as the ordinary decode,
  for example by returning a flag from `decode_quad_impl` that says the soft path matched.
  Better fix: an explicit way to turn the soft path off. Without it, exact-only decoding cannot be expressed.
- Verification: VERIFIED. `repro-D/soft_hamming.c` draws a tag with two payload cells just across the threshold and
  `{min_tag_px 16, max_hamming 0, min_contrast 20, min_border_cells 22, sharpening 0}`. napa_detect returns `id=7
  hamming=2` for tag16h5, tag25h9 and tag36h10, and nothing for tag36h11. The 6691 inconsistency was checked by reading
  the code (6691 is in part E's range).

### B2. Comments that read as model-written (PhotonVision AI policy)
- Problem: several comments in this range narrate, justify defensive choices, or address a reviewer instead of the
  reader. Under PhotonVision's policy, code that reads as LLM output gets the PR closed. Quoted below, worst first:
  - `5510-5512` "Complete that corner from the same component; never read a tag ID or introduce a second fit. Keep the
    old seed unless the completed quad has the established winding." The middle clause is a disclaimer aimed at a
    reviewer. It describes nothing the function does.
  - `5254-5255` "Coverage is queried for every proposal. Compute each accepted centre once, preserving corner summation
    order; caches have the same logical lengths as their output buffers." Bookkeeping narration.
  - `5292-5293` "Return the first distance hit as index+1, keeping the common negative search independent of quad
    loads and the cold footprint calculation." Perf jargon justifying a three-line loop.
  - `5300-5301` "Start at a known distance hit, then search only its unvisited tail. Every centre is tested once even
    when the first close tag has a disjoint oblique footprint."
  - `4489-4491` "...with bounded asymmetric least-squares iterations. ... This estimates local levels; it does not assume
    a flat exposure." The "this X; it does not Y" construction.
  - `6123-6126` "...restore the nearest endpoint from the retained support point. Bound the replacement by the fitter's
    existing movement limit and keep convex winding." Restates the code line by line.
  - `6193` "These decisions are shared by serial candidates and the parallel pre-pass."
  - `5112` "Split-piece eligibility uses box density, independently of the whole quad's fill."
  - Also: `4577` "/* validated white > black >= 0 at every corner */" (justifies a division), `5532` "/* Three unique
    corners imply exactly one absent bit. */" (restates the next line), `4522`, `4572-4574`, `5117-5118`, and the
    stacked double comment at `4129-4131`.
- Fix: delete each of these, or cut it to a one-line *why*. Examples: 5509 becomes
  `/* A small outline's fourth rough pick can fall inside the box: move it to the box corner the other three leave free. */`.
  Delete 5254, 5275, 5292, 5300, 6193 and 5112 outright, since the code says the same thing.
- Verification: VERIFIED by reading. The quotes are exact.

## Should-fix

### S1. border_bias divides by tag36h11's factor for every family
- `napa_core.c:4100` (comment at 4067)
- `double d = (cell_px - width_px) / 1.75;`
- Problem: the outline shrinks by delta per side, so the measured cell is `S/cells - 2δ/cells` and the measured border
  is `S/cells - 2δ`. Their difference is `δ(2 - 2/cells)`. The value 1.75 is correct only when cells = 8. border_bias
  runs for every family (6366, and 8450 for napa_border_bias_cells). The true factor is 1.60 for tagStandard41h12,
  tagCircle21h7 and tagCircle49h12, 1.667 for tag16h5, tagStandard52h13 and tagCustom48h12, and 1.714 for tag25h9.
  With 1.75, the bias correction (and the public bias value) comes out 4-9% low for those families.
- Why a maintainer cares: a hard-coded tag36h11 constant in a family-generic function. The correction is applied to
  corners, so this feeds pose.
- Fix: `double d = (cell_px - width_px) / (2.0 - 2.0 / L->cells);` and change the comment to "delta = (cell - width) /
  (2 - 2 / cells)". It costs nothing.
- Verification: VERIFIED. The derivation is above. `repro-D/families.c` prints each family's cells and the true
  factor. The size of the accuracy effect is UNVERIFIED.

### S2. Tone size correction switches on and off at hard curvature thresholds
- `napa_core.c:5836-5838`, `5848`
- `const int straight = m->curvature > NAPA_TONE_STRAIGHT_MIN_CURVATURE;` / `if (m->curvature > NAPA_TONE_MAX_CURVATURE && !straight) return 0;`
- Problem: this runs by default for every uncut tag36h11 tag at least 16 px with wide edges (6557-6566), not only under
  the gamma option. The applied side shift is discontinuous in the measured curvature. At blur s = 0.5 cell, the shift
  is -0.054 cell just below -0.1, 0 in (-0.1, 0], and +0.071 cell just above 0. At s = 0.6 the values are -0.066, 0 and
  +0.128. A linear camera's curvature estimate sits near 0, so a noisy estimate toggles a 0.07-0.13 cell side shift
  between frames. At 10 px cells that is up to 1.3 px.
- Why a maintainer cares: frame-to-frame corner jitter becomes pose jitter. The file already has `fade()` (4322)
  "a decision that fades in instead of switching" for exactly this situation.
- Fix: blend across both boundaries with `fade(m->curvature, ...)`, for example by weighting the curved shift with
  `1 - fade(curvature, NAPA_TONE_MAX_CURVATURE - w, NAPA_TONE_MAX_CURVATURE + w)` and the straight shift with
  `fade(curvature, -w, w)`. Alternatively, drop the dead zone. Check on the Pi frame sets.
- Verification: VERIFIED for the discontinuity (both polynomials evaluated at the branch edges). The jitter on real
  frames is UNVERIFIED.

### S3. Tone polynomials and over-precise constants have no provenance
- `napa_core.c:5641-5642`, `5647`
- `return -0.00567 + s * (0.09974 + s * (-0.55038 + s * 0.53232)) + k * (...)`
- Problem: a 10-coefficient fit and a 4-coefficient fit with no source. The repo has no generator script (a grep for
  the coefficients finds only this file). The constants they pair with are tuned to 5-6 digits: `NAPA_TONE_MIN_FIT
  0.94719`, and in the soft section `NAPA_SOFT_MIN_SIDE 8.172`, `NAPA_SOFT_MAX_CONTRAST 238.118` and
  `NAPA_SOFT_MIN_NCC 0.900182`.
- Why a maintainer cares: "Where did this come from?" is a provenance blocker in the maintainer lenses. Over-precise
  tuning reads as overfit, and nobody can refit these when the sampling changes.
- Fix: commit the script that fits them, and cite it in one line above each function, for example
  `/* Fitted by tools/fit_tone_shift.py over blur 0.2-0.6 cells, curvature -1..0.5. */`. Round tuned thresholds to the
  precision the data supports.
- Verification: VERIFIED (grep). Whether a script exists outside the repo is UNVERIFIED.

### S4. tone_fit's comment sits on tone_across
- `napa_core.c:5650-5653`
- `/* The tag's picture against its code, ... Returns the residual, and the tone terms through c. */` followed directly
  by `/* across[r][col] for the lattice columns in use ... */` and `tone_across`.
- Problem: two stacked comments. The first describes `tone_fit` (5669), which returns the residual and fills `c`, but
  it sits above `tone_across`. `tone_fit` itself is undocumented, including its non-obvious residual
  `count - (c[1] * v[0] + c[2] * v[1])`. That formula holds only because `y` is standardized over exactly the sampled
  subset (Σy = 0, Σy² = count).
- Fix: move the first comment to `tone_fit` and add the standardization assumption in one clause.
- Verification: VERIFIED by reading.

### S5. One line-intersection routine, three copies
- `napa_core.c:4426-4432` (grow_quad), `4923-4929` (extend_cut_sides), `5853-5859` (tone_corrected_quad)
- `double t = ((px[k] - px[p]) * dy[k] - (py[k] - py[p]) * dx[k]) / cross;` appears in all three, with the same names
  apart from px/lx.
- Problem: copy-pasted corner-from-sides intersection. Two copies guard `fabs(cross) < 0.2`; grow_quad does not.
- Fix: `static int intersect_sides(const double px[4], const double py[4], const double dx[4], const double dy[4], double min_cross, vec2 out[4])`,
  returning 0 when `fabs(cross) < min_cross`. grow_quad passes 0.
- Verification: VERIFIED by reading.

### S6. Experimental hooks inside the core decode, and a struct fill copied three times
- `napa_core.c:4597-4661`, `4725-4734`
- `if (det->soft_capturing) { soft_capture(...); blocked_capture(...); }` / `if (det->grid_probe != NULL) {`
- Problem: `decode_quad_impl` carries three experimental side effects. `grid_probe` is a detector field that the blocked
  recovery (8261-8264) sets around a call to the whole decoder, just to read its sampled grid back out. The "fill a
  soft_candidate from q/black/white/grid" block is copied in soft_capture (4628-4630), blocked_capture (4657-4659) and
  the probe (4731-4733). The border z-test is copied between soft_capture (4603-4618) and blocked_capture (4638-4648).
  soft_capture also indexes `grid[r * 8 + c]`, which is correct only because a remote guard (8468) limits it to
  tag36h11.
- Fix: split cell sampling out of `decode_quad_impl` (`sample_cells(L, im, q, params, grid, &black, &white)`, lines
  4672-4734). Callers that need the grid then call it directly, and grid_probe goes away. Move capture to the soft
  caller. Add `static void fill_soft_candidate(soft_candidate *e, const vec2 q[4], double black, double white, const double *grid)`
  and `static int soft_border_ok(const double *grid, double black, double white)`.
- Verification: VERIFIED by reading.

### S7. Eleven hand-rolled growth blocks with three different overflow policies
- `napa_core.c:4621-4626`, `4650-4655`, `5092-5106`, `5123-5133`, `5256-5265`, `5444-5455`, `5479-5485`, `5965-5969`
- Examples: `const size_t cap = det->soft_capacity ? 2 * det->soft_capacity : 256;` (no overflow check) versus
  `if (cap < det->fine_whole_capacity || cap <= index || cap > SIZE_MAX / sizeof(fine_whole)) return 0;` (three checks)
  versus save_center's own variant.
- Problem: there are no bugs here. Every site keeps the old pointer on failure, and grow_pieces' partial failure leaves
  `piece_capacity` unchanged, so it stays safe. But the same doubling is written 11 times, and its defensive checks are
  inconsistent. On the error side, failure returns -1, -2, 0, or nothing (best effort), depending on the site.
- Fix: one helper, `static int grow(void **p, size_t *cap, size_t need, size_t elem, size_t first)`, returning 0 or -1
  with a single overflow check. Map its result to the documented -2 at the API boundary.
- Verification: VERIFIED by reading. ASan runs of the repros were clean.

### S8. tone_side_visible: stale bound formula, dead checks, 8 KB buffer for 21 values
- `napa_core.c:5581`, `5594`, `5596`, `5607`
- `enum { MAX_OFFSETS = 1024 };` / `if (rows < 3 || offsets < 8 || offsets > MAX_OFFSETS) return 0;` /
  `const double far_offset = -1.3 * c + 0.25 * floor(2 * 1.3 * c / 0.25 + 1e-6)`
- Problem: since `length >= 8` and `dp = max(c/8, 0.25)`, `offsets` is always 11-21, so `offsets < 8` and
  `offsets > MAX_OFFSETS` never fire, and `profile[1024]` uses 21 entries. `far_offset` assumes a step of 0.25, but the
  step is `c / 8` once c ≥ 2. For c just above 2 (55 of 97,000 sampled values, up to 0.05 px), the corner check stops
  short of the last sample. Only the per-sample re-check at 5607 catches that, and the comment at 5595 says the corners
  alone decide.
- Fix: `const double far_offset = -1.3 * c + dp * (offsets - 1);` Then drop the per-sample check at 5607, the two dead
  conditions, and size `profile` to 22 (or `enum { MAX_OFFSETS = 21 }`).
- Verification: VERIFIED by brute force over c in [1, 98] (Python, step 0.001): offsets range 11-21; far_offset falls
  short in 55 cases, by at most 0.0475 px.

## Nit

- `4817-4821`: `decode_quad` is a pass-through wrapper that fixes `exact = 0`. It has three callers (7071, 7084, 7104).
  Call `decode_quad_impl` directly and rename it `decode_quad`. Also unformatted: `decode_quad_impl(det,im,q,params,slack,...)`
  (the same at 7426).
- `4757`, together with `init_layout`: the slack-2 early decode filters almost nothing for short codes. It allows
  `soft + 2` bits: 4 for tag16h5, 5 for tagCircle21h7. Random payload patterns pass 99.9% and 92.7% of the time
  (versus 1.6% for tag36h11), so for those families every bordered blob goes on to full fitting.
  Question for the author: cap at `L->max_hamming`? The recall cost is UNVERIFIED. VERIFIED rates: `repro-D/early_gate.c`.
- `4758`: `L->piece_hamming >= 0` doubles as "family has long codes" for the unsharpened re-read, which reuses
  split_touching's budget for an unrelated decision. Use a named flag in `family_layout`.
- `4101`, `4106`: `if (n < NAPA_BORDER_CELLS_MAX) cell_d[n] = ...; n++;` and `if (n > NAPA_BORDER_CELLS_MAX) n = ...` are
  unreachable. `n <= 4 * (W - 2) <= 56` because `init_layout` caps the grid at 16. Replace them with a static assert
  next to the define.
- `4124`, `4101`, `5487` and others: multi-statement comma expressions such as
  `sum += cell_d[i], side_sum[cell_side[i]] += cell_d[i], side_n[cell_side[i]]++, kept++;`. Use braces and separate
  statements. Any formatter or reviewer flags these.
- `4225` `double (*M)[3]` shadows `quad_map M` (4176); `4513` `double scale` shadows the outer `scale`; `5348`
  `int floor` shadows libm's `floor`. These were found with `-Wshadow`. Rename them.
- `4396`: `refine_x_corner` calls `exp()` 49 times per iteration (up to 20 iterations), but the weights depend only on
  (i, j). Hoist a 7x7 table out of the iteration loop. The cost is small; this path is rare.
- `4704-4711`, `4694-4703`: for families with outer data (o > 0), the decode samples the quiet-ring cells again, though
  `read_border` already sampled them as `ring` (same H, same points). The outermost ring also uses per-point
  `project` + `sample_bilinear` instead of `sample_points`.
- `4523`, `4593`: `edge_light_model(..., const image_view *visible)` takes the same `im` pointer as a boolean flag
  (`visible_only ? im : NULL`). Pass an int.
- `5168` versus `5113-5114`: `(double)B[r].count < 0.2 * (double)w * h` repeats `box_is_sparse`. The value `72`
  appears in both `propose_piece` (5168) and `dense_whole_needs_deferral` (5120) with no name or rationale. Likewise
  `22` in `rough_screen_mode` (6209) and `6.0 : 4.8` in `quiet_zone_passes` (6190).
- `5771`: `strcmp(det->fam.f->name, "tag36h11")` runs on every tag. The tone size correction then runs by default for
  tag36h11 only, so corner accuracy silently differs by family. Use a `family_layout` flag, and say in the header that
  default corner refinement differs for tag36h11.
- `5783`: the screen builds `across` with step 1 (all 30 columns) and then fits with step 3. Pass 3 and skip
  two-thirds of that work.
- `5889-5927`: the `if (iter == 0)` block inside the `NAPA_ALIGN_ITERATIONS` loop is loop-invariant setup. Hoist it
  above the loop. The `24.0f` at 5901 is `1 / soft_position spacing / 8`; name it.
- `5957`: `NAPA_LINEAR_MIN_CONTRAST 1.0` is an identity multiplier. Drop it or justify it.
- `6076`, `6115`, `6167`, `4584`, `5302`: `NAPA_NOINLINE` on small helpers such as `rough_corners`, a 4-iteration
  loop. If these exist for profiler attribution, say so once, or drop them. Keep them only with a Pi measurement.
- `5493-5506`: `failed_before` scans every remembered failure for every candidate, so the cost is O(C·F) per frame.
  Pi impact on busy frames is UNVERIFIED. Measure before changing it.
- `6200`: `ex * ex + ey * ey` is int math. It peaks at 1.8e9 with NAPA_MAX_SIDE = 30000, so it is safe but has
  little headroom. Cast to double as the line already does for `sqrt`.
- `6275`: params_valid hard-codes `30000`. Use `NAPA_MAX_SIDE`, which is what the header range means.

## Fine as is

- **errors_connected and its why-comment at 4784-4787.** The counts are exact: 420 of the 7,140 three-cell placements
  are connected (`repro-D/families.c`), so it rejects about 94% of chance three-bit matches. Keep this comment; it is
  the kind maintainers ask for.
- **Bit sampling and rotation mapping in decode_quad_impl (4752-4797).** A clean tag decodes, and rotating the image
  90° rotates the reported corners with it (0.000 px mismatch) for tag16h5, tag25h9, tag36h10 and tag36h11
  (`repro-D/soft_hamming.c`). Every grid cell is written before it is read for every `outer` the families use
  (o = 0, 2, 3); checked by walking the three loops by hand, not by running them.
- **Hamming accounting for the hard path.** `max_hamming` is capped by both the params and the family. The connected
  test applies at exactly 3 on final decodes. `nearest_code`'s early return is sound because codes are
  2·max_hamming + 1 apart. Decision margin matches upstream (mean distance per colour, minimum of the two).
- **Allocation failure paths.** No site loses the old pointer. `regrow_small` frees both buffers when one allocation
  fails. grow_pieces' partial failure is safe.
- **Threads.** `memo_candidates` writes only `det->memo[ci]` and is disabled with a lens (7142), which matters because
  the lens memo mutates through a const pointer. `floor_row_regions` and `gather_rest` write disjoint rows. None of the
  pool code in this range calls `nearest_code` (which mutates `L->stamp`) or `regrow_small` (which mutates
  `det->regrow_*`).
- **Fixed buffers.** `read_border` (ring 68, border 64), `edge_light_model` (64/68) and `decode_quad_impl` (256) are
  bounded by `init_layout`'s `grid <= 16`. `inner_edge` respects `max`. `lobe_centroid` stays inside its 33- and 25-
  sample profiles, and border_bias's `pts[(int)ji + 1]` reaching index 32 is the payload sample at the correct spacing.
- **Image borders.** `sample_bilinear` clamps, including NaN coordinates. regrow_small clips its window and rejects
  components touching it. tone_side_visible and extend_cut_sides check the frame explicitly.
- **Duplicate suppression with hundreds of tags.** `first_near` and `covered_tail` are O(n) per query, about 10^5
  cheap operations for 500 tags. Capacity growth is amortized doubling.
- **params_valid** matches every range in napa_core.h:23-30 exactly.
- **Small, sound helpers.** pair_diffs' NEON path (`vld2q_u8` + `vabdq_u8`, correct for the Pi), `floor_from` with its
  sigma rationale comment, comp_flush_row / comp_add_pair_run, complete_small_outline (it has its own native test),
  restore_rough_corner, rough_pick, halve_frame, and fit_initial_from_level, which is a legitimate dedupe of the
  window formula across three callers.

## Structure notes

- **decode_quad_impl (4667-4815, 150 lines, 10 parameters, 4 optional outputs)** should become `sample_cells`
  (border, payload and outer rings: 4672-4712), `side_levels` (4713-4724), `sharpen_cells` (4735-4750), `match_code`
  (hard, then unsharpened, then soft, then the connected check: 4752-4788), and `fill_detection` (4789-4814). The
  `exact`/`slack` combinations (7426 passes both) then become readable at the call site.
- **Split into files.** decode.c: read_border, decode, errors_connected, inner_edge, extend_cut_sides. edge_bias.c:
  lobe_centroid, border_profile, border_bias, payload_bias, quad_line. corner_refine.c: edge_crossing, fit_edge_run,
  refit_corner, refine_x_corner, measure_corner_sides. components.c: comp_*, pieces and joins. coverage.c: centres and
  footprints. floors.c: floor_from, pair_diffs, contrast_floors, gather_rest. tone.c: 5554-5958, about 400 lines.
  The six forward declarations at 5554-5559 (`soft_position`, `standardize`, `solve_8x8`, ...) show tone code borrowing
  the soft decoder's lattice from 2,000 lines further down.
- **Delete before PhotonVision.**
  - The `NAPA_OPTION_ALIGN_CORNERS` path: `tone_aligned_quad`, `tone_picture`, and the tone_measure fields `ring_error`,
    `seen` and `seen_at` (about 120 lines). It is never default, by the project's own decision (small gains at 2-4x
    time).
  - `blocked_capture`, `grid_probe` and the blocked recovery. That recovery is a second pass over captured candidates.
  - The soft decode itself is opt-in and tag36h11-only, and per the header "structured non-tags can pass". Do not
    expose it in PhotonVision.
  - Keep `regrow_small`. It runs in-pass, is bounded (32 per pass), is off by default, and is cheap.
- **Renames.**
  - `straight` / `straight_only` / `NAPA_TONE_STRAIGHT_*` cover curvature in (0, 0.5), while a curvature near 0 gets
    no correction at all. Name the branches by what they model.
  - `piece_hamming >= 0` used as "long codes" (4758).
  - `edge_light_model`'s `visible` (an image pointer used as a boolean).
  - `n` for the opposite corner in corners_touch (5240).
- **The most LLM-sounding comments** are quoted in B2: 5510-5512, 5254-5255, 5292-5293, 5300-5301, 4489-4491,
  6123-6126, 6193 and 5112.
