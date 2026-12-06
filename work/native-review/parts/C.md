# Part C review: napa_core.c 2380-4000 (profiles, side fits, lens, homography)

Repros are in `work/native-review/repro-C/`. Each was built with
`gcc -O1 -g -fsanitize=address,undefined -std=c99` under `systemd-run ... MemoryMax=1500M`. OpenCV is cv2 5.0.0 from the
main checkout's venv. No source file was edited. The proposed fix in Blocking 1 was tried on a copy at `repro-C/patched/`.

## Blocking

### 1. A calibrated lens drops every tag whose border runs off the frame
- `napa_core.c:3384` and `napa_core.c:3617`
- `const int use_lens = im->lens != NULL && !outermost && capture == NULL && lens_frame_init(...)`
- `if (use_lens || frame_sides == NULL || !frame_side(im, a, b, r_out, &lx[k], &ly[k], &dx[k], &dy[k])) return 0;`
- Problem: the fit uses the lens plane whenever the lens bows the sides by at least 0.25 px (coarse passes) or 0.02 px (final
  passes). Bow is largest at the frame edge. When a side has no edge because the frame cuts it, the lens path returns 0 for
  the whole fit. The refinement then fails (`ok = fit_sides(...)` at 6649), so the tag is lost. Without a lens, the same tag
  is found through `frame_side` (d5918cc). So calling `napa_set_lens` makes the detector find fewer tags.
- Why a maintainer would care: PhotonVision will pass every camera's calibration. The "use the calibration" path would then
  find fewer tags than the default exactly where close tags fill the frame. The existing frame-cut tests
  (`test_measures_tags_whose_border_runs_off_the_frame`, `..._tilted_tag_cut_at_a_frame_corner`) never set a lens.
- Fix (decided before sampling, no retry): keep such quads in pixels. Replace line 3384 with:
  ```c
  /* A side frame_side could take must stay in pixels: the frame boundary isn't a line in the lens plane. */
  int frame_candidate = 0;
  for (int k = 0; k < 4 && frame_sides != NULL && im->lens != NULL; k++) {
      double fl[4];
      frame_candidate |= frame_side(im, in[k], in[(k + 1) & 3], r_out, &fl[0], &fl[1], &fl[2], &fl[3]);
  }
  const int use_lens = im->lens != NULL && !outermost && !frame_candidate && lens_frame_init(im->lens, in, &lens_view, plane,
  ```
  This drops `capture == NULL`, which is redundant (see Nit 6). Also add a lens case to the two frame-cut tests.
- Verification: VERIFIED. `repro-C/cut_lens.c` uses the tilted frame from the existing test and a straight tag cut 4 px into
  its left border, each with Brown-Conrady k1 = 0, -0.05 and -0.3:

  | Frame | No lens | k1 = -0.05 | k1 = -0.3 |
  | --- | --- | --- | --- |
  | Tilted, cut at the frame corner | 1 (id 521) | 0 | 0 |
  | Straight, cut on the left | 1 | 0 | 0 |
  | Control: same place, not cut | 1 | 1 | 1 |

  With the fix (`repro-C/patched/`, `cut_lens_patched`), all frames give 1 detection with every lens. The uncut control's
  results are unchanged.

## Should-fix

### 2. The fisheye undistortion fails when its starting guess is past the polynomial's turning point
- `napa_core.c:3044`, `3053`
- `double t = td < 3.0 ? td : 3.0, f = 0;` ... `if (!(g > 0)) return 0;`
- Problem: Newton starts at theta = theta_d. If theta_d(theta) grows faster than theta (positive k1), the start lies above the
  root. It can land where d theta_d / d theta <= 0, and then the function returns 0 even though a root exists on the
  rising branch.
- Example: k = (0.3, -0.2, 0.1, -0.02) rises up to theta = 1.67, where theta_d = 2.07. For theta_d between about 1.6 and 2.07
  it fails with `g<=0`: 36 of 300 solvable values are rejected. Real calibrations with |k1| < 0.1 are unaffected in my sweep.
  Two other sets (one mild, one negative) had no misses.
- Why a maintainer would care: the lens frame for those tags fails silently, and they fall back to pixel fits. It is cheap
  to make this correct: `lens_ray` runs 4 times per tag.
- Fix: guard Newton with a bracket. Keep `lo = 0`, `hi = min(3.0, ...)` with f(lo) < 0. When a Newton step leaves
  (lo, hi), or `g <= 0`, take the bisection midpoint instead. Each iteration updates lo or hi from the sign of f. This costs
  nothing when Newton converges, and it finds the rising-branch root whenever one exists.
- Verification: VERIFIED (`repro-C/fold_check.py`, plus a Python transcription of the loop that shows `g<=0` at the start).

### 3. One task, four copies: weighted TLS line fits and Gauss-Jordan solves
- `napa_core.c:2490-2550` (`fit_side_line_impl`), `2925-2956` (`fit_side_line_soft`), `2769-2789` (`side_line`, a third
  TLS using atan2/cos/sin and one-pass sums); `2610-2627` (Gauss-Jordan with pivoting inside `fit_curve_side`) next to
  `solve_3x3` at `2743`.
- Problem: the half-angle principal-axis block appears twice character for character (2512-2522 and 2947-2952). A third
  TLS variant computes the same thing differently. `fit_curve_side` carries its own 3x3 elimination 120 lines above
  `solve_3x3`.
- Why a maintainer would care: copy-paste of numeric kernels is the first thing a strict reviewer flags. A fix in one copy
  (for example the sxy = 0 branch) won't reach the others.
- Fix: add one `static void tls_axis(const double *x, const double *y, const double *w, int n, double *mx, double *my,
  double *ct, double *st)` and call it from all three. Call `solve_3x3` from `fit_curve_side`. The tolerance there is 1e-7 on
  a matrix normalized by m[0], against solve_3x3's 1e-12, so either pass the tolerance or confirm the change doesn't
  matter. Behaviour must not change: rerun the corner tests.
- Verification: VERIFIED by reading. The two half-angle blocks are identical, and both give the correct axis: worst
  |sin error| 0.009 under 0.1 px noise, including vertical lines (`repro-C/misc_check.c`). Whether behaviour is unchanged
  after merging is UNVERIFIED.

### 4. The line-pair corner intersection is pasted 4 times, with unexplained magic gates
- `napa_core.c:2717-2725`, `2876-2880`, `3688-3701`, `3707-3717` (also 4926 and 5856 outside this range)
- `if (fabs(cross) < 0.2) return 0;` ... `if (mv > 4.0 * reach + 2.0) return 0;`
- Problem: the same "intersect side k-1 with side k, reject when sin(angle) < 0.2 or the corner moved more than 4 reach + 2"
  is written out four times here. Neither number has a name or a reason. The NaN handling also differs between copies:
  3701 uses `mv > X`, which lets NaN through, while 3717 and 2724 use `!(mv <= X)`.
- Fix: `static int intersect_sides(const double lx[4], const double ly[4], const double dx[4], const double dy[4], vec2
  out[4])`, plus `#define NAPA_CORNER_MIN_SIN 0.2` and `#define NAPA_CORNER_MAX_MOVE(reach) (4.0 * (reach) + 2.0)`, each
  with a one-line reason. Use the NaN-rejecting form everywhere.
- Verification: VERIFIED by reading. I found no path that feeds NaN in today (UNVERIFIED reachability).

### 5. `fit_sides_impl` is 400 lines with 18 parameters, 7 of them nullable outputs, a backward `goto`, and is force-inlined 3 times
- `napa_core.c:3361-3362`, `3449` (`retake:`), `3652` (`goto retake;`), `3756-3782`
- Problem: three wrappers each pass a different mix of `NULL`s, so a reader has to track which of `alternate`, `curved`,
  `est_lens`/`est_ok`, `width_ratio`, `capture` and `frame_sides` are live in which caller. `NAPA_FORCE_INLINE` stamps
  three copies of the function into the binary. That may be deliberate specialization, but no comment says so, and nothing
  shows the Pi needs it. `max_points > 24` is used four times (3385, 3422-3423, 3435) to mean "dense final pass".
- Why a maintainer would care: this is the function they would ask to see split before reading the rest.
- Fix: replace the outputs with a `side_fit_extras` struct (NULL = none). Pass `int dense` instead of re-deriving it from
  `max_points > 24`. Turn `retake` into `for (int attempt = 0; attempt < 2; attempt++)`. Pull the per-profile edge
  location (3466-3563) into `static int profile_edge(...)`, the end-zone check (3625-3654) into `static int ends_unbroken(...)`,
  and the lens-estimate sample bookkeeping (3571-3597) into its own helper. Drop `NAPA_FORCE_INLINE`, unless a Pi
  measurement shows it matters.
- Verification: VERIFIED by reading. Any performance effect is UNVERIFIED (not measured on the Pi).

### 6. x86-only SIMD the speed judge never runs
- `napa_core.c:2382-2409` (`profile_fixed` SSE2), `3841-3879` (`sample_points_impl` SSE2)
- `/* Vectors are built in registers, not stored point by point and loaded back four at a time: a load spanning several
  smaller pending stores can't be forwarded from them ... */`
- Problem: on the Pi 5 both functions run their scalar loops. There is no NEON branch here. These 66 lines are x86
  micro-tuning (store-forwarding notes) that the project's own speed rule doesn't count, and they double the surface for
  parity bugs.
- Fix: delete both SSE2 blocks, or keep them only with a parity test in CI (built with and without `NAPA_NO_SIMD`). If the
  Pi needs `profile_fixed` faster (it runs per profile sample in every fit pass), write NEON for it and measure on the Pi.
- Verification: the SSE2 and scalar `profile_fixed` gave bit-identical output on 260k samples. Both are within 0.095 grey
  of float bilinear (12-bit weights). VERIFIED (`misc_check.c` with and without `-DNAPA_NO_SIMD`, `cmp` equal). Whether it
  helps the Pi is UNVERIFIED.

## Nit

1. `napa_core.c:3403` `if (len < 6.0) return 0;` and `3770` `if (x * x + y * y < 36.0) return 0;`. Both let NaN through,
   and then `int np = (int)(len / ...)` at 3423 converts NaN to int, which is UB. Use `if (!(len >= 6.0)) return 0;` (and
   the same for 3770). Costs nothing. NaN reachability is UNVERIFIED (corners come from earlier checked fits, or from
   `project()` at 6335).
2. `napa_core.c:3431-3432` and `3447-3448` hold duplicate state. `side_width_sum`/`side_width_n` equal
   `kept_width_sum`/`kept_width_n`. `kept_side_width`/`kept_side_widths` are always 0, because `side_width[k]` is only
   written in iteration k. Keep one pair, and reset `side_width[k] = 0, side_widths[k] = 0`. VERIFIED by reading.
3. `napa_core.c:3665-3679` has two consecutive `if (capture != NULL)` blocks, and `if (good > INITIAL_SIDE_POINTS) return 0;`
   is dead: `capture` only comes from `fit_initial_captured`, with `max_points = INITIAL_SIDE_POINTS`, so `good <= np <= 6`.
   The same applies to `n > INITIAL_SIDE_POINTS` at 2710. Merge the blocks and drop the dead checks. Also
   `capture->count[k]=good;` lacks spaces. VERIFIED by reading.
4. `napa_core.c:2559-2565` `fit_initial_side_observed` is a single-use wrapper with a vague name. Inline it at 3675:
   `int rejected = 0; if (!fit_side_line_impl(..., &rejected)) return 0; if (rejected) capture->rejection_mask |= 1u << k;`.
   Then rename `fit_side_line_impl` to `fit_side_line_rejecting` or similar. VERIFIED (one caller).
5. `napa_core.c:2714` `weight[i] = capture->weight[k][i] * capture->weight[k][i];`. `confidence_quad` refits with squared
   weights while the first fit used linear ones, and nothing says why. Neither the name `confidence_quad` nor any comment
   says what the function is. Add a comment, or use the same weights. Accuracy effect UNVERIFIED.
6. `napa_core.c:3384` `capture == NULL` is redundant: `capture` is non-NULL only with `outermost = 1`. VERIFIED (callers at
   3772 and 6215).
7. `napa_core.c:3808-3818` `square_to_quad` silently falls back to an affine map when `den` is near 0, and then
   (1,1) no longer maps to q[2]: for q = (0,0), (10,0), (5,5), (0,10) it maps to (10,10). The `fabs(sx) > 1e-12 || ...`
   term is redundant, since g = hh = 0 already follow when sx = sy = 0. Say so in the comment ("degenerate quads get the
   parallelogram on q0, q1, q3"), or return 0. VERIFIED (`misc_check.c`). Non-degenerate corners map with error < 3e-8 px.
8. `napa_core.c:2845-2873` `cost[20]` is the straight (kappa = 0) cost, but nothing names it. Use
   `enum { STEPS = 41, STRAIGHT = 20 };` and `kappa = 0.02 * (g - STRAIGHT)`. The current `-0.4 + 0.02 * 20` is exactly 0.0
   in double (VERIFIED), so this is readability only. The `9` in `(samples - 9)` is 4 lines x 2 + kappa: say so.
9. `napa_core.c:2840` compares the MAD gate about 0 (`fabs(e[i]) <= limit`) while the MAD is taken about `median`
   (2834). Use `fabs(e[i] - median) <= limit`. The effect is small for a near-symmetric bow. UNVERIFIED.
10. `napa_core.c:3218-3221` "is exact to well under a thousandth of a pixel". This is true up to about 600 px sides. With
    the 33-knot cap it measures 2.5e-3 px on a 1500 px side through a 4K fisheye, and 5.2e-4 px near a VGA Brown-Conrady
    corner. Say "under a hundredth of a pixel", or raise `NAPA_LENS_KNOTS`. VERIFIED (`repro-C/knots_check.c`).
11. `napa_core.c:3932` `vec2 d = {-1, -1}; /* not imaged: read as the frame's corner pixel ... */`. `lens_project_d`
    (3033) writes `*p` before its `isfinite` check, so on that failure `d` is inf/NaN, not (-1, -1). The samplers clamp NaN
    to 0, so the result is the same. Write `*p` only on success. VERIFIED by reading; reachable only through a rational
    denominator of exactly 0.
12. `napa_core.c:3120` `if (!(n > 0.1)) return 0;` makes the lens frame fail when the tag's view axis is within about 6
    degrees of the camera's x axis (fisheye beyond about 168 degrees), and those tags fall back to pixels. Use the y axis
    in that case. UNVERIFIED in practice.
13. Types and names: `observed_profile_edge(... double min_edge ...)` takes the `int min_edge` used everywhere else.
    `fit_initial_captured(... double *width ...)` vs `edge_width`. `hh` vs `g` in `square_to_quad`. `(*lx) = mx;` at
    2523-2526 vs `*lx = mx` elsewhere. Comment spelling mixes "pixel-center" (2732) with "pixel centres" (header and
    elsewhere).
14. Comma-operator statement chains such as `if (spread >= 0) ct = ..., st = ...;` (2950-2951),
    `*lx = mx, *ly = my, *dx = ct, *dy = st;` and `sw += v, sx += v * px, sy += v * py;` appear throughout. Upstream C
    reviewers (and clang-tidy's `bugprone-*`) will ask for braces and separate statements.
15. `napa_core.c:2455-2476` `enum FINE_WHOLE_*` and `struct fine_whole` sit in the middle of the geometry section, about
    4,700 lines from their users (around 7160). Move them next to their use.

## Fine as is
- **Brown-Conrady matches OpenCV.** `bc_distort` follows `cv::projectPoints` term for term: k1 k2 p1 p2 k3, rational
  k4-k6, prism s1-s4, tau checked as 0 in `napa_set_lens`. Against cv2 5.0.0 projection differs by at most 2.3e-13 px for
  count 4/5/8/12/14. Undistortion (`lens_ray`) matches `cv2.undistortPoints` with tight criteria to at most 1.2e-14 and
  reprojects to 2e-13 px. The analytic Jacobian matches central differences to about 1e-7 relative. VERIFIED
  (`lens_vs_opencv.py`).
- **Skew follows OpenCV.** It is ignored for Brown-Conrady: cv2 `projectPoints` also ignores K[0][1] (VERIFIED). Fisheye
  uses skew = fx * alpha exactly like `cv::fisheye::projectPoints(..., alpha)`: 3.4e-13 px. Note: OpenCV's own
  `fisheye::undistortPoints` ignores K[0][1] (VERIFIED), so with skew it disagrees with OpenCV's projection by 1.35e-2 in
  normalized coordinates. NAPA inverts the projection, which is the right choice. The header needs no change.
- **Near-axis fisheye branch.** g = (1 + (k1 - 1/3) u) / z and its derivatives check out analytically, and the finite
  differences pass. The `atan2` form deliberately allows theta > 90 degrees.
- **Brown-Conrady past a fold.** `lens_ray` rejects pixels beyond the fold through the `det > 0` check and converges to the
  inner root (k1 = -0.6: accepted to r_d 0.488, rejected from 0.500 on; the fold is at 0.497). VERIFIED.
- **Lens memo.** It mutates through a `const napa_lens` but is never shared across threads: the parallel pre-pass is
  disabled when `view.lens != NULL` (7142). `napa_set_lens` resets it.
- **Coordinate conventions.** `square_to_quad` / `project` follow Heckbert with (0,0)->q0, (1,0)->q1, (1,1)->q2,
  (0,1)->q3. There is no +/-0.5 anywhere in the homography, which is correct with pixel-centre coordinates. `frame_side`'s
  -0.5 and w - 0.5 are the pixel-edge boundaries in those coordinates. `sample_is_observed` uses [0, w-1]. All consistent.
- **16.16 fixed-point profile walk.** Bounds are checked end to end in int64 (3480-3481). The int32 start can't overflow
  because `NAPA_MAX_SIDE` (30000) is below 32768. A `_Static_assert`-style enum check would document that. The
  past-K SSE lanes wrap harmlessly (intrinsics, not C arithmetic) and are never stored past the padded buffer.
- **Lobe and indexing.** The `g[]` lobe walk and `initial_plateau_peak` stay within [1, K-2]. `observed_profile_edge`'s
  `j + 1 <= hi` holds by its checks. `balanced_crossing` rejects NaN and out-of-range brackets before its `(int)` casts.
- **Small numeric routines.** `median_even` is correct (200,000 random arrays with heavy ties against qsort), and its three
  buffers never alias the source. `solve_3x3` uses proper partial pivoting.
- **`intersect_curves`.** The Newton step (Cramer's rule) and the `curve_value` gradient are correct. The convexity and
  orientation checks are sound.
- **Samplers on NaN.** `sample_bilinear` and the SSE sampler clamp NaN and inf before converting to int.
- **`shared_lens_quad`.** The fold limit `1 + 3 kappa r^2 > 0`, the parabolic vertex refinement and the inverse Newton are
  correct. The fold exclusion only removes low (negative) kappa, so `cost[best + 1]` is always finite.

## Structure notes
- **Split.** `lens.c` should hold `bc_distort`, `lens_project_d`, `lens_ray`, `lens_frame_*`, `lens_bow`, the memo and
  `lens_side*`/`lens_profiles` (about 2960-3290). It is self-contained, matches OpenCV, and is the piece other projects
  would read. `fit.c` should hold `profile_fixed`, the TLS helpers, `fit_curve_side`/`intersect_curves`,
  `shared_lens_quad` and `fit_sides*`. `quad_map.c` (or keep it with decode) should hold `square_to_quad`, `project`,
  `sample_points*`, `quad_map_*`, `cubic_through` and `median_even`.
- **Wrappers.** `fit_sides` / `fit_sides_alternate` / `fit_initial_captured` around an 18-argument `_impl`: replace them
  with one function and an extras struct (Should-fix 5). Keep `fit_side_line` (2 callers), `lens_project` (2) and
  `sample_points` (3). Inline `fit_initial_side_observed` (1 caller).
- **`fit_independent_alternate` (3784-3797) is a refit after a failed decode.** It runs only when "ordinary final decoding
  fails" (caller at 6681), which is a recovery pass. Its comment argues defensively that it isn't one ("it does not rerun
  proposals or add a frame pass"). Under the project's no-retry rule, a maintainer would ask either for it to be removed
  or for its alternate to be computed in the first fit. I'm not proposing either; I'm flagging it.
- **Pi performance.** Nothing in this range is NEON-accelerated. `profile_fixed`'s scalar loop is what the Pi runs for
  every profile. That is the place to measure before adding any SIMD.
- **The worst LLM-sounding comments** (quote, line):
  1. 2462-2463: "Outlines and exact early alternatives share the existing deferred allocation. Confidence detections stay
     quarantined until established wholes are complete."
  2. 3784-3787: "The shared-white model denoises geometry after a tag already decodes. When ordinary final decoding fails,
     retain recovery from independent light planes. This cold refit uses the same input quad, image, samples and window;
     it does not rerun proposals or add a frame pass."
  3. 3836-3837: "Project/sample two points with the scalar operation order and NaN-safe clamps. All families, including
     inverted families, retain the same floating-point values."
  4. 3765-3767: "A short later side will fail the same fit after sampling earlier sides. Check those lengths before
     spending profiles; side zero is checked first by the fitter itself. Failed initial-fit outputs are never consumed."
  5. 3302-3304: "A partial profile can locate a measured intensity crossing without observing the gradient's whole tail.
     Only use image-supported samples, including every sample the existing balance correction reads."
     ("existing" narrates history.)
  6. 3332-3337: "This ranks splits; it does not certify a dark landing. ... The original gradient-lobe centroid still
     supplies the subpixel location." ("original", "still" narrate a diff.)
  7. 2557-2558: "Record which side rejected initial samples, including when too few inliers remain to shorten the second
     fit pass."
  8. 2732: "Observation domain in pixel-center coordinates, independent of the sampler's address guard." Also 3320: "The
     balance estimator needs one observed pixel on each side; a bracket alone is insufficient."; 2478: "Keep the rare
     illumination fit's sample arrays off the hot refinement stack."; 2598: "Require meaningful weighted support across the
     side and a conditioned tangent spread."
- **Good comments to keep as models.** The lens section's comments: 2960-2963, 3022-3023, 3152-3155 and 3218-3221 (apart
  from the overclaim in Nit 10) are specific and explain why. 3655, "TLS compacts its arrays, so assess curvature from the
  original weighted samples first.", is a useful ordering note.
