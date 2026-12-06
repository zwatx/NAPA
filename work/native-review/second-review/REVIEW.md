# Independent Native C Review of NAPA (`napa_core.c` and Boundaries)

Scope reviewed in full:
- `src/napa_vision/_native/napa_core.c` (lines 1–8491)
- `src/napa_vision/_native/napa_core.h` and `src/napa_vision/_native/families.h`
- `src/napa_vision/_native/families/*.h` (headers, layout macros, and license notices)
- `napa-java/src/main/native/napa_jni.cpp`
- `src/napa_vision/napa_detector.py` (ctypes boundary)

Reproducers built and run under `gcc -O1 -g -fsanitize=address,undefined` (with `float-cast-overflow,float-divide-by-zero` where noted) in `work/native-review/second-review/` (`verify_bugs.c`, `verify_bugs2.c`, `verify_bugs3.c`, `verify_simd.c`). Host is x86-64; ARM64 NEON paths were checked by static instruction-level reasoning only.

---

## Blocking

### 1. `napa_core.c:7557-7562` — Negative `width`, `height`, and `stride` return `0` instead of `-1`

Current text:
```c
    if (det == NULL || img == NULL || (max_out > 0 && out == NULL)) return -1;
    if (stride < width || max_out < 0) return -1;
    if (width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE) return -1;
    if (!params_valid(params)) return -1;
    det->touching_seen = 0;
    if (width < 16 || height < 16) return 0;
```

**Problem:** `detect_pass` never rejects negative `width` or `height` (and therefore negative `stride` when `stride >= width`). Calls with `(width=-10, height=-10, stride=-10)`, `(100, -5, 100)`, or `(-5, 100, 0)` pass every guard and hit `if (width < 16 || height < 16) return 0;`, reporting success across `napa_detect`, `napa_detect_shadows`, `napa_detect_shadows_configured`, and `napa_detect_options`.

**Why a maintainer cares:** `napa_jni.cpp:140-175` delegates dimension validation directly to `napa_detect`. A buggy caller or corrupt `Mat` metadata silently returns an empty detection array instead of an error, masking broken pipelines on a robot.

**Fix:** Reject negative dimensions (and decide explicitly whether `0` is invalid or empty; `napa_gray_from_pixels:8366` rejects `< 1` and `napa_border_bias_cells:8436` rejects `< 2`):
```c
    if (det == NULL || img == NULL || (max_out > 0 && out == NULL)) return -1;
    if (width <= 0 || height <= 0 || stride < width || max_out < 0) return -1;
    if (width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE) return -1;
```
Also document the `width < 16 || height < 16` empty-return threshold in `napa_core.h:73-78`.

**Status:** VERIFIED (`verify_bugs.c` Test 1: `napa_detect`, `napa_detect_shadows`, `napa_detect_shadows_configured`, and `napa_detect_options` all return `0` on `(-10,-10,-10)`, `(100,-5,100)`, and `(-5,100,0)`).

---

### 2. `napa_core.c:3443-3444` (also `napa_core.c:3286-3287`) — Float-to-`int32_t` overflow UB in `fit_sides_impl`, reachable via `napa_border_bias_cells`

Current text (`napa_core.c:3443-3444`):
```c
        double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
        int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
```
And `lens_profiles` (`napa_core.c:3286-3287`):
```c
        const double sx = set->n[i].x * step * 65536.0, sy = set->n[i].y * step * 65536.0;
        set->ix[i] = (int32_t)(sx < 0 ? sx - 0.5 : sx + 0.5), set->iy[i] = (int32_t)(sy < 0 ? sy - 0.5 : sy + 0.5);
```

**Problem:** `ixp`/`iyp` are only used when `inside` is true (`napa_core.c:3480, 3484`), yet the `double` -> `int32_t` cast runs unconditionally before checking `inside`. Public `napa_border_bias_cells` (`napa_core.h:148`, `napa_core.c:8437-8458`) accepts any finite `corners[8]` and passes `reach = 0.75 * cell + 1.0` to `fit_sides`. Corners with large finite coordinates (e.g., `1e8`) make `step * 65536.0 > INT32_MAX`, triggering undefined behavior.

**Why a maintainer cares:** Public C API input meeting every documented precondition triggers UBSan / undefined behavior.

**Fix:** Guard the fixed-point conversion by range before casting and disable the fixed-point fast path when `step` is out of `int32_t` range:
```c
        double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
        int step_fixed_ok = fabs(ixd) < 2e9 && fabs(iyd) < 2e9;
        int32_t ixp = step_fixed_ok ? (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5) : 0;
        int32_t iyp = step_fixed_ok ? (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5) : 0;
```
Then require `step_fixed_ok` in `inside` at line 3477 (and store a per-profile flag or clamp in `lens_profiles:3286-3287`).

**Status:** VERIFIED (`verify_bugs3.c` Repro A under `gcc -fsanitize=address,undefined,float-cast-overflow`: `napa_core.c:3444:103: runtime error: 4.38858e+10 is outside the range of representable values of type 'int'` via public `napa_border_bias_cells`). `lens_profiles:3287` is verified by inspection.

---

### 3. `napa_core.c:4754-4782` (and `napa_core.c:6348-6349, 6392-6393`) — `soft_hamming` silently violates `params->max_hamming` on 4 families and leaks into `napa_detect_shadows`

Current text (`napa_core.c:4754-4757, 4766-4771`):
```c
    int max_hamming = params->max_hamming < L->max_hamming ? params->max_hamming : L->max_hamming;
    int soft = L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;
    int best = 64;
    int bi = nearest_code(det, code, exact ? 0 : (slack ? soft : max_hamming) + slack, &best);
...
    if (!exact && bi < 0 && slack == 0 && soft > max_hamming) {
        bi = nearest_code(det, code, soft, &best);
```

**Problem:** For `tag16h5` (`soft_hamming=2`), `tag25h9` (`3`), `tag36h10` (`3`), and `tagCircle21h7` (`3`), `decode_quad_impl` ignores `params->max_hamming = 0` (or `1`/`2`) and returns detections with `hamming` up to `L->soft_hamming` whenever the wrong bits are the least certain readings. This violates `napa_core.h:24` (`corrected payload bits (0-3), capped by the family`) and contradicts `correct_border_geometry:6411` and `select_curve_geometry:6482` (which reject `hamming > policy->params->max_hamming`). Additionally, in `napa_detect_shadows` on `tag36h10`, `recovery.max_hamming = 0` runs with `exact = 0`: `decode_quad_impl` accepts `hamming > 0` during refinement, and `correct_border_geometry:6349, 6393` (which check `!policy->require_exact` but not `!policy->shadow`) can overwrite a valid `hamming == 0` shadow tag with a `hamming > 0` soft match that `process_level_candidates:7453` then drops.

**Why a maintainer cares:** PhotonVision exposes a Hamming-distance setting so teams can clamp false positives (especially on `tag16h5`, which FRC used in 2023). Having `max_hamming = 0` silently return `hamming = 1` or `2` breaks the UI contract and makes strict exact matching impossible on 4 of 9 families.

**Fix:** Honor `params->max_hamming` as an actual upper bound (or make soft-decision decoding an explicit opt-in and document it in `napa_core.h`), and enforce `exact` whenever `policy->shadow || policy->require_exact`:
```c
    /* In decode_quad_impl: only allow soft_hamming when caller allows bit correction, or cap by params->max_hamming */
    int soft = (params->max_hamming > 0 && L->soft_hamming > max_hamming) ? L->soft_hamming : max_hamming;
    /* Better yet, make params->max_hamming the hard ceiling everywhere: */
    int soft = max_hamming;
```
And in `refine_decoded_candidate` / `correct_border_geometry`, treat `policy->shadow` as requiring `exact = 1` (just like `policy->confidence`).

**Status:** VERIFIED (`verify_bugs2.c` Test 2b: `tag16h5`, `tag25h9`, `tag36h10` all return `n=1, hamming=1` with `params.max_hamming = 0`; `verify_bugs3.c` Repro C confirms `decode_quad_impl` returns `hamming=1` on `tag36h10` with `recovery.max_hamming = 0, exact = 0`).

---

### 4. `napa_core.c:6431` + `napa_core.c:6520` — `polish_decoded_corners` indexes unrotated `c->corner_out[k]` against rotated `q->d.corners`

Current text (`napa_core.c:6430-6433` and `6495-6496, 6517-6520`):
```c
        for (int k = 0; k < 4; k++) {
            c->corner_out[k] = !inside_frame(rview, q->finer[k]) || !inside_frame(rview, ordered[k]);
            c->near_frame |= c->corner_out[k];
        }
```
```c
        for (int k = 0; k < 4; k++) {
            local[k].x = q->d.corners[2 * k], local[k].y = q->d.corners[2 * k + 1];
            mx += 0.25 * local[k].x, my += 0.25 * local[k].y;
        }
...
        for (int k = 0; k < 4; k++) {
            vec2 fitted;
            corner_sides sides;
            if (c->corner_out[k]) continue;
```

**Problem:** `c->corner_out[k]` is computed in `q->finer`'s unrotated (observed) corner order, while `local[k]` is loaded from `q->d.corners`, which `decode_quad_impl:4792-4796` rotated cyclically by `rot`. When a tag is rotated 90°, 180°, or 270°, has one corner outside `inside_frame`, and clears `c->near_frame` via `clear_span >= NAPA_CURVED_TAG_MIN` (`napa_core.c:6441`), `polish_decoded_corners` skips an in-frame corner and runs local/X-corner refitting on the out-of-frame corner.

**Why a maintainer cares:** Silent corner-accuracy corruption on rotated tags near frame borders — directly affecting pose estimation.

**Fix:** Remove `corner_out[4]` from `border_correction` (make it a local in `select_curve_geometry`) and test the actual corner in `polish_decoded_corners`:
```c
        for (int k = 0; k < 4; k++) {
            vec2 fitted;
            corner_sides sides;
            if (!inside_frame(rview, start[k])) continue;
```

**Status:** VERIFIED (`verify_bugs2.c` Test 3b: for a 90°-rotated tag with `finer[0]=(0.5,29.5)` out of frame, `corner_out[0]=1` while `d.corners[0]=(79.5,29.5)` is in frame, and `corner_out[3]=0` while `d.corners[3]=(0.5,29.5)` is out of frame).

---

### 5. `napa_core.c:916, 2416, 3872` — Signed `int` overflow on `stride + 1` when `stride == INT_MAX`

Current text:
- `napa_core.c:916`: `double b = p[stride] + (p[stride + 1] - p[stride]) * fx;`
- `napa_core.c:2416`: `int32_t bot = (q[stride] << 12) + (q[stride + 1] - q[stride]) * fx;`
- `napa_core.c:3872`: `__m128d d23 = _mm_cvtepi32_pd(_mm_setr_epi32(pa[stride + 1] - pa[stride], pb[stride + 1] - pb[stride], 0, 0));`

**Problem:** `stride` is signed `int` and both `napa_core.c` and `napa_detector.py:22` (`_MAX_STRIDE = (1 << 31) - 1`) permit `stride == INT_MAX`. Evaluating `stride + 1` overflows signed `int` (UB) and indexes `p[-2147483648]`. (Note `profile_fixed` SSE2 at line 2395 already avoids `stride + 1` by computing `q + stride` and copying 2 bytes.)

**Why a maintainer cares:** Signed integer overflow UB and instant OOB read at the documented maximum stride boundary.

**Fix:** Compute row pointers with `(size_t)stride` before offsetting by `1`:
```c
/* sample_bilinear (line 914-916): */
const uint8_t *p = img + (size_t)y0 * (size_t)stride + x0;
const uint8_t *p1 = p + (size_t)stride;
double a = p[0] + (p[1] - p[0]) * fx;
double b = p1[0] + (p1[1] - p1[0]) * fx;
```
Apply the same `q + (size_t)stride` / `pa + (size_t)stride` pattern at lines 2416 and 3871–3872.

**Status:** UNVERIFIED at runtime (cannot allocate a 2 GiB buffer under the 1500 MiB memory cap); verified statically by C99 type rules (`int stride = INT_MAX; stride + 1` is UB).

---

### 6. `napa_core.c` (multiple lines quoted below) — Comments read as LLM-generated diff defense and will trip PhotonVision's AI Usage policy

Under PhotonVision's "AI Usage" policy (`guidelines.md:46-61`), contributions whose code or comments look model-written are closed regardless of authorship. `napa_core.c` contains a cluster of unmistakable agent-patch comments that narrate prompt constraints, PR history, and defensive guarantees instead of explaining the code:

- `napa_core.c:5509-5512`:
  ```c
  /* A sparsely sampled small outline can retain three box corners while its
   * fourth rough pick lies along an edge or inside the box. Complete that corner
   * from the same component; never read a tag ID or introduce a second fit.
   * Keep the old seed unless the completed quad has the established winding. */
  ```
  ("never read a tag ID or introduce a second fit" reads directly like an agent repeating its prompt rules.)
- `napa_core.c:3784-3787`:
  ```c
  /* The shared-white model denoises geometry after a tag already decodes.
   * When ordinary final decoding fails, retain recovery from independent light
   * planes. This cold refit uses the same input quad, image, samples and window;
   * it does not rerun proposals or add a frame pass. */
  ```
- `napa_core.c:1809-1810`:
  ```c
  * Labelling runs of each row pair's union follows PR23's row-pair scan,
  * 7735f7a2e41b40584cd48a7f07c0bd947c4993c2 (same project/license), extended to keep corner contacts exact.
  ```
  (PR number, raw commit hash, and `(same project/license)` in a C comment.)
- `napa_core.c:1528`: `/* Point at the owning fields so successful reallocations remain published even if a later one fails. */`
- `napa_core.c:2462-2463`: `/* Outlines and exact early alternatives share the existing deferred allocation. Confidence detections stay quarantined until established wholes are complete. */`
- `napa_core.c:6283`: `/* Geometry passed from the early decode into final fitting. It owns no component or queue pointers. */`
- `napa_core.c:6720`: `return REFINE_CUT_FAILED; /* cut extension failed without changing the component fate */`
- `napa_core.c:7185-7186`: `/* Mark rejected before refinement: each failure continue keeps that state. No pointer into the deferred buffer survives an append/reallocation. */`
- `napa_core.c:7301-7302`: `/* Extended wholes retain rough rejection so their additional fitting does not change split-piece eligibility. */`
- `napa_core.c:7319-7321`: `/* Ordinary rough corners are dark samples. A completed small corner is a geometric hypothesis from the same component bounds, not a new dark sample. Retain the established mostly-outward fit window and final payload validation. */`
- `napa_core.c:7458` & `7495`: `/* No established fates, coverage, outputs or restart changes. */` and `/* No ordinary coverage, output count or restart decision changes. */`
- `napa_core.c:7536-7537`: `/* Confidence successes must not suppress ordinary proposals through coverage checks. Append them after wholes/shapes and before optional pieces, preserving their prefix. */`

**Why a maintainer cares:** PhotonVision enforces this as an outright PR-closing policy ("I'm tired of my brain fogging over trying to read slop").

**Fix:** Delete diff-defense, prompt-echo, and PR-history comments across the file; rewrite only the ones documenting genuine invariants in plain, terse "how it works now" prose (e.g., `/* Keep the completed corner only if the quad stays convex and clockwise. */`).

**Status:** VERIFIED (quoted verbatim from `napa_core.c`).

---

### 7. `napa_core.h:1-3`, `napa_core.c:1-3` vs `napa_jni.cpp:1-16` — License mismatch (`GPL-3.0-only` vs `GPL-3.0-or-later`) and custom attribution line

Current text (`napa_core.h:1-3` & `napa_core.c:1-3`):
```c
/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
```
vs `napa_jni.cpp:4-7`:
```cpp
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
```

**Problem:** `napa_core.{c,h}` are `GPL-3.0-only` (with an extra line "must keep this notice and credit Zachary Wilson"), whereas `napa_jni.cpp` (and PhotonVision) are `GPL-3.0-or-later`. While GPL-3.0-or-later can link with GPL-3.0-only under GPLv3, PhotonVision maintainers block merges until license compatibility and extra attribution clauses (GPLv3 §7(b) vs additional restrictions under §7) are explicitly resolved.

**Why a maintainer cares:** Licensing and provenance are a hard merge gate in PhotonVision.

**Fix:** Align `napa_core.{c,h}` and `napa_jni.cpp` on the intended license (ideally `GPL-3.0-or-later` if targeting PhotonVision, or explicitly confirm `GPL-3.0-only` is acceptable) and ensure the attribution notice is clearly scoped to GPLv3 §7(b).

**Status:** VERIFIED (read verbatim from all three files).

---

## Should-fix

### 1. `napa_core.c:4415-4433` — `grow_quad` divides by zero (`len == 0` or `cross == 0`), emitting `NaN` corners

Current text:
```c
        double ex = b.x - a.x, ey = b.y - a.y, len = hypot(ex, ey);
        ex /= len, ey /= len;
...
        double cross = dx[p] * dy[k] - dy[p] * dx[k];
        double t = ((px[k] - px[p]) * dy[k] - (py[k] - py[p]) * dx[k]) / cross;
```

**Problem:** `grow_quad` is called on rough quads (`quiet_zone_passes:6171`) and refined quads (`correct_border_geometry:6391`, `select_curve_geometry:6461, 6479`). A triangular dark blob with duplicate vertices in `rough_pick`, or two collinear sides, gives `len == 0` or `cross == 0`, producing `NaN` corners (and triggering `-fsanitize=float-divide-by-zero`).

**Why a maintainer cares:** Silent `NaN` propagation into `square_to_quad` / `decode_quad_impl` (and into `blocked_capture`; see Should-fix #3).

**Fix:** Guard `if (!(len > 1e-12))` and `if (!(fabs(cross) > 1e-6))`, returning `0` (or copying `q` to `out` unchanged).

**Status:** VERIFIED (`verify_bugs.c` Test 5: duplicate vertex -> `(-nan, nan)`, collinear sides -> `(-nan, -nan)`).

---

### 2. `napa_core.c:4085-4086, 4123` — `border_bias` divides by zero on a zero-length side and lets `NaN` pass the outlier filter

Current text:
```c
        double side_len = hypot(nx, ny);
        nx /= side_len; ny /= side_len;
...
        if (fabs(cell_d[i] - middle) > reach) continue;
```

**Problem:** Reachable from public `napa_border_bias_cells` if two adjacent input corners coincide: `side_len == 0` puts `NaN` into `cell_d[]`, and `fabs(NaN - middle) > reach` evaluates false so the `NaN` is added into `sum`, poisoning `*delta` to `NaN` even when the other three sides are valid.

**Why a maintainer cares:** Degenerate public-API input produces `NaN` arithmetic instead of skipping the degenerate side.

**Fix:**
```c
        if (!(side_len > 0)) continue;
```
and at line 4123:
```c
        if (!(fabs(cell_d[i] - middle) <= reach)) continue;
```

**Status:** VERIFIED (`verify_bugs.c` Test 4a: degenerate zero-length side returns status `1` via `NaN` poisoning).

---

### 3. `napa_core.c:4634-4661` + `napa_core.c:8058-8065` — `blocked_capture` does not validate finite quads before `compare_soft_rounded` calls `lrintf()`

Current text (`napa_core.c:4657`, `8061`):
```c
    for (int k = 0; k < 4; k++) e->quad[2 * k] = (float)q[k].x, e->quad[2 * k + 1] = (float)q[k].y;
...
    const long l = lrintf(x->quad[k]), m = lrintf(y->quad[k]);
```

**Problem:** Unlike `soft_capture:4602` (which requires `side` in `[8.172, 18.933]`, rejecting `NaN`/`inf`), `blocked_capture` does not check `isfinite(q[k].x)` or bounds. If a degenerate `grow_quad` call feeds `NaN`/`inf` into `decode_quad_impl` while `soft_capturing` is on, `lrintf` in `qsort`'s comparator produces an unspecified `long` value (`FE_INVALID`).

**Why a maintainer cares:** Violating `qsort`'s strict weak ordering or calling `lrintf` on `NaN`/huge floats is UB.

**Fix:** Add a finite/bounded check at the start of `blocked_capture`:
```c
    for (int k = 0; k < 4; k++)
        if (!isfinite(q[k].x) || !isfinite(q[k].y) || fabs(q[k].x) > 1e6 || fabs(q[k].y) > 1e6) return;
```

**Status:** UNVERIFIED end-to-end via `napa_detect_options`; verified by code inspection.

---

### 4. `napa_core.c:8266` — `blocked_pass` truncates refined `double` corners through `float probe.quad`

Current text:
```c
        det->grid_probe = &probe;
        decode_quad_impl(det, view, refined, params, 0, &unused, NULL, NULL, 0, NULL);
        det->grid_probe = NULL;
        if (!probe.order) continue;
        for (int k = 0; k < 4; k++) refined[k].x = probe.quad[2 * k], refined[k].y = probe.quad[2 * k + 1];
```

**Problem:** `refined` was already made positively wound at line 8256, so `decode_quad_impl` never swaps its corners. Copying `float probe.quad` back into `double refined[4]` only discards double precision on the reported corners.

**Why a maintainer cares:** Pointless precision loss on output corners.

**Fix:** Delete line 8266.

**Status:** VERIFIED by code inspection.

---

### 5. `napa_core.c:7160, 7169` — `FINE_WHOLE_OUTLINE` deferred entries run twice when neck-splitting restarts on the terminal level

Current text:
```c
        if (confidence && det->fine_wholes[pending_index].kind != FINE_WHOLE_CONFIDENCE_PENDING) continue;
...
        if (!delayed && redo && (!piece || (k >= fine && det->pieces[k].work.candidate.fate != CANDIDATE_WAITING_FOR_NECKS))) continue;
```

**Problem:** On a restart (`goto start;` at line 7623) that reaches the terminal level (`level->last && level->redo`), `FINE_WHOLE_CONFIDENCE_*` entries are skipped by line 7160 and ordinary candidates by line 7169, but `FINE_WHOLE_OUTLINE` entries (`delayed && !confidence`) are not skipped and get refit/redecoded a second time.

**Why a maintainer cares:** Wasted per-frame CPU on the restart path and duplicate captures into `soft_candidates` when `NAPA_OPTION_SOFT_DECODE` is active.

**Fix:** Add `if (delayed && !confidence && redo) continue;` right after line 7160.

**Status:** VERIFIED by code inspection.

---

### 6. `napa_core.c:6621-6626` — `det->linear_frame` allocates a full `width * height` buffer (up to 900 MB) and retains stale pixels between frames

Current text:
```c
        if (det->linear_capacity < (size_t)width * height) {
            free(det->linear_frame);
            det->linear_frame = (uint8_t *)calloc((size_t)width * height, 1);
            det->linear_capacity = det->linear_frame != NULL ? (size_t)width * height : 0;
            if (det->linear_frame == NULL) return REFINE_NO_MEMORY;
        }
```

**Problem:** To avoid offsetting coordinates by `(ix0, iy0)`, `napa_set_camera_gamma` allocates and keeps an entire `width * height` frame buffer per detector even though only a tiny rectangle around each decoded tag is populated. Outside that rectangle, the buffer retains stale linearized pixels from previous frames or previous tags if any refinement pass drifts past `margin`.

**Why a maintainer cares:** Multi-camera coprocessors (Pi 5 / Orange Pi) pay megabytes of permanent RAM per detector instance for a patch-only operation, and `NAPA_MAX_SIDE` (30000×30000) would attempt a 900 MB `calloc`.

**Fix:** Linearize into a compact reusable patch buffer sized to `(ix1 - ix0 + 1) * (iy1 - iy0 + 1)` and shift the quad by `(-ix0, -iy0)` for the linear refinement pass, then shift back.

**Status:** VERIFIED by code inspection.

---

### 7. `napa_core.c:5595-5609` — Stale `0.25` step in `tone_side_visible`'s corner bounds check plus redundant inner-loop check

Current text:
```c
    const double dp = c / 8 > 0.25 ? c / 8 : 0.25;
    const int offsets = (int)floor(2 * 1.3 * c / dp + 1e-6) + 1, full_rows = (int)floor(0.6 * length / 4.5 + 1e-6) + 1;
...
    const double far_offset = -1.3 * c + 0.25 * floor(2 * 1.3 * c / 0.25 + 1e-6), far_row = 0.2 * length + 4.5 * (full_rows - 1);
    for (int corner = 0; corner < 4; corner++) {
        const double o = corner & 1 ? far_offset : -1.3 * c, d = corner & 2 ? far_row : 0.2 * length, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
        if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
    }
    ...
        for (int j = 0; j < offsets; j++) {
            const double o = -1.3 * c + dp * j, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
            if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
            profile[j] += sample_bilinear(view, x, y);
        }
```

**Problem:** Line 5596 hardcodes `0.25` instead of `dp` (stale from before `dp = max(c/8, 0.25)`), so for tags with `c > 2`, `far_offset` checks a different rectangle edge than the loop samples, and line 5607 then repeats the exact same bounds test on every single sample.

**Why a maintainer cares:** Dead/stale pre-check masking real sample bounds and adding per-sample branches.

**Fix:** Set `const double far_offset = -1.3 * c + dp * (offsets - 1);` and remove the duplicate `if` on line 5607 (the sampled band is an affine rectangle, so checking its four corners suffices).

**Status:** VERIFIED by code inspection.

---

### 8. `napa_core.c:8095-8097` + `napa_core.c:8137-8139` — `soft_pass` deduplicates before sorting by lead, making the second `clash` loop dead

Current text (`napa_core.c:8095-8097`, `8133-8139`):
```c
        int known = 0;
        for (size_t j = 0; j < count && !known; j++) known = quad_overlap(q, accepted[j].q) >= 0.5;
        if (known) continue;
...
    qsort(accepted, count, sizeof *accepted, compare_soft_lead);
    for (size_t index = 0; index < count && n < max_out; index++) {
        ...
        int clash = 0;
        for (size_t j = 0; j < index && !clash; j++) clash = quad_overlap(a->q, accepted[j].q) >= 0.5;
        if (clash) continue;
```

**Problem:** Loop 1 already rejects every quad with `quad_overlap >= 0.5` against earlier entries in coordinate order (`compare_soft_rounded`). Since `quad_overlap` is symmetric, `clash` in loop 2 can never be true. Worse, deduplicating before sorting by `lead` lets a lower-lead candidate suppress a higher-lead candidate on the same tag.

**Why a maintainer cares:** Dead defensive code plus suboptimal NMS ordering.

**Fix:** Delete lines 8095–8097 and lines 8137–8139; loop 2 already calls `overlaps_found(out, n, q)` at line 8148 in descending `lead` order, which suppresses only against actually-accepted detections.

**Status:** VERIFIED by code inspection.

---

### 9. `napa_core.c:3743-3752` — `fit_sides_impl` dereferences `curved` and `est_ok` when only `est_lens != NULL` was checked

Current text:
```c
    if (est_lens != NULL && use_lens) *est_ok = 0; /* the lens is already known */
    else if (est_lens != NULL) {
        int near_frame = 0, corner_clear[4], side_clear[4];
        for (int k = 0; k < 4; k++) {
            corner_clear[k] = inside_frame(im, out[k]) && inside_frame(im, curved[k]);
```

**Problem:** `fit_sides_impl` takes 18 parameters and assumes `est_lens != NULL` implies both `est_ok != NULL` and `curved != NULL`. Safe today only because the one caller passes all three.

**Why a maintainer cares:** Fragile 18-parameter internal contract that invites NULL dereferences during future edits.

**Fix:** Pack the optional final-pass outputs (`alternate`, `curved`, `est_lens`, `est_ok`, `width_ratio`) into a single `fit_extras *` struct pointer, or assert/check `curved != NULL && est_ok != NULL`.

**Status:** VERIFIED by code inspection.

---

### 10. `napa_jni.cpp:173-189` — Collapses `-1` and `-2` into `nullptr`, and omits `static_assert` on `kValuesPerDetection`

Current text:
```cpp
  if (count < 0) {
    return nullptr;
  }
...
    double values[kValuesPerDetection] = {
        static_cast<double>(detection.id),
        static_cast<double>(detection.hamming), detection.decision_margin};
    std::copy(detection.corners, detection.corners + 8, values + 3);
```

**Problem:** `napa_jni.cpp` checks lens constants with `static_assert` (lines 34–37), but never checks `static_assert(kValuesPerDetection == 11);` before copying 8 doubles to `values + 3`. Also, collapsing `-1` (invalid params) and `-2` (OOM) into `nullptr` makes parameter bugs indistinguishable from allocation failures on the Java side.

**Why a maintainer cares:** A Java-side constant change silently overflows a stack buffer in JNI; OOM vs bad-arg confusion slows field debugging.

**Fix:** Add `static_assert(kValuesPerDetection == 11);` right after line 33, and throw `OutOfMemoryError` on `count == -2` (or return distinct sentinel / log once).

**Status:** VERIFIED by code inspection of `napa-java/src/main/native/napa_jni.cpp`.

---

### 11. `napa_detector.py:413, 430, 434, 440` — Four native return codes ignored in `NapaDetector.__init__`

Current text:
```python
        library.napa_family_info(family.encode(), ctypes.byref(layout))
...
                library.napa_set_camera_gamma(self._handle, float(camera_gamma))
...
                library.napa_set_tag_shape(self._handle, _TAG_SHAPES[tag_shape])
...
                library.napa_set_regrow_small_tags(self._handle, 1)
```

**Problem:** `napa_set_lens` (line 444) and `napa_set_threads` (line 449) check `!= 0` and raise, while these four ignore the returned status completely. Any mismatch between Python validation and an older/different `.so` fails silently.

**Why a maintainer cares:** Silent fallback / ignored error codes violate PhotonVision's "fail loudly, never report success and fail later" rule.

**Fix:** Check `!= 0` on all four calls and raise `RuntimeError` or `ValueError`.

**Status:** VERIFIED by code inspection of `napa_detector.py:413-450`.

---

### 12. `napa_core.c` (8,491 lines) & `napa_core.h` (17 functions) — Overlong monolith, duplicated geometry loops, and experimental `tag36h11`-only subsystems in core

**Problem:**
- Two functions approach 400 lines (`process_level_candidates` L7114–7508: 395 lines; `fit_sides_impl` L3361–3754: 394 lines), and `struct napa_detector` has ~68 fields mixing core detection, thread pools, lens memoization, tone/blur alignment, soft decoding, and blocked-tag recovery.
- Duplicated blocks across the file:
  - Winding normalization `if (signed_area(q) < 0) { swap 1, 3; }` appears 10 times (`napa_core.c:4672, 6381, 6402, 6429, 6460, 6471, 6684, 7970, 8256, 8443`).
  - 4-line intersection loop (`cross = dx[p]*dy[k] - dy[p]*dx[k]`) appears 7 times (`napa_core.c:2717, 2876, 3688, 3707, 4426, 4923, 5853`).
  - 3×3 Gauss-Jordan elimination is written 3 separate times (`fit_curve_side` L2610–2627, `solve_3x3` L2743–2757, `light_plane` L4505–4517).
- `napa_jni.cpp` (PhotonVision) uses only 6 of 17 public functions (`napa_create_family`, `napa_family_info`, `napa_destroy`, `napa_set_threads`, `napa_set_lens`, `napa_detect`). The remaining ~1,100 lines of experimental `tag36h11`-only soft/blocked/tone/align/gamma code sit inside the same TU and public header.
- `napa_core.c:8491` defines `NAPA_API void *PyInit__napa_core(void) { return 0; }` inside the core C library instead of the Python extension build shim.

**Why a maintainer cares:** Volunteer maintainers (including students) have to read, debug, and own what gets merged. An 8,500-line single-file C core with 10+ interleaved experimental features is a maintenance cliff.

**Fix:** See the concrete split/delete plan in **Overall** below.

**Status:** VERIFIED by inspection and function-length audit.

---

## Nit

1. **`napa_core.c:3431-3432` vs `3447-3448` (`fit_sides_impl`)** — `side_width_sum`/`side_width_n` and `kept_width_sum`/`kept_width_n` are identical backups of the same two variables. Delete one pair. *(VERIFIED by inspection)*
2. **`napa_core.c:5783` (`tone_measure_tag`)** — Calls `tone_across(..., step=1, across)` computing all 30 columns when the loop at line 5787 only calls `tone_fit(..., step=3)` (every 3rd column). Pass `step = 3`. *(VERIFIED by inspection)*
3. **`napa_core.c:6810-6831` (`sample_threshold_level`)** — If `contrast_floors` fails with `-1` (OOM), `lazy_rows` still runs `gather_rest` across the thread pool before line 6831 checks `if (sampling->contrast < 0) return -2;`. Check `< 0` immediately after line 6810. *(VERIFIED by inspection)*
4. **`napa_core.c:8067-8070` (`compare_soft_lead`)** — Lacks a tie-breaker on `order` (unlike `compare_soft_rounded:8064`), making equal-lead ordering libc-dependent. Add `order` tie-break. *(VERIFIED by inspection)*
5. **`napa_core.c:1654` (`tile_row_minmax` NEON comment)** — Says "three pairwise min/max steps" when it is two reduction stages (three `vpminq_u8` instructions). *(VERIFIED by inspection)*
6. **`napa_core.c:1296, 1348` (`box_rake`)** — `x_hi = (w - kernel + half) / s + 1` relies on `w >= kernel - half` (true for `pw >= 8` today, but if `w = 1, s = 2, kernel = 2, half = 0`, C truncating division gives `(-1)/2 + 1 = 1`, reading OOB). Guard `int x_hi = w >= kernel - half ? (w - kernel + half) / s + 1 : 0;`. *(VERIFIED by inspection)*
7. **`napa_core.c:990, 1013-1026, 1043, 5641-5648`** — Six-digit fitted magic constants (`0.94719`, `0.900182`, `0.626128`, `0.606306`, `0.058770`, `0.0406`, and the 15 polynomial terms in `tone_side_shift`/`tone_straight_shift`) have no cited calibration script, dataset, or valid domain. Document where they came from or move them out of core. *(VERIFIED by inspection)*
8. **`napa_core.c:169-172` (`pool_create`)** — `pthread_mutex_init` and `pthread_cond_init` return codes are unchecked; handle failure cleanly before spawning threads. *(VERIFIED by inspection)*
9. **`napa_core.c:4790-4810` (`decode_quad_impl`)** — Does not zero the 4 struct-padding bytes between `float decision_margin` and `double corners[8]` in `napa_detection`. `memset(out, 0, sizeof *out)` makes `memcmp` deterministic too. *(VERIFIED in `verify_bugs2.c` Test 6)*
10. **`napa_core.c:3118-3120` (`lens_frame_build`)** — Always orthogonalizes `(1, 0, 0)` against `z` and gives up when `|z[0]| > 0.995` (>84° off-axis horizontally in >168° fisheye). Falling back to `(0, 1, 0)` avoids a blind spot near the left/right image borders. *(VERIFIED by inspection)*
11. **`napa_core.c:8491`** — Move `NAPA_API void *PyInit__napa_core(void) { return 0; }` out of `napa_core.c` into a tiny Python-only wrapper file compiled by `setup.py`. *(VERIFIED by inspection)*
12. **`napa_core.c:2392, 2411` (`profile_fixed`)** — `fxp += ixp` runs one extra signed `int32_t` addition after the last sample `j = K - 1`. Safe for all reachable `detect_pass` steps (max `1.966e9 + 1.18e8 < INT32_MAX`), but stepping `uint32_t` or skipping the post-increment removes the edge near `NAPA_MAX_SIDE`. *(VERIFIED by inspection)*
13. **Single-use pass-through wrappers (`napa_core.c`)** — Thin 1–3 line wrappers called once (`fit_initial_side_observed`, `label_contacts_for`, `suppresses_pieces`, `box_is_sparse`, `dense_whole_needs_deferral`, `lens_project`) add jump targets without reuse. Inline the trivial ones. *(VERIFIED by inspection)*

---

## Fine as is

- **Thread pool (`napa_core.c:101-206`):** Clean mutex/condvar generation protocol, safe partial-init teardown, and `napa_mutex_trylock(&pool->owner)` protects `napa_gray_from_pixels` against concurrent callers without deadlocking. Leave alone.
- **Banded labelling and multi-thread determinism (`napa_core.c:2034-2375, 6242-6272`):** Union-by-smaller-root preserves exact raster component numbering across bands; `memo_candidates` stays read-only on shared state and skips when `view.lens != NULL` (protecting `lens_memo`). Verified exact field-for-field match across 1, 2, 4, and 8 threads (`verify_bugs2.c`).
- **SIMD paths:**
  - x86 SSE2 / SSSE3 / POPCNT (`gather2`, `gather3_ssse3`, `block_sums`, `dark_bits`, `expand4`, `tile_row_minmax`, `profile_fixed`, `sample_points_impl`, `pair_diffs`) verified bit-exact against `-DNAPA_NO_SIMD` across odd lengths, short tile bands, all-255 pixels, and `NaN`/`±inf`/`-0.0` (`verify_simd.c`: identical FNV-1a hash `b57e122c55e34082`).
  - ARM64 NEON (`gather2`, `gather_row`, `block_sums`, `dark_bits`, `expand4`, `tile_row_minmax`, `pair_diffs`, `gray_rows`) checked instruction-by-instruction: lane ordering, `vrshrn_n_u32(..., 15)` OpenCV BGR2GRAY rounding, and `vector_end = w - 1` tail guards match scalar. *(UNVERIFIED on ARM64 hardware; x86-64 host.)*
- **Lens projection & inversion (`napa_core.c:2964-3079`):** OpenCV Brown-Conrady (4/5/8/12/14 coeffs, `tau=0`, skew ignored) and Kannala-Brandt fisheye (4 coeffs + `fx * alpha` skew) formulas and analytic Jacobians match OpenCV; round-trip error `< 1e-13` px (`verify_bugs.c` Test 7).
- **Homography, rotation, and OpenCV corner order (`napa_core.c:493-497, 606-613, 3808-3828, 4790-4796`):** Heckbert unit-square homography, clockwise (y-down) winding, and 180°-rotated codewords match OpenCV's AprilTag convention.
- **Multi-index Hamming hashing (`napa_core.c:509-564`):** Pigeonhole guarantees for `index3` (4 blocks) and `index5` (6 blocks or 3 multi-probe blocks) are exact.
- **Detector memory ownership (`napa_core.c:767-890`):** Every allocated pointer on `struct napa_detector` is freed in `napa_destroy`, and multi-buffer `realloc` helpers (`scratch_reserve`, `ensure_buffers`, `band_reserve`) only advance capacity after every allocation succeeds.
- **`families.h` and `families/*.h`:** Clean generated layout, pinned upstream commit `b7c0ebe9aa20f82ec7a828579004f9e706bfecd9`, and upstream University of Michigan BSD-2-Clause license preserved in all 9 files.
- **Python ctypes ABI structs and signatures (`napa_detector.py:70-217`):** `_Params`, `_Detection`, `_FamilyLayout`, and all 20 bound function signatures match `napa_core.h`; `napa_params_size()` catches ABI drift; `_native_gray` stride validation matches `napa_gray_from_pixels:8368`.

---

## Overall

**What to delete or quarantine first:**
1. **Separate experimental `tag36h11`-only features from the core PhotonVision API.** `napa_detect_shadows*`, `napa_detect_soft`, `napa_detect_options`, `napa_set_camera_gamma`, `napa_set_tag_shape`, `napa_set_regrow_small_tags`, and `napa_border_bias_cells` account for 11 of 17 public functions and ~1,500 lines of `napa_core.c` (plus 6-digit magic numbers and a full-frame `linear_frame` allocation) while `napa_jni.cpp` uses none of them. Move them to `napa_experimental.h` / `napa_experimental.c` (or drop unshipped experiments like `align_corners`, whose own Python docstring admits it "has no check on a real camera").
2. **Move `PyInit__napa_core` (`napa_core.c:8491`)** out of the C core into the Python build shim.
3. **Deduplicate geometry primitives** (`ensure_clockwise`, `intersect_quad_lines`, and reuse `solve_3x3` in `fit_curve_side` and `light_plane`).

**What to split first:**
Split the 8,491-line `napa_core.c` into 5–6 readable internal translation units (with a private `napa_internal.h`):
1. `napa_pool.c` (worker pool, ~150 lines)
2. `napa_family.c` (family tables, rotation, multi-index hashing, ~250 lines)
3. `napa_label.c` (rake, SIMD thresholding, row-pair & banded labelling, split pieces, ~1,800 lines)
4. `napa_lens.c` (Brown-Conrady / fisheye math, tangent plane, memoization, ~350 lines)
5. `napa_fit.c` (side fitting, curve/lens quad fitting, border/payload bias, cut-side extension, ~2,000 lines)
6. `napa_detect.c` (candidate loop, refinement orchestration, public entry points, gray conversion, ~1,500 lines)

**What to rename first:**
- `napa_core.c` has `level->s` / `s` / `stride` overloaded between image row stride (bytes) and sampling step (pixels) (e.g. `fine_whole.stride` at line 2475 is actually the sampling step `s`, not row stride!). Rename sampling step to `step` or `sample_step` consistently.
- `fit_sides_impl` (18 parameters, 394 lines) and `process_level_candidates` (395 lines) need clear sub-phase names and a small parameter struct instead of 18 positional arguments.

**What reads most LLM-written:**
The patch-defense comments in `napa_core.c` — especially lines `5509-5512` ("never read a tag ID or introduce a second fit"), `3784-3787` ("it does not rerun proposals or add a frame pass"), `1809-1810` ("PR23's row-pair scan, 7735f7a2... (same project/license)"), `1528`, `2462-2463`, `6283`, `7185-7186`, `7301-7302`, `7319-7321`, `7458`, `7495`, and `7536-7537`. They read like an agent justifying incremental patches to an automated diff reviewer, and they will get a PhotonVision PR closed immediately under the AI Usage policy. Do a full comment-deletion pass before submitting anything upstream.
