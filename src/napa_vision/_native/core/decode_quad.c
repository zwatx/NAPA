/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * sampling and decoding a fitted quad (decode_sampled_quad), and cut-side extension. */

/* A clipped quiet ring contains replicated pixels. Use visible ink and paper medians
 * and measure high-frequency noise locally: the mixed second-difference kernel
 * cancels a linear ramp and has L2 norm six. Subtract its amplified median magnitude
 * before applying the normal minimum contrast. */
static NAPA_NOINLINE double visible_rim_contrast(const image_view *im, const double H[9], const double border[28],
                                                 const double ring[36], double amplification) {
    double ink[28], paper[36], noise[64], scratch[64];
    int ni = 0, nw = 0, nn = 0;
    for (int i = 0; i < 64; i++) {
        vec2 pt = project(H, grid8_border_u[i], grid8_border_v[i]);
        if (!inside_frame(im, pt)) continue;
        if (i < 28)
            ink[ni++] = border[i];
        else
            paper[nw++] = ring[i - 28];
        int x = (int)(pt.x + .5), y = (int)(pt.y + .5);
        ptrdiff_t s = im->stride;
        const uint8_t *row = im->p + (size_t)y * s + x;
        noise[nn++] = fabs((double)(4 * row[0] - 2 * (row[-1] + row[1] + row[s] + row[-s]) + row[s + 1] +
                                    row[s - 1] + row[1 - s] + row[-s - 1])) /
                      6;
    }
    if (ni < 3 || nw < 3) return 0;
    return select_kth(paper, nw, nw / 2, scratch) - select_kth(ink, ni, ni / 2, scratch) -
           amplification * select_kth(noise, nn, nn / 2, scratch);
}

/* Two adjacent light cells on any side interrupt the rough black outline. An
 * isolated light sample can be a corner or a local reflection. */
static int border_has_gap(const family_layout *L, const double *grid, double threshold) {
    const int width = L->width, stride = L->grid;
    const int starts[4] = {0, (width - 1) * stride, 0, width - 1};
    const int steps[4] = {1, 1, stride, stride};
    grid += L->outer * (stride + 1);
    for (int side = 0; side < 4; side++) {
        const double *p = grid + starts[side];
        int light = p[0] >= threshold;
        for (int i = 1; i < width; i++) {
            int next = p[i * steps[side]] >= threshold;
            if (light && next) return 1;
            light = next;
        }
    }
    return 0;
}

static NAPA_NOINLINE void sample_inner_cells(const image_view *im, const double H[9], int W, int G, int o,
                                             const double *center, double *grid) {
    double u[256], v[256], val[256];
    int at[256], n = 0;
    for (int r = 1 - o; r < W - 1 + o; r++) {
        for (int c = 1 - o; c < W - 1 + o; c++) {
            if (o > 0 && r >= 0 && r < W && c >= 0 && c < W && (r == 0 || r == W - 1 || c == 0 || c == W - 1))
                continue; /* a border cell, already read */
            u[n] = center[c], v[n] = center[r], at[n++] = (r + o) * G + c + o;
        }
    }
    if (n <= 0) return; /* unreachable for valid families; proves u/v are initialized */
    sample_points(im, H, u, v, n, val);
    for (int k = 0; k < n; k++) grid[at[k]] = val[k];
}

/* How many bit corrections a read may claim. */
typedef enum {
    SAMPLE_CALLER_LIMIT,       /* the caller's max_hamming; a rough read searches the family's soft range */
    SAMPLE_PROVISIONAL_REPAIR, /* up to the family's recommended distance, as a provisional word for a border
                                * repair: the caller applies its own limit afterwards */
    SAMPLE_INTERNAL_ROUGH,     /* a rough read for an internally exact-only caller: a large quad searches up to
                                * the family's recommended distance */
    SAMPLE_CENTRED             /* centre-of-mass sides: no integrated compact cells, and more than one
                                * correction needs independent support */
} sampled_allowance;

/* What the preliminary read says about the final samples. On a weak preliminary match, the final samples must
 * establish their own contrast. */
typedef enum {
    SAMPLE_NORMAL,            /* no preliminary read */
    SAMPLE_EXACT_SEED,        /* the preliminary word matched exactly */
    SAMPLE_SUPPORTED_SEED,    /* its corrections are within the caller's limit and on the least certain cells */
    SAMPLE_PROVISIONAL_SEED,  /* the same, past the caller's limit: its measured bits label the final samples */
    SAMPLE_WEAK,              /* past the caller's limit, without that support */
    SAMPLE_WEAK_RESOLVED      /* a weak split piece whose first fit resolved individual cells: it keeps that
                               * sampling grid across subpixel refinements of its side length */
} sample_support;

static uint64_t sampled_word(const family_layout *L, const double *grid, double threshold) {
    uint64_t word = 0;
    for (int k = 0; k < L->nbits; k++) word = (word << 1) | (grid[L->cell[k]] > threshold ? 1u : 0u);
    return word;
}

/* Five-point sharpening: each cell plus gain times (four times itself less its four neighbours). A neighbour off
 * the grid counts as the cell itself. */
static NAPA_FORCE_INLINE void sharpen_cells(const double *src, double *dst, int G, double gain) {
    for (int r = 0; r < G; r++) {
        for (int c = 0; c < G; c++) {
            double v = src[r * G + c], lap = 4 * v;
            lap -= r > 0 ? src[(r - 1) * G + c] : v;
            lap -= r < G - 1 ? src[(r + 1) * G + c] : v;
            lap -= c > 0 ? src[r * G + c - 1] : v;
            lap -= c < G - 1 ? src[r * G + c + 1] : v;
            dst[r * G + c] = v + gain * lap;
        }
    }
}

/* sharpen_cells for one cell of an 8-cell grid away from its edge. */
static NAPA_FORCE_INLINE double sharpened_cell(const double *g, int i, double gain) {
    double lap = 4 * g[i];
    lap -= g[i - 8];
    lap -= g[i + 8];
    lap -= g[i - 1];
    lap -= g[i + 1];
    return g[i] + gain * lap;
}

/* A provisional seed retains its measured bits. Trust independent fitted
 * samples if they preserve reliable cells and resolve enough preliminary
 * errors to satisfy the caller's budget. */
static NAPA_NOINLINE int supports_refined_samples(const image_view *im, const double H[9], const family_layout *L,
                                                  const double *center, double grid[64], int calibrated,
                                                  double threshold, double gain, uint64_t provisional,
                                                  const edge_levels *early, int budget) {
    double linear[64];
    const double *src = grid;
    if (!calibrated) {
        memcpy(linear, grid, sizeof linear);
        for (int r = 1; r < 7; r++)
            for (int c = 1; c < 7; c++)
                linear[8 * r + c] = sample_bilinear(im, project(H, center[c], center[r]).x,
                                                    project(H, center[c], center[r]).y);
        src = linear;
    }
    uint64_t sharpened = 0;
    for (int k = 0; k < 36; k++) sharpened = (sharpened << 1) | (sharpened_cell(src, L->cell[k], gain) > threshold);
    const uint64_t errors = early->provisional_errors, changed = sharpened ^ provisional;
    const uint64_t remaining = errors ^ changed;
    const int distance = napa_popcount64(remaining);
    int ok = (!(changed & ~(errors | early->uncertain_cells)) &&
              distance <= budget && (distance < 3 || errors_connected(L, remaining))) ||
             (sampled_word(L, src, threshold) ^ provisional) == errors;
    if (ok && !calibrated) memcpy(grid, linear, sizeof linear);
    return ok;
}

/* Whether the corrected cells are among the least certain samples. A
 * read with a misplaced grid tends to disagree even on cells whose values
 * lie far from the threshold. Compare ranks so the test follows contrast. */
static int corrections_uncertain(const family_layout *L, const double *grid, double threshold,
                                 uint64_t wrong, int denominator) {
    double strongest_error = 0.0;
    for (int k = 0; k < L->nbits; k++) {
        if (wrong >> (L->nbits - 1 - k) & 1)
            strongest_error = fmax(strongest_error, fabs(grid[L->cell[k]] - threshold));
    }
    int agreeing = 0, clearer = 0;
    for (int k = 0; k < L->nbits; k++) {
        if (wrong >> (L->nbits - 1 - k) & 1) continue;
        agreeing++;
        clearer += fabs(grid[L->cell[k]] - threshold) > strongest_error;
    }
    return clearer * denominator >= agreeing * (denominator - 1);
}

/* Record what a preliminary (slack) read measured in levels, for the later decode of the same quad.
 * `whole_border` is whether every border cell read dark. */
static void record_preliminary_read(edge_levels *levels, const family_layout *L, const napa_params *params,
                                    const double *grid, const double *unsharpened, double thr, double black,
                                    double white, uint64_t code, int bi, int best, int max_hamming, int raster,
                                    int whole_border, float decision_margin) {
    if (best > 0 && L->nbits == 36 && compact_search(params)) {
        if (best > max_hamming) levels->provisional_errors = code ^ L->codes[bi];
        for (int k = 0; k < 36; k++) {
            int j = L->cell[k];
            double v = grid[j] - thr;
            double before = unsharpened[j] - .5 * (black + white);
            if (v * before < 0 || fabs(v) < .5 * decision_margin)
                levels->uncertain_cells |= UINT64_C(1) << (35 - k);
        }
    }
    levels->supported_word = best == 0 ||
        (L->nbits == 36 && best <= L->recommended_hamming &&
         corrections_uncertain(L, grid, thr, code ^ L->codes[bi], 2));
    if (L->nbits == 36 && best > 1 && best <= L->recommended_hamming && !raster && whole_border) {
        levels->sampled_word = sampled_word(L, unsharpened, 0.5 * (black + white));
        levels->stable_cells = ~(levels->sampled_word ^ code);
    }
    levels->model_family = L;
    levels->model_pending = 1;
}

/* Whether a 36-bit read with more than one corrected bit (code, `best` bits from code bi) has the evidence it needs.
 * Multiple corrections on estimated cells or centred sides need it; an earlier independent read of the same word
 * with its own support also supplies it. `whole_border` is whether every border cell read dark. */
static int corrections_corroborated(const family_layout *L, const double *grid, const double *unsharpened, double thr,
                                    double black, double white, uint64_t code, int bi, int best, int raster,
                                    int unresolved, int whole_border, sample_support support,
                                    sampled_allowance allowance, const uint64_t *prior,
                                    const edge_levels *early_samples) {
    const int corroborated = support == SAMPLE_EXACT_SEED ||
        (support == SAMPLE_SUPPORTED_SEED && allowance != SAMPLE_CENTRED);
    if (!(raster == COMPACT_GRID_INTEGRATED || (!raster && (unresolved || allowance == SAMPLE_CENTRED))) ||
        (corroborated && prior != NULL && *prior == L->codes[bi]) ||
        corrections_uncertain(L, grid, thr, code ^ L->codes[bi], allowance == SAMPLE_CENTRED ? 3 : 2))
        return 1;
    /* The sign of a clearly damaged cell must agree on both complete
     * rims. Blur can change other cells when the grid moves. */
    const uint64_t wrong = code ^ L->codes[bi];
    if (raster || early_samples == NULL || prior == NULL || !whole_border ||
        napa_popcount64(*prior ^ L->codes[bi]) > L->recommended_hamming ||
        (wrong & (~early_samples->stable_cells | (early_samples->sampled_word ^ code))))
        return 0;
    const uint64_t unsharpened_word = sampled_word(L, unsharpened, 0.5 * (black + white));
    /* Calibration must preserve other errors measured on both grids. */
    const uint64_t stable_errors = early_samples->stable_cells &
        ~(early_samples->sampled_word ^ unsharpened_word) & (unsharpened_word ^ L->codes[bi]);
    if (stable_errors & ~wrong) return 0;
    const uint64_t unsupported = wrong & (unsharpened_word ^ code);
    /* One of two corrections can cross the threshold on the refined
     * grid if the whole word was stable before refinement. */
    return !(unsupported && !(best == 2 && early_samples->sampled_word == code &&
                              early_samples->stable_cells == UINT64_MAX && unsupported != wrong));
}

/* Hand a decode attempt to the soft decoder's capture lists. Soft scoring uses sampled intensities even when the
 * ordinary word came directly from a measured digital raster. */
static void capture_soft_samples(napa_detector *det, const image_view *im, const vec2 q[4], const napa_params *params,
                                 int slack, const double H[9], const double *center, const double *grid, double black,
                                 double white, int unresolved, int raster) {
    const family_layout *L = &det->fam;
    const int W = L->width, o = L->outer, G = L->grid;
    double sampled[64];
    const double *soft_grid = grid;
    double soft_black = black, soft_white = white;
    if (unresolved && !raster) {
        /* Soft scoring needs sensor samples, without the compact grid's reconstruction. */
        double plain_h[9], plain_border[64];
        square_to_quad(q, plain_h);
        const int plain_dark = read_border(L, im, plain_h, params->min_contrast, sampled, plain_border,
                                           &soft_black, &soft_white, NULL);
        if (plain_dark >= 0 && plain_dark >= min_border(L, params->min_border_cells) - slack) {
            sample_inner_cells(im, plain_h, W, G, o, center, sampled);
            soft_grid = sampled;
        } else {
            soft_black = black, soft_white = white;
        }
    } else if (raster) {
        memcpy(sampled, grid, sizeof sampled);
        sample_inner_cells(im, H, W, G, o, center, sampled);
        soft_grid = sampled;
    }
    soft_capture(det, q, soft_black, soft_white, soft_grid);
    /* The soft decoder's own test for a dark tag border: without it most candidates aren't tag-like and the search is wasted. */
    const double *blocked_grid = raster ? soft_grid : grid;
    if (white - black >= NAPA_SOFT_MIN_CONTRAST && soft_border_dark(blocked_grid, black, white))
        push_soft_candidate(&det->blocked_candidates, &det->blocked_count, &det->blocked_capacity, &det->soft_failed,
                            q, black, white, blocked_grid);
}

/* Decode the tag inside quad q (reordered in place to a consistent winding). `slack` loosens the
 * border and Hamming limits, for a cheap early decode on unrefined corners. Optionally reports each
 * side's border level (side_level), the tag's black and white levels and what the read measured
 * (levels), and its matched code in q's observed orientation (code_out). A provisional read outside
 * the correction budget supplies its measured bits as the calibration labels.
 * - prior, early_samples: the code and levels of a preliminary read of the same tag, or NULL.
 * - support: what that preliminary read establishes for these samples.
 * - allowance: how many bit corrections this read may claim.
 * - compact: the rim measurement of an earlier read, reused if both select the same native pixels, or NULL. */
static int decode_sampled_quad(napa_detector *det, const image_view *im, vec2 q[4],
                               const napa_params *params, int slack, napa_detection *out, double side_level[4],
                               edge_levels *levels, uint64_t *code_out, const uint64_t *prior,
                               const edge_levels *early_samples, sample_support support, sampled_allowance allowance,
                               const compact_cells *compact) {
    const family_layout *L = &det->fam;
    const int W = L->width, o = L->outer, G = L->grid, full_border = 4 * (W - 1);
    int weak = support == SAMPLE_WEAK || support == SAMPLE_WEAK_RESOLVED;
    if (levels != NULL) {
        levels->compact_grid = levels->final_raster = levels->supported_word = levels->compact.rim = 0;
        levels->sampled_word = levels->stable_cells = levels->uncertain_cells = levels->provisional_errors = 0;
    }
    wind_positive(q);
    const double *center = L->cell_center + o + 1;
    double H[9];
    vec2 sample_quad[4];
    int oblique = 0, independent = 0, measured_oblique = 0;
    int tiny = compact_search(params) && eight_cell(L) && tiny_sampling_quad(q, sample_quad, &oblique, slack, 1);
    /* The compact tools read native sensor pixels through the plain
     * homography and model blur in linear light. They belong to the first
     * pass (no probe or recovery) over a tag the lens leaves straight; with
     * a camera gamma only the linearized copy qualifies. */
    const int linear_light = !det->has_camera_gamma || im->p == det->linear_frame;
    if (!linear_light) tiny = oblique = 0;
    const int bent = tiny && lens_bends(im, q);
    const int native_pixels = L->nbits == 36 && !det->grid_probe && !det->recovery_support && !bent && linear_light;
    const int native_compact = tiny && !oblique;
    if (oblique) {
        vec2 measured[4];
        measured_oblique = measured_tiny_rim(im, q, measured, 0);
        if (measured_oblique) memcpy(sample_quad, measured, sizeof sample_quad);
    } else if (tiny) {
        /* A side crossing sensor rows and columns supplies independent ink
         * coverage measurements. When all four do, centre the sampling grid
         * between that rim and the fitted quad. Sides within one native row
         * or column share pixel phase and keep their existing alignment. */
        independent = 1;
        for (int k = 0; k < 4; k++) {
            vec2 a = q[k], b = q[(k + 1) & 3];
            if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) < 1) independent = 0;
        }
        vec2 measured[4];
        if (independent && measured_tiny_rim(im, q, measured, 1)) {
            for (int k = 0; k < 4; k++) {
                sample_quad[k].x += 0.5 * (measured[k].x - sample_quad[k].x);
                sample_quad[k].y += 0.5 * (measured[k].y - sample_quad[k].y);
            }
        }
    }
    /* Measure ink and paper on the fitted rim where resolved cells or
     * independent sensor crossings support it. Keep the adjusted grid for
     * a narrow unresolved rim whose sides share the same pixel phase. */
    const int unresolved_area = tiny && signed_area(q) < W * W * 2 && support != SAMPLE_WEAK_RESOLVED;
    square_to_quad(tiny && !independent && (oblique || unresolved_area) ? sample_quad : q, H);
    double grid[256];
    double border[64];
    double black, white;
    /* Border cells and the quiet-zone ring first: most candidates are rejected on their contrast
     * or border before the payload cells are worth sampling. */
    double ring[68];
    int dark = read_border(L, im, H, params->min_contrast, grid, border, &black, &white, tiny ? ring : NULL);
    if (dark < 0) return 0;
    if (tiny) {
        /* Pixel sharpening amplifies noise along both image axes. Reserve
         * that read for separated ink and paper levels after accounting for
         * the dispersion actually observed on the border and quiet ring. */
        double dispersion = 0;
        for (int i = 0; i < 28; i++) dispersion += fabs(border[i] - black) / 28;
        for (int i = 0; i < 36; i++) dispersion += fabs(ring[i] - white) / 36;
        const double amplification = 1 + 4 * (params->sharpening_x100 / 100.0);
        if (white - black - dispersion < params->min_contrast * amplification * amplification) {
            int partial = 0;
            if (oblique)
                for (int k = 0; k < 4; k++) partial |= !inside_frame(im, q[k]);
            if (!partial || visible_rim_contrast(im, H, border, ring, amplification * amplification) < params->min_contrast) {
                tiny = oblique = 0;
                square_to_quad(q, H);
                if (((weak && measured_oblique && white - black - dispersion >= params->min_contrast) ||
                     (native_compact && !independent && unresolved_area)) && memcmp(sample_quad, q, sizeof sample_quad) != 0) {
                    /* The fitted payload and its border threshold must use the same grid. */
                    dark = read_border(L, im, H, params->min_contrast, grid, border, &black, &white, NULL);
                    if (dark < 0) return 0;
                }
            }
        }
    }
    /* Keep provisional calibration only if the refined border also closes. */
    if (support == SAMPLE_PROVISIONAL_SEED && dark != full_border) weak = 1;
    /* Resolved cells keep the fitted grid that read their border. A quad
     * whose sides could each lie half a pixel outside an unresolved rim at
     * both ends keeps the phase-adjusted grid close to a sensor axis, as
     * does any read through a bending lens or of gamma-encoded light. */
    const double resolved_side = sqrt(2.0 * W * W) + 1;
    const int resolved = native_pixels && signed_area(q) >= resolved_side * resolved_side;
    if (tiny && ((independent && unresolved_area) || (!oblique && !unresolved_area && !independent && !resolved)))
        square_to_quad(sample_quad, H);
    if (levels != NULL) {
        levels->black = black; levels->white = white; levels->has_model = 0; levels->model_pending = 0;
        levels->all_border_dark = dark == full_border;
        levels->weak_small_border = compact_search(params) && eight_cell(L) && !levels->all_border_dark;
    }
    double thr = 0.5 * (black + white);
    if (dark < min_border(L, params->min_border_cells) - slack) return 0;
    /* Without an exact raster, compact sampling needs help below two native pixels
     * per cell in area. Oblique cells can still be narrow along one axis. */
    const int unresolved = tiny && (oblique || unresolved_area);
    vec2 raster_bounds[4];
    int raster = 0;
    if (tiny && !oblique && L->nbits == 36 && !det->grid_probe && !det->recovery_support)
        raster = read_compact_raster(im, sample_quad, grid, thr, raster_bounds, params->min_contrast);
    const int measured_rim = raster != COMPACT_GRID_RASTER && native_compact && native_pixels;
    /* One rim measurement decides the payload samples before any dictionary
     * lookup. Between whole pixel pitches, integer cell centres hold only if
     * a common translation of two levels explains the native pixels. Below
     * two native pixels per cell in area, where fitted sampling needs a
     * reconstruction, other measured rims supply integrated native cells.
     * The rim decides that area: measure it unless the quad is resolved
     * with half a pixel to spare on every side. */
    const int integrate = measured_rim && allowance != SAMPLE_CENTRED && !resolved;
    const int optical = measured_rim && (raster == COMPACT_GRID_UNVERIFIED_RASTER || integrate)
        ? read_integrated_cells(im, q, grid, thr, params->min_contrast, params->sharpening_x100, slack,
                                integrate, compact, levels ? &levels->compact : NULL) : 0;
    if (raster == COMPACT_GRID_UNVERIFIED_RASTER)
        raster = optical == COMPACT_GRID_FILTERED_RASTER ? COMPACT_GRID_FILTERED_RASTER : 0;
    if (optical == COMPACT_GRID_INTEGRATED) raster = COMPACT_GRID_INTEGRATED;
    const int calibrated = !raster && !weak && unresolved && !oblique && L->nbits == 36 && prior != NULL &&
                           det->recovery_support == NULL;
    const int provisional = unresolved && !oblique && !raster && !slack && prior && early_samples &&
                            early_samples->provisional_errors && L->nbits == 36 && !det->recovery_support;
    /* Every other cell of the grid: the payload, and for families with data outside the quiet ring,
     * that ring and the data around it. */
    if (unresolved && !calibrated && !raster) {
        double gain = params->sharpening_x100 / 100.0;
        for (int r = 1; r < 7; r++)
            for (int c = 1; c < 7; c++)
                grid[8 * r + c] = sample_tiny_cell(im, project(H, center[c], center[r]), gain);
    } else if (!raster) {
#ifdef NAPA_LINUX_AARCH64
        if (eight_cell(L)) {
            double val[36];
            sample_points(im, H, grid8_payload_u, grid8_payload_v, 36, val);
            for (int k = 0; k < 36; k++) grid[grid8_payload_index[k]] = val[k];
        } else
#endif
            sample_inner_cells(im, H, W, G, o, center, grid);
    }
    if (o > 0) {
        /* The grid's outermost ring, outside the quiet ring. */
        for (int r = -o; r < W + o; r++) {
            for (int c = -o; c < W + o; c += (r == -o || r == W + o - 1) ? 1 : W + 2 * o - 1) {
                vec2 p = project(H, center[c], center[r]);
                grid[(r + o) * G + c + o] = sample_bilinear(im, p.x, p.y);
            }
        }
    }
    if (side_level != NULL) border_side_levels(L, grid, black, white, side_level);
    if (det->soft_capturing)
        capture_soft_samples(det, im, q, params, slack, H, center, grid, black, white, unresolved, raster);
    if (det->grid_probe != NULL) fill_soft_candidate(det->grid_probe, q, black, white, grid, 1);
    const int supported_direct = provisional &&
        supports_refined_samples(im, H, L, center, grid, calibrated, thr, params->sharpening_x100 / 100.0,
                                 *prior, early_samples, params->max_hamming);
    double binary_threshold = -1;
    if (unresolved && !calibrated && !raster && !supported_direct) {
        int confirm = weak && !oblique && L->nbits == 36 && det->recovery_support == NULL;
        unmix_tiny_payload(im, H, grid, !oblique, black, white, L, prior, confirm ? &binary_threshold : NULL);
    }
    /* Sharpen the cell samples, as upstream AprilTag does, to undo blur between neighbouring cells. */
    double unsharpened[256];
    const int guarded = det->recovery_support != NULL;
    memcpy(unsharpened, grid, sizeof(double) * (size_t)(G * G));
    if (!raster && params->sharpening_x100 > 0 && binary_threshold < 0) {
        double k = params->sharpening_x100 / 100.0;
#ifdef NAPA_LINUX_AARCH64
        if (eight_cell(L)) {
            /* Both 36-bit families keep the entire payload inside the border. */
            for (int r = 1; r < 7; r++)
                for (int c = 1; c < 7; c++) grid[r * 8 + c] = sharpened_cell(unsharpened, r * 8 + c, k);
        } else
#endif
        sharpen_cells(unsharpened, grid, G, k);
    }

    /* Both fits measured the same exact word. Keep the independently read
     * refined cells at the rim threshold when they confirm the first fit. */
    const int confirmed_direct = supported_direct || (calibrated && support == SAMPLE_EXACT_SEED &&
        sampled_word(L, grid, thr) == *prior);
    if (calibrated && !confirmed_direct) {
        /* A cell supported by one dominant sensor pixel supplies an
         * independent level where its preliminary label was uncertain. */
        double direct[36], weight[36];
        uint64_t uncertain = 0;
        uint64_t inspect = early_samples && !bent ? early_samples->uncertain_cells : 0;
        while (inspect) {
            const int bit = napa_ctz64(inspect);
            inspect &= inspect - 1;
            const int k = 35 - bit, cell = L->cell[k];
            const vec2 p = project(H, center[cell & 7], center[cell >> 3]);
            if (!sample_is_observed(im, p.x, p.y)) continue;
            const int x = (int)(p.x + 0.5), y = (int)(p.y + 0.5);
            /* tap is the nearest pixel's bilinear weight, 0.25 to 1. From 0.5 the cell leaves compact_threshold's
             * fit; its own level counts from 2/3, fully at 1. */
            const double tap = (1 - fabs(x - p.x)) * (1 - fabs(y - p.y));
            if (tap < 0.5) continue;
            uncertain |= UINT64_C(1) << bit;
            direct[k] = grid[cell] - thr;
            weight[k] = fmax(0, 3 * tap - 2);
        }
        thr = compact_threshold(L, *prior, uncertain, unsharpened, grid, black, white, params->min_contrast);
        while (uncertain) {
            const int k = 35 - napa_ctz64(uncertain), cell = L->cell[k];
            uncertain &= uncertain - 1;
            grid[cell] += weight[k] * (direct[k] - (grid[cell] - thr));
        }
    } else if (binary_threshold >= 0)
        thr = binary_threshold;
    else if (unresolved && !raster && !confirmed_direct)
        thr = payload_midpoint(L, grid, thr, !oblique);
    int aligned = !raster && slack && unresolved && !oblique && L->nbits == 36 &&
                  aligned_payload(im, sample_quad, q, grid, thr, black, white, params->min_contrast);
    uint64_t code = sampled_word(L, grid, thr);
    /* max_hamming caps every corrected bit. Past hard_hamming, wrong bits must be the least certain ones. */
    int max_hamming = params->max_hamming < L->max_hamming ? params->max_hamming : L->max_hamming;
    /* The early read on unrefined corners only screens candidates, so it searches the family's whole soft range. */
    int early = max_hamming > L->soft_hamming ? max_hamming : L->soft_hamming;
    /* Internally exact-only candidates retain the ordinary caller's rough
     * allowance. Their measured word must still pass the internal bit limit. */
    if (allowance == SAMPLE_INTERNAL_ROUGH && !compact_search(params) && early < L->recommended_hamming &&
        signed_area(q) >= 4.0 * W * W)
        early = L->recommended_hamming;
    /* The raster proves a complete dark border and a unique word. Apply
     * final correction rules now. An internally exact undersized proposal
     * may carry a one-bit read to the caller's small-tag policy check. */
    const int final_raster = raster == COMPACT_GRID_RASTER && !bent && !det->has_camera_gamma;
    if (final_raster) {
        if (slack && allowance == SAMPLE_INTERNAL_ROUGH && max_hamming == 0) max_hamming = 1;
        slack = 0;
        early = max_hamming;
    }
    const int hard_limit = max_hamming < L->hard_hamming ? max_hamming : L->hard_hamming;
    /* Preliminary words stand in for noisy geometry. The final read
     * enforces the caller's bit budget after refinement, at any tag size:
     * a closed border earns the family's recommended allowance here. */
    const int closed_rough = slack && eight_cell(L) && allowance == SAMPLE_CALLER_LIMIT &&
        (dark == full_border || (dark >= 3 * W && !border_has_gap(L, unsharpened, 0.5 * (black + white))));
    const int rough_limit = closed_rough && L->recommended_hamming > early ? L->recommended_hamming : early;
    const int limit = (slack ? rough_limit : hard_limit) + slack;
    const int repair = allowance == SAMPLE_PROVISIONAL_REPAIR && !guarded && L->recommended_hamming > max_hamming;
    int hard_distance = 64;
    int hard_match = nearest_code(det, code, repair ? L->recommended_hamming + slack : limit, &hard_distance);
    if (levels != NULL) {
        levels->compact_grid = raster ? raster : aligned ? COMPACT_GRID_SHARED : 0;
        levels->final_raster = final_raster;
    }
    int best = hard_distance;
    int bi = best <= limit ? hard_match : -1;
    if (bi < 0 && !raster && slack == 0 && params->sharpening_x100 > 0 && L->piece_hamming >= 0) {
        /* Sharpening can flip a cell that read correctly without it. Take the unsharpened word only as an exact
         * code: a corrected one would raise the chance of a false match for a very small gain. Families too short
         * for split pieces to decode skip this. */
        const uint64_t unsharpened_code = sampled_word(L, unsharpened, thr);
        int unsharpened_best = 64, match = nearest_code(det, unsharpened_code, 0, &unsharpened_best);
        if (match >= 0) bi = match, best = unsharpened_best, code = unsharpened_code, memcpy(grid, unsharpened, sizeof(double) * (size_t)(G * G));
    }
    if (bi < 0 && slack == 0 && max_hamming > hard_limit) {
        /* Soft decision, for families whose codes are too close for more hard corrections: accept up to
         * `max_hamming` wrong bits only if they are exactly the least certain readings (nearest the threshold),
         * as blur and compression make them. A random pattern's wrong bits are that set by chance only
         * once in C(n, d), so each extra bit adds about the chance-match rate of exact decoding. */
        bi = nearest_code(det, code, max_hamming, &best);
        if (bi >= 0) {
            uint64_t wrong = code ^ L->codes[bi];
            double worst_wrong = 0, best_right = 1e300;
            for (int k = 0; k < L->nbits; k++) {
                double certainty = fabs(grid[L->cell[k]] - thr);
                if (wrong >> (L->nbits - 1 - k) & 1) worst_wrong = certainty > worst_wrong ? certainty : worst_wrong;
                else best_right = certainty < best_right ? certainty : best_right;
            }
            if (worst_wrong >= best_right) bi = -1;
        }
    }
    /* A wider match may guide a border repair only after the ordinary read has had priority. */
    if (bi < 0 && repair && hard_match >= 0 && (!slack || dark == full_border ||
        !border_has_gap(L, unsharpened, 0.5 * (black + white)))) {
        bi = hard_match;
        best = hard_distance;
    }
    /* Ignore settings with no match. All settings that match must agree on
     * the code and orientation. Retain the read with the fewest corrections. */
    if (guarded && (bi < 0 || best > 0)) {
        if (dark < 26 || !recovery_supported(det, q)) return 0;
        const double gains[] = {.15,.40}, fractions[] = {.46,.34};
        int agreed = -1, agreed_bits = 3;
        for (int a = 0; a < 2; a++) {
            double values[64];
            sharpen_cells(unsharpened, values, 8, gains[a]);
            for (int b = 0; b < 2; b++) {
                double threshold = black + fractions[b]*(white-black);
                uint64_t candidate = sampled_word(L, values, threshold);
                int errors;
                int index = nearest_code(det, candidate, 2, &errors);
                if (index < 0) continue;
                if (agreed >= 0 && index != agreed) return 0;
                agreed = index;
                if (errors < agreed_bits) {
                    agreed_bits = errors;
                    code = candidate;
                    thr = threshold;
                    memcpy(grid, values, sizeof values);
                }
            }
        }
        bi = agreed, best = agreed_bits;
    }
    if (bi < 0) return 0;
    if (slack == 0 && L->nbits == 36 && best > 1 &&
        !corrections_corroborated(L, grid, unsharpened, thr, black, white, code, bi, best, raster, unresolved,
                                  dark == full_border, support, allowance, prior, early_samples))
        return 0;
    /* Three corrected bits are accepted only when the wrong cells touch (8-connected): real damage,
     * a finger, cable, or glare spot, is spatially coherent, while a random pattern that happens to
     * fall within three bits of a code has its errors scattered: for tag36h11, only 420 of the 7,140
     * three-cell placements are connected, so this rejects ~94% of chance three-bit matches. */
    if (slack == 0 && best == 3 && !errors_connected(L, code ^ L->codes[bi])) return 0;
    if (code_out != NULL) *code_out = slack && best > max_hamming ? code : L->codes[bi];
    int rot = L->rotations[bi];
    /* Observed grid == rot90(canonical, rot); the canonical top-left sits at corner index (4 - rot) % 4. */
    for (int k = 0; k < 4; k++) {
        vec2 c = (raster == COMPACT_GRID_RASTER ? raster_bounds : q)[(k - rot + 4) & 3];
        out->corners[2 * k] = c.x;
        out->corners[2 * k + 1] = c.y;
    }
    out->id = L->ids[bi];
    out->hamming = best;
    /* As upstream AprilTag: the smaller of the white and black payload bits' mean distance from the
     * threshold, in grey levels. Low values mean bits were nearly ambiguous. */
    double white_sum = 0, black_sum = 0;
    int white_n = 0, black_n = 0;
    for (int k = 0; k < L->nbits; k++) {
        double v = grid[L->cell[k]] - thr;
        if (v > 0) white_sum += v, white_n++;
        else black_sum -= v, black_n++;
    }
    double wm = white_n ? white_sum / white_n : 0, bm = black_n ? black_sum / black_n : 0;
    out->decision_margin = (float)(wm < bm ? wm : bm);
    if (levels != NULL && slack)
        record_preliminary_read(levels, L, params, grid, unsharpened, thr, black, white, code, bi, best, max_hamming,
                                raster, dark == full_border, out->decision_margin);
    return 1;
}

/* decode_sampled_quad without a preliminary read. `compact` is the rim measurement of a read of a quad this one was
 * adjusted from, shared if both select the same native pixels, or NULL. */
static int decode_quad(napa_detector *det, const image_view *im, vec2 q[4],
                       const napa_params *params, int slack, napa_detection *out, double side_level[4],
                       edge_levels *levels, const compact_cells *compact) {
    return decode_sampled_quad(det, im, q, params, slack, out, side_level, levels, NULL, NULL, NULL, SAMPLE_NORMAL,
                               SAMPLE_CALLER_LIMIT, compact);
}

/* Points on the inner edge of the square's border along one side (0 top, v = 0, then clockwise), for the square
 * mapped by H: where the decoded code (as observed) has a white cell just inside the border, the rising step from
 * the border's black to that white, searched t0..t1 cells in from the outer edge. Each profile must start dark
 * and end light, so a window that starts inside the cell (the frame cut off the edge there too) is skipped. Writes
 * up to max points and their depths in cells (depth, if not NULL); returns the count, and in *cells how many
 * white cells gave one. */
static int inner_edge(const family_layout *L, const image_view *im, const double H[9], int side, uint64_t code,
                      double black, double white, double t0, double t1, double *px, double *py, double *depth,
                      int max, int *cells) {
    enum { N = 25, PER_CELL = 3 };
    const int W = L->width, o = L->outer, G = L->grid;
    int n = 0;
    *cells = 0;
    for (int c = 1; c < W - 1 && n + PER_CELL <= max; c++) {
        int row = side == 0 ? 1 : side == 2 ? W - 2 : c, col = side == 3 ? 1 : side == 1 ? W - 2 : c;
        int g = (row + o) * G + col + o, white_cell = 0;
        for (int k = 0; k < L->nbits; k++)
            if (L->cell[k] == g) white_cell = (int)(code >> (L->nbits - 1 - k) & 1);
        if (!white_cell) continue;
        int got = 0;
        for (int i = 0; i < PER_CELL; i++) {
            double a = (c + (i + 1.0) / (PER_CELL + 1)) / L->cells, prof[N];
            vec2 pts[N];
            for (int j = 0; j < N; j++) {
                double t = (t0 + (t1 - t0) * j / (N - 1)) / L->cells;
                double u = side == 0 || side == 2 ? a : side == 1 ? 1 - t : t;
                double v = side == 1 || side == 3 ? a : side == 2 ? 1 - t : t;
                pts[j] = project(H, u, v);
                prof[j] = sample_bilinear(im, pts[j].x, pts[j].y);
            }
            if (prof[0] > black + 0.3 * (white - black) || prof[N - 1] < black + 0.6 * (white - black)) continue;
            double jc = lobe_centroid(prof, 1, N - 2, 0);
            if (jc < 0) continue;
            int j0 = (int)jc;
            double f = jc - j0;
            px[n] = pts[j0].x + (pts[j0 + 1].x - pts[j0].x) * f;
            py[n] = pts[j0].y + (pts[j0 + 1].y - pts[j0].y) * f;
            if (depth != NULL) depth[n] = t0 + (t1 - t0) * jc / (N - 1);
            n++, got = 1;
        }
        *cells += got;
    }
    return n;
}

/* A side taken from the frame edge leaves its two corners short of the true ones by however much of the border
 * the frame cuts off. The border's inner edge still shows against the white cells next to it, one cell in from
 * the true side: fit a line to it there, and extrapolate the square from that line and the other three sides.
 * Twice: the second pass samples at the cells' corrected positions. Then check the result against what it didn't
 * use: every other side's inner edge must lie a cell in from its outer edge, and the side opposite each cut one
 * must show it. A tilted side that also runs off the frame was fitted to the wrong edge, and a cut of more than a
 * cell, with a row of dark cells inside it that passed for the border, puts the square a cell off: both fail.
 * Returns 0 if a cut side shows its inner edge at fewer than four points or two white cells, the check fails, or a
 * corner would move by more than a cell and a quarter. */
static int extend_cut_sides(const family_layout *L, const image_view *im, const vec2 q[4], int cut, uint64_t code,
                            double black, double white, vec2 out[4]) {
    enum { MAXPTS = 48 };
    double lx[4], ly[4], dx[4], dy[4], inset[4], cell_px = 0, px[MAXPTS], py[MAXPTS], depth[MAXPTS], scratch[MAXPTS];
    for (int k = 0; k < 4; k++) {
        vec2 a = q[k], b = q[(k + 1) & 3];
        double len = vec_length(b.x - a.x, b.y - a.y);
        lx[k] = a.x, ly[k] = a.y, dx[k] = (b.x - a.x) / len, dy[k] = (b.y - a.y) / len, inset[k] = 0;
        cell_px += len / (4.0 * L->width);
    }
    vec2 cur[4];
    memcpy(cur, q, sizeof cur);
    double H[9];
    for (int pass = 0; pass < 2; pass++) {
        square_to_quad(cur, H);
        /* Depth inward from the outer edge, in cells. The first pass's quad is squeezed toward the frame edge by
         * the cut (up to 0.9 cell): its window holds the inner edge, but not the next cell's rising edge. */
        double t0 = pass ? 0.55 : 0.1, t1 = pass ? 1.45 : 1.35;
        for (int side = 0; side < 4; side++) {
            if (!(cut >> side & 1)) continue;
            int cells, n = inner_edge(L, im, H, side, code, black, white, t0, t1, px, py, NULL, MAXPTS, &cells);
            if (cells < 2 || n < 4) return 0;
            /* Total-least-squares line, then once more without points off it (blur from a dark neighbour). The
             * corrected pass must agree: most of its points on one line. */
            const int measured = n;
            for (int fit = 0; fit < 2; fit++) {
                double mx = 0, my = 0, sxx = 0, syy = 0, sxy = 0;
                for (int i = 0; i < n; i++) mx += px[i] / n, my += py[i] / n;
                for (int i = 0; i < n; i++) {
                    double ex = px[i] - mx, ey = py[i] - my;
                    sxx += ex * ex, syy += ey * ey, sxy += ex * ey;
                }
                double th = 0.5 * atan2(2 * sxy, sxx - syy);
                lx[side] = mx, ly[side] = my, dx[side] = cos(th), dy[side] = sin(th);
                int kept = 0;
                double limit = 0.1 * cell_px > 0.5 ? 0.1 * cell_px : 0.5;
                for (int i = 0; i < n; i++)
                    if (fabs((px[i] - mx) * dy[side] - (py[i] - my) * dx[side]) <= limit) px[kept] = px[i], py[kept++] = py[i];
                if (pass && 4 * kept < 3 * measured) return 0;
                if (kept == n || kept < 4) break;
                n = kept;
            }
            inset[side] = 1.0 / L->cells;
        }
        /* The four lines bound the square inset by a cell on each cut side; map the whole square through it. */
        vec2 in[4];
        for (int k = 0; k < 4; k++) {
            const double cross = side_cross(dx, dy, k);
            if (fabs(cross) < NAPA_CORNER_MIN_SIN) return 0;
            in[k] = side_corner(lx, ly, dx, dy, k, cross);
        }
        double u0 = inset[3], u1 = 1 - inset[1], v0 = inset[0], v1 = 1 - inset[2], Hi[9];
        square_to_quad(in, Hi);
        for (int k = 0; k < 4; k++) {
            double u = (k == 1 || k == 2) ? 1 : 0, v = k >= 2 ? 1 : 0;
            cur[k] = project(Hi, (u - u0) / (u1 - u0), (v - v0) / (v1 - v0));
        }
    }
    square_to_quad(cur, H);
    for (int side = 0; side < 4; side++) {
        if (cut >> side & 1) continue;
        int cells, n = inner_edge(L, im, H, side, code, black, white, 0.55, 1.45, px, py, depth, MAXPTS, &cells);
        if (cells < 2) {
            if (cut >> ((side + 2) & 3) & 1) return 0; /* the one side that tests the extrapolation */
            /* Unchecked, and within a cell of the frame edge: it may run off the frame too. */
            for (int e = 0; e < 2; e++) {
                vec2 c = cur[(side + e) & 3];
                if (c.x < cell_px - 0.5 || c.y < cell_px - 0.5 || c.x > im->w - 0.5 - cell_px || c.y > im->h - 0.5 - cell_px)
                    return 0;
            }
            continue;
        }
        /* The median depth: a point blurred by a dark neighbour can't sink it. */
        if (fabs(median_of(depth, n, scratch) - 1.0) > 0.1) return 0;
    }
    for (int k = 0; k < 4; k++)
        if (!(vec_length(cur[k].x - q[k].x, cur[k].y - q[k].y) <= 1.25 * cell_px)) return 0;
    memcpy(out, cur, sizeof cur);
    return 1;
}
