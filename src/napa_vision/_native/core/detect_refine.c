/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * refining a decoded candidate: border repair, alternate geometry, raster quads and clipped rims. */

/* The converged profile and its alternate geometric hypotheses. */
typedef struct {
    vec2 finer[4], alternative[4], curved[4], lens_quad[4];
    double edge_w, cell, side_widths_seen[2], side_level[4];
    edge_levels lv, final_lv;
    int lens_ok, cut, accepted_blur;
    napa_detection d;
} refined_quad;

typedef struct {
    int corrected_border, accepted_clip, near_frame, corner_out[4];
    double edge_shift, measured_bias, whole_share, bias_estimate, payload_agreement, accepted_border_level, curve_span;
} border_correction;

/* A side end whose border cells lie more than this of the way from the tag's black to its white reads as quiet zone. */
#define NAPA_END_WHITE 0.6
/* Corner sets that differ by less than this (pixels, summed over the four corners' x and y) are the same fit. */
#define NAPA_MOVED_PX 0.02
/* Border-bias estimates (pixels) at or past this are not used. */
#define NAPA_MAX_BORDER_BIAS 1.5

/* Half-width of the window a repaired side is refitted in: 1.25 edge widths, at least 1.5 pixels. */
static double refit_reach(double edge_w) { return 1.25 * edge_w > 1.5 ? 1.25 * edge_w : 1.5; }

/* Each side's two border cells at each end (the corner cell and its neighbour along the side) as a fraction of the way
 * from the tag's black to its white: about 0 where the side runs along the border, about 1 where it runs out on the quiet
 * zone. levels[side][end], sides top, right, bottom, left of q's square; end 0 at the side's first corner. 0 if the
 * border can't be read. */
static int side_end_levels(const family_layout *L, const image_view *im, const vec2 q[4], int min_contrast, int whiter,
                           double levels[4][2], double outer_level[4]) {
    const int W = L->width, o = L->outer, G = L->grid;
    double H[9], grid[256], border[64], ring[4 * 16 + 4], black, white;
    square_to_quad(q, H);
    if (read_border(L, im, H, min_contrast, grid, border, &black, &white, outer_level != NULL ? ring : NULL) < 0 || white <= black) return 0;
    if (outer_level != NULL) {
        double sum[4] = {0, 0, 0, 0};
        const int side_off = 2 * (W + 2);
        for (int i = 2; i < W; i++) {
            sum[0] += ring[2 * i];
            sum[2] += ring[2 * i + 1];
            sum[3] += ring[side_off + 2 * (i - 1)];
            sum[1] += ring[side_off + 2 * (i - 1) + 1];
        }
        for (int k = 0; k < 4; k++) outer_level[k] = (sum[k] / (W - 2) - black) / (white - black);
    }
    for (int k = 0; k < 4; k++)
        for (int e = 0; e < 2; e++) {
            double cell[3];
            for (int j = 0; j <= 2; j++) {
                const int along = e ? W - 1 - j : j;
                cell[j] = grid[((k == 0 ? 0 : k == 2 ? W - 1 : along) + o) * G + (k == 1 ? W - 1 : k == 3 ? 0 : along) + o];
            }
            /* whiter: the corner cell also lies on the other side's border, so when only this side pivots out it
             * stays dark; judge the end by the whiter of its two pairs. The corner repair keeps the plain pair. */
            const double pair = whiter && cell[1] + cell[2] > cell[0] + cell[1] ? cell[1] + cell[2] : cell[0] + cell[1];
            levels[k][e] = (0.5 * pair - black) / (white - black);
        }
    return 1;
}

/* The two side ends that meet at each corner, as (side, end) of side_end_levels: corner 0 is side 0's start and side
 * 3's start. */
static const int corner_ends[4][2][2] = {{{0, 0}, {3, 0}}, {{0, 1}, {1, 0}}, {{1, 1}, {2, 1}}, {{2, 0}, {3, 1}}};

/* The whitest of the corner's two side ends that across marks, from side_end_levels (0 when it marks neither). levels
 * is read only, but a const parameter would need a cast at every call in C99. */
static double corner_end_level(double levels[4][2], int corner, const int across[2]) {
    double level = 0;
    for (int j = 0; j < 2; j++) {
        const double v = levels[corner_ends[corner][j][0]][corner_ends[corner][j][1]];
        if (across[j] && v > level) level = v;
    }
    return level;
}

/* A side whose border cells read white was fitted one cell out, on the quiet zone's outer edge (the payload still
 * decodes through error correction). Move it in by a cell, refit, and keep the result if it decodes the same tag with a
 * darker border. Returns the white sides (bit k for side k), less those left to the corner repair. */
static NAPA_FORCE_INLINE int shift_white_sides(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                               refined_quad *q, border_correction *c) {
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    int bad = 0;
    double level_before = 0;
    for (int k = 0; k < 4; k++) {
        bad |= (q->side_level[k] > 0.3) << k;
        level_before += q->side_level[k];
    }
    /* A side that pivoted out reads black at the end it pivots on (that end runs along the border) and white at
     * the end that left it: moving the whole side in a cell would pull the anchored end into the tag, so leave
     * such sides to the corner repair below. Conversely, if the quiet-zone strip one cell outside a bad side reads
     * dark, the side was fitted one cell inward onto the payload and must step outward by a cell instead. */
    double end_levels[4][2], outer_levels[4];
    int outward = 0;
    if (bad && side_end_levels(&det->fam, rview, q->finer, policy->params->min_contrast, 1, end_levels, outer_levels))
        for (int k = 0; k < 4; k++) {
            if (!((bad >> k) & 1)) continue;
            if (outer_levels[k] < 0.3) {
                outward |= 1 << k;
                continue;
            }
            const double lo = end_levels[k][0] < end_levels[k][1] ? end_levels[k][0] : end_levels[k][1];
            const double hi = end_levels[k][0] < end_levels[k][1] ? end_levels[k][1] : end_levels[k][0];
            if (lo < 0.15 && hi > NAPA_END_WHITE) bad &= ~(1 << k);
        }
    c->accepted_border_level = level_before;
    if (bad && bad != 15 && !q->cut) {
        double Hs[9], orig_perim = 0, perim = 0;
        for (int k = 0; k < 4; k++) orig_perim += vec_length(q->finer[(k + 1) & 3].x - q->finer[k].x, q->finer[(k + 1) & 3].y - q->finer[k].y);
        square_to_quad(q->finer, Hs);
        double one = 1.0 / W, rest = (W - 1.0) / W;
        double u0 = (bad & 8) ? ((outward & 8) ? -one : one) : 0;
        double v0 = (bad & 1) ? ((outward & 1) ? -one : one) : 0;
        double u1 = (bad & 2) ? ((outward & 2) ? 1.0 + one : rest) : 1;
        double v1 = (bad & 4) ? ((outward & 4) ? 1.0 + one : rest) : 1;
        vec2 moved[4];
        int moved_ok = project_checked(Hs, u0, v0, &moved[0]) && project_checked(Hs, u1, v0, &moved[1]) &&
                       project_checked(Hs, u1, v1, &moved[2]) && project_checked(Hs, u0, v1, &moved[3]);
        for (int k = 0; k < 4 && moved_ok; k++) {
            if (moved[k].x < -(double)rview->w || moved[k].x > 2.0 * rview->w ||
                moved[k].y < -(double)rview->h || moved[k].y > 2.0 * rview->h)
                moved_ok = 0;
        }
        if (moved_ok && signed_area(moved) * signed_area(q->finer) <= 0) moved_ok = 0;
        for (int k = 0; k < 4 && moved_ok; k++) perim += vec_length(moved[(k + 1) & 3].x - moved[k].x, moved[(k + 1) & 3].y - moved[k].y);
        double r = 0.45 * perim / (4.0 * W);
        if (moved_ok && !(perim <= 3.0 * orig_perim && r >= 1.0 && r <= 16384.0)) moved_ok = 0;
        vec2 fixed[4];
        napa_detection d2;
        double side2[4], level_after = 0, edge_w = q->edge_w;
        edge_levels lv = q->lv, final_lv2 = q->final_lv;
        /* The moved side starts tilted (it came from a skewed quad): fit, then refit once re-centred
         * in a window just wide enough for the edge, as the main refinement converges. */
        double r2 = refit_reach(edge_w);
        vec2 first[4];
        int refit = moved_ok && fit_sides(rview, moved, first, r, r, policy->params->min_contrast, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL);
        if (refit && r2 < r) refit = fit_sides(rview, first, fixed, r2, r2, policy->params->min_contrast, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL);
        else if (refit) memcpy(fixed, first, sizeof fixed);
        if (refit && decode_quad(det, rview, fixed, policy->decode_params, 0, &d2, side2, &final_lv2, NULL) &&
            within_bit_limit(policy, d2.hamming) && d2.id == q->d.id) {
            for (int k = 0; k < 4; k++) level_after += side2[k];
            if (level_after < level_before - 0.2) {
                q->d = d2;
                c->corrected_border = 1;
                c->accepted_border_level = level_after;
                q->edge_w = edge_w, q->lv = lv, q->final_lv = final_lv2;
                memcpy(q->finer, fixed, sizeof q->finer);
                memcpy(q->alternative, fixed, sizeof q->alternative);
                memcpy(q->curved, fixed, sizeof q->curved);
                q->lens_ok = 0;
            }
        }
    }
    return bad;
}

/* A corner fitted out on the quiet zone (a speck of the margin joined the blob there): one side pivots out at that
 * end, or both sides meeting there do. The sides as a whole needn't read white, but their border cells next to that
 * corner do. Step the corner in a cell at a time, square to each side whose end there reads white, until those
 * cells read dark, refit twice in a narrow window, and keep the result if the same tag decodes with them dark and
 * the border as a whole no lighter. Steps may pass through a decode with more corrected bits; the repair as a
 * whole must not end with more. bad is shift_white_sides' result. */
static NAPA_FORCE_INLINE void repair_white_corners(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                                  refined_quad *q, border_correction *c, int bad) {
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    const refined_quad before_ends = *q;
    const border_correction before_c = *c;
    /* Each pass repairs the whitest corner end; a pass that keeps nothing ends the repair. */
    for (int rep = 0; rep < 3 && !q->cut && bad != 15; rep++) {
        double levels[4][2], end_white = NAPA_END_WHITE;
        int corner = -1;
        /* If every decoded border cell was below the midpoint, no pair of end cells can exceed NAPA_END_WHITE. */
        if (q->final_lv.all_border_dark) break;
        if (side_end_levels(&det->fam, rview, q->finer, policy->params->min_contrast, 0, levels, NULL))
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 2; j++)
                    if (levels[corner_ends[k][j][0]][corner_ends[k][j][1]] > end_white)
                        end_white = levels[corner_ends[k][j][0]][corner_ends[k][j][1]], corner = k;
        if (corner < 0) break;
        /* Step the corner in square to each side whose end there reads white: one side when only that side pivoted
         * out, both when the corner itself sits out on the margin. */
        int across[2];
        for (int j = 0; j < 2; j++) across[j] = levels[corner_ends[corner][j][0]][corner_ends[corner][j][1]] > NAPA_END_WHITE;
        vec2 trial[4];
        memcpy(trial, q->finer, sizeof trial);
        double level = end_white;
        for (int step = 0; step < 3 && level > NAPA_END_WHITE; step++) {
            double Hs[9], cu = (corner == 1 || corner == 2) ? 1.0 : 0.0, cv = corner >= 2 ? 1.0 : 0.0;
            for (int j = 0; j < 2; j++) {
                if (!across[j]) continue;
                const int side = corner_ends[corner][j][0];
                if (side == 0) cv += 1.0 / W; else if (side == 2) cv -= 1.0 / W; else if (side == 1) cu -= 1.0 / W; else cu += 1.0 / W;
            }
            square_to_quad(trial, Hs);
            trial[corner] = project(Hs, cu, cv);
            if (!side_end_levels(&det->fam, rview, trial, policy->params->min_contrast, 0, levels, NULL)) break;
            level = corner_end_level(levels, corner, across);
        }
        if (level >= end_white - 0.3) break;
        const double reach = refit_reach(q->edge_w);
        vec2 fixed[4];
        napa_detection d2;
        double side2[4], level_after = 0, edge_w = q->edge_w;
        edge_levels lv = q->lv, final_lv2 = q->final_lv;
        vec2 first[4];
        if (!fit_sides(rview, trial, first, reach, reach, policy->params->min_contrast, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL) ||
            !fit_sides(rview, first, fixed, reach, reach, policy->params->min_contrast, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL) ||
            signed_area(fixed) * signed_area(q->finer) <= 0 ||
            !decode_quad(det, rview, fixed, policy->decode_params, 0, &d2, side2, &final_lv2, NULL) ||
            d2.id != q->d.id || !redecode_within_limits(det, policy, d2.hamming))
            break;
        for (int k = 0; k < 4; k++) level_after += side2[k];
        if (!side_end_levels(&det->fam, rview, fixed, policy->params->min_contrast, 0, levels, NULL)) break;
        const double end_after = corner_end_level(levels, corner, across);
        if (!(end_after < 0.5 && end_after < end_white - 0.3 && level_after <= c->accepted_border_level)) break;
        q->d = d2;
        c->corrected_border = 1;
        c->accepted_border_level = level_after;
        q->edge_w = edge_w, q->lv = lv, q->final_lv = final_lv2;
        memcpy(q->finer, fixed, sizeof q->finer);
        /* The fits' alternatives described the quad before the repair. */
        memcpy(q->alternative, fixed, sizeof q->alternative);
        memcpy(q->curved, fixed, sizeof q->curved);
        q->lens_ok = 0;
    }
    if (q->d.hamming > before_ends.d.hamming) *q = before_ends, *c = before_c;
}

/* Clipped levels, and gamma-encoded images under blur, bias every edge the same way: the half-level
 * isn't the true edge. Measure the bias from the border's own width, which is one cell whatever the
 * camera, and undo it. Without visible clipping only a clear narrowing counts: gamma can only narrow a
 * black border, while a border that looks wider than a cell is blur, which needs no correction. */
static NAPA_FORCE_INLINE void undo_border_bias(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                              refined_quad *q, border_correction *c) {
    c->bias_estimate = 0; /* set even when the sides disagree and the correction is set aside */
    if (!q->cut) {
        double disagreement = 0, thin_cell = 0;
        const int samples = border_bias(&det->fam, rview, q->finer, q->final_lv.black, q->final_lv.white, &c->bias_estimate, &disagreement, &thin_cell);
        /* border_bias looks for each edge of the border within 7/16 of a cell of its place, so it reads at most half a
         * cell of the border it measured, and the correction moves every side by the same pixels. On a foreshortened
         * tag the estimate comes from the thick borders, whose cells are too narrow along the side to resolve and read
         * wide, and can be most of a thin border. A bias the thinnest border could not have shown is not a tone bias,
         * here or in the later corner fits. */
        if (2 * fabs(c->bias_estimate) >= thin_cell) c->bias_estimate = 0;
        const double delta = c->bias_estimate;
        const int clipped = q->final_lv.white >= NAPA_CLIP_WHITE || q->final_lv.black <= NAPA_CLIP_BLACK;
        const double enough_bias = samples >= 4 && fabs(delta) < NAPA_MAX_BORDER_BIAS
            ? (clipped ? fade(fabs(delta), 0.02 - NAPA_FADE_CLIPPED_BIAS, 0.02 + NAPA_FADE_CLIPPED_BIAS)
                       : fade(delta, 0.1 - NAPA_FADE_BIAS_STEP, 0.1 + NAPA_FADE_BIAS_STEP))
            : 0;
        double share = enough_bias * (1 - fade(disagreement, 1 - NAPA_FADE_AGREEMENT, 1 + NAPA_FADE_AGREEMENT));
        /* Bright clipping can shrink black regions by different amounts on different pixel phases.
         * Independent payload edges can corroborate the outward correction even when the sides disagree. */
        const int check_clipped_payload = q->final_lv.white >= NAPA_CLIP_WHITE && q->final_lv.black > NAPA_CLIP_BLACK && delta > 0 && enough_bias > 0;
        /* The border also looks narrow when the artwork's border simply is not one cell wide. A real tone bias
         * shows up at the payload's edges by the same amount; keep the correction only as far as they agree. */
        double payload_delta = 0;
        /* A bowed tag's payload lines aren't on the straight grid this measures against, so it isn't asked. */
        vec2 bowed[4];
        double bow = 0;
        memcpy(bowed, q->curved, sizeof bowed);
        wind_positive(bowed);
        for (int k = 0; k < 4; k++) {
            const double span = vec_length(bowed[k].x - q->finer[k].x, bowed[k].y - q->finer[k].y);
            if (span > bow) bow = span;
        }
        if ((share > 0 || check_clipped_payload) && bow < NAPA_CURVED_TAG_MIN &&
            payload_bias(&det->fam, rview, q->finer, q->final_lv.black, q->final_lv.white, &payload_delta)) {
            const double agreement = fade(payload_delta / delta, 0.25, 0.75);
            double s_agree = share * agreement;
            if (check_clipped_payload) {
                const double clip_override = enough_bias * fade(payload_delta / delta, 0.75, 1.0);
                if (clip_override > s_agree) s_agree = clip_override;
            }
            share = s_agree;
            if (!clipped) c->payload_agreement = agreement;
        }
        if (share > 0) {
            vec2 grown[4];
            napa_detection d3;
            grow_quad(q->finer, share * delta, grown);
            if (decode_quad(det, rview, grown, policy->decode_params, 0, &d3, NULL, NULL, &q->final_lv.compact) &&
                within_bit_limit(policy, d3.hamming) && d3.id == q->d.id &&
                (!policy->piece || q->d.hamming > det->fam.piece_hamming || d3.hamming <= det->fam.piece_hamming)) {
                q->d = d3;
                c->measured_bias = delta;
                c->whole_share = share;
                if (clipped) c->accepted_clip = 1;
                else c->edge_shift = share * delta;
            }
        }
    }
}

/* The fits' alternative corners, which read the edges under blur (q->alternative), moved by the same bias correction:
 * keep their decode (q->accepted_blur) if it reads the same tag within the limits and, after a border repair, the
 * border no lighter. */
static NAPA_FORCE_INLINE void accept_alternative_fit(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                                    refined_quad *q, const border_correction *c) {
    wind_positive(q->alternative);
    double alternate_move = 0;
    for (int k = 0; k < 4; k++) alternate_move += fabs(q->alternative[k].x - q->finer[k].x) + fabs(q->alternative[k].y - q->finer[k].y);
    if (!q->cut && alternate_move > NAPA_MOVED_PX && q->final_lv.white < NAPA_CLIP_WHITE && q->final_lv.black > NAPA_CLIP_BLACK) {
        napa_detection refined;
        double alternative_border[4];
        /* The fits share the same biased edge location, so they share its correction. */
        if (c->edge_shift != 0) grow_quad(q->alternative, c->edge_shift, q->alternative);
        if (decode_quad(det, rview, q->alternative, policy->decode_params, 0, &refined, alternative_border, NULL,
                        &q->final_lv.compact) &&
            refined.id == q->d.id && redecode_within_limits(det, policy, refined.hamming)) {
            double border_sum = 0;
            for (int k = 0; k < 4; k++) border_sum += alternative_border[k];
            if (!c->corrected_border || border_sum <= c->accepted_border_level) { q->d = refined; q->accepted_blur = 1; }
        }
    }
}

static void correct_border_geometry(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c) {
    c->corrected_border = 0;
    c->accepted_clip = 0;
    c->edge_shift = 0; /* the measured bias moved every side by this, without visible clipping */
    c->measured_bias = 0; c->whole_share = 0; c->payload_agreement = 1;
    const int bad = shift_white_sides(det, rview, policy, q, c);
    repair_white_corners(det, rview, policy, q, c, bad);
    undo_border_bias(det, rview, policy, q, c);
    accept_alternative_fit(det, rview, policy, q, c);
}

/* Replace *d with the read of quad when that reads the same tag with no more corrected bits and, if limited, within
 * the redecode limits. */
static int redecode_no_worse(napa_detector *det, const image_view *rview, const decode_policy *policy, vec2 quad[4],
                             int limited, napa_detection *d) {
    napa_detection redone;
    if (!decode_quad(det, rview, quad, policy->decode_params, 0, &redone, NULL, NULL, NULL) ||
        !same_tag_no_worse(d, &redone) || (limited && !redecode_within_limits(det, policy, redone.hamming)))
        return 0;
    *d = redone;
    return 1;
}

static void select_curve_geometry(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c) {
    vec2 ordered[4];
    double span[4], clear_span = 0;
    c->curve_span = 0;
    c->near_frame = 0;
    memcpy(ordered, q->curved, sizeof ordered);
    wind_positive(ordered);
    for (int k = 0; k < 4; k++) {
        c->corner_out[k] = !inside_frame(rview, q->finer[k]) || !inside_frame(rview, ordered[k]);
        c->near_frame |= c->corner_out[k];
    }
    for (int k = 0; k < 4; k++) {
        span[k] = vec_length(ordered[k].x - q->finer[k].x, ordered[k].y - q->finer[k].y);
        if (span[k] > c->curve_span) c->curve_span = span[k];
        if (span[k] > clear_span && !c->corner_out[k] && !c->corner_out[(k + 1) & 3] && !c->corner_out[(k + 3) & 3]) clear_span = span[k];
    }
    /* A side cut by the frame has no samples at its true end, so its curve is extrapolated. Believe it
     * only if a corner whose two sides both lie inside the frame shows the bow too. */
    if (clear_span >= NAPA_CURVED_TAG_MIN) c->near_frame = 0;
    /* A lens bows every side; one side bowing alone, by a large part of a cell, is a poor curve fit. */
    if (c->curve_span >= NAPA_CURVED_TAG_MIN) {
        int moved_corners = 0;
        for (int k = 0; k < 4; k++) moved_corners += span[k] >= NAPA_BOW_MIN_SHARE * c->curve_span;
        if (moved_corners < 3 && c->curve_span > NAPA_BOW_LOPSIDED_CELLS * q->cell) c->curve_span = 0;
    }
    if (q->cut) c->near_frame = 1; /* cut sides were measured from their inner edges */
    if (c->near_frame) c->curve_span = 0;
    if (!q->cut && q->lens_ok) {
        double lens_bias = c->measured_bias;
        if (lens_bias == 0 && q->final_lv.white < NAPA_CLIP_WHITE && c->bias_estimate >= NAPA_LOCAL_BIAS_MIN && c->bias_estimate < NAPA_MAX_BORDER_BIAS) lens_bias = c->bias_estimate;
        wind_positive(q->lens_quad);
        if (lens_bias != 0) grow_quad(q->lens_quad, lens_bias, q->lens_quad);
        if (redecode_no_worse(det, rview, policy, q->lens_quad, 1, &q->d))
            c->near_frame = 1, c->curve_span = 0; /* no later step should move these corners */
    }
    /* The final profile points precede these corrections, so keep any later geometry winner. */
    if (!q->cut && !c->corrected_border && !c->accepted_clip && !q->accepted_blur) {
        wind_positive(q->curved);
        double curve_move = 0;
        for (int k = 0; k < 4; k++)
            curve_move += fabs(q->curved[k].x - q->finer[k].x) + fabs(q->curved[k].y - q->finer[k].y);
        if (curve_move > NAPA_MOVED_PX && !c->near_frame) {
            if (c->edge_shift != 0) grow_quad(q->curved, c->edge_shift, q->curved);
            redecode_no_worse(det, rview, policy, q->curved, 1, &q->d);
        }
    }
}

static int polish_decoded_corners(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c) {
    if (q->cut) return 0;
    const int W = det->fam.width;
    vec2 local[4];
    double mx = 0, my = 0, side = 0;
    for (int k = 0; k < 4; k++) {
        local[k].x = q->d.corners[2 * k], local[k].y = q->d.corners[2 * k + 1];
        mx += 0.25 * local[k].x, my += 0.25 * local[k].y;
    }
    for (int k = 0; k < 4; k++)
        side += 0.25 * vec_length(local[(k + 1) & 3].x - local[k].x, local[(k + 1) & 3].y - local[k].y);
    const double one_cell = side / W;
    int moved = 0;
    vec2 start[4];
    memcpy(start, local, sizeof start);
    /* Sides that disagree about the border's width set aside the correction for the whole tag, as on a
     * bowed one. A large narrowing still says how far the half level sits from the edge; widening is blur. */
    /* How much each reason to refit applies, from 0 to 1, so a tag near a limit moves part of the way. */
    double straight_weight = 0;
    if (c->whole_share < 1 && q->final_lv.white < NAPA_CLIP_WHITE && c->bias_estimate < NAPA_MAX_BORDER_BIAS) {
        /* An actual narrow border can make the unshifted edges look wrong if the rejected bias
         * is added back here. Carry the payload's evidence into the local refit too. */
        straight_weight = c->payload_agreement * (1 - c->whole_share) * fade(c->bias_estimate, NAPA_LOCAL_BIAS_MIN - NAPA_FADE_BIAS, NAPA_LOCAL_BIAS_MIN + NAPA_FADE_BIAS) * fade(NAPA_MAX_BORDER_BIAS - c->bias_estimate, 0, 0.2) *
                          (1 - fade(q->side_widths_seen[0], NAPA_LOCAL_MAX_WIDTH_RATIO - NAPA_FADE_WIDTH_RATIO, NAPA_LOCAL_MAX_WIDTH_RATIO + NAPA_FADE_WIDTH_RATIO));
        if (straight_weight > 0 && c->measured_bias == 0) c->measured_bias = c->bias_estimate;
    }
    const double bowed_weight = c->near_frame || c->curve_span > NAPA_LOCAL_MAX_BOW ? 0 : fade(c->curve_span, NAPA_CURVED_TAG_MIN - NAPA_FADE_BOW, NAPA_CURVED_TAG_MIN + NAPA_FADE_BOW);
    /* Straight tags whose whole-tag correction stood are already right. */
    const int refittable = !c->near_frame && (bowed_weight > 0 || straight_weight > 0);
    for (int k = 0; k < 4; k++) {
        vec2 fitted;
        corner_sides sides;
        /* corner_out follows q->finer's order and start the decoded order; they differ when the decode rotated. */
        if (c->corner_out[k]) continue;
        if (refittable && measure_corner_sides(start, k, one_cell, &sides)) {
            double weight = bowed_weight;
            if (weight < 1 && straight_weight > 0) {
                const double disagree = straight_weight * fade(corner_sides_offset(rview, start[k], &sides, one_cell, c->measured_bias), NAPA_LOCAL_EDGE_DISAGREE - NAPA_FADE_EDGE, NAPA_LOCAL_EDGE_DISAGREE + NAPA_FADE_EDGE);
                if (disagree > weight) weight = disagree;
            }
            if (weight > 0 && refit_corner(rview, start[k], &sides, one_cell, c->measured_bias, q->edge_w, &fitted)) {
                const double dx = fitted.x - start[k].x, dy = fitted.y - start[k].y;
                /* A small local move can still correct a bowed edge; fade it as bow confidence falls. */
                const double move_weight = fade(vec_length(dx, dy), NAPA_LOCAL_MIN_MOVE - NAPA_FADE_MOVE, NAPA_LOCAL_MIN_MOVE + NAPA_FADE_MOVE);
                weight *= bowed_weight + (1 - bowed_weight) * move_weight;
                if (weight > 0) local[k].x = start[k].x + weight * dx, local[k].y = start[k].y + weight * dy, moved = 1;
                continue;
            }
            if (weight > 0 && bowed_weight < 1) continue;
        }
        if (c->curve_span < NAPA_CURVED_TAG_MIN) continue;
        double px = q->d.corners[2 * k], py = q->d.corners[2 * k + 1], norm = vec_length(px - mx, py - my);
        double ux = (px - mx) / norm, uy = (py - my) / norm;
        vec2 prev = local[(k + 3) & 3], next = local[(k + 1) & 3];
        double ax = next.x - px, ay = next.y - py, bx = prev.x - px, by = prev.y - py;
        double al = vec_length(ax, ay), bl = vec_length(bx, by);
        ax /= al, ay /= al, bx /= bl, by /= bl;
        double white = sample_bilinear(rview, px + 0.2 * one_cell * ux - one_cell * ax, py + 0.2 * one_cell * uy - one_cell * ay);
        double white2 = sample_bilinear(rview, px + 0.2 * one_cell * ux - one_cell * bx, py + 0.2 * one_cell * uy - one_cell * by);
        if (white2 > white) white = white2;
        double inside = sample_bilinear(rview, px - one_cell * ux, py - one_cell * uy);
        if (sample_bilinear(rview, px + one_cell * ux, py + one_cell * uy) >= 0.5 * (inside + white)) continue;
        double nx = px, ny = py;
        if (refine_x_corner(rview, &nx, &ny) && vec_length(nx - px, ny - py) < 3.0) local[k].x = nx, local[k].y = ny, moved = 1;
    }
    if (moved && q->edge_w <= NAPA_POLISH_MAX_EDGE_CELLS * one_cell) redecode_no_worse(det, rview, policy, local, 0, &q->d);
    tone_measure tone;
    int measured = tone_measure_tag(det, rview, &q->d, det->align_corners ? q->side_widths_seen[1] : q->edge_w, det->align_corners, &tone);
    if (measured < 0) return -2;
    if (measured) {
        vec2 sized[4], aligned[4];
        if (tone_corrected_quad(&q->d, &tone, sized)) redecode_no_worse(det, rview, policy, sized, 0, &q->d);
        if (det->align_corners && tone_aligned_quad(rview, &q->d, &tone, aligned))
            redecode_no_worse(det, rview, policy, aligned, 0, &q->d);
    }
    return 0;
}

typedef struct {
    refined_quad q;
    candidate_fit fit;
    vec2 second;
    uint64_t code;
    refinement_result status;
    int provisional;
} refine_attempt;

/* With a one-bit limit, a read may change the early ID only when it is exact and the early read was not. */
static int breaks_one_bit_rule(const decode_policy *p, const napa_detection *d, const napa_detection *early) {
    return p->bit_limit == 1 && (d->hamming > 0 || early->hamming == 0) && d->id != early->id;
}

/* How the refined samples may use the preliminary read in fit_in. *weak_out is set when that read is past the
 * caller's limit and does not seed the compact grid. finer: the refined quad. */
static NAPA_FORCE_INLINE sample_support pick_sample_support(const napa_detector *det, const decode_policy *policy,
                                                            const candidate_fit *fit_in, const vec2 finer[4],
                                                            int *weak_out) {
    const double cells = det->fam.cells;
    /* A lone uncertain cell on a tilted preliminary grid should be
     * measured anew. Axis-aligned sides share their pixel phase. */
    int aligned_single = 1;
    if (compact_search(policy->params) && fit_in->early.hamming == 1 &&
        fit_in->early.hamming > policy->decode_params->max_hamming) {
        for (int k = 0; k < 4; k++) {
            vec2 a = fit_in->fine[k], b = fit_in->fine[(k + 1) & 3];
            if (fmin(fabs(b.x - a.x), fabs(b.y - a.y)) >= 1) aligned_single = 0;
        }
    }
    const int reliable_compact_seed = compact_search(policy->params) && det->fam.nbits == 36 && aligned_single &&
        fit_in->early.hamming <= det->fam.recommended_hamming && fit_in->lv.all_border_dark &&
        fit_in->lv.supported_word;
    /* Low-certainty disagreements on a complete compact rim need not
     * discard contrast calibration. Above the caller's bit limit, its
     * measured word supplies the labels as the geometry is refined. */
    int weak = fit_in->early.hamming > policy->decode_params->max_hamming &&
        !fit_in->lv.compact_grid && !reliable_compact_seed;
    /* An aligned preliminary read has already estimated the shared pixel
     * mixtures without a dictionary. Its measured bits can label the refined
     * samples. On other weak reads fit binary levels to the native pixels. */
    sample_support support = SAMPLE_NORMAL;
    if (weak) support = SAMPLE_WEAK;
    else if (fit_in->early.hamming == 0) support = SAMPLE_EXACT_SEED;
    else if (fit_in->lv.supported_word)
        support = fit_in->early.hamming <= policy->decode_params->max_hamming ? SAMPLE_SUPPORTED_SEED
                                                                                : SAMPLE_PROVISIONAL_SEED;
    if (weak && policy->piece && compact_search(policy->params) && eight_cell(&det->fam)) {
        const double rough_area = fabs(signed_area(fit_in->fine));
        const double refined_area = fabs(signed_area(finer));
        /* At the two-pixel area boundary a subpixel change in fitted side
         * length can switch reconstruction models. An already resolved piece
         * keeps direct samples within one row of payload cells of that boundary. */
        if (rough_area >= 2 * cells * cells && refined_area >= 2 * cells * cells - cells)
            support = SAMPLE_WEAK_RESOLVED;
    }
    *weak_out = weak;
    return support;
}

/* A quad's mean cell size in px, for a tag W cells across. */
static double mean_cell_px(const vec2 q[4], int W) {
    double cell = 0;
    for (int k = 0; k < 4; k++) {
        double ex = q[(k + 1) & 3].x - q[k].x, ey = q[(k + 1) & 3].y - q[k].y;
        cell += sqrt(ex * ex + ey * ey) / (4.0 * W);
    }
    return cell;
}

/* Run the coarse-to-fine side refinement and confirming decode on one image view (either the raw frame or a
 * tone-linearized patch) without mutating the caller's fit. */
static void refine_view_attempt(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                const candidate_fit *fit_in, refine_attempt *att) {
    const double cells = det->fam.cells;
    att->fit = *fit_in;
    att->q.edge_w = att->fit.edge_w;
    att->q.lv = att->fit.lv;
    att->q.cell = mean_cell_px(att->fit.fine, det->fam.width);
    /* Coarse-to-fine: shrink the symmetric window to the previous pass's resolution, but
     * never below the measured edge width, so the whole ramp stays inside it. */
    int ok = 1;
    for (int pass = 0; pass < 5; pass++) {
        double step = 2.0 * att->fit.reach / 14.0;
        double next = 1.5 * step;
        if (next < 1.5) next = 1.5;
        if (next < 1.25 * att->q.edge_w) next = 1.25 * att->q.edge_w;
        /* ...but within half a cell, so the window never reaches the next payload edge. */
        if (next > 0.45 * att->q.cell && 0.45 * att->q.cell >= 1.0) next = 0.45 * att->q.cell;
        if (pass > 0 && (next >= 0.9 * att->fit.reach || step <= 0.35)) break;
        att->fit.reach = next;
        ok = fit_sides(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                       policy->params->min_contrast, 8, &att->q.edge_w, &att->q.lv, cells,
                       &att->fit.frame_sides);
        if (!ok) break;
        memcpy(att->fit.fine, att->q.finer, sizeof att->fit.fine);
    }
    /* One more pass at the converged window, re-centred on the last estimate, with every edge sample. */
    att->q.lens_ok = 0;
    att->q.side_widths_seen[0] = 1; att->q.side_widths_seen[1] = 0;
    att->q.accepted_blur = 0;
    /* Undersized and small (<1.8 px/cell) tags also keep this pass's centre-of-mass sides, decoded below when the
     * crossing fit fails: half-cell crossing probes can drift into neighbouring payload cells. */
    vec2 centred[4];
    const int undersized = policy->bit_limit >= 0;
    const int read_centred = undersized || att->q.cell < NAPA_SMALL_CELL_PX;
    if (ok) {
        if (read_centred)
            ok = fit_sides_alternate_centred(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                                             policy->params->min_contrast, NAPA_FINAL_POINTS, &att->q.edge_w,
                                             &att->q.lv, cells, att->q.alternative, att->q.curved, att->q.lens_quad,
                                             &att->q.lens_ok, att->q.side_widths_seen, &att->fit.frame_sides, centred);
        else
            ok = fit_sides_alternate(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                                     policy->params->min_contrast, NAPA_FINAL_POINTS, &att->q.edge_w,
                                     &att->q.lv, cells, att->q.alternative, att->q.curved, att->q.lens_quad,
                                     &att->q.lens_ok, att->q.side_widths_seen, &att->fit.frame_sides);
    }
    if (!ok) {
        att->status = REFINE_FIT_FAILED;
        return;
    }

    att->q.final_lv.black = 255; att->q.final_lv.white = 0;
    att->q.final_lv.has_model = 0; att->q.final_lv.model_pending = 0;
    att->code = 0;
    att->second = att->q.finer[1];
    int weak;
    const sample_support support = pick_sample_support(det, policy, fit_in, att->q.finer, &weak);
    const uint64_t *prior = &fit_in->early_code;
    if (fit_in->early.hamming >= det->fam.max_hamming) prior = NULL;
    const int repair = policy->bit_limit < 0 && !policy->shadow && !policy->piece &&
        !fit_in->lv.all_border_dark && weak && att->q.cell >= 2 &&
        (!compact_search(policy->params) || (!det->has_camera_gamma && !lens_bends(rview, att->q.finer))) &&
        policy->decode_params->max_hamming < det->fam.recommended_hamming;
    int decoded = decode_sampled_quad(det, rview, att->q.finer, policy->decode_params, 0, &att->q.d,
                                       att->q.side_level, &att->q.final_lv, &att->code, prior,
                                       &fit_in->lv, support,
                                       repair ? SAMPLE_PROVISIONAL_REPAIR : SAMPLE_CALLER_LIMIT, &fit_in->lv.compact);
    if (decoded && (!within_bit_limit(policy, att->q.d.hamming) ||
                    breaks_one_bit_rule(policy, &att->q.d, &att->fit.early)))
        decoded = 0;
    const int pending = decoded && repair && att->q.d.hamming > policy->decode_params->max_hamming;
    if (pending) decoded = 0;
    /* Blur can mix the crossing fit's edge levels so that it fails to decode (or leaves bit errors on an undersized
     * tag). Then the sides fitted against separately fitted black and white light planes are decoded too, and kept
     * when they read the early ID within the limits, with fewer errors than any read already accepted. */
    if ((!decoded || (undersized && att->q.d.hamming > 0)) && !att->fit.frame_sides && att->q.lv.has_model) {
        vec2 alt_q[4];
        memcpy(alt_q, att->q.alternative, sizeof alt_q);
        int alternative_ok = rview->invert || fit_independent_alternate(rview, att->fit.fine, alt_q,
                                    att->fit.reach, policy->params->min_contrast, cells, &att->q.lv);
        if (alternative_ok) {
            wind_positive(alt_q);
            double move = 0;
            for (int k = 0; k < 4; k++)
                move += fabs(alt_q[k].x - att->q.finer[k].x) + fabs(alt_q[k].y - att->q.finer[k].y);
            napa_detection alt_d;
            double alt_side[4];
            edge_levels alt_lv = att->q.final_lv;
            uint64_t alt_code = 0;
            if (move > NAPA_MOVED_PX &&
                decode_sampled_quad(det, rview, alt_q, policy->decode_params, 0, &alt_d, alt_side, &alt_lv,
                                    &alt_code, prior, &fit_in->lv, support, SAMPLE_CALLER_LIMIT,
                                    &fit_in->lv.compact) &&
                alt_d.id == att->fit.early.id && redecode_within_limits(det, policy, alt_d.hamming) &&
                (!decoded || alt_d.hamming < att->q.d.hamming)) {
                att->q.d = alt_d;
                memcpy(att->q.side_level, alt_side, sizeof alt_side);
                att->q.final_lv = alt_lv;
                att->code = alt_code;
                att->q.accepted_blur = 1;
                memcpy(att->q.finer, alt_q, sizeof att->q.finer);
                memcpy(att->q.alternative, alt_q, sizeof att->q.alternative);
                decoded = 1;
            }
        }
    }
    /* Small and undersized tags then decode this pass's centre-of-mass sides if no read is accepted yet (or an
     * undersized read still has bit errors), and keep them on fewer errors. Except on undersized tags they must read
     * the early ID, so a loose Hamming limit cannot switch IDs. */
    if (read_centred && (!decoded || (undersized && att->q.d.hamming > 0)) &&
        memcmp(centred, att->q.finer, sizeof centred) != 0) {
        napa_detection cd;
        double cside[4];
        edge_levels clv = att->q.final_lv;
        uint64_t ccode = 0;
        vec2 rep[4];
        memcpy(rep, centred, sizeof rep);
        int cok = decode_sampled_quad(det, rview, rep, policy->decode_params, 0, &cd, cside, &clv,
                                      &ccode, prior, NULL, support, SAMPLE_CENTRED, &fit_in->lv.compact);
        if (cok && (!within_bit_limit(policy, cd.hamming) || (!undersized && cd.id != att->fit.early.id) ||
                    breaks_one_bit_rule(policy, &cd, &att->fit.early)))
            cok = 0;
        if (cok && (!decoded || cd.hamming < att->q.d.hamming)) {
            att->q.d = cd;
            memcpy(att->q.side_level, cside, sizeof cside);
            att->q.final_lv = clv;
            att->code = ccode;
            memcpy(att->q.finer, rep, sizeof att->q.finer);
            memcpy(att->q.alternative, rep, sizeof att->q.alternative);
            memcpy(att->q.curved, rep, sizeof att->q.curved);
            att->q.lens_ok = 0;
            /* The reported quad is now centred: compare its corner 1 before decoding, so a cut side is only
             * remapped when decoding really reversed the winding. */
            att->second = centred[1];
            decoded = 1;
        }
    }
    /* A provisional word can guide border correction. It must still pass
     * the caller's limit before the result is returned. */
    att->provisional = pending && !decoded;
    if (pending) decoded = 1;
    att->status = decoded ? REFINE_ACCEPTED : REFINE_DECODE_FAILED;
}

/* A long sharp border can bow farther from its chord than the converged gradient
 * window. On each integer row (or column for shallow sides), locate the native
 * light-to-dark crossing. A complete border gives equally spaced observations,
 * so the least-squares basis is the discrete orthogonal polynomial sequence. */
enum { RASTER_SIDE_SAMPLES = 1024 };
/* The native raster fit runs only on tags at least this many px across. */
#define NAPA_RASTER_MIN_PX 96

typedef struct {
    int vertical;
    double center, scale, coeff[5], beta[5];
} raster_curve;

static double raster_value(const raster_curve *s, double along, double *slope) {
    const double u = (along - s->center) * s->scale;
    const double *c = s->coeff;
    *slope = (((4 * c[4] * u + 3 * c[3]) * u + 2 * c[2]) * u + c[1]) * s->scale;
    return (((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0];
}

/* A binary scanline brackets the border to half a pixel on either side.
 * Bound the slope with the first and last observations, then tighten each
 * bound with whichever two pixels violate it most. The midpoint of the two
 * feasible limiting lines is itself feasible, including on digital plateaus. */
static int binary_line(const double *y, int n, double c[5]) {
    double slope_sum = 0, intercept_sum = 0;
    for (int end = -1; end <= 1; end += 2) {
        double slope = (y[n - 1] - y[0] + end) / (n - 1);
        for (int iter = 0;; iter++) {
            int low = 0, high = 0;
            double lo = y[0], hi = y[0];
            for (int i = 1; i < n; i++) {
                double offset = y[i] - slope * i;
                if (offset < lo) lo = offset, low = i;
                if (offset > hi) hi = offset, high = i;
            }
            if (hi - lo <= 1.000001) {
                slope_sum += slope;
                intercept_sum += 0.5 * (lo + hi);
                break;
            }
            if (iter == 16 || (high - low) * end >= 0) return 0;
            slope = (y[high] - y[low] - 1) / (high - low);
        }
    }
    double slope = 0.5 * slope_sum;
    c[0] = 0.5 * intercept_sum + 0.5 * (n - 1) * slope;
    c[1] = 0.5 * n * slope;
    c[2] = c[3] = c[4] = 0;
    return 1;
}

/* Discrete Remez exchange. A binary edge crossing says the true boundary lies anywhere between two
 * adjacent pixel centers. On shallow or nearly diagonal sides, ordinary least
 * squares follows the staircase. Fit the lowest-degree curve lying inside all
 * those intervals by exchanging the alternating extrema of its residual. */
static int fit_binary_edge(const double *sample, int n, double center, double scale,
                           int degree, double coefficients[5]) {
    int at[6], count = degree + 2;
    for (int j = 0; j < count; j++) at[j] = j * (n - 1) / (count - 1);
    for (int iter = 0; iter < 32; iter++) {
        /* Barycentric weights give the alternating error for these extrema. */
        double nodes[6], values[6], num = 0, den = 0;
        for (int j = 0; j < count; j++) nodes[j] = (at[j] - center) * scale;
        for (int j = 0; j < count; j++) {
            double w = 1;
            for (int k = 0; k < count; k++) if (k != j) w /= nodes[j] - nodes[k];
            num += w * sample[at[j]];
            den += j & 1 ? -w : w;
        }
        double amplitude = num / den;
        if (fabs(amplitude) > 0.500001) return 0;
        for (int j = 0; j <= degree; j++)
            values[j] = sample[at[j]] - (j & 1 ? -amplitude : amplitude);
        for (int k = 1; k <= degree; k++)
            for (int j = degree; j >= k; j--)
                values[j] = (values[j] - values[j - 1]) / (nodes[j] - nodes[j - k]);
        /* Convert the interpolating polynomial from divided differences to powers of u. */
        double c[5] = {0};
        c[0] = values[degree];
        for (int j = degree - 1; j >= 0; j--) {
            for (int k = degree - j; k > 0; k--) c[k] = c[k - 1] - nodes[j] * c[k];
            c[0] = values[j] - nodes[j] * c[0];
        }
        double largest = 0;
        int peak = 0;
        for (int i = 0; i < n; i++) {
            double u = (i - center) * scale;
            double err = sample[i] - ((((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0]);
            if (fabs(err) > fabs(largest)) {
                largest = err;
                peak = i;
            }
        }
        if (fabs(largest) <= fabs(amplitude) + 1e-6) {
            memcpy(coefficients, c, sizeof c);
            return 1;
        }
        int j = 0;
        while (j < count && at[j] < peak) j++;
        /* Exchange the extremum of matching sign, preserving alternation. */
        int same = ((largest > 0) == (amplitude > 0)) != (j & 1);
        if (!j && !same) {
            memmove(at + 1, at, (size_t)(count - 1) * sizeof *at);
            at[0] = peak;
        } else if (j == count && same) {
            memmove(at, at + 1, (size_t)(count - 1) * sizeof *at);
            at[count - 1] = peak;
        } else {
            at[same ? j : j - 1] = peak;
        }
    }
    return 0;
}

static int raster_side(const image_view *im, vec2 a, vec2 b, double cells,
                       double black, double white, raster_curve *s) {
    double ax = a.x, ay = a.y, bx = b.x, by = b.y;
    s->vertical = fabs(b.y - a.y) > fabs(b.x - a.x);
    if (s->vertical) {
        ax = a.y, ay = a.x;
        bx = b.y, by = b.x;
    }
    /* The input has positive signed area. On vertical sides the exchanged axes
     * reverse the winding. dir points from the quiet zone into the black ink. */
    int dir = (bx > ax) != s->vertical ? 1 : -1;
    if (bx < ax) {
        double t = ax;
        ax = bx, bx = t;
        t = ay;
        ay = by, by = t;
    }
    double span = bx - ax, cell = span / cells;
    if (span < NAPA_RASTER_MIN_PX || cell < 4 || white - black < 1) return 0;
    int first = (int)ceil(ax + cell * 0.5), last = (int)floor(bx - cell * 0.5);
    /* Bound work on very large images while keeping the sample grid uniform. */
    int step = 1 + (last - first) / RASTER_SIDE_SAMPLES;
    int n = (last - first) / step + 1;
    if (n < 16) return 0;
    last = first + (n - 1) * step;
    s->center = 0.5 * (first + last);
    s->scale = 2.0 / (n * step);
    for (int k = 0; k < 5; k++)
        s->beta[k] = k ? (1.0 - (double)(k * k) / (n * n)) * (k * k) / (4.0 * k * k - 1.0) : 0;
    double norm[5] = {0}, sum[5] = {0}, yy = 0, sample[RASTER_SIDE_SAMPLES];
    int binary = 1;
    double mid = 0.5 * (white + black), contrast = white - black;
    if (im->invert) mid = 255 - mid;
    const int stride = s->vertical ? 1 : im->stride;
    const int limit = s->vertical ? im->w : im->h;
    if (first < 0 || last >= (s->vertical ? im->h : im->w)) return 0;
    const double line_slope = (by - ay) / span;
    int across = (int)(ay + (first - ax) * line_slope);
    const int increasing = im->invert;
    for (int i = 0; i < n; i++) {
        const int along = first + i * step;
        const double line = ay + (along - ax) * line_slope;
        const int lo = (int)floor(line - cell), hi = (int)ceil(line + cell);
        if (lo < 2 || hi >= limit - 2 || across < lo || across > hi) return 0;
        const uint8_t *row = s->vertical ? im->p + (size_t)along * im->stride : im->p + along;
        while (across > lo && across < hi && ((row[(size_t)across * stride] < mid) != increasing)) across -= dir;
        while (across > lo && across < hi && ((row[(size_t)(across + dir) * stride] >= mid) != increasing)) across += dir;
        if (across <= lo || across >= hi) return 0;
        int light = row[(size_t)across * stride], dark = row[(size_t)(across + dir) * stride];
        int outside = row[(size_t)(across - dir) * stride], inside = row[(size_t)(across + 2 * dir) * stride];
        /* Coverage treats each pixel as a mixture of two plateaus. Keep the
         * inferred coverage error below 0.05 pixel at both ends of the ramp. */
        int observed_white = increasing ? 255 - outside : outside;
        int observed_black = increasing ? 255 - inside : inside;
        if (fabs(observed_white - white) + fabs(observed_black - black) > 0.05 * contrast || light == dark) return 0;
        /* The sum of the two mixed pixels estimates their combined light coverage. */
        double coverage = (light + dark - 2.0 * inside) / (outside - inside);
        double y = across + dir * (coverage - 0.5) - line;
        binary &= light == outside && dark == inside;
        sample[i] = y;
        double u = (along - s->center) * s->scale, prev = 0, cur = 1;
        for (int k = 0; k < 5; k++) {
            norm[k] += cur * cur;
            sum[k] += y * cur;
            double next = u * cur - s->beta[k] * prev;
            prev = cur, cur = next;
        }
        yy += y * y;
    }
    for (int k = 0; k < 5; k++) {
        s->coeff[k] = sum[k] / norm[k];
        yy -= sum[k] * s->coeff[k];
    }
    if (yy > 0.25 * n) return 0; /* deviations exceed native-pixel quantization */
    /* Keep higher orders only when their energy exceeds digitization noise: more than 3 log n times the residual
     * variance per order, a BIC-like penalty. */
    for (int k = 4; k >= 2; k--) {
        if (sum[k] * s->coeff[k] > 3.0 * log(n) * fmax(yy / n, 1e-4)) break;
        s->coeff[k] = 0;
    }
    /* Convert the discrete orthogonal coefficients to powers of normalized position. */
    double *c = s->coeff;
    c[0] -= s->beta[1] * c[2] - s->beta[1] * s->beta[3] * c[4];
    c[1] -= (s->beta[1] + s->beta[2]) * c[3];
    c[2] -= (s->beta[1] + s->beta[2] + s->beta[3]) * c[4];
    if (binary && !binary_line(sample, n, c)) {
        for (int degree = 2; degree <= 4; degree++)
            if (fit_binary_edge(sample, n, 0.5 * (n - 1), 2.0 / n, degree, s->coeff)) break;
    }
    /* A short occlusion can dominate a high-order extrapolation at a
     * corner while leaving a small mean residual. Require support along
     * the entire visible edge at native pixel precision. */
    for (int i = 0; i < n; i++) {
        double u = (first + i * step - s->center) * s->scale;
        double pred = (((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0];
        if (fabs(pred - sample[i]) > 0.500001) return 0;
    }
    s->coeff[0] += ay + (s->center - ax) * line_slope;
    s->coeff[1] += line_slope / s->scale;
    return 1;
}

static int raster_quad(const image_view *im, vec2 q[4], double cells, const edge_levels *lv) {
    raster_curve sides[4];
    int bowed = 0;
    for (int k = 0; k < 4; k++) {
        if (!raster_side(im, q[k], q[(k + 1) & 3], cells, lv->black, lv->white, &sides[k])) return 0;
        /* On [-1, 1] the chord midpoint minus the curve midpoint is c2 + c4. */
        bowed |= fabs(sides[k].coeff[2] + sides[k].coeff[4]) > NAPA_CURVED_TAG_MIN;
    }
    if (!bowed) return 0;
    for (int k = 0; k < 4; k++) {
        vec2 p = q[k];
        for (int iter = 0; iter < 6; iter++) {
            double f[2], gx[2], gy[2];
            for (int j = 0; j < 2; j++) {
                raster_curve *s = &sides[(k + 3 + j) & 3];
                double slope, val = raster_value(s, s->vertical ? p.y : p.x, &slope);
                f[j] = (s->vertical ? p.x : p.y) - val;
                gx[j] = s->vertical ? 1 : -slope;
                gy[j] = s->vertical ? -slope : 1;
            }
            if (fabs(f[0]) + fabs(f[1]) < 1e-6) break;
            double cross = gx[0] * gy[1] - gx[1] * gy[0];
            if (fabs(cross) < 0.2 || iter == 5) return 0;
            p.x -= (f[0] * gy[1] - f[1] * gy[0]) / cross;
            p.y -= (gx[0] * f[1] - gx[1] * f[0]) / cross;
            if (!inside_frame(im, p) || fabs(p.x - q[k].x) + fabs(p.y - q[k].y) > 2.0 / (cells * sides[k].scale)) return 0;
        }
        q[k] = p;
    }
    return 1;
}

/* Each visible crossing of a printed ink edge constrains one coordinate of
 * the inverse homography. Collect the crossings once, in native pixels.
 * CLIP_GRID: cells across the tag; CLIP_STEPS: crossings kept; CLIP_REACH: the widest search either side of an
 * edge, in px. */
enum { CLIP_GRID = 8, CLIP_STEPS = 320, CLIP_REACH = 8 };
typedef struct {
    double x, y, strength, line, scale;
    int axis;
} rim_crossing;

typedef struct {
    const image_view *view;
    double H[9], cx, cy, radius, midpoint, contrast;
    rim_crossing points[CLIP_STEPS];
    int count;
} clipped_rim;

static vec2 rim_position(const clipped_rim *rim, int axis, double line, double along) {
    return project(rim->H, axis ? along : line, axis ? line : along);
}

/* Scan across the edge at integer rows or columns, whichever is closer to
 * perpendicular. Keep the nearest native level crossing with the expected
 * polarity and a gradient consistent with the direction of this segment.
 * Limits: segments 1.5-256 px long on tags 3-300 px across (scale); a search half-width of scale / 15 px (about half
 * a cell), 2 to CLIP_REACH; at most 24 rows or columns per segment; gradients above 3 grey levels; a gradient
 * direction within 0.55 (slope) of the segment's, its weight falling to 0 there. */
static void collect_rim_segment(clipped_rim *rim, int axis, double line, double from, double to, int light_before) {
    const image_view *view = rim->view;
    vec2 a = rim_position(rim, axis, line, from), b = rim_position(rim, axis, line, to);
    int vertical = fabs(b.y - a.y) > fabs(b.x - a.x);
    double t0 = vertical ? a.y : a.x, t1 = vertical ? b.y : b.x;
    double z0 = vertical ? a.x : a.y, z1 = vertical ? b.x : b.y;
    double length = fabs(t1 - t0);
    if (!(length > 1.5 && length < 256)) return;
    double slope = (z1 - z0) / (t1 - t0);
    vec2 offset = rim_position(rim, axis, line + .01, (from + to) * .5);
    double normal_scale = ((vertical ? offset.x : offset.y) - z0 - slope * ((vertical ? offset.y : offset.x) - t0)) * 100;
    double scale = fabs(normal_scale);
    if (!(scale > 3 && scale < 300)) return;
    double width = fmin(CLIP_REACH, fmax(2, scale / 15));
    int polarity = (((normal_scale > 0) == light_before) != view->invert) ? 1 : -1;
    int along = vertical ? view->h : view->w, across = vertical ? view->w : view->h;
    ptrdiff_t dt = vertical ? view->stride : 1, dz = vertical ? 1 : view->stride;
    /* Close to a corner, two blurred edges contribute to the same gradient. */
    double trim = fmin(length * .28, 1.7);
    double first = fmax(1, ceil(fmin(t0, t1) + trim)), last = fmin(along - 2, floor(fmax(t0, t1) - trim));
    if (!(first <= last)) return;
    int span = (int)(last - first), step = 1 + span / 24;
    for (int i = 0; i <= span && rim->count < CLIP_STEPS; i += step) {
        int t = (int)first + i;
        double predicted = z0 + (t - t0) * slope;
        double lo = fmax(0, floor(predicted - width)), hi = fmin(across - 2, floor(predicted + width));
        if (!(lo <= hi)) continue;
        double nearest = width + 1, observed = 0, strength = 0;
        for (int j = (int)lo; j <= (int)hi; j++) {
            const uint8_t *p = view->p + (size_t)t * dt + (size_t)j * dz;
            double gradient = p[0] - p[dz];
            if (gradient * polarity <= 3 || (p[0] - rim->midpoint) * polarity < 0 ||
                (rim->midpoint - p[dz]) * polarity < 0) continue;
            double f = (p[0] - rim->midpoint) / gradient, position = j + f;
            /* A sharp pixel records area coverage. When the surrounding
             * samples reach both plateaus, integrate the two crossing pixels. */
            if (j > 0 && j + 2 < across && fabs(gradient) > .4 * rim->contrast) {
                double left = p[-dz], right = p[2 * dz], difference = left - right;
                if (difference * polarity > .94 * rim->contrast && (p[0] - right) * polarity >= 0 &&
                    (left - p[dz]) * polarity >= 0)
                    position = j - .5 + (p[0] + p[dz] - 2 * right) / difference;
            }
            double tangent = (1 - f) * (p[dt] - p[-dt]) + f * (p[dz + dt] - p[dz - dt]);
            double deviation = tangent / (2 * gradient) - slope, distance = fabs(position - predicted);
            if (fabs(deviation) >= .55 || distance >= nearest) continue;
            nearest = distance;
            observed = position;
            strength = fabs(gradient) * (1 - deviation * deviation / (.55 * .55));
        }
        if (strength == 0) continue;
        rim->points[rim->count++] = (rim_crossing){((vertical ? observed : t) - rim->cx) / rim->radius,
            ((vertical ? t : observed) - rim->cy) / rim->radius, strength, line, scale, axis};
    }
}

/* Along each grid line, use transitions attached to the black rim. The
 * first white cell may sit several cells in when the payload touches the
 * border. Adjacent cells with the same transition share one segment. */
static void collect_ink_edges(clipped_rim *rim, const int light[64], int axis) {
    for (int k = 1; k < CLIP_GRID; k++) {
        int signs[8] = {0};
        for (int t = 1; t <= 6; t++) {
            int before = axis ? (k - 1) * 8 + t : t * 8 + k - 1;
            int after = axis ? k * 8 + t : t * 8 + k;
            signs[t] = light[before] - light[after];
        }
        if (k != 1 && k != 7) {
            int left = 1, right = 6;
            while (left < 6 && signs[left + 1] == signs[1]) left++;
            while (right > 1 && signs[right - 1] == signs[6]) right--;
            for (int t = left + 1; t < right; t++) {
                if (!signs[t]) continue;
                int first = signs[t] > 0 ? k : 1, stop = signs[t] > 0 ? 7 : k;
                for (int c = first; c < stop; c++) {
                    if (light[axis ? 8 * c + t : 8 * t + c]) { signs[t] = 0; break; }
                }
            }
        }
        int start = 1, sign = 0;
        for (int t = 1; t <= 7; t++) {
            if (sign == signs[t]) continue;
            if (sign) collect_rim_segment(rim, axis, k / 8.0, start / 8.0, t / 8.0, sign > 0);
            start = t;
            sign = signs[t];
        }
    }
}

/* A short visible sliver cannot establish a side's direction. Give it a
 * weak parallel constraint from the opposite edge, which still has a
 * measured span. Other crossing equations remain free to show perspective. */
static void rim_direction_prior(const clipped_rim *rim, int axis, double prior[2]) {
    double span[2], squared_strength = 0;
    int count[2] = {0};
    vec2 tangent[2];
    for (int end = 0; end < 2; end++) {
        vec2 a = rim_position(rim, axis, end, 0), b = rim_position(rim, axis, end, 1);
        double dx = b.x - a.x, dy = b.y - a.y, length = hypot(dx, dy);
        if (!(length > 1)) return;
        tangent[end] = (vec2){dx / length, dy / length};
        double lo = HUGE_VAL, hi = -HUGE_VAL;
        for (int i = 0; i < rim->count; i++) {
            const rim_crossing *p = &rim->points[i];
            if (p->axis != axis || p->line != end) continue;
            double location = rim->radius * (p->x * tangent[end].x + p->y * tangent[end].y);
            lo = fmin(lo, location);
            hi = fmax(hi, location);
            squared_strength += p->strength * p->strength;
            count[end]++;
        }
        span[end] = fmax(0, hi - lo);
    }
    int longer = span[1] > span[0], shorter = 1 - longer;
    if (count[longer] >= 3 && (count[shorter] < 3 || span[shorter] * CLIP_GRID < span[longer])) {
        /* An edge crossing half the ink contrast in one native pixel is
         * resolved even over a short span. Reserve the prior for broad ramps. */
        double gradient = sqrt(squared_strength / (count[0] + count[1]));
        double weight = fmin(gradient, fmax(0, rim->contrast * .5 - gradient)) * span[longer] * .5;
        prior[0] = weight * tangent[longer].x;
        prior[1] = weight * tangent[longer].y;
    }
}

/* Needs 12 crossings. Five passes: the four after the first down-weight crossings whose residual exceeds 0.80, 0.48,
 * 0.30 and 0.30 px. A measured corner must stay within half the rim radius of its seed. */
static int fit_rim_crossings(const clipped_rim *rim, const vec2 seed[4], vec2 measured[4]) {
    if (rim->count < 12) return 0;
    double prior[2][2] = {{0}}, coeff[8] = {0};
    for (int axis = 0; axis < 2; axis++) rim_direction_prior(rim, axis, prior[axis]);
    /* A point on u = line satisfies (H0 - line*H2) . (x,y,1) = 0.
     * Reweight these cached equations in native pixels to suppress crossings
     * from neighbouring ink. No image samples are taken in this solve. */
    for (int pass = 0; pass < 5; pass++) {
        double system[8][9] = {{0}};
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
            system[6 + i][6 + j] = prior[0][i] * prior[0][j] + prior[1][i] * prior[1][j];
        for (int k = 0; k < rim->count; k++) {
            const rim_crossing *p = &rim->points[k];
            int base = 3 * p->axis, index[5] = {base, base + 1, base + 2, 6, 7};
            double row[5] = {p->x, p->y, 1, -p->line * p->x, -p->line * p->y};
            double weight = p->strength * p->scale;
            if (pass) {
                double z = 1 + coeff[6] * p->x + coeff[7] * p->y;
                double prediction = (coeff[base] * p->x + coeff[base + 1] * p->y + coeff[base + 2]) / z;
                double error = fabs(prediction - p->line) * p->scale;
                double cutoff = pass == 1 ? .80 : pass == 2 ? .48 : .30;
                if (error > cutoff) { double fraction = cutoff / error; weight *= fraction * fraction; }
            }
            weight *= weight;
            for (int i = 0; i < 5; i++) {
                double factor = row[i] * weight;
                for (int j = 0; j < 5; j++) system[index[i]][index[j]] += factor * row[j];
                system[index[i]][8] += factor * p->line;
            }
        }
        if (!solve_linear((double *)system, 8, coeff)) return 0;
    }
    for (int k = 0; k < 4; k++) {
        double u = k == 1 || k == 2, v = k >= 2;
        double a = coeff[0] - u * coeff[6], b = coeff[1] - u * coeff[7];
        double c = coeff[3] - v * coeff[6], d = coeff[4] - v * coeff[7], det = a * d - b * c;
        double x = ((u - coeff[2]) * d - (v - coeff[5]) * b) / det;
        double y = (a * (v - coeff[5]) - c * (u - coeff[2])) / det;
        measured[k] = (vec2){rim->cx + rim->radius * x, rim->cy + rim->radius * y};
        if (!(hypot(measured[k].x - seed[k].x, measured[k].y - seed[k].y) < rim->radius * .5)) return 0;
    }
    return 1;
}

static NAPA_NOINLINE int measure_clipped_rim(const image_view *view, const family_layout *family,
                                             const candidate_fit *fit, vec2 measured[4]) {
    clipped_rim rim;
    vec2 seed[4];
    rim.view = view; rim.cx = rim.cy = rim.radius = 0; rim.count = 0;
    int partial = 0;
    for (int k = 0; k < 4; k++) {
        seed[k] = (vec2){fit->early.corners[2 * k], fit->early.corners[2 * k + 1]};
        partial |= !inside_frame(view, seed[k]);
        rim.cx += .25 * seed[k].x;
        rim.cy += .25 * seed[k].y;
    }
    if (!partial) return 0;
    double longest2 = 0;
    for (int k = 0; k < 4; k++) {
        vec2 a = seed[k], b = seed[(k + 1) & 3];
        rim.radius = fmax(rim.radius, fmax(fabs(rim.cx - a.x), fabs(rim.cy - a.y)));
        longest2 = fmax(longest2, (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
    }
    double black = fit->lv.black, white = fit->lv.white;
    /* Tags 8-256 px across (twice the radius), with at least 20 grey levels between border and margin. */
    if (!(rim.radius > 4 && rim.radius < 128 && white - black >= 20)) return 0;
    /* If even the narrow dimension spans a full profile per cell, the ordinary
     * side estimator resolves the rim directly. Interior cell rounding on a
     * large raster print can otherwise pull the extrapolated corner off it. */
    double area = signed_area(seed), span = 2 * CLIP_REACH * CLIP_GRID;
    if (area * area > span * span * longest2) return 0;
    square_to_quad(seed, rim.H);
    int light[64] = {0};
    uint64_t code = family->codes[fit->early.id];
    for (int k = 0; k < family->nbits; k++) light[family->cell[k]] = (int)(code >> (family->nbits - 1 - k) & 1);
    /* A narrow blurred border contaminates a level taken half a cell away.
     * Include the quiet margin and the adjoining dark cells when visible. */
    for (int axis = 0; axis < 2; axis++) for (int end = 0; end < 2; end++) for (int t = 0; t < 8; t++) {
        double along = (t + .5) / 8, inward = end ? -1 : 1;
        vec2 border = rim_position(&rim, axis, end + inward / 16, along);
        vec2 quiet = rim_position(&rim, axis, end - inward / 16, along);
        vec2 outer = rim_position(&rim, axis, end - 3 * inward / 16, along);
        if (inside_frame(view, border)) black = fmin(black, sample_bilinear(view, border.x, border.y));
        if (inside_frame(view, quiet)) white = fmax(white, sample_bilinear(view, quiet.x, quiet.y));
        if (inside_frame(view, outer)) white = fmax(white, sample_bilinear(view, outer.x, outer.y));
        int inner = end ? 6 : 1;
        if (!light[axis ? 8 * inner + t : 8 * t + inner]) {
            vec2 ink = rim_position(&rim, axis, end + inward / 8, along);
            if (inside_frame(view, ink)) black = fmin(black, sample_bilinear(view, ink.x, ink.y));
        }
    }
    rim.contrast = white - black;
    rim.midpoint = .5 * (black + white);
    if (view->invert) rim.midpoint = 255 - rim.midpoint;
    /* Reserve a native measurement of every visible side before interior
     * transitions consume the bounded sample buffer. */
    for (int axis = 0; axis < 2; axis++) {
        collect_rim_segment(&rim, axis, 0, 0, 1, 1);
        collect_rim_segment(&rim, axis, 1, 0, 1, 0);
    }
    collect_ink_edges(&rim, light, 0);
    collect_ink_edges(&rim, light, 1);
    return fit_rim_crossings(&rim, seed, measured);
}

/* Distances use pixel centres (0 .. size - 1). A fitted side on the
 * physical frame boundary is half a pixel beyond the last centre. */
static double rim_overhang(const image_view *im, double x, double y) {
    return fmax(0, fmax(fmax(-x, x - (im->w - 1)), fmax(-y, y - (im->h - 1))));
}

typedef enum { RIM_UNSUPPORTED, RIM_CORNERS, RIM_PAYLOAD } rim_use;

/* Decide the reading geometry from the fitted rim before inspecting payload
 * intensities. A grazing extrapolation offers little leverage on an uncertain
 * word. A small adjustment also cannot reveal several off-sensor cells. */
static rim_use clipped_rim_use(const image_view *view, const family_layout *family, const candidate_fit *fit,
                               const napa_params *params, const vec2 measured[4]) {
    double depth = 0, prior_depth = 0, movement = 0;
    for (int k = 0; k < 4; k++) {
        double x = fit->early.corners[2*k], y = fit->early.corners[2*k+1];
        depth = fmax(depth, rim_overhang(view, measured[k].x, measured[k].y));
        prior_depth = fmax(prior_depth, rim_overhang(view, x, y));
        movement = fmax(movement, hypot(measured[k].x - x, measured[k].y - y));
    }
    /* Extrapolating an exact seed another full cell beyond the sensor
     * changes payload phase without any new image support there. */
    if (fit->early.hamming == 0 && depth > prior_depth &&
        (depth - prior_depth) * (depth - prior_depth) * CLIP_GRID * CLIP_GRID >= fabs(signed_area(measured)))
        return RIM_UNSUPPORTED;
    if (fit->early.hamming > 1 && depth < 1 && (depth == 0 || prior_depth > .5)) return RIM_CORNERS;
    double H[9];
    square_to_quad(measured, H);
    if (fit->early.hamming > params->max_hamming && movement < 2) {
        int missing = 0;
        for (int y = 1; y < CLIP_GRID - 1; y++) for (int x = 1; x < CLIP_GRID - 1; x++) {
            vec2 p = project(H, (x + .5) / CLIP_GRID, (y + .5) / CLIP_GRID);
            if (!sample_is_observed(view, p.x, p.y) && ++missing > params->max_hamming) return RIM_CORNERS;
        }
    }
    double grid[64], border[28], black, white;
    int dark = read_border(family, view, H, params->min_contrast, grid, border, &black, &white, NULL);
    /* An outline that fails the dark-border measurement supplies neither the
     * payload grid nor the reported corners. */
    if (dark < min_border(family, params->min_border_cells)) return RIM_UNSUPPORTED;
    /* Use the rim to report a small correction to a fully visible exact
     * seed. The ordinary refinement can confirm that word on its own grid. */
    if (fit->early.hamming == 0 && depth == 0 && prior_depth == 0 && movement < 1.0) return RIM_CORNERS;
    return RIM_PAYLOAD;
}

/* Each corner shares a side with independent subpixel crossings when an
 * opposite pair traverses sensor rows or columns. For a single tilted side
 * whose closure error stays within one pixel, require the weakest rim contrast
 * to improve by a full contrast threshold per sample on a corrected word. */
static int native_compact_corners(const image_view *view, const vec2 prior[4], int corrected,
                                  int min_contrast, vec2 measured[4]) {
    /* Fewer than two native pixel areas per cell leaves the rim's phase
     * unresolved. If three corners predict the fourth within half a pixel,
     * the ordinary side fits already agree at native sampling precision. */
    const double warp_x = prior[0].x - prior[1].x + prior[2].x - prior[3].x;
    const double warp_y = prior[0].y - prior[1].y + prior[2].y - prior[3].y;
    const double warp2 = warp_x * warp_x + warp_y * warp_y;
    if (signed_area(prior) >= 2 * CLIP_GRID * CLIP_GRID || warp2 <= 0.25) return 0;
    int tilted = 0;
    for (int k = 0; k < 4; k++) {
        const vec2 a = prior[k], b = prior[(k + 1) & 3];
        if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) >= 1) tilted |= 1 << k;
    }
    const int opposing = (tilted & 5) == 5 || (tilted & 10) == 10;
    if ((!opposing && (!tilted || !corrected)) || !measured_tiny_rim(view, prior, measured, 1)) return 0;
    if (!opposing && warp2 <= 1) {
        double h[9];
        square_to_quad(prior, h);
        const double before = contour_rim_support(view, h, min_contrast);
        square_to_quad(measured, h);
        if (contour_rim_support(view, h, min_contrast) <= before + 8 * min_contrast) return 0;
    }
    /* Each reported vertex already locates the native pixels containing its
     * fitted sides. Apply at most half a pixel of subpixel correction. */
    for (int k = 0; k < 4; k++) {
        const double dx = measured[k].x - prior[k].x, dy = measured[k].y - prior[k].y;
        const double shift = vec_length(dx, dy);
        if (shift > 0.5) {
            measured[k].x = prior[k].x + 0.5 * dx / shift;
            measured[k].y = prior[k].y + 0.5 * dy / shift;
        }
    }
    return 1;
}

static void set_corners(napa_detection *d, const vec2 q[4]) {
    for (int k = 0; k < 4; k++) d->corners[2 * k] = q[k].x, d->corners[2 * k + 1] = q[k].y;
}

static refinement_result refine_decoded_candidate(napa_detector *det, const image_view *view, const decode_policy *policy,
                                    candidate_fit *fit, napa_detection *result, image_view *result_view) {
    const int width = view->w, height = view->h, stride = view->stride;
    const uint8_t *img = view->p;
    vec2 measured_rim[4];
    const rim_use rim = eight_cell(&det->fam) && compact_search(policy->params) &&
        !det->has_camera_gamma && policy->bit_limit < 0 && !lens_bends(view, fit->fine) &&
        measure_clipped_rim(view, &det->fam, fit, measured_rim)
        ? clipped_rim_use(view, &det->fam, fit, policy->decode_params, measured_rim) : RIM_UNSUPPORTED;
    if (rim == RIM_PAYLOAD) {
        if (!decode_quad(det, view, measured_rim, policy->decode_params, 0, result, NULL, NULL, NULL))
            return REFINE_DECODE_FAILED;
        /* A provisional orientation can be wrong. Its visible crossings may
         * still determine the rim: require an exact final word to overturn it. */
        int same = result->id == fit->early.id && result->corners[0] == measured_rim[0].x &&
                   result->corners[1] == measured_rim[0].y;
        if (!same && (result->hamming != 0 || fit->early.hamming <= policy->decode_params->max_hamming))
            return REFINE_DECODE_FAILED;
        *result_view = *view;
        return REFINE_ACCEPTED;
    }
    /* Confirm the word on the initial reading grid. Its canonical order identifies
     * which two measured ink borders meet at each reported vertex. */
    if (!det->has_camera_gamma && !fit->frame_sides &&
        fit->lv.black > NAPA_CLIP_BLACK && fit->lv.white < NAPA_CLIP_WHITE &&
        fabs(fit->early.corners[0] - fit->early.corners[4]) +
        fabs(fit->early.corners[1] - fit->early.corners[5]) >= NAPA_RASTER_MIN_PX) {
        vec2 q[4];
        for (int k = 0; k < 4; k++)
            q[k] = (vec2){fit->early.corners[2 * k], fit->early.corners[2 * k + 1]};
        vec2 reading[4];
        memcpy(reading, q, sizeof reading);
        if (raster_quad(view, q, det->fam.cells, &fit->lv) && !lens_bends(view, q) &&
            decode_quad(det, view, reading, policy->decode_params, 0, result, NULL, NULL, NULL) &&
            result->id == fit->early.id && result->hamming == 0 &&
            result->corners[0] == reading[0].x && result->corners[1] == reading[0].y) {
            set_corners(result, q);
            *result_view = *view;
            return REFINE_ACCEPTED;
        }
    }
    /* An exact undersized tag may correct one bit (small_tag_one_bit): raise its decodes' limit to one. */
    decode_policy one_bit_policy;
    napa_params one_bit;
    if (policy->bit_limit == 0 && policy->decode_params->max_hamming == 0 && small_tag_one_bit(det, policy->params, &fit->early)) {
        one_bit = *policy->decode_params, one_bit.max_hamming = 1;
        one_bit_policy = *policy, one_bit_policy.decode_params = &one_bit, one_bit_policy.bit_limit = 1;
        policy = &one_bit_policy;
    }
    image_view lin_view = *view;
    const image_view *rview = view;
    refine_attempt chosen;
    int try_linear = 0;
    /* With a camera gamma set, refine on a tone-linearized copy of the tag's own rectangle: blur is linear in light,
     * so edges there sit where the fits expect. A tag too dark to clear the contrast floor in linear terms stays raw. */
    if (det->has_camera_gamma && linear_contrast_enough(det, &fit->lv, policy->params)) {
        const double cell = mean_cell_px(fit->fine, det->fam.width);
        double x0 = fit->fine[0].x, x1 = fit->fine[0].x, y0 = fit->fine[0].y, y1 = fit->fine[0].y;
        for (int k = 1; k < 4; k++) {
            if (fit->fine[k].x < x0) x0 = fit->fine[k].x;
            if (fit->fine[k].x > x1) x1 = fit->fine[k].x;
            if (fit->fine[k].y < y0) y0 = fit->fine[k].y;
            if (fit->fine[k].y > y1) y1 = fit->fine[k].y;
        }
        const double margin = NAPA_LINEAR_MARGIN_CELLS * cell + NAPA_LINEAR_MARGIN_PIXELS;
        int ix0 = (int)(x0 - margin), ix1 = (int)(x1 + margin) + 1, iy0 = (int)(y0 - margin), iy1 = (int)(y1 + margin) + 1;
        if (ix0 < 0) ix0 = 0;
        if (iy0 < 0) iy0 = 0;
        if (ix1 > width - 1) ix1 = width - 1;
        if (iy1 > height - 1) iy1 = height - 1;
        if (det->linear_capacity < (size_t)width * height) {
            free(det->linear_frame);
            det->linear_frame = (uint8_t *)calloc((size_t)width * height, 1);
            det->linear_capacity = det->linear_frame != NULL ? (size_t)width * height : 0;
            if (det->linear_frame == NULL) return REFINE_NO_MEMORY;
        }
        if (ix1 > ix0 && iy1 > iy0) {
            for (int y = iy0; y <= iy1; y++) {
                const uint8_t *src = img + (size_t)y * stride;
                uint8_t *dst = det->linear_frame + (size_t)y * width;
                for (int x = ix0; x <= ix1; x++) dst[x] = det->linearize[src[x]];
            }
            lin_view.p = det->linear_frame, lin_view.stride = width;
            try_linear = 1;
        }
    }
    if (try_linear) {
        refine_view_attempt(det, &lin_view, policy, fit, &chosen);
        rview = &lin_view;
        /* Keep the linearized read unless it failed or an undersized tag needed a corrected bit: then the raw frame
         * is refined too, and its read is kept if it is the only one or is exact. */
        if (chosen.status != REFINE_ACCEPTED || (policy->bit_limit == 1 && chosen.q.d.hamming > 0)) {
            refine_attempt raw_att;
            refine_view_attempt(det, view, policy, fit, &raw_att);
            if (raw_att.status == REFINE_ACCEPTED && (chosen.status != REFINE_ACCEPTED || raw_att.q.d.hamming == 0))
                chosen = raw_att, rview = view;
            else if (chosen.status != REFINE_ACCEPTED)
                return raw_att.status;
        }
    } else {
        refine_view_attempt(det, view, policy, fit, &chosen);
        if (chosen.status != REFINE_ACCEPTED) return chosen.status;
    }
    refined_quad q = chosen.q;
    *fit = chosen.fit;
    /* An undersized tag read exactly stays exact: no later repair may settle for a one-bit match, on any ID. */
    if (policy->bit_limit == 1 && q.d.hamming == 0) {
        one_bit.max_hamming = 0;
        one_bit_policy.bit_limit = 0;
    }
    /* A side on the frame edge stands in for a cut-off one: measure where its corners really are. Decoding
     * may have reversed the winding (swapped corners 1 and 3), which reverses the side order. */
    q.cut = fit->frame_sides;
    if (q.cut && (q.finer[1].x != chosen.second.x || q.finer[1].y != chosen.second.y))
        q.cut = (q.cut & 1) << 3 | (q.cut & 2) << 1 | (q.cut & 4) >> 1 | (q.cut & 8) >> 3;
    if (q.cut) {
        vec2 extended[4];
        napa_detection d1;
        if (!extend_cut_sides(&det->fam, rview, q.finer, q.cut, chosen.code, q.final_lv.black, q.final_lv.white, extended) ||
            !decode_quad(det, rview, extended, policy->decode_params, 0, &d1, NULL, NULL, NULL) ||
            !within_bit_limit(policy, d1.hamming) || d1.id != q.d.id) {
            return REFINE_CUT_FAILED;
        }
        q.d = d1;
        memcpy(q.finer, extended, sizeof q.finer);
    }
    border_correction correction;
    correct_border_geometry(det, rview, policy, &q, &correction);
    select_curve_geometry(det, rview, policy, &q, &correction);
    if (polish_decoded_corners(det, rview, policy, &q, &correction) < 0) return REFINE_NO_MEMORY;
    if (chosen.provisional &&
        (q.d.hamming > policy->decode_params->max_hamming || q.d.id != fit->early.id))
        return REFINE_DECODE_FAILED;
    *result_view = *rview;
    *result = q.d;
    if (!q.cut && (compact_search(policy->params) || q.cell < NAPA_SMALL_CELL_PX) && eight_cell(&det->fam)) {
        vec2 prior[4], sample[4], measured[4];
        for (int k = 0; k < 4; k++) prior[k] = (vec2){result->corners[2*k], result->corners[2*k+1]};
        int oblique = 0, outside = 0;
        for (int k = 0; k < 4; k++) outside += !sample_is_observed(rview, prior[k].x, prior[k].y);
        /* When the border is narrower than two pixels, an axis-aligned rim's
         * outer pixel row still gives uniform coverage. In small-tag mode use
         * it when the ordinary fit fails half-pixel parallelogram closure. */
        const double warp_x = prior[0].x - prior[1].x + prior[2].x - prior[3].x;
        const double warp_y = prior[0].y - prior[1].y + prior[2].y - prior[3].y;
        /* Rim measurements assume linear light: with a camera gamma that is
         * the linearized view only. */
        const int linear_light = !det->has_camera_gamma || rview == &lin_view;
        const int bent = compact_search(policy->params) && lens_bends(rview, prior);
        const int raster_eligible = !compact_search(policy->params) ||
            (!bent && linear_light && warp_x * warp_x + warp_y * warp_y > 0.25);
        int raster = raster_eligible && q.cell < NAPA_SMALL_CELL_PX && !outside &&
                     compact_raster_quad(rview, prior, measured, q.final_lv.black, q.final_lv.white);
        const int compact = compact_search(policy->params) && tiny_sampling_quad(prior, sample, &oblique, 0, 0);
        /* Wider cells already have resolved crossings on the linearized
         * image. A clipped corner alone does not call for the compact fit. */
        const int clipped_compact = outside == 1 && (rview != &lin_view || compact);
        const int native = !raster && compact && !oblique && !outside && !bent && linear_light &&
            native_compact_corners(rview, prior, q.d.hamming > 0, policy->params->min_contrast, measured);
        if (raster || native || (compact_search(policy->params) && ((compact && oblique) || clipped_compact) &&
            measured_tiny_rim(rview, prior, measured, 1)))
            set_corners(result, measured);
    }
    /* The ordinary read can confirm the preliminary ID on its own geometry.
     * Report the crossing fit in the orientation of the confirmed word. */
    if (rim == RIM_CORNERS && result->id == fit->early.id) {
        int first = 0;
        double nearest = HUGE_VAL;
        for (int k = 0; k < 4; k++) {
            double d = hypot(result->corners[0] - measured_rim[k].x, result->corners[1] - measured_rim[k].y);
            if (d < nearest) nearest = d, first = k;
        }
        for (int k = 0; k < 4; k++) {
            vec2 p = measured_rim[(first + k) & 3];
            result->corners[2*k] = p.x;
            result->corners[2*k+1] = p.y;
        }
    }
    return REFINE_ACCEPTED;
}
