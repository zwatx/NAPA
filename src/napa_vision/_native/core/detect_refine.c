/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

typedef struct {
    vec2 finer[4], alternative[4], curved[4], lens_quad[4];
    double edge_w, cell, side_widths_seen[2], side_level[4];
    edge_levels lv, final_lv;
    int lens_ok, cut, accepted_blur;
    int weighed;
    napa_detection d;
} refined_quad;

typedef struct {
    int corrected_border, accepted_clip, accepted_curve, near_frame, corner_out[4];
    double edge_shift, measured_bias, whole_share, bias_estimate, payload_agreement, accepted_border_level, curve_span,
        raw_curve_span;
} border_correction;

#define NAPA_END_WHITE 0.6
#define NAPA_MOVED_PX 0.02
#define NAPA_MAX_BORDER_BIAS 1.5

static double refit_reach(double edge_w) { return 1.25 * edge_w > 1.5 ? 1.25 * edge_w : 1.5; }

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
            const double pair = whiter && cell[1] + cell[2] > cell[0] + cell[1] ? cell[1] + cell[2] : cell[0] + cell[1];
            levels[k][e] = (0.5 * pair - black) / (white - black);
        }
    return 1;
}

static const int corner_ends[4][2][2] = {{{0, 0}, {3, 0}}, {{0, 1}, {1, 0}}, {{1, 1}, {2, 1}}, {{2, 0}, {3, 1}}};

static double corner_end_level(double levels[4][2], int corner, const int across[2]) {
    double level = 0;
    for (int j = 0; j < 2; j++) {
        const double v = levels[corner_ends[corner][j][0]][corner_ends[corner][j][1]];
        if (across[j] && v > level) level = v;
    }
    return level;
}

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

static NAPA_FORCE_INLINE void repair_white_corners(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                                  refined_quad *q, border_correction *c, int bad) {
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    const refined_quad before_ends = *q;
    const border_correction before_c = *c;
    for (int rep = 0; rep < 3 && !q->cut && bad != 15; rep++) {
        double levels[4][2], end_white = NAPA_END_WHITE;
        int corner = -1;
        if (q->final_lv.all_border_dark) break;
        if (side_end_levels(&det->fam, rview, q->finer, policy->params->min_contrast, 0, levels, NULL))
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 2; j++)
                    if (levels[corner_ends[k][j][0]][corner_ends[k][j][1]] > end_white)
                        end_white = levels[corner_ends[k][j][0]][corner_ends[k][j][1]], corner = k;
        if (corner < 0) break;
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
        memcpy(q->alternative, fixed, sizeof q->alternative);
        memcpy(q->curved, fixed, sizeof q->curved);
        q->lens_ok = 0;
    }
    if (q->d.hamming > before_ends.d.hamming) *q = before_ends, *c = before_c;
}

static int straight_fit(const refined_quad *q) {
    vec2 bowed[4];
    memcpy(bowed, q->curved, sizeof bowed);
    wind_positive(bowed);
    for (int k = 0; k < 4; k++)
        if (vec_length(bowed[k].x - q->finer[k].x, bowed[k].y - q->finer[k].y) >= NAPA_CURVED_TAG_MIN) return 0;
    return 1;
}

/* Range of the levels of every black cell, border and payload, over the tag's contrast (near 0 under even light).
 * Also reports the darkest white read: the quiet zone and the payload's white cells. */
static double exposure_spread(const family_layout *L, const image_view *im, const napa_detection *d, double white,
                              double *darkest_white) {
    double H[9], grid[256], blacks[64 + 64], whites[4 * 16 + 4 + 64], black, ignored, bu[64], bv[64], wu[64], wv[64];
    vec2 q[4];
    *darkest_white = 0;
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1];
    square_to_quad(q, H);
    if (read_border(L, im, H, 0, grid, blacks, &black, &ignored, whites) < 0 || !(white > black)) return HUGE_VAL;
    int nb = 4 * L->width - 4, nw = 4 * L->width + 4, dark = 0, light = 0;
    const uint64_t code = L->codes[d->id];
    for (int k = 0; k < L->nbits; k++) {
        const double u = L->cell_center[L->cell[k] % L->grid + 1], v = L->cell_center[L->cell[k] / L->grid + 1];
        if (code >> (L->nbits - 1 - k) & 1) wu[light] = u, wv[light++] = v;
        else bu[dark] = u, bv[dark++] = v;
    }
    sample_points(im, H, bu, bv, dark, blacks + nb);
    sample_points(im, H, wu, wv, light, whites + nw);
    nb += dark, nw += light;
    double lo = blacks[0], hi = blacks[0];
    for (int i = 1; i < nb; i++) {
        if (blacks[i] < lo) lo = blacks[i];
        if (blacks[i] > hi) hi = blacks[i];
    }
    *darkest_white = whites[0];
    for (int i = 1; i < nw; i++)
        if (whites[i] < *darkest_white) *darkest_white = whites[i];
    return (hi - lo) / (white - black);
}

static NAPA_FORCE_INLINE void undo_border_bias(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                              refined_quad *q, border_correction *c) {
    c->bias_estimate = 0;
    if (!q->cut) {
        double disagreement = 0, thin_cell = 0, least_side = 0;
        const int samples = border_bias(&det->fam, rview, q->finer, q->final_lv.black, q->final_lv.white, &c->bias_estimate,
                                        &disagreement, &thin_cell, &least_side);
        if (2 * fabs(c->bias_estimate) >= thin_cell) c->bias_estimate = 0;
        const double delta = c->bias_estimate;
        const int clipped = q->final_lv.white >= NAPA_CLIP_WHITE || q->final_lv.black <= NAPA_CLIP_BLACK;
        const double enough_bias = samples >= 4 && fabs(delta) < NAPA_MAX_BORDER_BIAS
            ? (clipped ? fade(fabs(delta), 0.02 - NAPA_FADE_CLIPPED_BIAS, 0.02 + NAPA_FADE_CLIPPED_BIAS)
                       : fade(delta, 0.1 - NAPA_FADE_BIAS_STEP, 0.1 + NAPA_FADE_BIAS_STEP))
            : 0;
        double share = enough_bias * (1 - fade(disagreement, 1 - NAPA_FADE_AGREEMENT, 1 + NAPA_FADE_AGREEMENT));
        const int check_clipped_payload = q->final_lv.white >= NAPA_CLIP_WHITE && q->final_lv.black > NAPA_CLIP_BLACK && delta > 0 && enough_bias > 0;
        double payload_delta = 0;
        if ((share > 0 || check_clipped_payload) && straight_fit(q) &&
            payload_bias(&det->fam, rview, q->finer, q->final_lv.black, q->final_lv.white, &payload_delta)) {
            const double agreement = fade(payload_delta / delta, 0.25, 0.75);
            share *= agreement;
            if (check_clipped_payload) {
                const double clip_override = enough_bias * fade(payload_delta / delta, 0.75, 1.0);
                if (clip_override > share) share = clip_override;
                /* Under one exposure all around the tag, clipped white spreads into every black edge by the same
                 * amount, and the payload's estimate and each side's of the border measure that one shift. The share
                 * may then rise to what all of them support, but never lowers what is already applied. A shadow, side
                 * light or glare breaks that premise where it leaves a white unclipped or lights the black unevenly,
                 * and keeps the faded share.
                 * The rise is only for a border profile that samples its edges coarsely, in steps of a third of an edge
                 * width or more: its side estimates then scatter about the one shift. A profile that resolves its edges
                 * reads real differences between sides, from uneven light or blur, which the faded share already weighs. */
                const double supported = enough_bias * (payload_delta < least_side ? payload_delta : least_side) / delta;
                const double profile_step = 2 * q->cell / (BORDER_PROFILE_SAMPLES - 1);
                const double coarse = fade(profile_step, 0.3 * q->edge_w, 0.4 * q->edge_w);
                if (supported > share && coarse > 0) {
                    double darkest_white;
                    const double spread = exposure_spread(&det->fam, rview, &q->d, q->final_lv.white, &darkest_white);
                    share += coarse * (1 - fade(spread, 0.06, 0.12)) *
                             fade(darkest_white, NAPA_CLIP_WHITE - 10, NAPA_CLIP_WHITE) * (supported - share);
                }
            }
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

static NAPA_FORCE_INLINE void accept_alternative_fit(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                                    refined_quad *q, const border_correction *c) {
    wind_positive(q->alternative);
    double alternate_move = 0;
    for (int k = 0; k < 4; k++) alternate_move += fabs(q->alternative[k].x - q->finer[k].x) + fabs(q->alternative[k].y - q->finer[k].y);
    if (!q->cut && alternate_move > NAPA_MOVED_PX && q->final_lv.white < NAPA_CLIP_WHITE && q->final_lv.black > NAPA_CLIP_BLACK) {
        napa_detection refined;
        double alternative_border[4];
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
    c->edge_shift = 0;
    c->measured_bias = 0; c->whole_share = 0; c->payload_agreement = 1;
    const int bad = shift_white_sides(det, rview, policy, q, c);
    repair_white_corners(det, rview, policy, q, c, bad);
    undo_border_bias(det, rview, policy, q, c);
    accept_alternative_fit(det, rview, policy, q, c);
}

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
    c->accepted_curve = 0;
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
    c->raw_curve_span = c->curve_span;
    if (clear_span >= NAPA_CURVED_TAG_MIN) c->near_frame = 0;
    if (c->curve_span >= NAPA_CURVED_TAG_MIN) {
        int moved_corners = 0;
        for (int k = 0; k < 4; k++) moved_corners += span[k] >= NAPA_BOW_MIN_SHARE * c->curve_span;
        if (moved_corners < 3 && c->curve_span > NAPA_BOW_LOPSIDED_CELLS * q->cell) c->curve_span = 0;
    }
    if (q->cut) c->near_frame = 1;
    if (c->near_frame) c->curve_span = 0;
    if (!q->cut && q->lens_ok) {
        double lens_bias = c->measured_bias;
        if (lens_bias == 0 && q->final_lv.white < NAPA_CLIP_WHITE && c->bias_estimate >= NAPA_LOCAL_BIAS_MIN && c->bias_estimate < NAPA_MAX_BORDER_BIAS) lens_bias = c->bias_estimate;
        wind_positive(q->lens_quad);
        if (lens_bias != 0) grow_quad(q->lens_quad, lens_bias, q->lens_quad);
        if (redecode_no_worse(det, rview, policy, q->lens_quad, 1, &q->d))
            c->near_frame = 1, c->curve_span = 0;
    }
    if (!q->cut && !c->corrected_border && !c->accepted_clip && !q->accepted_blur) {
        wind_positive(q->curved);
        double curve_move = 0;
        for (int k = 0; k < 4; k++)
            curve_move += fabs(q->curved[k].x - q->finer[k].x) + fabs(q->curved[k].y - q->finer[k].y);
        if (curve_move > NAPA_MOVED_PX && !c->near_frame) {
            if (c->edge_shift != 0) grow_quad(q->curved, c->edge_shift, q->curved);
            c->accepted_curve = redecode_no_worse(det, rview, policy, q->curved, 1, &q->d);
        }
    }
}

static int nearest_corner(const vec2 quad[4], vec2 p) {
    int best = 0;
    for (int k = 1; k < 4; k++)
        if (vec_length(quad[k].x - p.x, quad[k].y - p.y) < vec_length(quad[best].x - p.x, quad[best].y - p.y)) best = k;
    return best;
}

static int clamp_pixel(double v, int last) { return !(v > 0) ? 0 : v >= last ? last : (int)v; }

static void margin_box(const image_view *view, const vec2 quad[4], double margin, int box[4]) {
    double x0 = quad[0].x, x1 = quad[0].x, y0 = quad[0].y, y1 = quad[0].y;
    for (int k = 1; k < 4; k++) {
        if (quad[k].x < x0) x0 = quad[k].x;
        if (quad[k].x > x1) x1 = quad[k].x;
        if (quad[k].y < y0) y0 = quad[k].y;
        if (quad[k].y > y1) y1 = quad[k].y;
    }
    box[0] = clamp_pixel(x0 - margin, view->w - 1), box[2] = clamp_pixel(x1 + margin + 1, view->w - 1);
    box[1] = clamp_pixel(y0 - margin, view->h - 1), box[3] = clamp_pixel(y1 + margin + 1, view->h - 1);
}

/* row[x] = lut[src[x]] for x in [0, n). */
static void map_row(const uint8_t *NAPA_RESTRICT src, const uint8_t lut[256], uint8_t *NAPA_RESTRICT row, int n) {
    int x = 0;
#ifdef NAPA_NEON64_LE
    /* A quarter of the table at a time: an index past a quarter's end leaves the byte as the other quarters set it. */
    uint8x16x4_t t[4];
    for (int k = 0; k < 16; k++) t[k / 4].val[k % 4] = vld1q_u8(lut + 16 * k);
    const uint8x16_t quarter = vdupq_n_u8(64);
    for (; x + 16 <= n; x += 16) {
        const uint8x16_t a = vld1q_u8(src + x), b = vsubq_u8(a, quarter), c = vsubq_u8(b, quarter);
        const uint8x16_t low = vqtbx4q_u8(vqtbl4q_u8(t[0], a), t[1], b);
        vst1q_u8(row + x, vqtbx4q_u8(vqtbx4q_u8(low, t[2], c), t[3], vsubq_u8(c, quarter)));
    }
#endif
    for (; x < n; x++) row[x] = lut[src[x]];
}

static void map_box(const image_view *view, const int box[4], const uint8_t lut[256], uint8_t *dst, int stride) {
    for (int y = box[1]; y <= box[3]; y++)
        map_row(view->p + (size_t)y * view->stride + box[0], lut, dst + (size_t)(y - box[1]) * stride,
                box[2] - box[0] + 1);
}

static int make_gamma_crop(const image_view *view, const vec2 quad[4], double margin, const uint8_t lut[256],
                           image_view *out_view, napa_lens *lens_copy, uint8_t **out_buf, int *out_ix0,
                           int *out_iy0) {
    int box[4];
    margin_box(view, quad, margin, box);
    const int ix0 = box[0], iy0 = box[1], cw = box[2] - ix0 + 1, ch = box[3] - iy0 + 1;
    if (cw < 8 || ch < 8) return 0;
    uint8_t *buf = (uint8_t *)malloc((size_t)cw * (size_t)ch);
    if (buf == NULL) return -2;
    map_box(view, box, lut, buf, cw);
    *out_view = *view;
    out_view->frame_w = view->frame_w ? view->frame_w : view->w;
    out_view->frame_h = view->frame_h ? view->frame_h : view->h;
    out_view->p = buf, out_view->w = cw, out_view->h = ch, out_view->stride = cw;
    out_view->frame_x += ix0, out_view->frame_y += iy0;
    if (view->lens != NULL) {
        *lens_copy = *view->lens;
        lens_copy->cx -= ix0, lens_copy->cy -= iy0;
        lens_copy->memo = NULL, lens_copy->replay = NULL;
        out_view->lens = lens_copy;
    }
    *out_buf = buf, *out_ix0 = ix0, *out_iy0 = iy0;
    return 1;
}

static const double tone_log_lut[256] = {
    0, -5.5412635451584258, -4.8481163645984813, -4.4426512564903167,
    -4.1549691840385359, -3.9318256327243257, -3.7495040759303713, -3.5953533961031128,
    -3.46182200347859, -3.3440389678222067, -3.2386784521643803, -3.1433682723600556,
    -3.0563568953704259, -2.9763141876968895, -2.9022062155431674, -2.8332133440562162,
    -2.7686748229186451, -2.7080502011022101, -2.6508917872622613, -2.5968245659919855,
    -2.5455312716044354, -2.4967411074350032, -2.4502210918001102, -2.4057693292292766,
    -2.3632097148104805, -2.3223877202902252, -2.2831670071369441, -2.2454266791540971,
    -2.2090590349832224, -2.1739677151719521, -2.1400661634962708, -2.10727634067328,
    -2.0755276423586997, -2.044755983691946, -2.0149030205422647, -1.9859154836690123,
    -1.9577446067023161, -1.9303456325142017, -1.9036773854320403, -1.8777018990287797,
    -1.85238409104449, -1.8276914784541183, -1.8035939268750578, -1.7800634294648636,
    -1.757073911240165, -1.7346010553881064, -1.7126221486693312, -1.6911159434483676,
    -1.6700625342505353, -1.6494432470477995, -1.62924053973028, -1.6094379124341003,
    -1.5900198265769987, -1.5709716316063043, -1.5522794985941517, -1.5339303599259551,
    -1.515911854423277, -1.498212277323876, -1.4808205346120069, -1.4637261012527067,
    -1.4469189829363254, -1.4303896809851149, -1.4141291601133346, -1.3981288187668934,
    -1.3823804617987543, -1.3668762752627892, -1.3516088031320006, -1.3365709257674601,
    -1.3217558399823195, -1.3071570405611668, -1.2927683031090671, -1.2785836681171108,
    -1.2645974261423709, -1.2508041040100351, -1.2371984519542563, -1.2237754316221157,
    -1.2105302048720952, -1.1974581233047423, -1.1845547184688343, -1.1718156926914047,
    -1.1592369104845446, -1.1468143904859875, -1.1345442978941729, -1.1224229373618282,
    -1.1104467463151124, -1.0986122886681098, -1.0869162489049184, -1.0753554265038425,
    -1.0639267306802198, -1.0526271754262864, -1.041453874828161, -1.030404038641576,
    -1.0194749681093858, -1.0086640520051704, -0.99796876288842218, -0.98738665355788524,
    -0.9769153536905899, -0.96655256665504341, -0.95629606648785415, -0.94614369502383622,
    -0.93609335917033476, -0.92614302831716677, -0.916290731874155, -0.90653455692879037,
    -0.89687264601705352, -0.88730319500090282, -0.87782445104635898, -0.86843471069652001,
    -0.85913231803420653, -0.84991566292928256, -0.84078317936600988, -0.83173334384609199,
    -0.82276467386333163, -0.81387572644608563, -0.80506509676393068, -0.79633141679517605,
    -0.78767335405206151, -0.77908961036067004, -0.77057892069276135, -0.76214005204689672,
    -0.7537718023763802, -0.74547299956168511, -0.73724250042516959, -0.72907918978600861,
    -0.72098197955338927, -0.71294980785612505, -0.70498163820694815, -0.69707645869983481,
    -0.689233281238809, -0.68145114079675406, -0.67372909470284381, -0.66606622195727472,
    -0.65846162257205521, -0.65091441693667229, -0.64342374520751477, -0.63598876671999671,
    -0.62860865942237409, -0.62128261933030127, -0.61400986000122149, -0.60678961202773452,
    -0.5996211225491217, -0.59250365478025779, -0.58543648755716537, -0.57841891489851882,
    -0.57145024558242552, -0.5645298027378518, -0.55765692345008977, -0.55083095837968998,
    -0.54405127139431098, -0.53731723921296692, -0.53062825106217038, -0.52398370834350183,
    -0.51738302431214978, -0.51082562376599072, -0.50431094274479704, -0.49783842823917962,
    -0.49140753790888902, -0.48501773981011803, -0.47866851213145933, -0.47235934293819459,
    -0.46608972992459924, -0.45985918017396321, -0.45366720992604215, -0.4475133443516639,
    -0.44139711733422765, -0.4353180712578455, -0.4292757568018829, -0.42326973274167101,
    -0.41729956575516725, -0.4113648302353527, -0.40546510810816444, -0.3995999886557664,
    -0.39376906834497305, -0.38797195066064716, -0.38220824594389707, -0.3764775712349121,
    -0.37077955012027436, -0.36511381258459702, -0.35947999486634108, -0.35387773931767125,
    -0.3483066942682157, -0.34276651389260038, -0.33725685808163075, -0.3317773923170052,
    -0.32632778754944053, -0.32090772008010138, -0.31551687144522494, -0.31015492830383962,
    -0.30482158232847689, -0.29951653009878371, -0.29423947299793995, -0.28899011711179629,
    -0.28376817313064462, -0.27857335625354063, -0.27340538609509807, -0.26826398659467943,
    -0.26314888592790886, -0.25805981642043763, -0.25299651446389088, -0.24795872043393374,
    -0.24294617861038947, -0.23795863709935042, -0.23299584775722143, -0.22805756611663888,
    -0.22314355131420971, -0.21825356602001794, -0.21338737636884506, -0.20854475189305707,
    -0.20372546545710818, -0.19892929319361519, -0.19415601444095751, -0.18940541168235972,
    -0.18467727048641364, -0.17997137944900099, -0.17528753013657464, -0.17062551703076334,
    -0.16598513747426116, -0.16136619161796661, -0.15676848236933719, -0.15219181534192538,
    -0.14763599880606457, -0.1431008436406733, -0.13858616328614667, -0.13409177369830738,
    -0.12961749330338632, -0.12516314295400605, -0.12072854588614032, -0.11631352767702353,
    -0.11191791620398533, -0.10754154160418647, -0.10318423623523075, -0.098845834636632601,
    -0.0945261734921162, -0.090225091592725612, -0.085942429800724765, -0.081678031014267238,
    -0.077431740132816035, -0.073203404023294935, -0.068992871486951435, -0.064799993226915473,
    -0.060624621816434854, -0.056466611667771179, -0.052325819001739791, -0.048202101817877749,
    -0.044095319865224233, -0.04000533461369913, -0.035932009226063329, -0.031875208530448951,
    -0.027834798993443988, -0.023810648693718559, -0.019802627296179754, -0.015810606026642315,
    -0.011834457647002796, -0.007874056430905883, -0.0039292781398895501, 0
};

typedef struct {
    int soft;
    soft_candidate *probe;
    image_view view;
    napa_lens lens;
} trial_scope;

static void begin_trial(napa_detector *det, const image_view *view, trial_scope *t) {
    t->soft = det->soft_capturing, t->probe = det->grid_probe, t->view = *view;
    det->soft_capturing = 0, det->grid_probe = NULL;
    if (view->lens != NULL) t->lens = *view->lens, t->lens.memo = NULL, t->lens.replay = NULL, t->view.lens = &t->lens;
}

static void end_trial(napa_detector *det, const trial_scope *t) {
    det->soft_capturing = t->soft, det->grid_probe = t->probe;
}

static NAPA_NOINLINE int tone_linearized_quad(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                              const napa_detection *d, const tone_measure *m, double tone_w,
                                              vec2 out[4], double *max_move_out) {
    const double gamma = tone_estimate_gamma(m);
    if (!(gamma > 0)) return 0;
    const napa_params *params = policy->params;
    const double cells = det->fam.cells;
    uint8_t lut[256];
    lut[0] = 0;
    for (int v = 1; v < 256; v++) lut[v] = (uint8_t)(255.0 * portable_exp(gamma * tone_log_lut[v]) + 0.5);
    const double black = m->raw_mean + m->raw_sigma * m->tone[0];
    const double white = m->raw_mean + m->raw_sigma * (m->tone[0] + m->tone[1] + m->tone[2]);
    if (!linear_contrast_enough(lut, black, white, params)) return 0;
    vec2 seed[4];
    for (int k = 0; k < 4; k++) seed[k] = (vec2){d->corners[2 * k], d->corners[2 * k + 1]};
    const double cell = m->mean_side / cells;
    double reach = refit_reach(tone_w);
    if (reach > NAPA_TONE_GAMMA_MAX_REACH_CELLS * cell && NAPA_TONE_GAMMA_MAX_REACH_CELLS * cell >= 1.5)
        reach = NAPA_TONE_GAMMA_MAX_REACH_CELLS * cell;
    const double margin = 1.5 * cell + 4.0 + reach;
    image_view lin_view;
    napa_lens lens_copy;
    uint8_t *buf = NULL;
    int ix0 = 0, iy0 = 0;
    const int cropped = make_gamma_crop(rview, seed, margin, lut, &lin_view, &lens_copy, &buf, &ix0, &iy0);
    if (cropped <= 0) return cropped;
    for (int k = 0; k < 4; k++) seed[k].x -= ix0, seed[k].y -= iy0;
    wind_positive(seed);
    edge_levels lv = {0};
    lv.black = 255, lv.white = 0;
    napa_detection d_lin;
    int ok = decode_quad(det, &lin_view, seed, policy->decode_params, 2, &d_lin, NULL, &lv, NULL) && d_lin.id == d->id;
    vec2 second[4], alt[4];
    double edge_w = tone_w;
    if (ok)
        ok = fit_sides_alternate(&lin_view, seed, second, reach, reach, params->min_contrast, NAPA_FINAL_POINTS,
                                 &edge_w, &lv, cells, alt, NULL, NULL, NULL, NULL, NULL);
    vec2 chosen[4];
    if (ok) {
        wind_positive(alt);
        wind_positive(second);
        double alt_move = 0;
        for (int k = 0; k < 4; k++) alt_move += fabs(alt[k].x - second[k].x) + fabs(alt[k].y - second[k].y);
        if (lv.has_model && alt_move > NAPA_MOVED_PX &&
            decode_quad(det, &lin_view, alt, policy->decode_params, 0, &d_lin, NULL, NULL, NULL) &&
            same_tag_no_worse(d, &d_lin) && redecode_within_limits(det, policy, d_lin.hamming))
            memcpy(chosen, alt, sizeof chosen);
        else if (lv.has_model &&
                 decode_quad(det, &lin_view, second, policy->decode_params, 0, &d_lin, NULL, NULL, NULL) &&
                 same_tag_no_worse(d, &d_lin) && redecode_within_limits(det, policy, d_lin.hamming))
            memcpy(chosen, second, sizeof chosen);
        else
            ok = 0;
    }
    free(buf);
    if (!ok) return 0;
    double moved = 0;
    for (int k = 0; k < 4; k++) {
        out[k].x = chosen[k].x + ix0, out[k].y = chosen[k].y + iy0;
        const double d_k = vec_length(chosen[k].x - seed[k].x, chosen[k].y - seed[k].y);
        if (d_k > moved) moved = d_k;
    }
    if (max_move_out != NULL) *max_move_out = moved;
    return 1;
}

static NAPA_NOINLINE int align_read(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    double tone_w, int moved, const tone_measure *m, napa_detection *d) {
    if (!det->align_corners) return 0;
    tone_measure at = *m;
    if (moved) {
        const int measured = tone_measure_tag(det, rview, d, tone_w, NAPA_TONE_MIN_EDGE_CELLS,
                                              NAPA_TONE_STRAIGHT_EDGE_CELLS, 1, &at);
        if (measured <= 0) return measured;
    }
    vec2 aligned[4];
    if (tone_aligned_quad(rview, d, &at, aligned)) redecode_no_worse(det, rview, policy, aligned, 0, d);
    return 0;
}

static NAPA_NOINLINE int linear_light_read(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                           const napa_detection *raw, const napa_detection *ordinary, int shifted,
                                           const tone_measure *m, double tone_w, napa_detection *placed) {
    napa_detection d = *raw;
    vec2 quad[4];
    double move = 0;
    int ok = tone_linearized_quad(det, rview, policy, &d, m, tone_w, quad, &move);
    if (ok <= 0) return ok;
    if (!redecode_no_worse(det, rview, policy, quad, 0, &d)) return 0;
    if (move > NAPA_TONE_GAMMA_RETRY_MOVE_PX) {
        tone_measure again = *m;
        tone_remeasure(det, rview, &d, &again);
        ok = tone_linearized_quad(det, rview, policy, &d, &again, tone_w, quad, NULL);
        if (ok < 0) return ok;
        if (ok) redecode_no_worse(det, rview, policy, quad, 0, &d);
    }
    if (!(tone_fit_at(det, rview, &d, m) > (shifted ? tone_fit_at(det, rview, ordinary, m) : m->fit))) return 0;
    *placed = d;
    return 1;
}

static int polish_decoded_corners(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c, int linearize, napa_detection *placed) {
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
    double straight_weight = 0;
    if (c->whole_share < 1 && q->final_lv.white < NAPA_CLIP_WHITE && c->bias_estimate < NAPA_MAX_BORDER_BIAS) {
        straight_weight = c->payload_agreement * (1 - c->whole_share) * fade(c->bias_estimate, NAPA_LOCAL_BIAS_MIN - NAPA_FADE_BIAS, NAPA_LOCAL_BIAS_MIN + NAPA_FADE_BIAS) * fade(NAPA_MAX_BORDER_BIAS - c->bias_estimate, 0, 0.2) *
                          (1 - fade(q->side_widths_seen[0], NAPA_LOCAL_MAX_WIDTH_RATIO - NAPA_FADE_WIDTH_RATIO, NAPA_LOCAL_MAX_WIDTH_RATIO + NAPA_FADE_WIDTH_RATIO));
        if (straight_weight > 0 && c->measured_bias == 0) c->measured_bias = c->bias_estimate;
    }
    const double bowed_weight = c->near_frame || c->curve_span > NAPA_LOCAL_MAX_BOW ? 0 : fade(c->curve_span, NAPA_CURVED_TAG_MIN - NAPA_FADE_BOW, NAPA_CURVED_TAG_MIN + NAPA_FADE_BOW);
    const int refittable = !c->near_frame && (bowed_weight > 0 || straight_weight > 0);
    for (int k = 0; k < 4; k++) {
        vec2 fitted;
        corner_sides sides;
        if (c->corner_out[nearest_corner(q->finer, start[k])]) continue;
        if (refittable && measure_corner_sides(start, k, one_cell, &sides)) {
            double weight = bowed_weight;
            if (weight < 1 && straight_weight > 0) {
                const double disagree = straight_weight * fade(corner_sides_offset(rview, start[k], &sides, one_cell, c->measured_bias), NAPA_LOCAL_EDGE_DISAGREE - NAPA_FADE_EDGE, NAPA_LOCAL_EDGE_DISAGREE + NAPA_FADE_EDGE);
                if (disagree > weight) weight = disagree;
            }
            if (weight > 0 && refit_corner(rview, start[k], &sides, one_cell, c->measured_bias, q->edge_w, &fitted)) {
                const double dx = fitted.x - start[k].x, dy = fitted.y - start[k].y;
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
    const int can_linearize = linearize && !det->has_camera_gamma && !det->recovery_support && !rview->invert &&
                              !q->lens_ok && c->raw_curve_span < NAPA_CURVED_TAG_MIN;
    const int aniso_blur = q->side_widths_seen[0] >= NAPA_TONE_ANISO_MIN_RATIO &&
                           q->side_widths_seen[1] >= NAPA_TONE_WIDE_MIN_PX;
    const int use_wide = det->align_corners || aniso_blur;
    const double tone_w = use_wide && q->side_widths_seen[1] > q->edge_w ? q->side_widths_seen[1] : q->edge_w;
    const int streaked = can_linearize && aniso_blur;
    int measured = tone_measure_tag(det, rview, &q->d, tone_w,
                                    streaked ? NAPA_TONE_GAMMA_ANISO_EDGE_CELLS : NAPA_TONE_MIN_EDGE_CELLS,
                                    streaked ? NAPA_TONE_GAMMA_ANISO_EDGE_CELLS : NAPA_TONE_STRAIGHT_EDGE_CELLS,
                                    det->align_corners, &tone);
    if (measured < 0) return -2;
    if (measured) {
        const napa_detection uncorrected = q->d;
        const int sizable = tone_w >= (tone.straight_only ? NAPA_TONE_STRAIGHT_EDGE_CELLS : NAPA_TONE_MIN_EDGE_CELLS) *
                                          tone.mean_side / 8;
        vec2 sized[4];
        const int shifted = sizable && tone_corrected_quad(&q->d, &tone, sized) &&
                            redecode_no_worse(det, rview, policy, sized, 0, &q->d);
        if (can_linearize) {
            trial_scope trial;
            begin_trial(det, rview, &trial);
            int better = linear_light_read(det, &trial.view, policy, &uncorrected, &q->d, shifted, &tone, tone_w, placed);
            if (better > 0) better = align_read(det, &trial.view, policy, tone_w, 1, &tone, placed);
            end_trial(det, &trial);
            if (better < 0) return -2;
        }
        if (sizable && align_read(det, rview, policy, tone_w, shifted, &tone, &q->d) < 0) return -2;
    }
    return 0;
}

static int tag_edges_eligible(const refined_quad *q, const border_correction *c, int provisional) {
    return !c->near_frame && !q->weighed && !provisional && q->cell >= NAPA_EDGE_MIN_CELL_PX &&
           q->side_widths_seen[1] > 0 && q->side_widths_seen[1] <= NAPA_EDGE_MAX_CELLS * q->cell;
}

typedef struct {
    refined_quad q;
    candidate_fit fit;
    vec2 second;
    uint64_t code;
    refinement_result status;
    int provisional;
} refine_attempt;

static int breaks_one_bit_rule(const decode_policy *p, const napa_detection *d, const napa_detection *early) {
    return p->bit_limit == 1 && (d->hamming > 0 || early->hamming == 0) && d->id != early->id;
}

static NAPA_FORCE_INLINE sample_support pick_sample_support(const napa_detector *det, const decode_policy *policy,
                                                            const candidate_fit *fit_in, const vec2 finer[4],
                                                            int *weak_out) {
    const double cells = det->fam.cells;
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
    int weak = fit_in->early.hamming > policy->decode_params->max_hamming &&
        !fit_in->lv.compact_grid && !reliable_compact_seed;
    sample_support support = SAMPLE_NORMAL;
    if (weak) support = SAMPLE_WEAK;
    else if (fit_in->early.hamming == 0) support = SAMPLE_EXACT_SEED;
    else if (fit_in->lv.supported_word)
        support = fit_in->early.hamming <= policy->decode_params->max_hamming ? SAMPLE_SUPPORTED_SEED
                                                                                : SAMPLE_PROVISIONAL_SEED;
    if (weak && policy->piece && compact_search(policy->params) && eight_cell(&det->fam)) {
        const double rough_area = fabs(signed_area(fit_in->fine));
        const double refined_area = fabs(signed_area(finer));
        if (rough_area >= 2 * cells * cells && refined_area >= 2 * cells * cells - cells)
            support = SAMPLE_WEAK_RESOLVED;
    }
    *weak_out = weak;
    return support;
}

static double mean_cell_px(const vec2 q[4], int W) {
    double cell = 0;
    for (int k = 0; k < 4; k++) {
        double ex = q[(k + 1) & 3].x - q[k].x, ey = q[(k + 1) & 3].y - q[k].y;
        cell += sqrt(ex * ex + ey * ey) / (4.0 * W);
    }
    return cell;
}

static int read_refined_quad(napa_detector *det, const image_view *rview, const decode_policy *policy,
                             const candidate_fit *fit_in, refine_attempt *att, const vec2 centred[4], int read_centred,
                             sample_support support, const uint64_t *prior, int repair, int weigh, int *pending) {
    const int undersized = policy->bit_limit >= 0;
    const double cells = det->fam.cells;
    int decoded = decode_sampled_quad(det, rview, att->q.finer, policy->decode_params, 0, &att->q.d,
                                      att->q.side_level, &att->q.final_lv, &att->code, prior, &fit_in->lv, support,
                                      repair ? SAMPLE_PROVISIONAL_REPAIR : SAMPLE_CALLER_LIMIT, weigh,
                                      &fit_in->lv.compact);
    if (decoded && ((!weigh && !within_bit_limit(policy, att->q.d.hamming)) ||
                    breaks_one_bit_rule(policy, &att->q.d, &att->fit.early)))
        decoded = 0;
    *pending = decoded && repair && att->q.d.hamming > policy->decode_params->max_hamming;
    if (*pending) decoded = 0;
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
                                    &alt_code, prior, &fit_in->lv, support, SAMPLE_CALLER_LIMIT, weigh,
                                    &fit_in->lv.compact) &&
                alt_d.id == att->fit.early.id && (weigh || redecode_within_limits(det, policy, alt_d.hamming)) &&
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
    if (read_centred && (!decoded || (undersized && att->q.d.hamming > 0)) &&
        memcmp(centred, att->q.finer, sizeof att->q.finer) != 0) {
        napa_detection cd;
        double cside[4];
        edge_levels clv = att->q.final_lv;
        uint64_t ccode = 0;
        vec2 rep[4];
        memcpy(rep, centred, sizeof rep);
        int cok = decode_sampled_quad(det, rview, rep, policy->decode_params, 0, &cd, cside, &clv,
                                      &ccode, prior, NULL, support, SAMPLE_CENTRED, weigh, &fit_in->lv.compact);
        if (cok && ((!weigh && !within_bit_limit(policy, cd.hamming)) || (!undersized && cd.id != att->fit.early.id) ||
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
            att->second = centred[1];
            decoded = 1;
        }
    }
    return decoded;
}

static void refine_view_attempt(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                const candidate_fit *fit_in, refine_attempt *att) {
    const double cells = det->fam.cells;
    att->fit = *fit_in;
    att->q.edge_w = att->fit.edge_w;
    att->q.lv = att->fit.lv;
    att->q.cell = mean_cell_px(att->fit.fine, det->fam.width);
    int ok = 1;
    for (int pass = 0; pass < 5; pass++) {
        double step = 2.0 * att->fit.reach / 14.0;
        double next = 1.5 * step;
        if (next < 1.5) next = 1.5;
        if (next < 1.25 * att->q.edge_w) next = 1.25 * att->q.edge_w;
        if (next > 0.45 * att->q.cell && 0.45 * att->q.cell >= 1.0) next = 0.45 * att->q.cell;
        if (pass > 0 && (next >= 0.9 * att->fit.reach || step <= 0.35)) break;
        att->fit.reach = next;
        ok = fit_sides(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                       policy->params->min_contrast, 8, &att->q.edge_w, &att->q.lv, cells,
                       &att->fit.frame_sides);
        if (!ok) break;
        memcpy(att->fit.fine, att->q.finer, sizeof att->fit.fine);
    }
    att->q.lens_ok = 0;
    att->q.side_widths_seen[0] = 1; att->q.side_widths_seen[1] = 0;
    att->q.accepted_blur = att->q.weighed = 0;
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
    const edge_levels initial_lv = att->q.final_lv;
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
    int pending;
    int decoded = read_refined_quad(det, rview, policy, fit_in, att, centred, read_centred, support, prior, repair, 0,
                                    &pending);
    if (!decoded && !pending && weighs_final_reads(det, policy)) {
        att->q.final_lv = initial_lv;
        decoded = att->q.weighed = read_refined_quad(det, rview, policy, fit_in, att, centred, read_centred, support,
                                                     prior, repair, 1, &pending);
    }
    att->provisional = pending && !decoded;
    if (pending) decoded = 1;
    att->status = decoded ? REFINE_ACCEPTED : REFINE_DECODE_FAILED;
}

static NAPA_NOINLINE int tag_fits_better(napa_detector *det, const image_view *view, const napa_detection *d,
                                         const napa_detection *base, double edge_w) {
    tone_measure m;
    const int measured = tone_measure_tag(det, view, base, edge_w, 0, 0, 0, &m);
    return measured > 0 ? tone_fit_at(det, view, d, &m) > m.fit : measured;
}

static NAPA_NOINLINE int wider_profile_read(napa_detector *det, const image_view *view, const decode_policy *policy,
                                            const candidate_fit *seed, const refine_attempt *chosen, int linearize,
                                            napa_detection *placed) {
    const double reach = chosen->fit.reach;
    const refined_quad *q = &chosen->q;
    if (!det->fam.is_tag36h11 || reach < 5 || reach >= 0.4 * q->cell || q->side_widths_seen[1] < 1.8 * reach ||
        refit_reach(q->edge_w) <= reach || chosen->fit.frame_sides || q->d.hamming ||
        q->lens_ok) return 0;

    candidate_fit wide = *seed;
    wide.edge_w = q->edge_w;
    refine_attempt retry;
    refined_quad *r = &retry.q;
    trial_scope trial;
    begin_trial(det, view, &trial);
    int kept = 0;
    refine_view_attempt(det, &trial.view, policy, &wide, &retry);
    if (retry.status == REFINE_ACCEPTED && !retry.fit.frame_sides && !r->lens_ok &&
        same_tag_no_worse(&q->d, &r->d) && straight_fit(r))
        kept = tag_fits_better(det, &trial.view, &r->d, &q->d, q->edge_w);
    if (kept > 0) {
        napa_detection better;
        better.id = -1;
        r->cut = 0;
        border_correction correction;
        correct_border_geometry(det, &trial.view, policy, r, &correction);
        select_curve_geometry(det, &trial.view, policy, r, &correction);
        if (polish_decoded_corners(det, &trial.view, policy, r, &correction, linearize, &better) < 0) kept = -2;
        else *placed = better.id >= 0 ? better : r->d;
    }
    end_trial(det, &trial);
    return kept;
}

enum { RASTER_SIDE_SAMPLES = 1024 };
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

static int fit_binary_edge(const double *sample, int n, double center, double scale,
                           int degree, double coefficients[5]) {
    int at[6], count = degree + 2;
    for (int j = 0; j < count; j++) at[j] = j * (n - 1) / (count - 1);
    for (int iter = 0; iter < 32; iter++) {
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
        int observed_white = increasing ? 255 - outside : outside;
        int observed_black = increasing ? 255 - inside : inside;
        if (fabs(observed_white - white) + fabs(observed_black - black) > 0.05 * contrast || light == dark) return 0;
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
    if (yy > 0.25 * n) return 0;
    for (int k = 4; k >= 2; k--) {
        if (sum[k] * s->coeff[k] > 3.0 * portable_log(n) * fmax(yy / n, 1e-4)) break;
        s->coeff[k] = 0;
    }
    double *c = s->coeff;
    c[0] -= s->beta[1] * c[2] - s->beta[1] * s->beta[3] * c[4];
    c[1] -= (s->beta[1] + s->beta[2]) * c[3];
    c[2] -= (s->beta[1] + s->beta[2] + s->beta[3]) * c[4];
    if (binary && !binary_line(sample, n, c)) {
        for (int degree = 2; degree <= 4; degree++)
            if (fit_binary_edge(sample, n, 0.5 * (n - 1), 2.0 / n, degree, s->coeff)) break;
    }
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

static void rim_direction_prior(const clipped_rim *rim, int axis, double prior[2]) {
    double span[2], squared_strength = 0;
    int count[2] = {0};
    vec2 tangent[2];
    for (int end = 0; end < 2; end++) {
        vec2 a = rim_position(rim, axis, end, 0), b = rim_position(rim, axis, end, 1);
        double dx = b.x - a.x, dy = b.y - a.y, length = vec_length(dx, dy);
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
        double gradient = sqrt(squared_strength / (count[0] + count[1]));
        double weight = fmin(gradient, fmax(0, rim->contrast * .5 - gradient)) * span[longer] * .5;
        prior[0] = weight * tangent[longer].x;
        prior[1] = weight * tangent[longer].y;
    }
}

static int fit_rim_crossings(const clipped_rim *rim, const vec2 seed[4], vec2 measured[4]) {
    if (rim->count < 12) return 0;
    double prior[2][2] = {{0}}, coeff[8] = {0};
    for (int axis = 0; axis < 2; axis++) rim_direction_prior(rim, axis, prior[axis]);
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
        if (!(vec_length(measured[k].x - seed[k].x, measured[k].y - seed[k].y) < rim->radius * .5)) return 0;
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
    if (!(rim.radius > 4 && rim.radius < 128 && white - black >= 20)) return 0;
    double area = signed_area(seed), span = 2 * CLIP_REACH * CLIP_GRID;
    if (area * area > span * span * longest2) return 0;
    square_to_quad(seed, rim.H);
    int light[64] = {0};
    uint64_t code = family->codes[fit->early.id];
    for (int k = 0; k < family->nbits; k++) light[family->cell[k]] = (int)(code >> (family->nbits - 1 - k) & 1);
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
    for (int axis = 0; axis < 2; axis++) {
        collect_rim_segment(&rim, axis, 0, 0, 1, 1);
        collect_rim_segment(&rim, axis, 1, 0, 1, 0);
    }
    collect_ink_edges(&rim, light, 0);
    collect_ink_edges(&rim, light, 1);
    return fit_rim_crossings(&rim, seed, measured);
}

static double rim_overhang(const image_view *im, double x, double y) {
    return fmax(0, fmax(fmax(-x, x - (im->w - 1)), fmax(-y, y - (im->h - 1))));
}

typedef enum { RIM_UNSUPPORTED, RIM_CORNERS, RIM_PAYLOAD } rim_use;

static rim_use clipped_rim_use(const image_view *view, const family_layout *family, const candidate_fit *fit,
                               const napa_params *params, const vec2 measured[4]) {
    double depth = 0, prior_depth = 0, movement = 0;
    for (int k = 0; k < 4; k++) {
        double x = fit->early.corners[2*k], y = fit->early.corners[2*k+1];
        depth = fmax(depth, rim_overhang(view, measured[k].x, measured[k].y));
        prior_depth = fmax(prior_depth, rim_overhang(view, x, y));
        movement = fmax(movement, vec_length(measured[k].x - x, measured[k].y - y));
    }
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
    if (dark < min_border(family, params->min_border_cells)) return RIM_UNSUPPORTED;
    if (fit->early.hamming == 0 && depth == 0 && prior_depth == 0 && movement < 1.0) return RIM_CORNERS;
    return RIM_PAYLOAD;
}

static int native_compact_corners(const image_view *view, const vec2 prior[4], int corrected,
                                  int min_contrast, vec2 measured[4]) {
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

static const uint8_t gamma22_lut[256] = {
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,
      1,   1,   1,   1,   1,   1,   1,   1,   1,   2,   2,   2,   2,   2,   2,   2,
      3,   3,   3,   3,   3,   4,   4,   4,   4,   5,   5,   5,   5,   6,   6,   6,
      6,   7,   7,   7,   8,   8,   8,   9,   9,   9,  10,  10,  11,  11,  11,  12,
     12,  13,  13,  13,  14,  14,  15,  15,  16,  16,  17,  17,  18,  18,  19,  19,
     20,  20,  21,  22,  22,  23,  23,  24,  25,  25,  26,  26,  27,  28,  28,  29,
     30,  30,  31,  32,  33,  33,  34,  35,  35,  36,  37,  38,  39,  39,  40,  41,
     42,  43,  43,  44,  45,  46,  47,  48,  49,  49,  50,  51,  52,  53,  54,  55,
     56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,
     73,  74,  75,  76,  77,  78,  79,  81,  82,  83,  84,  85,  87,  88,  89,  90,
     91,  93,  94,  95,  97,  98,  99, 100, 102, 103, 105, 106, 107, 109, 110, 111,
    113, 114, 116, 117, 119, 120, 121, 123, 124, 126, 127, 129, 130, 132, 133, 135,
    137, 138, 140, 141, 143, 145, 146, 148, 149, 151, 153, 154, 156, 158, 159, 161,
    163, 165, 166, 168, 170, 172, 173, 175, 177, 179, 181, 182, 184, 186, 188, 190,
    192, 194, 196, 197, 199, 201, 203, 205, 207, 209, 211, 213, 215, 217, 219, 221,
    223, 225, 227, 229, 231, 234, 236, 238, 240, 242, 244, 246, 248, 251, 253, 255
};

static NAPA_NOINLINE refinement_result refine_gamma_fallback(napa_detector *det, const image_view *view,
                                                             const decode_policy *policy, const candidate_fit *fit,
                                                             napa_detection *result) {
    const double cell = mean_cell_px(fit->fine, det->fam.width);
    if (!(cell >= NAPA_GAMMA_FALLBACK_MIN_CELL_PX && cell <= NAPA_TONE_MAX_CELL)) return REFINE_DECODE_FAILED;
    int blk = (int)(fit->lv.black + 0.5), wht = (int)(fit->lv.white + 0.5);
    blk = blk < 0 ? 0 : blk > 255 ? 255 : blk;
    wht = wht < 0 ? 0 : wht > 255 ? 255 : wht;
    if (!linear_contrast_enough(gamma22_lut, fit->lv.black, fit->lv.white, policy->params)) return REFINE_DECODE_FAILED;
    const double margin = NAPA_LINEAR_MARGIN_CELLS * cell + NAPA_LINEAR_MARGIN_PIXELS;
    image_view lin_view;
    napa_lens lens_copy;
    uint8_t *buf = NULL;
    int ix0 = 0, iy0 = 0;
    const int cropped = make_gamma_crop(view, fit->fine, margin, gamma22_lut, &lin_view, &lens_copy, &buf, &ix0, &iy0);
    if (cropped < 0) return REFINE_NO_MEMORY;
    if (cropped == 0) return REFINE_DECODE_FAILED;
    candidate_fit fit_lin = *fit;
    for (int k = 0; k < 4; k++) {
        fit_lin.fine[k].x -= ix0, fit_lin.fine[k].y -= iy0;
        fit_lin.early.corners[2 * k] -= ix0, fit_lin.early.corners[2 * k + 1] -= iy0;
    }
    fit_lin.lv.black = gamma22_lut[blk];
    fit_lin.lv.white = gamma22_lut[wht];
    fit_lin.lv.has_model = 0;
    fit_lin.lv.model_pending = 1;
    fit_lin.lv.cx = fit_lin.lv.cy = 0;
    fit_lin.lv.compact.rim = 0;
    fit_lin.lv.compact_grid = 0;
    trial_scope trial;
    begin_trial(det, &lin_view, &trial);
    refine_attempt att;
    refine_view_attempt(det, &trial.view, policy, &fit_lin, &att);
    if (att.status != REFINE_ACCEPTED || att.q.d.id != fit->early.id || att.fit.frame_sides) {
        end_trial(det, &trial);
        free(buf);
        return REFINE_DECODE_FAILED;
    }
    refined_quad q = att.q;
    q.cut = 0;
    border_correction correction;
    correct_border_geometry(det, &trial.view, policy, &q, &correction);
    select_curve_geometry(det, &trial.view, policy, &q, &correction);
    const int polished = polish_decoded_corners(det, &trial.view, policy, &q, &correction, 0, NULL);
    end_trial(det, &trial);
    free(buf);
    if (polished < 0) return REFINE_NO_MEMORY;
    if (att.provisional && q.d.hamming > policy->decode_params->max_hamming) return REFINE_DECODE_FAILED;
    for (int k = 0; k < 4; k++) q.d.corners[2 * k] += ix0, q.d.corners[2 * k + 1] += iy0;
    *result = q.d;
    return REFINE_ACCEPTED;
}

static refinement_result refine_decoded_candidate(napa_detector *det, const image_view *view, const decode_policy *policy,
                                    candidate_fit *fit, napa_detection *result, image_view *result_view,
                                    int *weighed, napa_detection *placed) {
    vec2 measured_rim[4];
    const rim_use rim = eight_cell(&det->fam) && compact_search(policy->params) &&
        !det->has_camera_gamma && policy->bit_limit < 0 && !lens_bends(view, fit->fine) &&
        measure_clipped_rim(view, &det->fam, fit, measured_rim)
        ? clipped_rim_use(view, &det->fam, fit, policy->decode_params, measured_rim) : RIM_UNSUPPORTED;
    if (rim == RIM_PAYLOAD) {
        if (!decode_quad(det, view, measured_rim, policy->decode_params, 0, result, NULL, NULL, NULL))
            return REFINE_DECODE_FAILED;
        int same = result->id == fit->early.id && result->corners[0] == measured_rim[0].x &&
                   result->corners[1] == measured_rim[0].y;
        if (!same && (result->hamming != 0 || fit->early.hamming <= policy->decode_params->max_hamming))
            return REFINE_DECODE_FAILED;
        *result_view = *view;
        return REFINE_ACCEPTED;
    }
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
    decode_policy one_bit_policy;
    napa_params one_bit;
    if (policy->bit_limit == 0 && policy->decode_params->max_hamming == 0 && small_tag_one_bit(det, policy->params, &fit->early)) {
        one_bit = *policy->decode_params, one_bit.max_hamming = 1;
        one_bit_policy = *policy, one_bit_policy.decode_params = &one_bit, one_bit_policy.bit_limit = 1;
        policy = &one_bit_policy;
    }
    image_view lin_view = *view;
    napa_lens lin_lens;
    candidate_fit fit_lin;
    int lin_ix0 = 0, lin_iy0 = 0, lin_box[4] = {0};
    const image_view *rview = view;
    candidate_fit *rfit = fit;
    refine_attempt chosen;
    int try_linear = 0;
    if (det->has_camera_gamma && linear_contrast_enough(det->linearize, fit->lv.black, fit->lv.white, policy->params)) {
        const double cell = mean_cell_px(fit->fine, det->fam.width);
        margin_box(view, fit->fine, NAPA_LINEAR_MARGIN_CELLS * cell + NAPA_LINEAR_MARGIN_PIXELS, lin_box);
        const int cw = lin_box[2] - lin_box[0] + 1, ch = lin_box[3] - lin_box[1] + 1;
        if (cw >= 8 && ch >= 8) {
            const size_t need = (size_t)cw * (size_t)ch;
            if (det->linear_capacity < need) {
                uint8_t *buf = (uint8_t *)realloc(det->linear_frame, need);
                if (buf == NULL) return REFINE_NO_MEMORY;
                det->linear_frame = buf;
                det->linear_capacity = need;
            }
            lin_ix0 = lin_box[0], lin_iy0 = lin_box[1];
            map_box(view, lin_box, det->linearize, det->linear_frame, cw);
            lin_view.frame_w = view->frame_w ? view->frame_w : view->w;
            lin_view.frame_h = view->frame_h ? view->frame_h : view->h;
            lin_view.p = det->linear_frame, lin_view.w = cw, lin_view.h = ch, lin_view.stride = cw;
            lin_view.frame_x += lin_ix0, lin_view.frame_y += lin_iy0;
            if (view->lens != NULL) {
                lin_lens = *view->lens;
                lin_lens.cx -= lin_ix0, lin_lens.cy -= lin_iy0;
                lin_lens.memo = NULL, lin_lens.replay = NULL;
                lin_view.lens = &lin_lens;
            }
            fit_lin = *fit;
            for (int k = 0; k < 4; k++) {
                fit_lin.fine[k].x -= lin_ix0, fit_lin.fine[k].y -= lin_iy0;
                fit_lin.early.corners[2 * k] -= lin_ix0, fit_lin.early.corners[2 * k + 1] -= lin_iy0;
            }
            if (fit_lin.lv.has_model) fit_lin.lv.cx -= lin_ix0, fit_lin.lv.cy -= lin_iy0;
            try_linear = 1;
        }
    }
    if (try_linear) {
        refine_view_attempt(det, &lin_view, policy, &fit_lin, &chosen);
        rview = &lin_view;
        rfit = &fit_lin;
        if (chosen.status != REFINE_ACCEPTED || chosen.q.weighed ||
            (policy->bit_limit == 1 && chosen.q.d.hamming > 0)) {
            refine_attempt raw_att;
            refine_view_attempt(det, view, policy, fit, &raw_att);
            if (raw_att.status == REFINE_ACCEPTED && (chosen.status != REFINE_ACCEPTED || raw_att.q.d.hamming == 0 ||
                                                      (chosen.q.weighed && !raw_att.q.weighed)))
                chosen = raw_att, rview = view, rfit = fit;
            else if (chosen.status != REFINE_ACCEPTED)
                return raw_att.status;
        }
    } else {
        refine_view_attempt(det, view, policy, fit, &chosen);
        if (chosen.status != REFINE_ACCEPTED) return chosen.status;
    }
    const int widened = wider_profile_read(det, rview, policy, rfit, &chosen, rview != &lin_view, placed);
    if (widened < 0) return REFINE_NO_MEMORY;
    refined_quad q = chosen.q;
    if (policy->bit_limit == 1 && q.d.hamming == 0) {
        one_bit.max_hamming = 0;
        one_bit_policy.bit_limit = 0;
    }
    q.cut = chosen.fit.frame_sides;
    /* Decoding can swap corners 1 and 3 (reversing winding), which reverses the side bitmask. */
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
    if (polish_decoded_corners(det, rview, policy, &q, &correction, rview != &lin_view && !widened, placed) < 0)
        return REFINE_NO_MEMORY;
    if (placed->id >= 0 && !same_tag_no_worse(&q.d, placed)) placed->id = -1;
    if (chosen.provisional &&
        (q.d.hamming > policy->decode_params->max_hamming || q.d.id != chosen.fit.early.id))
        return REFINE_DECODE_FAILED;
    *fit = chosen.fit;
    *result_view = *view;
    *result = q.d;
    *weighed = q.weighed;
    if (!q.cut && (compact_search(policy->params) || q.cell < NAPA_SMALL_CELL_PX) && eight_cell(&det->fam)) {
        vec2 prior[4], sample[4], measured[4];
        for (int k = 0; k < 4; k++) prior[k] = (vec2){result->corners[2*k], result->corners[2*k+1]};
        int oblique = 0, outside = 0;
        for (int k = 0; k < 4; k++) outside += !sample_is_observed(rview, prior[k].x, prior[k].y);
        const double warp_x = prior[0].x - prior[1].x + prior[2].x - prior[3].x;
        const double warp_y = prior[0].y - prior[1].y + prior[2].y - prior[3].y;
        const int linear_light = !det->has_camera_gamma || rview == &lin_view;
        const int bent = compact_search(policy->params) && lens_bends(rview, prior);
        const int raster_eligible = !compact_search(policy->params) ||
            (!bent && linear_light && warp_x * warp_x + warp_y * warp_y > 0.25);
        int raster = raster_eligible && q.cell < NAPA_SMALL_CELL_PX && !outside &&
                     compact_raster_quad(rview, prior, measured, q.final_lv.black, q.final_lv.white);
        const int compact = compact_search(policy->params) && tiny_sampling_quad(prior, sample, &oblique, 0, 0);
        const int clipped_compact = outside == 1 && (rview != &lin_view || compact);
        const int native = !raster && compact && !oblique && !outside && !bent && linear_light &&
            native_compact_corners(rview, prior, q.d.hamming > 0, policy->params->min_contrast, measured);
        if (raster || native || (compact_search(policy->params) && ((compact && oblique) || clipped_compact) &&
            measured_tiny_rim(rview, prior, measured, 1)))
            set_corners(result, measured);
    }
    if (rim == RIM_CORNERS && result->id == fit->early.id) {
        int first = 0;
        double nearest = HUGE_VAL;
        for (int k = 0; k < 4; k++) {
            double d = vec_length(result->corners[0] - measured_rim[k].x, result->corners[1] - measured_rim[k].y);
            if (d < nearest) nearest = d, first = k;
        }
        for (int k = 0; k < 4; k++) {
            vec2 p = measured_rim[(first + k) & 3];
            result->corners[2*k] = p.x;
            result->corners[2*k+1] = p.y;
        }
    }
    edge_fit_spec spec;
    int save_edge = 0;
    if (det->fit_tag_edges && tag_edges_eligible(&q, &correction, chosen.provisional)) {
        napa_detection e = placed->id >= 0 ? *placed : *result;
        const napa_detection reported = e;
        const int curved = correction.accepted_curve != 0;
        if (curved && placed->id < 0) {
            const int first = nearest_corner(q.finer, (vec2){e.corners[0], e.corners[1]});
            for (int k = 0; k < 4; k++)
                e.corners[2 * k] = q.finer[(first + k) & 3].x, e.corners[2 * k + 1] = q.finer[(first + k) & 3].y;
        }
        int clear = 1;
        for (int k = 0; k < 8; k++) {
            const double *at = (k < 4 ? reported.corners : e.corners) + 2 * (k & 3);
            clear &= inside_frame(rview, (vec2){at[0], at[1]});
        }
        if (clear) {
            save_edge = 1;
            memcpy(spec.start_corners, e.corners, sizeof spec.start_corners);
            spec.decode_params = *policy->decode_params;
            spec.min_contrast = policy->params->min_contrast;
            spec.black = q.final_lv.black, spec.white = q.final_lv.white;
            spec.side_width = q.side_widths_seen[1];
            spec.curved = (uint8_t)curved;
            spec.linear = (uint8_t)(rview == &lin_view);
            memcpy(spec.lin_box, lin_box, sizeof spec.lin_box);
        }
    }
    if (rview == &lin_view) {
        /* Gamma disables decode-ahead and memoization, so the caller samples this crop before reuse. */
        *result_view = lin_view;
        result_view->lens = NULL;
        for (int k = 0; k < 4; k++) {
            result->corners[2 * k] += lin_ix0, result->corners[2 * k + 1] += lin_iy0;
            fit->fine[k].x += lin_ix0, fit->fine[k].y += lin_iy0;
            fit->early.corners[2 * k] += lin_ix0, fit->early.corners[2 * k + 1] += lin_iy0;
        }
        if (fit->lv.has_model) fit->lv.cx += lin_ix0, fit->lv.cy += lin_iy0;
        if (placed->id >= 0) {
            for (int k = 0; k < 4; k++)
                placed->corners[2 * k] += lin_ix0, placed->corners[2 * k + 1] += lin_iy0;
        }
    }
    if (save_edge) {
        spec.from = placed->id >= 0 ? *placed : *result;
        if (det->edge_spec_n == det->edge_spec_capacity) {
            edge_fit_spec *p = (edge_fit_spec *)grown(det->edge_specs, &det->edge_spec_capacity,
                                                      det->edge_spec_capacity ? 2 * det->edge_spec_capacity : 64,
                                                      sizeof *p);
            if (p == NULL) return REFINE_NO_MEMORY;
            det->edge_specs = p;
        }
        det->edge_specs[det->edge_spec_n++] = spec;
    }
    return REFINE_ACCEPTED;
}
