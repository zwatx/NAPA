/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * reading the border ring, edge lighting, soft-decode capture and recovery geometry. */

/* Cell centres of an 8-cell square: its 28 border cells, then the 36 quiet-ring cells half a cell outside them. */
static const double grid8_border_u[64] = {
    0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375,
    0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.1875, 0.3125, 0.4375,
    0.5625, 0.6875, 0.8125, 0.9375, -0.0625, -0.0625, 0.0625, 0.0625, 0.1875, 0.1875, 0.3125, 0.3125,
    0.4375, 0.4375, 0.5625, 0.5625, 0.6875, 0.6875, 0.8125, 0.8125, 0.9375, 0.9375, 1.0625, 1.0625,
    -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625,
    -0.0625, 1.0625, -0.0625, 1.0625,
};
static const double grid8_border_v[64] = {
    0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.1875, 0.1875, 0.3125, 0.3125,
    0.4375, 0.4375, 0.5625, 0.5625, 0.6875, 0.6875, 0.8125, 0.8125, 0.9375, 0.9375, 0.9375, 0.9375,
    0.9375, 0.9375, 0.9375, 0.9375, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625,
    -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625,
    0.0625, 0.0625, 0.1875, 0.1875, 0.3125, 0.3125, 0.4375, 0.4375, 0.5625, 0.5625, 0.6875, 0.6875,
    0.8125, 0.8125, 0.9375, 0.9375,
};
#ifdef NAPA_LINUX_AARCH64
static const uint8_t grid8_border_index[28] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 23,
    24, 31, 32, 39, 40, 47, 48, 55, 56, 57, 58, 59,
    60, 61, 62, 63,
};
static const double grid8_payload_u[36] = {
    0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125,
    0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125,
    0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125,
};
static const double grid8_payload_v[36] = {
    0.1875, 0.1875, 0.1875, 0.1875, 0.1875, 0.1875, 0.3125, 0.3125, 0.3125, 0.3125, 0.3125, 0.3125,
    0.4375, 0.4375, 0.4375, 0.4375, 0.4375, 0.4375, 0.5625, 0.5625, 0.5625, 0.5625, 0.5625, 0.5625,
    0.6875, 0.6875, 0.6875, 0.6875, 0.6875, 0.6875, 0.8125, 0.8125, 0.8125, 0.8125, 0.8125, 0.8125,
};
static const uint8_t grid8_payload_index[36] = {
    9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22,
    25, 26, 27, 28, 29, 30, 33, 34, 35, 36, 37, 38,
    41, 42, 43, 44, 45, 46, 49, 50, 51, 52, 53, 54,
};
#endif

/* Read the square's border cells (into grid and border) and the quiet ring half a cell outside them, for
 * the square mapped by H: 28 and 36 samples for an 8-cell square. Black and white are their medians.
 * Returns how many border cells are darker than the midpoint, or -1 if white - black is under
 * min_contrast. */
static int read_border(const family_layout *L, const image_view *im, const double H[9], int min_contrast,
                       double *grid, double *border, double *black_out, double *white_out, double *ring_out) {
    const int W = L->width, o = L->outer, G = L->grid;
    const double *center = L->cell_center + o + 1;
    double ring[4 * 16 + 4], u[4 * 16 + 4], v[4 * 16 + 4];
#ifdef NAPA_LINUX_AARCH64
    if (eight_cell(L)) {
        double values[64];
        sample_points(im, H, grid8_border_u, grid8_border_v, 64, values);
        const double black = median_even(values, 28), white = median_even(values + 28, 36);
        *black_out = black, *white_out = white;
        if (ring_out != NULL) memcpy(ring_out, values + 28, 36 * sizeof(double));
        memcpy(border, values, 28 * sizeof(double));
        if (white - black < min_contrast) return -1;
        const double threshold = 0.5 * (black + white);
        int dark = 0;
        for (int i = 0; i < 28; i++) dark += values[i] < threshold;
        for (int i = 0; i < 28; i++) grid[grid8_border_index[i]] = values[i];
        return dark;
    }
#endif
    int nb = 0, nr = 0;
    for (int r = 0; r < W; r++) {
        for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) {
            u[nb] = center[c], v[nb] = center[r];
            nb++;
        }
    }
    if (nb <= 0) return -1; /* unreachable for valid families; proves u/v are initialized */
    sample_points(im, H, u, v, nb, border);
    for (int r = 0, k = 0; r < W; r++)
        for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) grid[(r + o) * G + c + o] = border[k++];
    for (int i = 0; i < W + 2; i++) {
        u[nr] = center[i - 1], v[nr++] = center[-1];
        u[nr] = center[i - 1], v[nr++] = center[W];
    }
    for (int i = 1; i < W + 1; i++) {
        u[nr] = center[-1], v[nr++] = center[i - 1];
        u[nr] = center[W], v[nr++] = center[i - 1];
    }
    sample_points(im, H, u, v, nr, ring);
    if (ring_out != NULL) memcpy(ring_out, ring, (size_t)nr * sizeof(double));
    double black = median_even(border, nb);
    double white = median_even(ring, nr);
    *black_out = black, *white_out = white;
    if (white - black < min_contrast) return -1;
    double thr = 0.5 * (black + white);
    int dark = 0;
    for (int i = 0; i < nb; i++) dark += border[i] < thr;
    return dark;
}

/* Of two outlines fitted from the same coarse profiles with different weights, whether the second reads more like
 * an 8-cell tag: a more complete, higher-contrast black rim and fewer payload cells near mid-grey. It needs no code
 * lookup. The coarse fit runs only for families 8 cells wide. */
static int prefer_coarse_grid(const image_view *im, const vec2 first[4], const vec2 strong[4],
                              int min_contrast) {
    double H[2][9], contrast[2], midpoint[2];
    int count[2];
    for (int v = 0; v < 2; v++) {
        double values[64];
        square_to_quad(v ? strong : first, H[v]);
        sample_points(im, H[v], grid8_border_u, grid8_border_v, 64, values);
        double black = median_even(values, 28), white = median_even(values + 28, 36);
        contrast[v] = white - black;
        if (contrast[v] < min_contrast) return 0;
        midpoint[v] = (black + white) * 0.5;
        count[v] = 0;
        for (int j = 0; j < 28; j++) count[v] += values[j] < midpoint[v];
        if (!v && count[v] == 28) return 0;
    }
    if (count[1] <= count[0] || count[1] * contrast[1] < count[0] * contrast[0]) return 0;
    /* A fully closed, higher-contrast rim already corroborates the side fit. */
    if (count[1] == 28 && contrast[1] >= contrast[0]) return 1;
    int weak[2] = {0, 0};
    for (int v = 0; v < 2; v++) {
        for (int r = 1; r <= 6; r++) for (int c = 1; c <= 6; c++) {
            vec2 p = project(H[v], (c + 0.5) / 8, (r + 0.5) / 8);
            double z = sample_bilinear(im, p.x, p.y);
            weak[v] += fabs(z - midpoint[v]) < contrast[v] / 8;
        }
    }
    /* A corrected word tolerates few ambiguous cells: also require fewer payload centres in the middle quarter of
     * the measured light range. */
    return weak[1] < weak[0] && weak[1] <= 2;
}

/* The params' min_border_cells counts out of NAPA_BORDER_CELLS; scale it to the family's. */
static int min_border(const family_layout *L, int min_border_cells) {
    return (min_border_cells * 4 * (L->width - 1) + NAPA_BORDER_CELLS / 2) / NAPA_BORDER_CELLS;
}

/* A plane through the light levels of one colour's samples: a least-squares fit, then three reweighted passes.
 * Samples mixed with the other colour pull toward it, so after the first pass dark white-ring samples and bright
 * black-border samples are down-weighted: an expectile fit (tau 0.9) in which a sample on the other colour's
 * side of the plane counts one ninth as much. */
static int light_plane(double points[][3], int n, int white, double out[3]) {
    out[0] = out[1] = out[2] = 0;
    for (int pass = 0; pass < 4; pass++) {
        double a[3][4] = {{0}};
        for (int i = 0; i < n; i++) {
            double x[3] = {1, points[i][0], points[i][1]}, value = points[i][2];
            double residual = value - (out[0] + out[1] * x[1] + out[2] * x[2]);
            double weight = pass == 0 ? 1.0 : ((white ? residual < 0 : residual > 0) ? 0.1 : 0.9);
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) a[r][c] += weight * x[r] * x[c];
                a[r][3] += weight * x[r] * value;
            }
        }
        for (int c = 0; c < 3; c++) {
            int pivot = c;
            for (int r = c + 1; r < 3; r++) if (fabs(a[r][c]) > fabs(a[pivot][c])) pivot = r;
            if (fabs(a[pivot][c]) < 1e-9) return 0;
            for (int k = c; k < 4; k++) { double t = a[c][k]; a[c][k] = a[pivot][k]; a[pivot][k] = t; }
            double scale = a[c][c];
            for (int k = c; k < 4; k++) a[c][k] /= scale;
            for (int r = 0; r < 3; r++) if (r != c) {
                double factor = a[r][c];
                for (int k = c; k < 4; k++) a[r][k] -= factor * a[c][k];
            }
        }
        for (int k = 0; k < 3; k++) out[k] = a[k][3];
    }
    return 1;
}

/* With `visible`, samples outside the frame are skipped, and the medians of the rest replace levels->black and
 * levels->white. */
static void edge_light_model(const family_layout *L, const double H[9], const vec2 q[4],
                             const double *ring, const double *border, edge_levels *levels, const image_view *visible) {
    double bp[64][3], wp[68][3], b[3], w[3];
    int nb = 0, nw = 0, bi = 0, wi = 0, W = L->width;
    levels->cx = levels->cy = levels->scale = 0;
    for (int k = 0; k < 4; k++) {
        levels->cx += q[k].x * 0.25; levels->cy += q[k].y * 0.25;
        levels->scale += vec_length(q[k].x-q[(k+1)&3].x, q[k].y-q[(k+1)&3].y) * 0.25;
    }
    if (!(levels->scale > 0)) return;
    for (int r = 0; r < W; r++) for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) {
        vec2 pos = project(H, (c+0.5)/L->cells, (r+0.5)/L->cells);
        const double value = border[bi++];
        if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
        bp[nb][0] = (pos.x-levels->cx)/levels->scale; bp[nb][1] = (pos.y-levels->cy)/levels->scale;
        bp[nb][2] = value; nb++;
    }
    for (int i = 0; i < W + 2; i++) for (int side = 0; side < 2; side++) {
        vec2 pos = project(H, (i-0.5)/L->cells, (side ? W+0.5 : -0.5)/L->cells);
        const double value = ring[wi++];
        if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
        wp[nw][0] = (pos.x-levels->cx)/levels->scale; wp[nw][1] = (pos.y-levels->cy)/levels->scale;
        wp[nw][2] = value; nw++;
    }
    for (int i = 1; i < W + 1; i++) for (int side = 0; side < 2; side++) {
        vec2 pos = project(H, (side ? W+0.5 : -0.5)/L->cells, (i-0.5)/L->cells);
        const double value = ring[wi++];
        if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
        wp[nw][0] = (pos.x-levels->cx)/levels->scale; wp[nw][1] = (pos.y-levels->cy)/levels->scale;
        wp[nw][2] = value; nw++;
    }
    if (visible != NULL) {
        if (nb < 3 || nw < 3) return;
        double values[68], scratch[68];
        for (int i = 0; i < nb; i++) values[i] = bp[i][2];
        levels->black = median_of(values, nb, scratch);
        for (int i = 0; i < nw; i++) values[i] = wp[i][2];
        levels->white = median_of(values, nw, scratch);
        /* Round-off in two independently fitted planes can turn identical levels into a false contrast. */
        if (!(levels->white - levels->black > 1e-9)) return;
    }
    if (light_plane(bp, nb, 0, b) && light_plane(wp, nw, 1, w)) {
        for (int k = 0; k < 3; k++) if (!isfinite(b[k]) || !isfinite(w[k])) return;
        for (int k = 0; k < 4; k++) {
            double x = (q[k].x - levels->cx) / levels->scale, y = (q[k].y - levels->cy) / levels->scale;
            double black = b[0] + b[1] * x + b[2] * y, white = w[0] + w[1] * x + w[2] * y;
            if (!(black >= 0 && white <= 255 && white > black)) return;
        }
        for (int k = 0; k < 3; k++) levels->midpoint[k] = 0.5 * (b[k] + w[k]);
        /* Thin border samples mix with payload under blur. For normal print the midpoint keeps its centre level
         * but takes its slope from the white ring; fit_independent_alternate uses the plain one. Inverting the
         * image breaks this multiplicative-light model. */
        if (!L->f->reversed) {
            memcpy(levels->independent_midpoint, levels->midpoint, sizeof levels->midpoint);
            double scale = levels->midpoint[0] / w[0];
            for (int k = 1; k < 3; k++) levels->midpoint[k] = scale * w[k];
        }
        levels->has_model = 1;
    }
}

static NAPA_NOINLINE void refresh_edge_light(const image_view *im, const vec2 q[4], edge_levels *levels, int visible_only) {
    double H[9], grid[256], border[64], ring[68], black, white;
    if (visible_only) {
        levels->black = 255, levels->white = 0;
        levels->has_model = levels->model_pending = 0;
    }
    square_to_quad(q, H);
    const int dark = read_border(levels->model_family, im, H, 0, grid, border, &black, &white, ring);
    if (visible_only || (dark >= 0 && white > black))
        edge_light_model(levels->model_family, H, q, ring, border, levels, visible_only ? im : NULL);
}

/* Whether an 8-by-8 grid's border reads as a dark tag border between black and white: the soft decoder's test. */
static int soft_border_dark(const double *grid, double black, double white) {
    const double mid = 0.5 * (black + white), half = 0.5 * (white - black);
    double brightest = -HUGE_VAL;
    int dark = 0;
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++) {
            if (r != 0 && r != 7 && c != 0 && c != 7) continue;
            const double z = (grid[r * 8 + c] - mid) / half;
            dark += z < 0;
            if (z > brightest) brightest = z;
        }
    return !(dark < NAPA_SOFT_MIN_DARK_BORDER || brightest > NAPA_SOFT_MAX_BORDER_Z);
}

static void fill_soft_candidate(soft_candidate *e, const vec2 q[4], double black, double white, const double *grid,
                                int order) {
    for (int k = 0; k < 4; k++) e->quad[2 * k] = (float)q[k].x, e->quad[2 * k + 1] = (float)q[k].y;
    e->black = (float)black, e->white = (float)white, e->order = order;
    for (int k = 0; k < 64; k++) e->grid[k] = (float)grid[k];
}

/* Appends a candidate numbered in arrival order; sets *failed when out of memory. */
static void push_soft_candidate(soft_candidate **items, size_t *count, size_t *capacity, int *failed,
                                const vec2 q[4], double black, double white, const double *grid) {
    if (*count == *capacity) {
        const size_t cap = *capacity ? 2 * *capacity : 256;
        soft_candidate *more = (soft_candidate *)grown(*items, capacity, cap, sizeof *more);
        if (more == NULL) { *failed = 1; return; }
        *items = more;
    }
    fill_soft_candidate(&(*items)[*count], q, black, white, grid, (int)*count);
    (*count)++;
}

/* Keep a decode attempt for the soft decoder if it could be a tiny tag. The cells are the unsharpened samples. */
static void soft_capture(napa_detector *det, const vec2 q[4], double black, double white, const double *grid) {
    const double contrast = white - black;
    if (contrast < NAPA_SOFT_MIN_CONTRAST || contrast > NAPA_SOFT_MAX_CONTRAST) return;
    const double side = mean_side(q);
    if (!(side >= NAPA_SOFT_MIN_SIDE && side <= NAPA_SOFT_MAX_SIDE)) return;
    if (!soft_border_dark(grid, black, white)) return;
    const double mid = 0.5 * (black + white), half = 0.5 * contrast;
    double sum = 0, squares = 0;
    for (int r = 1; r < 7; r++) {
        for (int c = 1; c < 7; c++) {
            double z = (grid[r * 8 + c] - mid) / half;
            z = z < -1.5 ? -1.5 : z > 1.5 ? 1.5 : z;
            sum += z, squares += z * z;
        }
    }
    const double variance = squares / 36 - (sum / 36) * (sum / 36);
    if (variance < NAPA_SOFT_MIN_SPREAD * NAPA_SOFT_MIN_SPREAD || variance > NAPA_SOFT_MAX_SPREAD * NAPA_SOFT_MAX_SPREAD) return;
    push_soft_candidate(&det->soft_candidates, &det->soft_count, &det->soft_capacity, &det->soft_failed,
                        q, black, white, grid);
}

/* Each side's non-corner border cells (top, right, bottom, left, unsharpened), as a fraction of the way from the
 * tag's black to its white: about 0 for a true border side. */
static void border_side_levels(const family_layout *L, const double *grid, double black, double white, double side_level[4]) {
    const int W = L->width, o = L->outer, G = L->grid;
    for (int k = 0; k < 4; k++) side_level[k] = 0;
    for (int k = 1; k < W - 1; k++) {
        side_level[0] += grid[o * G + k + o];
        side_level[1] += grid[(k + o) * G + W - 1 + o];
        side_level[2] += grid[(W - 1 + o) * G + k + o];
        side_level[3] += grid[(k + o) * G + o];
    }
    for (int k = 0; k < 4; k++) side_level[k] = (side_level[k] / (W - 2) - black) / (white - black);
}

static void recovery_geometry(const vec2 q[4], double *aspect, double *side, vec2 *center) {
    double length[4];
    center->x = center->y = 0;
    for (int k = 0; k < 4; k++) {
        int j = (k + 1) & 3;
        length[k] = vec_length(q[j].x - q[k].x, q[j].y - q[k].y);
        center->x += q[k].x * .25, center->y += q[k].y * .25;
    }
    double a = .5 * (length[0] + length[2]), b = .5 * (length[1] + length[3]);
    *aspect = a > b ? a / b : b / a;
    *side = (a + b) * .5;
}

static int recovery_supported(const napa_detector *det, const vec2 q[4]) {
    double aspect, side;
    vec2 center;
    recovery_geometry(q, &aspect, &side, &center);
    if (aspect <= 1.5) return 1;
    /* Strongly slanted reads need two similarly sized, similarly slanted
     * ordinary detections nearby. Recoveries never corroborate each other. */
    int support = 0;
    for (int i = 0; i < det->recovery_support_count; i++) {
        const napa_detection *d = &det->recovery_support[i];
        vec2 v[4], other;
        double other_aspect, other_side;
        for (int k = 0; k < 4; k++) v[k].x = d->corners[2 * k], v[k].y = d->corners[2 * k + 1];
        recovery_geometry(v, &other_aspect, &other_side, &other);
        const double distance = vec_length(center.x - other.x, center.y - other.y);
        if (distance <= 8 * side && other_side >= 0.67 * side && other_side <= 1.5 * side &&
            other_aspect >= 0.72 * aspect && other_aspect <= 1.38 * aspect && ++support == 2) return 1;
    }
    return 0;
}
