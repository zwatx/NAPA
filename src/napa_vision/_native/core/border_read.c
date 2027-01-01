/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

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

static int read_border(const family_layout *L, const image_view *im, const double H[9], int min_contrast,
                       double *grid, double *border, double *black_out, double *white_out, double *ring_out) {
    const int W = L->width, o = L->outer, G = L->grid;
    const double *center = L->cell_center + o + 1;
    double ring[4 * 16 + 4], u[4 * 16 + 4], v[4 * 16 + 4];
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
    int nb = 0, nr = 0;
    for (int r = 0; r < W; r++) {
        for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) {
            u[nb] = center[c], v[nb] = center[r];
            nb++;
        }
    }
    if (nb <= 0) return -1;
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
    if (count[1] == 28 && contrast[1] >= contrast[0]) return 1;
    int weak[2] = {0, 0};
    for (int v = 0; v < 2; v++) {
        for (int r = 1; r <= 6; r++) for (int c = 1; c <= 6; c++) {
            vec2 p = project(H[v], (c + 0.5) / 8, (r + 0.5) / 8);
            double z = sample_bilinear(im, p.x, p.y);
            weak[v] += fabs(z - midpoint[v]) < contrast[v] / 8;
        }
    }
    return weak[1] < weak[0] && weak[1] <= 2;
}

static int min_border(const family_layout *L, int min_border_cells) {
    return (min_border_cells * 4 * (L->width - 1) + NAPA_BORDER_CELLS / 2) / NAPA_BORDER_CELLS;
}

static int light_plane(double points[][3], int n, int white, double out[3]) {
    out[0] = out[1] = out[2] = 0;
    for (int pass = 0; pass < 4; pass++) {
        double s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s21 = 0, s22 = 0, b0 = 0, b1 = 0, b2 = 0;
        if (pass == 0) {
            for (int i = 0; i < n; i++) {
                const double x1 = points[i][0], x2 = points[i][1], value = points[i][2];
                s00 += 1.0, s01 += x1, s02 += x2;
                s11 += x1 * x1, s12 += x1 * x2, s22 += x2 * x2;
                b0 += value, b1 += x1 * value, b2 += x2 * value;
            }
            s21 = s12;
        } else {
            const double o0 = out[0], o1 = out[1], o2 = out[2];
            for (int i = 0; i < n; i++) {
                const double x1 = points[i][0], x2 = points[i][1], value = points[i][2];
                const double residual = value - (o0 + o1 * x1 + o2 * x2);
                const double w = (white ? residual < 0 : residual > 0) ? 0.1 : 0.9;
                const double wx1 = w * x1, wx2 = w * x2;
                s00 += w, s01 += wx1, s02 += wx2;
                s11 += wx1 * x1, s12 += wx1 * x2, s21 += wx2 * x1, s22 += wx2 * x2;
                b0 += w * value, b1 += wx1 * value, b2 += wx2 * value;
            }
        }
        double a[3][4] = {
            {s00, s01, s02, b0},
            {s01, s11, s12, b1},
            {s02, s21, s22, b2},
        };
        for (int c = 0; c < 3; c++) {
            int pivot = c;
            for (int r = c + 1; r < 3; r++) if (fabs(a[r][c]) > fabs(a[pivot][c])) pivot = r;
            if (!(fabs(a[pivot][c]) >= 1e-9)) return 0;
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
    for (int i = 0; i < W + 2; i++) {
        vec2 p0, p1;
        project_pair_quad(H, (i - 0.5) / L->cells, -0.5 / L->cells, (i - 0.5) / L->cells, (W + 0.5) / L->cells, &p0, &p1);
        const vec2 ps[2] = {p0, p1};
        for (int side = 0; side < 2; side++) {
            const vec2 pos = ps[side];
            const double value = ring[wi++];
            if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
            wp[nw][0] = (pos.x - levels->cx) / levels->scale; wp[nw][1] = (pos.y - levels->cy) / levels->scale;
            wp[nw][2] = value; nw++;
        }
    }
    for (int i = 1; i < W + 1; i++) {
        vec2 p0, p1;
        project_pair_quad(H, -0.5 / L->cells, (i - 0.5) / L->cells, (W + 0.5) / L->cells, (i - 0.5) / L->cells, &p0, &p1);
        const vec2 ps[2] = {p0, p1};
        for (int side = 0; side < 2; side++) {
            const vec2 pos = ps[side];
            const double value = ring[wi++];
            if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
            wp[nw][0] = (pos.x - levels->cx) / levels->scale; wp[nw][1] = (pos.y - levels->cy) / levels->scale;
            wp[nw][2] = value; nw++;
        }
    }
    if (visible != NULL) {
        if (nb < 3 || nw < 3) return;
        double values[68], scratch[68];
        for (int i = 0; i < nb; i++) values[i] = bp[i][2];
        levels->black = median_of(values, nb, scratch);
        for (int i = 0; i < nw; i++) values[i] = wp[i][2];
        levels->white = median_of(values, nw, scratch);
        if (!(levels->white - levels->black > 1e-9)) return;
    }
    if (!light_plane(wp, nw, 1, w)) return;
    for (int k = 0; k < 3; k++) if (!isfinite(w[k])) return;
    double white_c[4];
    for (int k = 0; k < 4; k++) {
        const double x = (q[k].x - levels->cx) / levels->scale, y = (q[k].y - levels->cy) / levels->scale;
        white_c[k] = w[0] + w[1] * x + w[2] * y;
        if (!(white_c[k] <= 255)) return;
    }
    if (!light_plane(bp, nb, 0, b)) return;
    for (int k = 0; k < 3; k++) if (!isfinite(b[k])) return;
    for (int k = 0; k < 4; k++) {
        const double x = (q[k].x - levels->cx) / levels->scale, y = (q[k].y - levels->cy) / levels->scale;
        const double black = b[0] + b[1] * x + b[2] * y;
        if (!(black >= 0 && white_c[k] > black)) return;
    }
    for (int k = 0; k < 3; k++) levels->midpoint[k] = 0.5 * (b[k] + w[k]);
    if (!L->f->reversed) {
        memcpy(levels->independent_midpoint, levels->midpoint, sizeof levels->midpoint);
        double scale = levels->midpoint[0] / w[0];
        for (int k = 1; k < 3; k++) levels->midpoint[k] = scale * w[k];
    }
    levels->has_model = 1;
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

static int keep_soft_replaceable(napa_detector *det, const napa_detection *d) {
    if (det->kept_early_count == det->kept_early_capacity) {
        const size_t cap = det->kept_early_capacity ? 2 * det->kept_early_capacity : 64;
        napa_detection *more = (napa_detection *)grown(det->kept_early, &det->kept_early_capacity, cap, sizeof *more);
        if (more == NULL) return 0;
        det->kept_early = more;
    }
    det->kept_early[det->kept_early_count++] = *d;
    return 1;
}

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

static int recovery_supported(const napa_detector *det, const image_view *im, const vec2 q[4]) {
    double aspect, side;
    vec2 center;
    recovery_geometry(q, &aspect, &side, &center);
    if (aspect <= 1.5) return 1;
    center.x += im->frame_x, center.y += im->frame_y;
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
