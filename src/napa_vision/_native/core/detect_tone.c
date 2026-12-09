/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * the tone model: measuring and aligning a tag against its blurred picture. */

static float standardize(float *a, int n);
static double convex_area(const vec2 q[4]);
static double normal_cdf(double x);
static inline double soft_position(int i);

/* The tone model is tag36h11's: 8 cells across, 10 with the white ring (cells[10][10]), read on the soft decoder's
 * lattice of NAPA_SOFT_SAMPLES (30) samples a side, 3 per cell; across[][32] pads 30 columns to whole NEON vectors. */

/* Blur kernel b has sigma (b + 1) times this, in cells. */
#define NAPA_TONE_SIGMA_STEP 0.06

static int tone_prepare(napa_detector *det) {
    if (det->tone_blur != NULL) return 1;
    tone_kernel *t = (tone_kernel *)malloc(NAPA_TONE_SIGMAS * sizeof *t);
    if (t == NULL) return 0;
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        const double sigma = NAPA_TONE_SIGMA_STEP * (b + 1);
        for (int r = 0; r < 30; r++)
            for (int c = 0; c < 10; c++)
                t[b].weights[r][c] = (float)(normal_cdf((soft_position(r) - (c - 1.0)) / sigma) - normal_cdf((soft_position(r) - c) / sigma));
    }
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        for (int r = 0; r < 30; r++) {
            int first = 0, end = 10;
            while (first < end && t[b].weights[r][first] == 0) first++;
            while (end > first && t[b].weights[r][end - 1] == 0) end--;
            t[b].first[r] = (uint8_t)first, t[b].end[r] = (uint8_t)end;
        }
    }
    det->tone_blur = t;
    return 1;
}

/* The measured band: profiles from TONE_BAND_CELLS cells outside the edge to as far inside, on rows TONE_ROW_GAP_PX
 * pixels apart from 0.2 to 0.8 of the way along the side. */
#define TONE_BAND_CELLS 1.3
#define TONE_ROW_GAP_PX 4.5
/* Whether one side shows a whole edge: a dark border, its white ring, and a rising step between them, all in frame.
 * Tags on boards, with no white ring, and tags at the frame's edge stop here. */
static int tone_side_visible(const image_view *view, vec2 a, vec2 b, vec2 center, double *cell, double *nx, double *ny, double *tx, double *ty) {
    /* At most floor(2 * TONE_BAND_CELLS * 8) + 1 = 21 offsets: c / 8 apart, or 0.25 apart when c < 2; at least 11,
     * as c >= 1. */
    enum { MAX_OFFSETS = 21, VISIBLE_ROWS = 8 };
    const double length = vec_length(b.x - a.x, b.y - a.y);
    if (length < 8) return 0;
    const double c = length / 8;
    if (c > NAPA_TONE_MAX_CELL) return 0;
    const double ex = (b.x - a.x) / length, ey = (b.y - a.y) / length;
    double px = -ey, py = ex;
    if (px * (0.5 * (a.x + b.x) - center.x) + py * (0.5 * (a.y + b.y) - center.y) < 0) px = -px, py = -py;
    /* Every pixel of a long edge says the same thing: a fixed number of samples per cell and a few rows are enough. */
    const double dp = c / 8 > 0.25 ? c / 8 : 0.25;
    const int offsets = (int)floor(2 * TONE_BAND_CELLS * c / dp + 1e-6) + 1, full_rows = (int)floor(0.6 * length / TONE_ROW_GAP_PX + 1e-6) + 1;
    const int rows = full_rows < VISIBLE_ROWS ? full_rows : VISIBLE_ROWS;
    const double row_gap = rows == full_rows ? TONE_ROW_GAP_PX : TONE_ROW_GAP_PX * (full_rows - 1) / (rows - 1);
    if (rows < 3 || offsets < 8 || offsets > MAX_OFFSETS) return 0;
    /* The whole measured band must lie inside the frame, whichever samples are read. The band is a rectangle, so its corners decide. */
    const double far_offset = -TONE_BAND_CELLS * c + 0.25 * floor(2 * TONE_BAND_CELLS * c / 0.25 + 1e-6), far_row = 0.2 * length + TONE_ROW_GAP_PX * (full_rows - 1);
    for (int corner = 0; corner < 4; corner++) {
        const double o = corner & 1 ? far_offset : -TONE_BAND_CELLS * c, d = corner & 2 ? far_row : 0.2 * length, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
        if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
    }
    double profile[MAX_OFFSETS], xs[MAX_OFFSETS], ys[MAX_OFFSETS], row[MAX_OFFSETS];
    for (int j = 0; j < offsets; j++) profile[j] = 0;
    for (int i = 0; i < rows; i++) {
        const double d = 0.2 * length + row_gap * i;
        for (int j = 0; j < offsets; j++) {
            const double o = -TONE_BAND_CELLS * c + dp * j, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
            if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
            xs[j] = x, ys[j] = y;
        }
        sample_at(view, xs, ys, offsets, row);
        for (int j = 0; j < offsets; j++) profile[j] += row[j];
    }
    double white = 0, black = 0;
    int white_n = 0, black_n = 0, peak = -1;
    double best = 0;
    for (int j = 0; j < offsets; j++) {
        profile[j] /= rows;
        const double o = -TONE_BAND_CELLS * c + dp * j;
        if (o > 0.35 * c && o < 0.9 * c) white += profile[j], white_n++;
        if (o > -0.9 * c && o < -0.35 * c) black += profile[j], black_n++;
    }
    if (!white_n || !black_n) return 0;
    white /= white_n, black /= black_n;
    if (!(white - black > 12)) return 0;
    for (int j = 0; j + 1 < offsets; j++) {
        const double gradient = (profile[j + 1] - profile[j]) / dp, middle = -TONE_BAND_CELLS * c + dp * (j + 0.5);
        if (fabs(middle) < 0.6 * c && gradient > best) best = gradient, peak = j;
    }
    if (peak < 0) return 0;
    int lo = peak, hi = peak;
    while (lo > 0 && (profile[lo] - profile[lo - 1]) / dp > 0.05 * best) lo--;
    while (hi < offsets - 2 && (profile[hi + 2] - profile[hi + 1]) / dp > 0.05 * best) hi++;
    const double mid = 0.5 * (white + black);
    int crossing = 0;
    for (int j = lo; j <= hi && !crossing; j++) crossing = profile[j] <= mid && mid < profile[j + 1];
    if (!crossing) return 0;
    *cell = c, *nx = px, *ny = py, *tx = ex, *ty = ey;
    return 1;
}

/* How far the sides of a blurred tag have moved, as a fraction of a cell, for blur s in cells and tone curvature k. */
static double tone_side_shift(double s, double k) {
    return -0.00567 + s * (0.09974 + s * (-0.55038 + s * 0.53232)) +
           k * (-0.01674 + s * (0.19018 + s * (0.77825 + s * -0.04047))) + k * k * (-0.02427 + s * (0.44033 + s * -0.77273));
}

/* On a straight tone curve, how far blur pushes a tag's sides outward, in cells, for blur s in cells. */
static double tone_straight_shift(double s) {
    return 0.015747 + s * (-0.166991 + s * (0.386275 + s * 0.339914));
}

/* across[r][i] for lattice column i * step: the cells of each row, blurred along it. Sums per column rather
 * than per sample so they vectorize; each still adds its terms in the same order, so the rounding doesn't change. */
static void tone_across(const float cells[10][10], const float (*blur)[10], int step, float across[10][32]) {
    float by_column[10][10];
    for (int r = 0; r < 10; r++)
        for (int k = 0; k < 10; k++) by_column[k][r] = cells[r][k];
    for (int col = 0; col < 30; col += step) {
        float value[10];
#ifdef NAPA_NEON64
        float32x4_t v0 = vdupq_n_f32(0), v1 = vdupq_n_f32(0);
        float32x2_t v2 = vdup_n_f32(0);
        for (int k = 0; k < 10; k++) {
            const float weight = blur[col][k];
            const float32x4_t w = vdupq_n_f32(weight);
            v0 = vaddq_f32(v0, vmulq_f32(vld1q_f32(by_column[k]), w));
            v1 = vaddq_f32(v1, vmulq_f32(vld1q_f32(by_column[k] + 4), w));
            v2 = vadd_f32(v2, vmul_f32(vld1_f32(by_column[k] + 8), vdup_n_f32(weight)));
        }
        vst1q_f32(value, v0), vst1q_f32(value + 4, v1), vst1_f32(value + 8, v2);
#else
        memset(value, 0, sizeof value);
        for (int k = 0; k < 10; k++) {
            const float weight = blur[col][k];
            for (int r = 0; r < 10; r++) value[r] += by_column[k][r] * weight;
        }
#endif
        for (int r = 0; r < 10; r++) across[r][col / step] = value[r];
    }
    const int cols = (30 + step - 1) / step;
    if (cols % 4)
        for (int r = 0; r < 10; r++)
            for (int i = cols; i < (cols + 3) / 4 * 4; i++) across[r][i] = 0;
}

/* The tag's picture against its code, blurred separately along each axis and passed through a quadratic tone curve.
 * Returns the residual, and the tone terms through c. y must be standardized over the samples, which makes
 * the residual count - (c[1] * v[0] + c[2] * v[1]). */
static double tone_fit(const float y[NAPA_SOFT_AREA], const float across[10][32], const tone_kernel *kernel, int step, double c[3]) {
    double m[5] = {0, 0, 0, 0, 0}, v[2] = {0, 0}, a[3][4];
    int count = 0;
    const int columns = (30 + step - 1) / step;
    for (int r = 0; r < 30; r += step) {
        float values[32];
        memset(values, 0, sizeof values);
        for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
            const float weight = kernel->weights[r][k];
#ifdef NAPA_NEON64
            const float32x4_t w = vdupq_n_f32(weight);
            const float *pk = across[k];
            int i = 0;
            for (; i < columns; i += 4)
                vst1q_f32(values + i, vaddq_f32(vld1q_f32(values + i), vmulq_f32(w, vld1q_f32(pk + i))));
#else
            for (int i = 0; i < columns; i++) values[i] += weight * across[k][i];
#endif
        }
        for (int i = 0; i < columns; i++) {
            const int col = i * step;
            const float value = values[i];
            const double t = 0.5 * value + 0.5, t2 = t * t;
            m[1] += t, m[2] += t2, m[3] += t2 * t, m[4] += t2 * t2;
            v[0] += y[r * 30 + col] * t, v[1] += y[r * 30 + col] * t2;
            count++;
        }
    }
    m[0] = count;
    for (int r = 0; r < 3; r++) for (int q = 0; q < 3; q++) a[r][q] = m[r + q];
    a[0][3] = 0, a[1][3] = v[0], a[2][3] = v[1];
    if (!solve_linear((double *)a, 3, c)) return HUGE_VAL;
    return count - (c[1] * v[0] + c[2] * v[1]);
}

/* The tag's lattice at every step-th row and column, as read; points of every have-th row and column are already in
 * raw (have 0: none are). */
static void tone_read(const image_view *view, const vec2 q[4], int step, int have, double raw[NAPA_SOFT_AREA]) {
    double H[9], u[30], v[30], value[30];
    int column[30];
    square_to_quad(q, H);
    for (int r = 0; r < 30; r += step) {
        int n = 0;
        for (int c = 0; c < 30; c += step) {
            if (have && r % have == 0 && c % have == 0) continue;
            u[n] = soft_position(c) / 8, v[n] = soft_position(r) / 8, column[n++] = c;
        }
        sample_points(view, H, u, v, n, value); /* the values project and sample_bilinear give, two at a time */
        for (int i = 0; i < n; i++) raw[r * 30 + column[i]] = value[i];
    }
}

/* Every step-th row and column of a read lattice, standardized over those samples. */
static void tone_standardize(const double raw[NAPA_SOFT_AREA], int step, float y[NAPA_SOFT_AREA]) {
    double sum = 0, squares = 0;
    int n = 0;
    for (int r = 0; r < 30; r += step) {
        for (int c = 0; c < 30; c += step) {
            const double v = raw[r * 30 + c];
            y[r * 30 + c] = (float)v, sum += v, squares += v * v, n++;
        }
    }
    const double mean = sum / n, sigma = sqrt(squares / n - mean * mean);
#ifdef NAPA_NEON64
    if (step == 1) {
        if (sigma > 1e-6) {
            const float64x2_t mv = vdupq_n_f64(mean), sv = vdupq_n_f64(sigma);
            for (int i = 0; i < NAPA_SOFT_AREA; i += 2) {
                const float32x2_t f = vld1_f32(y + i);
                const float64x2_t d = vdivq_f64(vsubq_f64(vcvt_f64_f32(f), mv), sv);
                vst1_f32(y + i, vcvt_f32_f64(d));
            }
        } else
            for (int i = 0; i < NAPA_SOFT_AREA; i++) y[i] = 0;
        return;
    }
#endif
    for (int r = 0; r < 30; r += step)
        for (int c = 0; c < 30; c += step) y[r * 30 + c] = sigma > 1e-6 ? (float)((y[r * 30 + c] - mean) / sigma) : 0;
}

/* The tag's whole lattice, standardized. */
static void tone_sample(const image_view *view, const vec2 q[4], float y[NAPA_SOFT_AREA]) {
    double raw[NAPA_SOFT_AREA];
    tone_read(view, q, 1, 0, raw);
    tone_standardize(raw, 1, y);
}

/* Blur sweep along one axis, keeping the best fit so far. */
static void tone_sweep(const napa_detector *det, const float cells[10][10], const float y[NAPA_SOFT_AREA], int step, int vary_v, int *u, int *v,
                       double *best, double tone[3]) {
    float across[10][32];
    const int was_u = *u, was_v = *v;
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        const int su = vary_v ? was_u : b, sv = vary_v ? b : was_v;
        const int incumbent = *best != HUGE_VAL && su == *u && sv == *v;
        if ((!vary_v && !incumbent) || b == 0) tone_across(cells, (const float (*)[10])det->tone_blur[su].weights, step, across);
        if (incumbent) continue; /* this pair already produced *best; refitting cannot improve it */
        double c[3];
        const double sse = tone_fit(y, (const float (*)[32])across, &det->tone_blur[sv], step, c);
        if (sse < *best) *best = sse, *u = su, *v = sv, memcpy(tone, c, 3 * sizeof *tone);
    }
}

/* What a decoded tag's own picture says about its blur and the camera's tone curve. */
typedef struct {
    float cells[10][10], picture[NAPA_SOFT_AREA], seen[NAPA_SOFT_AREA]; /* picture: the code blurred to match the tag, from 0 to 1 */
    double seen_at[8];
    double tone[3], fit, curvature, ring_error, blur_u, blur_v, mean_side;
    double cell[4], nx[4], ny[4], tx[4], ty[4];
    int sides_visible, straight_only;
    vec2 center;
} tone_measure;

static void tone_picture(const napa_detector *det, const float cells[10][10], int u, int v, float picture[NAPA_SOFT_AREA]) {
    float across[10][32];
    tone_across(cells, (const float (*)[10])det->tone_blur[u].weights, 1, across);
    for (int r = 0; r < 30; r++)
        for (int col = 0; col < 30; col++) {
            float value = 0;
            for (int k = 0; k < 10; k++) value += det->tone_blur[v].weights[r][k] * across[k][col];
            picture[r * 30 + col] = 0.5f * value + 0.5f;
        }
}

static int tone_sides_visible(const image_view *view, const vec2 q[4], tone_measure *m) {
    for (int k = 0; k < 4; k++)
        if (!tone_side_visible(view, q[k], q[(k + 1) & 3], m->center, &m->cell[k], &m->nx[k], &m->ny[k], &m->tx[k], &m->ty[k])) return 0;
    return 1;
}

/* Measure a decoded tag's blur along each axis and its tone curve, or 0 if it's too small, sharp or straight-toned to matter.
 * Returns -2 on allocation failure.
 * Size correction alone needs every side's whole edge, which is cheaper to check before the search; alignment doesn't. */
static int tone_measure_tag(napa_detector *det, const image_view *view, const napa_detection *d, double edge_width, int aligning, tone_measure *m) {
    vec2 q[4];
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1];
    m->center = detection_center(d);
    m->mean_side = mean_side(q);
    if (m->mean_side < NAPA_TONE_MIN_SIDE || edge_width < NAPA_TONE_MIN_EDGE_CELLS * m->mean_side / 8 || signed_area(q) <= 0) return 0;
    if (!det->fam.is_tag36h11) return 0;
    if (!tone_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    float y[NAPA_SOFT_AREA];
    double raw[NAPA_SOFT_AREA]; /* the lattice is read once: the screen's third of it, then the rest */
    for (int r = 0; r < 10; r++) for (int c = 0; c < 10; c++) m->cells[r][c] = (r == 0 || r == 9 || c == 0 || c == 9) ? 1.0f : -1.0f;
    const uint64_t code = L->f->codes[d->id];
    for (int k = 0; k < 36; k++) m->cells[L->cell[k] / L->grid + 1][L->cell[k] % L->grid + 1] = (code >> (35 - k) & 1) ? 1.0f : -1.0f;
    int u = NAPA_TONE_START, v = NAPA_TONE_START;
    double best = HUGE_VAL, tone[3] = {0, 0, 0};
    /* A few samples and blurs are enough to see that a tone curve is straight, which is most tags. */
    {
        float across[10][32];
        tone_across((const float (*)[10])m->cells, (const float (*)[10])det->tone_blur[NAPA_TONE_START].weights, 3, across);
        tone_read(view, q, 3, 0, raw);
        tone_standardize(raw, 3, y);
        for (int b = 2; b <= 6; b += 2) {
            double c[3];
            const double sse = tone_fit(y, (const float (*)[32])across, &det->tone_blur[b], 3, c);
            if (sse < best) best = sse, memcpy(tone, c, sizeof tone);
        }
    }
    /* A screen reading above the limit means a straight tone, and only wide edges then have a size bias worth measuring. */
    m->straight_only = fabs(tone[1] + tone[2]) > 1e-9 && tone[2] / (tone[1] + tone[2]) > NAPA_TONE_SCREEN_CURVATURE;
    if (m->straight_only && !(edge_width >= NAPA_TONE_STRAIGHT_EDGE_CELLS * m->mean_side / 8)) return 0;
    m->sides_visible = 1;
    if (!aligning && !tone_sides_visible(view, q, m)) return 0;
    tone_read(view, q, 1, 3, raw);
    tone_standardize(raw, 2, y);
    best = HUGE_VAL, u = NAPA_TONE_START, v = NAPA_TONE_START;
    /* If the second sweep keeps u, a third would repeat the first exactly. */
    for (int round = 0, kept_u = u; round < 3 && (round < 2 || u != kept_u); round++) {
        if (round == 1) kept_u = u;
        tone_sweep(det, (const float (*)[10])m->cells, y, 2, !(round & 1), &u, &v, &best, tone);
    }
    /* The search ran on a quarter of the lattice; judge its answer on all of it. */
    tone_standardize(raw, 1, y);
    {
        float across[10][32];
        tone_across((const float (*)[10])m->cells, (const float (*)[10])det->tone_blur[u].weights, 1, across);
        best = tone_fit(y, (const float (*)[32])across, &det->tone_blur[v], 1, tone);
    }
    memcpy(m->tone, tone, sizeof tone);
    m->fit = 1 - best / NAPA_SOFT_AREA;
    const double slope = tone[1] + tone[2];
    m->curvature = fabs(slope) > 1e-9 ? tone[2] / slope : 0;
    m->blur_u = NAPA_TONE_SIGMA_STEP * (u + 1), m->blur_v = NAPA_TONE_SIGMA_STEP * (v + 1);
    if (aligning) {
        m->sides_visible = tone_sides_visible(view, q, m);
        memcpy(m->seen, y, sizeof m->seen), memcpy(m->seen_at, d->corners, sizeof m->seen_at);
        tone_picture(det, (const float (*)[10])m->cells, u, v, m->picture);
        double ring = 0;
        int ring_n = 0;
        for (int r = 0; r < 30; r++) {
            for (int c = 0; c < 30; c++) {
                if (r > 2 && r < 27 && c > 2 && c < 27) continue;
                const double p = m->picture[r * 30 + c], e = y[r * 30 + c] - (tone[0] + p * (tone[1] + p * tone[2]));
                ring += e * e, ring_n++;
            }
        }
        m->ring_error = sqrt(ring / ring_n);
    }
    return 1;
}

/* Corners with the size bias of blur and tone taken out, or 0 to keep them. */
static int tone_corrected_quad(const napa_detection *d, const tone_measure *m, vec2 out[4]) {
    if (!m->sides_visible || !(m->fit >= NAPA_TONE_MIN_FIT)) return 0;
    const int straight = m->curvature > NAPA_TONE_STRAIGHT_MIN_CURVATURE;
    if (m->curvature > NAPA_TONE_MAX_CURVATURE && !straight) return 0;
    if (straight && !(m->curvature < NAPA_TONE_STRAIGHT_MAX_CURVATURE)) return 0;
    const double mean_cell = m->mean_side / 8;
    /* Uneven blur, as from motion, moves the sides less than the fitted widths predict. */
    const double most = m->blur_u > m->blur_v ? m->blur_u : m->blur_v, least = m->blur_u < m->blur_v ? m->blur_u : m->blur_v;
    const double unevenness = most / least, even = 1.3 / (unevenness * unevenness) < 1 ? 1.3 / (unevenness * unevenness) : 1;
    double lx[4], ly[4];
    int moved = 0;
    for (int k = 0; k < 4; k++) {
        const double s = ((k & 1) ? m->blur_u : m->blur_v) * mean_cell / m->cell[k];
        const double sc = s < 0.6 ? s : 0.6;
        const double shift = s < NAPA_TONE_MIN_BLUR ? 0 : straight ? even * m->cell[k] * tone_straight_shift(sc) : m->cell[k] * tone_side_shift(s, m->curvature);
        moved |= shift != 0;
        lx[k] = d->corners[2 * k] - m->nx[k] * shift, ly[k] = d->corners[2 * k + 1] - m->ny[k] * shift;
    }
    if (!moved) return 0;
    for (int k = 0; k < 4; k++) {
        const int p = (k + 3) & 3;
        const double cross = m->tx[p] * m->ty[k] - m->ty[p] * m->tx[k];
        if (fabs(cross) < NAPA_CORNER_MIN_SIN) return 0;
        const double t = ((lx[k] - lx[p]) * m->ty[k] - (ly[k] - ly[p]) * m->tx[k]) / cross;
        out[k].x = lx[p] + t * m->tx[p], out[k].y = ly[p] + t * m->ty[p];
    }
    return 1;
}

/* Pull the corners onto the tag's own blurred, tone-mapped picture, which whole-side fits can't follow under uneven blur.
 * A white ring occupied by neighbours would mislead it, so the ring has to fit the picture. The Jacobian comes once from
 * the sampled picture's slopes, with no further image reads. */
static int tone_aligned_quad(const image_view *view, const napa_detection *d, const tone_measure *m, vec2 out[4]) {
    const double most = m->blur_u > m->blur_v ? m->blur_u : m->blur_v, least = m->blur_u < m->blur_v ? m->blur_u : m->blur_v;
    if (m->straight_only) return 0; /* the size shift alone serves these, and alignment would cost far more */
    if (!(m->ring_error <= NAPA_ALIGN_MAX_RING_ERROR) || !(m->fit >= NAPA_ALIGN_MIN_FIT) || !(m->curvature > -1 && m->curvature < 0.5) ||
        !(most >= NAPA_ALIGN_MIN_BLUR || most >= NAPA_ALIGN_MIN_ANISOTROPY * least)) return 0;
    float t[NAPA_SOFT_AREA], now[NAPA_SOFT_AREA], jacobian[8][NAPA_SOFT_AREA];
    double x[8], origin[8], kept[8];
    for (int i = 0; i < NAPA_SOFT_AREA; i++) {
        const double p = m->picture[i];
        t[i] = (float)(m->tone[0] + p * (m->tone[1] + p * m->tone[2]));
    }
    if (standardize(t, NAPA_SOFT_AREA) <= 1e-6f) return 0;
    for (int k = 0; k < 8; k++) x[k] = origin[k] = kept[k] = d->corners[k];
    const double limit = m->mean_side / 16 > 1 ? m->mean_side / 16 : 1;
    vec2 q[4];
    for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
    if (memcmp(m->seen_at, d->corners, sizeof m->seen_at) == 0) memcpy(now, m->seen, sizeof now);
    else tone_sample(view, q, now);
    double start = 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) start += (double)now[i] * t[i];
    start /= NAPA_SOFT_AREA;
    double best = start, jtj[8][8], trace = 0;
    for (int iter = 0; iter < NAPA_ALIGN_ITERATIONS; iter++) {
        if (iter == 0) {
            /* Slopes of the picture across the lattice, then how each corner slides the lattice under it. */
            const float *g = now;
            double H[9], Hi[9], Hk[9], M[9];
            square_to_quad(q, H);
            Hi[0] = H[4] * H[8] - H[5] * H[7], Hi[1] = H[2] * H[7] - H[1] * H[8], Hi[2] = H[1] * H[5] - H[2] * H[4];
            Hi[3] = H[5] * H[6] - H[3] * H[8], Hi[4] = H[0] * H[8] - H[2] * H[6], Hi[5] = H[2] * H[3] - H[0] * H[5];
            Hi[6] = H[3] * H[7] - H[4] * H[6], Hi[7] = H[1] * H[6] - H[0] * H[7], Hi[8] = H[0] * H[4] - H[1] * H[3];
            float gu[NAPA_SOFT_AREA], gv[NAPA_SOFT_AREA];
            for (int r = 0; r < 30; r++)
                for (int c = 0; c < 30; c++) {
                    const int i = r * 30 + c, cl = c > 0 ? c - 1 : c, cr = c < 29 ? c + 1 : c, ru = r > 0 ? r - 1 : r, rd = r < 29 ? r + 1 : r;
                    gu[i] = (g[r * 30 + cr] - g[r * 30 + cl]) * 24.0f / (cr - cl);
                    gv[i] = (g[rd * 30 + c] - g[ru * 30 + c]) * 24.0f / (rd - ru);
                }
            for (int k = 0; k < 8; k++) {
                double *c = k & 1 ? &q[k / 2].y : &q[k / 2].x;
                const double was = *c;
                *c = was + 0.25;
                square_to_quad(q, Hk);
                *c = was;
                for (int r = 0; r < 3; r++)
                    for (int cc = 0; cc < 3; cc++) M[3 * r + cc] = Hi[3 * r] * Hk[cc] + Hi[3 * r + 1] * Hk[3 + cc] + Hi[3 * r + 2] * Hk[6 + cc];
                for (int r = 0; r < 30; r++)
                    for (int cc = 0; cc < 30; cc++) {
                        const double u = soft_position(cc) / 8, v = soft_position(r) / 8;
                        const vec2 p = project(M, u, v);
                        jacobian[k][r * 30 + cc] = (float)((gu[r * 30 + cc] * (p.x - u) + gv[r * 30 + cc] * (p.y - v)) / 0.25);
                    }
            }
            for (int r = 0; r < 8; r++) {
                for (int c = r; c < 8; c++) {
                    double v = 0;
                    for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * jacobian[c][i];
                    jtj[r][c] = jtj[c][r] = v;
                }
                trace += jtj[r][r];
            }
        }
        double a[8][9], step[8];
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) a[r][c] = jtj[r][c];
            double v = 0;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * (t[i] - now[i]);
            a[r][8] = v;
        }
        for (int r = 0; r < 8; r++) a[r][r] += 1e-2 * trace / 8;
        if (!solve_linear((double *)a, 8, step)) break;
        for (int k = 0; k < 8; k++) x[k] += step[k];
        for (int k = 0; k < 4; k++) {
            const double dx = x[2 * k] - origin[2 * k], dy = x[2 * k + 1] - origin[2 * k + 1], len = vec_length(dx, dy);
            if (len > limit) x[2 * k] = origin[2 * k] + dx * limit / len, x[2 * k + 1] = origin[2 * k + 1] + dy * limit / len;
        }
        for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
        tone_sample(view, q, now);
        double value = 0;
        for (int i = 0; i < NAPA_SOFT_AREA; i++) value += (double)now[i] * t[i];
        value /= NAPA_SOFT_AREA;
        if (value > best) best = value, memcpy(kept, x, sizeof kept);
    }
    if (!(best - start >= NAPA_ALIGN_MIN_GAIN)) return 0;
    for (int k = 0; k < 4; k++) out[k].x = kept[2 * k], out[k].y = kept[2 * k + 1];
    return signed_area(out) > 0 && convex_area(out) > 0;
}
