/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

static float standardize(float *a, int n);
static double convex_area(const vec2 q[4]);
static double normal_cdf(double x);
static inline double soft_position(int i);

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

#define TONE_BAND_CELLS 1.3
#define TONE_ROW_GAP_PX 4.5

static int tone_side_visible(const image_view *view, vec2 a, vec2 b, vec2 center, double *cell, double *nx, double *ny, double *tx, double *ty) {
    enum { MAX_OFFSETS = 21, VISIBLE_ROWS = 8 };
    const double length = vec_length(b.x - a.x, b.y - a.y);
    if (length < 8) return 0;
    const double c = length / 8;
    if (c > NAPA_TONE_MAX_CELL) return 0;
    const double ex = (b.x - a.x) / length, ey = (b.y - a.y) / length;
    double px = -ey, py = ex;
    if (px * (0.5 * (a.x + b.x) - center.x) + py * (0.5 * (a.y + b.y) - center.y) < 0) px = -px, py = -py;
    const double dp = c / 8 > 0.25 ? c / 8 : 0.25;
    const int offsets = (int)floor(2 * TONE_BAND_CELLS * c / dp + 1e-6) + 1, full_rows = (int)floor(0.6 * length / TONE_ROW_GAP_PX + 1e-6) + 1;
    const int rows = full_rows < VISIBLE_ROWS ? full_rows : VISIBLE_ROWS;
    const double row_gap = rows == full_rows ? TONE_ROW_GAP_PX : TONE_ROW_GAP_PX * (full_rows - 1) / (rows - 1);
    if (rows < 3 || offsets < 8 || offsets > MAX_OFFSETS) return 0;
    const double far_offset = -TONE_BAND_CELLS * c + dp * (offsets - 1), far_row = 0.2 * length + TONE_ROW_GAP_PX * (full_rows - 1);
    for (int corner = 0; corner < 4; corner++) {
        const double o = corner & 1 ? far_offset : -TONE_BAND_CELLS * c, d = corner & 2 ? far_row : 0.2 * length, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
        if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
    }
    double profile[MAX_OFFSETS], xs[VISIBLE_ROWS * MAX_OFFSETS], ys[VISIBLE_ROWS * MAX_OFFSETS], vals[VISIBLE_ROWS * MAX_OFFSETS];
    for (int j = 0; j < offsets; j++) profile[j] = 0;
    for (int i = 0; i < rows; i++) {
        const double d = 0.2 * length + row_gap * i;
        for (int j = 0; j < offsets; j++) {
            const double o = -TONE_BAND_CELLS * c + dp * j, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
            if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
            xs[i * offsets + j] = x, ys[i * offsets + j] = y;
        }
    }
    sample_at(view, xs, ys, rows * offsets, vals);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < offsets; j++) profile[j] += vals[i * offsets + j];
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

static double tone_side_shift(double s, double k) {
    return -0.00567 + s * (0.09974 + s * (-0.55038 + s * 0.53232)) +
           k * (-0.01674 + s * (0.19018 + s * (0.77825 + s * -0.04047))) + k * k * (-0.02427 + s * (0.44033 + s * -0.77273));
}

static double tone_straight_shift(double s) {
    return 0.015747 + s * (-0.166991 + s * (0.386275 + s * 0.339914));
}

static void tone_across(const float by_column[10][10], const tone_kernel *blur, int step, float across[10][32]) {
    for (int col = 0; col < 30; col += step) {
        float value[10];
#ifdef NAPA_NEON64
        float32x4_t v0 = vdupq_n_f32(0), v1 = vdupq_n_f32(0);
        float32x2_t v2 = vdup_n_f32(0);
        for (int k = blur->first[col]; k < blur->end[col]; k++) {
            const float weight = blur->weights[col][k];
            const float32x4_t w = vdupq_n_f32(weight);
            v0 = vaddq_f32(v0, vmulq_f32(vld1q_f32(by_column[k]), w));
            v1 = vaddq_f32(v1, vmulq_f32(vld1q_f32(by_column[k] + 4), w));
            v2 = vadd_f32(v2, vmul_f32(vld1_f32(by_column[k] + 8), vdup_n_f32(weight)));
        }
        vst1q_f32(value, v0), vst1q_f32(value + 4, v1), vst1_f32(value + 8, v2);
#elif defined(NAPA_SSE2)
        __m128 v0 = _mm_setzero_ps(), v1 = _mm_setzero_ps(), v2 = _mm_setzero_ps();
        for (int k = blur->first[col]; k < blur->end[col]; k++) {
            const __m128 w = _mm_set1_ps(blur->weights[col][k]);
            v0 = _mm_add_ps(v0, _mm_mul_ps(_mm_loadu_ps(by_column[k]), w));
            v1 = _mm_add_ps(v1, _mm_mul_ps(_mm_loadu_ps(by_column[k] + 4), w));
            const __m128 tail = _mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)(by_column[k] + 8)));
            v2 = _mm_add_ps(v2, _mm_mul_ps(tail, w));
        }
        _mm_storeu_ps(value, v0), _mm_storeu_ps(value + 4, v1);
        _mm_storel_epi64((__m128i *)(value + 8), _mm_castps_si128(v2));
#else
        memset(value, 0, sizeof value);
        for (int k = blur->first[col]; k < blur->end[col]; k++) {
            const float weight = blur->weights[col][k];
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

static NAPA_FORCE_INLINE void tone_blur_row(const float across[10][32], const tone_kernel *kernel, int r, int columns, float values[32]) {
#ifdef NAPA_NEON64
    if (columns <= 16) {
        float32x4_t v0 = vdupq_n_f32(0), v1 = v0, v2 = v0, v3 = v0;
        for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
            const float32x4_t w = vdupq_n_f32(kernel->weights[r][k]);
            const float *pk = across[k];
            v0 = vaddq_f32(v0, vmulq_f32(w, vld1q_f32(pk)));
            v1 = vaddq_f32(v1, vmulq_f32(w, vld1q_f32(pk + 4)));
            v2 = vaddq_f32(v2, vmulq_f32(w, vld1q_f32(pk + 8)));
            if (columns > 12) v3 = vaddq_f32(v3, vmulq_f32(w, vld1q_f32(pk + 12)));
        }
        vst1q_f32(values, v0), vst1q_f32(values + 4, v1), vst1q_f32(values + 8, v2);
        if (columns > 12) vst1q_f32(values + 12, v3);
        return;
    }
    float32x4_t v0 = vdupq_n_f32(0), v1 = v0, v2 = v0, v3 = v0, v4 = v0, v5 = v0, v6 = v0, v7 = v0;
    for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
        const float32x4_t w = vdupq_n_f32(kernel->weights[r][k]);
        const float *pk = across[k];
        v0 = vaddq_f32(v0, vmulq_f32(w, vld1q_f32(pk)));
        v1 = vaddq_f32(v1, vmulq_f32(w, vld1q_f32(pk + 4)));
        v2 = vaddq_f32(v2, vmulq_f32(w, vld1q_f32(pk + 8)));
        v3 = vaddq_f32(v3, vmulq_f32(w, vld1q_f32(pk + 12)));
        v4 = vaddq_f32(v4, vmulq_f32(w, vld1q_f32(pk + 16)));
        v5 = vaddq_f32(v5, vmulq_f32(w, vld1q_f32(pk + 20)));
        v6 = vaddq_f32(v6, vmulq_f32(w, vld1q_f32(pk + 24)));
        v7 = vaddq_f32(v7, vmulq_f32(w, vld1q_f32(pk + 28)));
    }
    vst1q_f32(values, v0), vst1q_f32(values + 4, v1), vst1q_f32(values + 8, v2), vst1q_f32(values + 12, v3);
    vst1q_f32(values + 16, v4), vst1q_f32(values + 20, v5), vst1q_f32(values + 24, v6), vst1q_f32(values + 28, v7);
#elif defined(NAPA_SSE2)
    if (columns <= 16) {
        __m128 v0 = _mm_setzero_ps(), v1 = v0, v2 = v0, v3 = v0;
        for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
            const __m128 w = _mm_set1_ps(kernel->weights[r][k]);
            const float *pk = across[k];
            v0 = _mm_add_ps(v0, _mm_mul_ps(w, _mm_loadu_ps(pk)));
            v1 = _mm_add_ps(v1, _mm_mul_ps(w, _mm_loadu_ps(pk + 4)));
            v2 = _mm_add_ps(v2, _mm_mul_ps(w, _mm_loadu_ps(pk + 8)));
            if (columns > 12) v3 = _mm_add_ps(v3, _mm_mul_ps(w, _mm_loadu_ps(pk + 12)));
        }
        _mm_storeu_ps(values, v0), _mm_storeu_ps(values + 4, v1), _mm_storeu_ps(values + 8, v2);
        if (columns > 12) _mm_storeu_ps(values + 12, v3);
        return;
    }
    memset(values, 0, 32 * sizeof *values);
    for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
        const __m128 w = _mm_set1_ps(kernel->weights[r][k]);
        const float *pk = across[k];
        for (int i = 0; i < columns; i += 4)
            _mm_storeu_ps(values + i, _mm_add_ps(_mm_loadu_ps(values + i), _mm_mul_ps(w, _mm_loadu_ps(pk + i))));
    }
#else
    memset(values, 0, 32 * sizeof *values);
    for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
        const float weight = kernel->weights[r][k];
        for (int i = 0; i < columns; i++) values[i] += weight * across[k][i];
    }
#endif
}

static void tone_fit(const float y[NAPA_SOFT_AREA], int step, int n, const float (*const across[2])[32],
                     const tone_kernel *const kernel[2], double sse[2], double c[2][3]) {
    const int columns = (30 + step - 1) / step;
    double sums[6][2];
    memset(sums, 0, sizeof sums);
#ifdef NAPA_NEON64
    const float64x2_t half = vdupq_n_f64(0.5);
    float64x2_t s1 = vdupq_n_f64(0), s2 = s1, s3 = s1, s4 = s1, sy1 = s1, sy2 = s1;
#elif defined(NAPA_SSE2)
    const __m128d half = _mm_set1_pd(0.5);
    __m128d s1 = _mm_setzero_pd(), s2 = s1, s3 = s1, s4 = s1, sy1 = s1, sy2 = s1;
#endif
    for (int r = 0; r < 30; r += step) {
        float values[2][32];
        const float *row = y + r * 30;
        tone_blur_row(across[0], kernel[0], r, columns, values[0]);
        if (n == 2) {
            tone_blur_row(across[1], kernel[1], r, columns, values[1]);
#if defined(NAPA_NEON64) || defined(NAPA_SSE2)
#ifdef NAPA_NEON64
            int i = 0;
            for (; i + 4 <= columns; i += 4) {
                const float32x4_t v0 = vld1q_f32(values[0] + i), v1 = vld1q_f32(values[1] + i);
                const float32x4_t p01 = vzip1q_f32(v0, v1), p23 = vzip2q_f32(v0, v1);
                float32x4_t yv;
                if (step == 2) yv = vld2q_f32(row + 2 * i).val[0];
                else if (step == 1) yv = vld1q_f32(row + i);
                else if (step == 3) yv = vld3q_f32(row + 3 * i).val[0];
                else {
                    const float tmp[4] = {row[i * step], row[(i + 1) * step], row[(i + 2) * step], row[(i + 3) * step]};
                    yv = vld1q_f32(tmp);
                }
                const float64x2_t y01 = vcvt_f64_f32(vget_low_f32(yv)), y23 = vcvt_f64_f32(vget_high_f32(yv));
                const float64x2_t t0 = vaddq_f64(vmulq_f64(half, vcvt_f64_f32(vget_low_f32(p01))), half), t0_2 = vmulq_f64(t0, t0);
                const float64x2_t t1 = vaddq_f64(vmulq_f64(half, vcvt_f64_f32(vget_high_f32(p01))), half), t1_2 = vmulq_f64(t1, t1);
                const float64x2_t t2 = vaddq_f64(vmulq_f64(half, vcvt_f64_f32(vget_low_f32(p23))), half), t2_2 = vmulq_f64(t2, t2);
                const float64x2_t t3 = vaddq_f64(vmulq_f64(half, vcvt_f64_f32(vget_high_f32(p23))), half), t3_2 = vmulq_f64(t3, t3);
                const float64x2_t yd0 = vdupq_laneq_f64(y01, 0), yd1 = vdupq_laneq_f64(y01, 1);
                const float64x2_t yd2 = vdupq_laneq_f64(y23, 0), yd3 = vdupq_laneq_f64(y23, 1);
                s1 = vaddq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s1, t0), t1), t2), t3);
                s2 = vaddq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s2, t0_2), t1_2), t2_2), t3_2);
                s3 = vaddq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s3, vmulq_f64(t0_2, t0)), vmulq_f64(t1_2, t1)), vmulq_f64(t2_2, t2)), vmulq_f64(t3_2, t3));
                s4 = vaddq_f64(vaddq_f64(vaddq_f64(vaddq_f64(s4, vmulq_f64(t0_2, t0_2)), vmulq_f64(t1_2, t1_2)), vmulq_f64(t2_2, t2_2)), vmulq_f64(t3_2, t3_2));
                sy1 = vaddq_f64(vaddq_f64(vaddq_f64(vaddq_f64(sy1, vmulq_f64(yd0, t0)), vmulq_f64(yd1, t1)), vmulq_f64(yd2, t2)), vmulq_f64(yd3, t3));
                sy2 = vaddq_f64(vaddq_f64(vaddq_f64(vaddq_f64(sy2, vmulq_f64(yd0, t0_2)), vmulq_f64(yd1, t1_2)), vmulq_f64(yd2, t2_2)), vmulq_f64(yd3, t3_2));
            }
            for (; i < columns; i++) {
                const float32x2_t value = vld1_lane_f32(values[1] + i, vld1_dup_f32(values[0] + i), 1);
                const float64x2_t t = vaddq_f64(vmulq_f64(half, vcvt_f64_f32(value)), half), t2 = vmulq_f64(t, t);
                const float64x2_t yi = vdupq_n_f64(row[i * step]);
                s1 = vaddq_f64(s1, t), s2 = vaddq_f64(s2, t2), s3 = vaddq_f64(s3, vmulq_f64(t2, t)), s4 = vaddq_f64(s4, vmulq_f64(t2, t2));
                sy1 = vaddq_f64(sy1, vmulq_f64(yi, t)), sy2 = vaddq_f64(sy2, vmulq_f64(yi, t2));
            }
#else
            for (int i = 0; i < columns; i++) {
                const __m128 value = _mm_unpacklo_ps(_mm_load_ss(values[0] + i), _mm_load_ss(values[1] + i));
                const __m128d t = _mm_add_pd(_mm_mul_pd(half, _mm_cvtps_pd(value)), half), t2 = _mm_mul_pd(t, t);
                const __m128d yi = _mm_set1_pd(row[i * step]);
                s1 = _mm_add_pd(s1, t), s2 = _mm_add_pd(s2, t2), s3 = _mm_add_pd(s3, _mm_mul_pd(t2, t)), s4 = _mm_add_pd(s4, _mm_mul_pd(t2, t2));
                sy1 = _mm_add_pd(sy1, _mm_mul_pd(yi, t)), sy2 = _mm_add_pd(sy2, _mm_mul_pd(yi, t2));
            }
#endif
            continue;
#endif
        }
        for (int j = 0; j < n; j++)
            for (int i = 0; i < columns; i++) {
                const double t = 0.5 * values[j][i] + 0.5, t2 = t * t, yi = row[i * step];
                sums[0][j] += t, sums[1][j] += t2, sums[2][j] += t2 * t, sums[3][j] += t2 * t2;
                sums[4][j] += yi * t, sums[5][j] += yi * t2;
            }
    }
#ifdef NAPA_NEON64
    if (n == 2) {
        vst1q_f64(sums[0], s1), vst1q_f64(sums[1], s2), vst1q_f64(sums[2], s3), vst1q_f64(sums[3], s4);
        vst1q_f64(sums[4], sy1), vst1q_f64(sums[5], sy2);
    }
#elif defined(NAPA_SSE2)
    if (n == 2) {
        _mm_storeu_pd(sums[0], s1), _mm_storeu_pd(sums[1], s2), _mm_storeu_pd(sums[2], s3), _mm_storeu_pd(sums[3], s4);
        _mm_storeu_pd(sums[4], sy1), _mm_storeu_pd(sums[5], sy2);
    }
#endif
    for (int j = 0; j < n; j++) {
        const double m[5] = {columns * columns, sums[0][j], sums[1][j], sums[2][j], sums[3][j]};
        double a[3][4];
        for (int r = 0; r < 3; r++) for (int q = 0; q < 3; q++) a[r][q] = m[r + q];
        a[0][3] = 0, a[1][3] = sums[4][j], a[2][3] = sums[5][j];
        sse[j] = solve_linear((double *)a, 3, c[j]) ? m[0] - (c[j][1] * sums[4][j] + c[j][2] * sums[5][j]) : HUGE_VAL;
    }
}

static void tone_read_rest(const image_view *view, const vec2 q[4], double raw[NAPA_SOFT_AREA]) {
    double H[9], u[NAPA_SOFT_AREA], v[NAPA_SOFT_AREA], value[NAPA_SOFT_AREA];
    int idx[NAPA_SOFT_AREA];
    square_to_quad(q, H);
    int n = 0;
    for (int r = 0; r < 30; r++) {
        const double vr = soft_position(r) / 8;
        const int r_even = !(r & 1), r_mul3 = r % 3 == 0;
        for (int c = 0; c < 30; c++) {
            if ((r_even && !(c & 1)) || (r_mul3 && c % 3 == 0)) continue;
            u[n] = soft_position(c) / 8, v[n] = vr, idx[n++] = r * 30 + c;
        }
    }
    sample_points(view, H, u, v, n, value);
    for (int i = 0; i < n; i++) raw[idx[i]] = value[i];
}

static void tone_read(const image_view *view, const vec2 q[4], int step, int have, double raw[NAPA_SOFT_AREA]) {
    double H[9], u[NAPA_SOFT_AREA], v[NAPA_SOFT_AREA], value[NAPA_SOFT_AREA];
    int idx[NAPA_SOFT_AREA];
    square_to_quad(q, H);
    int n = 0;
    for (int r = 0; r < 30; r += step) {
        const double vr = soft_position(r) / 8;
        for (int c = 0; c < 30; c += step) {
            if (have && r % have == 0 && c % have == 0) continue;
            u[n] = soft_position(c) / 8, v[n] = vr, idx[n++] = r * 30 + c;
        }
    }
    sample_points(view, H, u, v, n, value);
    for (int i = 0; i < n; i++) raw[idx[i]] = value[i];
}

static void tone_standardize(const double raw[NAPA_SOFT_AREA], int step, float y[NAPA_SOFT_AREA], double *mean_out, double *sigma_out) {
    double sum = 0, squares = 0;
    int n = 0;
    for (int r = 0; r < 30; r += step) {
        for (int c = 0; c < 30; c += step) {
            const double v = raw[r * 30 + c];
            y[r * 30 + c] = (float)v, sum += v, squares += v * v, n++;
        }
    }
    const double mean = sum / n, var = squares / n - mean * mean, sigma = var > 0 ? sqrt(var) : 0;
    if (mean_out != NULL) *mean_out = mean;
    if (sigma_out != NULL) *sigma_out = sigma;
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

static void tone_sample(const image_view *view, const vec2 q[4], float y[NAPA_SOFT_AREA]) {
    double raw[NAPA_SOFT_AREA];
    tone_read(view, q, 1, 0, raw);
    tone_standardize(raw, 1, y, NULL, NULL);
}

static void tone_fit_pairs(const napa_detector *det, const float by_column[10][10], const float y[NAPA_SOFT_AREA], int step, int n,
                           const int us[], const int vs[], double *best, int *u, int *v, double tone[3]) {
    float across[2][10][32];
    int held[2] = {-1, -1};
    for (int i = 0; i < n; i += 2) {
        const int fits = n - i < 2 ? n - i : 2;
        const float (*lane_across[2])[32];
        const tone_kernel *lane_kernel[2];
        for (int j = 0; j < fits; j++) {
            const int buf = j && us[i + 1] == us[i] ? 0 : j;
            if (held[buf] != us[i + j])
                tone_across(by_column, &det->tone_blur[us[i + j]], step, across[buf]), held[buf] = us[i + j];
            lane_across[j] = (const float (*)[32])across[buf], lane_kernel[j] = &det->tone_blur[vs[i + j]];
        }
        double sse[2], c[2][3];
        tone_fit(y, step, fits, lane_across, lane_kernel, sse, c);
        for (int j = 0; j < fits; j++)
            if (sse[j] < *best) *best = sse[j], *u = us[i + j], *v = vs[i + j], memcpy(tone, c[j], 3 * sizeof *tone);
    }
}

static void tone_sweep(const napa_detector *det, const float by_column[10][10], const float y[NAPA_SOFT_AREA], int step, int vary_v, int *u, int *v,
                       double *best, double tone[3]) {
    const int was_u = *u, was_v = *v;
    int us[NAPA_TONE_SIGMAS], vs[NAPA_TONE_SIGMAS], n = 0;
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++)
        if (*best == HUGE_VAL || b != (vary_v ? was_v : was_u)) us[n] = vary_v ? was_u : b, vs[n++] = vary_v ? b : was_v;
    tone_fit_pairs(det, by_column, y, step, n, us, vs, best, u, v, tone);
}

typedef struct {
    float cells[10][10];
    float picture[NAPA_SOFT_AREA], seen[NAPA_SOFT_AREA];
    double seen_at[8];
    double tone[3], fit, curvature, ring_error, blur_u, blur_v, mean_side, raw_mean, raw_sigma;
    double cell[4], nx[4], ny[4], tx[4], ty[4];
    int sigma_u, sigma_v, sides_visible, straight_only;
    vec2 center;
} tone_measure;

static void tone_picture(const napa_detector *det, const float by_column[10][10], int u, int v, float picture[NAPA_SOFT_AREA]) {
    float across[10][32];
    tone_across(by_column, &det->tone_blur[u], 1, across);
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

static void tone_fit_whole(const napa_detector *det, const double raw[NAPA_SOFT_AREA], int u, int v, const double start[3],
                           float y[NAPA_SOFT_AREA], tone_measure *m) {
    tone_standardize(raw, 1, y, &m->raw_mean, &m->raw_sigma);
    float across[10][32];
    const float (*lanes[2])[32] = {(const float (*)[32])across, NULL};
    const tone_kernel *kernels[2] = {&det->tone_blur[v], NULL};
    double sse[2], c[2][3];
    memcpy(c[0], start, sizeof c[0]);
    tone_across((const float (*)[10])m->cells, &det->tone_blur[u], 1, across);
    tone_fit(y, 1, 1, lanes, kernels, sse, c);
    memcpy(m->tone, c[0], sizeof m->tone);
    m->fit = 1 - sse[0] / NAPA_SOFT_AREA;
    const double slope = m->tone[1] + m->tone[2];
    m->curvature = fabs(slope) > 1e-9 ? m->tone[2] / slope : 0;
    m->sigma_u = u, m->sigma_v = v;
    m->blur_u = NAPA_TONE_SIGMA_STEP * (u + 1), m->blur_v = NAPA_TONE_SIGMA_STEP * (v + 1);
}

static void tone_remeasure(const napa_detector *det, const image_view *view, const napa_detection *d, tone_measure *m) {
    vec2 q[4];
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1];
    m->center = detection_center(d);
    m->mean_side = mean_side(q);
    float y[NAPA_SOFT_AREA];
    double raw[NAPA_SOFT_AREA];
    tone_read(view, q, 1, 0, raw);
    tone_fit_whole(det, raw, m->sigma_u, m->sigma_v, m->tone, y, m);
}

static int tone_measure_tag(napa_detector *det, const image_view *view, const napa_detection *d, double edge_width,
                            double min_edge_cells, double straight_edge_cells, int aligning, tone_measure *m) {
    vec2 q[4];
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1];
    m->center = detection_center(d);
    m->mean_side = mean_side(q);
    if (m->mean_side < NAPA_TONE_MIN_SIDE || edge_width < min_edge_cells * m->mean_side / 8 || signed_area(q) <= 0) return 0;
    if (!det->fam.is_tag36h11) return 0;
    if (!tone_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    float y[NAPA_SOFT_AREA];
    double raw[NAPA_SOFT_AREA];
    for (int k = 0; k < 10; k++) for (int r = 0; r < 10; r++) m->cells[k][r] = (k == 0 || k == 9 || r == 0 || r == 9) ? 1.0f : -1.0f;
    const uint64_t code = L->f->codes[d->id];
    for (int k = 0; k < 36; k++) m->cells[L->cell[k] % L->grid + 1][L->cell[k] / L->grid + 1] = (code >> (35 - k) & 1) ? 1.0f : -1.0f;
    double best = HUGE_VAL, tone[3] = {0, 0, 0};
    {
        const int us[3] = {NAPA_TONE_START, NAPA_TONE_START, NAPA_TONE_START}, vs[3] = {2, 4, 6};
        int screen_u = 0, screen_v = 0;
        tone_read(view, q, 3, 0, raw);
        tone_standardize(raw, 3, y, NULL, NULL);
        tone_fit_pairs(det, (const float (*)[10])m->cells, y, 3, 3, us, vs, &best, &screen_u, &screen_v, tone);
    }
    m->straight_only = fabs(tone[1] + tone[2]) > 1e-9 && tone[2] / (tone[1] + tone[2]) > NAPA_TONE_SCREEN_CURVATURE;
    if (m->straight_only && !(edge_width >= straight_edge_cells * m->mean_side / 8)) return 0;
    m->sides_visible = 1;
    if (!aligning && !tone_sides_visible(view, q, m)) return 0;
    tone_read(view, q, 2, 3, raw);
    tone_standardize(raw, 2, y, NULL, NULL);
    best = HUGE_VAL;
    int u = NAPA_TONE_START, v = NAPA_TONE_START;
    for (int round = 0, kept_u = u; round < 3 && (round < 2 || u != kept_u); round++) {
        if (round == 1) kept_u = u;
        tone_sweep(det, (const float (*)[10])m->cells, y, 2, !(round & 1), &u, &v, &best, tone);
    }
    tone_read_rest(view, q, raw);
    tone_fit_whole(det, raw, u, v, tone, y, m);
    if (aligning) {
        m->sides_visible = tone_sides_visible(view, q, m);
        memcpy(m->seen, y, sizeof m->seen), memcpy(m->seen_at, d->corners, sizeof m->seen_at);
        tone_picture(det, (const float (*)[10])m->cells, u, v, m->picture);
        double ring = 0;
        int ring_n = 0;
        for (int r = 0; r < 30; r++) {
            for (int c = 0; c < 30; c++) {
                if (r > 2 && r < 27 && c > 2 && c < 27) continue;
                const double p = m->picture[r * 30 + c], e = y[r * 30 + c] - (m->tone[0] + p * (m->tone[1] + p * m->tone[2]));
                ring += e * e, ring_n++;
            }
        }
        m->ring_error = sqrt(ring / ring_n);
    }
    return 1;
}

static int tone_anisotropic_gamma(const tone_measure *m, double most, double least) {
    return m->curvature <= NAPA_TONE_ANISO_MAX_CURVATURE && most >= NAPA_TONE_ANISO_MIN_RATIO * least &&
           most >= NAPA_TONE_ANISO_MIN_BLUR;
}

static double tone_fit_at(const napa_detector *det, const image_view *view, const napa_detection *d, const tone_measure *m) {
    tone_measure at = *m;
    tone_remeasure(det, view, d, &at);
    return at.fit;
}

static double tone_estimate_gamma(const tone_measure *m) {
    if (!m->sides_visible) return 0;
    double b = (m->raw_mean + m->raw_sigma * m->tone[0]) / 255.0;
    double w = (m->raw_mean + m->raw_sigma * (m->tone[0] + m->tone[1] + m->tone[2])) / 255.0;
    double mid = (m->raw_mean + m->raw_sigma * (m->tone[0] + 0.5 * m->tone[1] + 0.25 * m->tone[2])) / 255.0;
    if (b < 0) b = 0;
    if (w > 1) w = 1;
    if (!(w - b > 0.05 && mid > 0.5 * (b + w) + 1e-4 && mid < w - 1e-4)) return 0;
    const double lb = b > 1e-6 ? portable_log(b) : 0, lm = portable_log(mid), lw = portable_log(w);
    double lo = 1.0, hi = NAPA_TONE_GAMMA_SOLVER_MAX;
    const double val_hi = (b > 1e-6 ? portable_exp(hi * lb) : 0.0) + portable_exp(hi * lw) - 2.0 * portable_exp(hi * lm);
    if (!(val_hi > 0.0)) return 0;
    for (int iter = 0; iter < 24; iter++) {
        const double g = 0.5 * (lo + hi);
        const double val = (b > 1e-6 ? portable_exp(g * lb) : 0.0) + portable_exp(g * lw) - 2.0 * portable_exp(g * lm);
        if (val < 0) lo = g;
        else hi = g;
    }
    const double gamma = 0.5 * (lo + hi);
    return gamma >= NAPA_TONE_GAMMA_MIN && gamma <= NAPA_TONE_GAMMA_MAX ? gamma : 0;
}

static int tone_corrected_quad(const napa_detection *d, const tone_measure *m, vec2 out[4]) {
    const double most = m->blur_u > m->blur_v ? m->blur_u : m->blur_v, least = m->blur_u < m->blur_v ? m->blur_u : m->blur_v;
    const double min_fit = tone_anisotropic_gamma(m, most, least) ? NAPA_TONE_ANISO_MIN_FIT : NAPA_TONE_MIN_FIT;
    if (!m->sides_visible || !(m->fit >= min_fit)) return 0;
    const int straight = m->curvature > NAPA_TONE_STRAIGHT_MIN_CURVATURE;
    if (m->curvature > NAPA_TONE_MAX_CURVATURE && !straight) return 0;
    if (straight && !(m->curvature < NAPA_TONE_STRAIGHT_MAX_CURVATURE)) return 0;
    const double mean_cell = m->mean_side / 8;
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

static NAPA_NOINLINE int tone_aligned_quad(const image_view *view, const napa_detection *d, const tone_measure *m, vec2 out[4]) {
    const double most = m->blur_u > m->blur_v ? m->blur_u : m->blur_v, least = m->blur_u < m->blur_v ? m->blur_u : m->blur_v;
    if (m->straight_only) return 0;
    const double align_min_fit = tone_anisotropic_gamma(m, most, least) ? NAPA_TONE_ANISO_MIN_FIT : NAPA_ALIGN_MIN_FIT;
    if (!(m->ring_error <= NAPA_ALIGN_MAX_RING_ERROR) || !(m->fit >= align_min_fit) || !(m->curvature > -1 && m->curvature < 0.5) ||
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
    double min_gain = NAPA_ALIGN_MIN_REL_GAIN * (1.0 - start);
    if (min_gain > NAPA_ALIGN_MIN_GAIN) min_gain = NAPA_ALIGN_MIN_GAIN;
    if (min_gain < NAPA_ALIGN_MIN_GAIN_FLOOR) min_gain = NAPA_ALIGN_MIN_GAIN_FLOOR;
    if (!(best - start >= min_gain)) return 0;
    for (int k = 0; k < 4; k++) out[k].x = kept[2 * k], out[k].y = kept[2 * k + 1];
    return signed_area(out) > 0 && convex_area(out) > 0;
}
