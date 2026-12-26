/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

static double signed_area(const vec2 q[4]) {
    double s = 0;
    for (int k = 0; k < 4; k++) {
        s += q[k].x * q[(k + 1) & 3].y - q[k].y * q[(k + 1) & 3].x;
    }
    return 0.5 * s;
}

static void wind_positive(vec2 q[4]) {
    if (signed_area(q) < 0) { vec2 swap = q[1]; q[1] = q[3]; q[3] = swap; }
}

static double mean_side(const vec2 q[4]) {
    double side = 0;
    for (int k = 0; k < 4; k++) side += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y);
    return side;
}

static void square_to_quad(const vec2 q[4], double H[9]) {
    double x0 = q[0].x, y0 = q[0].y, x1 = q[1].x, y1 = q[1].y;
    double x2 = q[2].x, y2 = q[2].y, x3 = q[3].x, y3 = q[3].y;
    double sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
    double dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
    double g = 0, hh = 0;
    double den = dx1 * dy2 - dx2 * dy1;
    if (fabs(den) > 1e-12 && (fabs(sx) > 1e-12 || fabs(sy) > 1e-12)) {
        g = (sx * dy2 - dx2 * sy) / den;
        hh = (dx1 * sy - sx * dy1) / den;
    }
    H[0] = x1 - x0 + g * x1;
    H[1] = x3 - x0 + hh * x3;
    H[2] = x0;
    H[3] = y1 - y0 + g * y1;
    H[4] = y3 - y0 + hh * y3;
    H[5] = y0;
    H[6] = g;
    H[7] = hh;
    H[8] = 1;
}

static inline vec2 project(const double H[9], double u, double v) {
    double iz = 1.0 / (H[6] * u + H[7] * v + H[8]);
    vec2 p = {(H[0] * u + H[1] * v + H[2]) * iz, (H[3] * u + H[4] * v + H[5]) * iz};
    return p;
}

static inline int project_checked(const double H[9], double u, double v, vec2 *out) {
    double z = H[6] * u + H[7] * v + H[8];
    if (!(z > 1e-3)) return 0;
    double iz = 1.0 / z;
    double x = (H[0] * u + H[1] * v + H[2]) * iz;
    double y = (H[3] * u + H[4] * v + H[5]) * iz;
    if (!isfinite(x) || !isfinite(y)) return 0;
    out->x = x, out->y = y;
    return 1;
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2")
static NAPA_NOINLINE int sample_points_avx2(const image_view *im, const double H[9], const double *u, const double *v,
                                            int n, double *out, vec2 *rawcoords) {
    const __m256d h0 = _mm256_set1_pd(H[0]), h1 = _mm256_set1_pd(H[1]), h2 = _mm256_set1_pd(H[2]), h3 = _mm256_set1_pd(H[3]);
    const __m256d h4 = _mm256_set1_pd(H[4]), h5 = _mm256_set1_pd(H[5]), h6 = _mm256_set1_pd(H[6]), h7 = _mm256_set1_pd(H[7]);
    const __m256d h8 = _mm256_set1_pd(H[8]), one = _mm256_set1_pd(1.0);
    const int stride = im->stride, invert = im->invert;
    enum { AVX2_BATCH_QUADS = 8 };
    int i = 0;
    while (n - i >= 4) {
        avx2_bilinear_quad samples[AVX2_BATCH_QUADS];
        int quads = (n - i) / 4;
        if (quads > AVX2_BATCH_QUADS) quads = AVX2_BATCH_QUADS;
        for (int j = 0; j < quads; j++) {
            const int k = i + 4 * j;
            const __m256d U = _mm256_loadu_pd(u + k), V = _mm256_loadu_pd(v + k);
            const __m256d iz = _mm256_div_pd(one, _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(h6, U), _mm256_mul_pd(h7, V)), h8));
            const __m256d x = _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(h0, U), _mm256_mul_pd(h1, V)), h2), iz);
            const __m256d y = _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(h3, U), _mm256_mul_pd(h4, V)), h5), iz);
            if (rawcoords) {
                double rx[4], ry[4];
                _mm256_storeu_pd(rx, x);
                _mm256_storeu_pd(ry, y);
                for (int m = 0; m < 4; m++) rawcoords[k + m].x = rx[m], rawcoords[k + m].y = ry[m];
            }
            samples[j] = prepare_bilinear_quad_avx2(im, x, y);
        }
        if (!invert) {
            for (int j = 0; j < quads; j++)
                _mm256_storeu_pd(out + i + 4 * j, read_bilinear_quad_avx2(stride, samples[j]));
        } else {
            const __m256d c255 = _mm256_set1_pd(255.0);
            for (int j = 0; j < quads; j++)
                _mm256_storeu_pd(out + i + 4 * j, _mm256_sub_pd(c255, read_bilinear_quad_avx2(stride, samples[j])));
        }
        i += 4 * quads;
    }
    NAPA_AVX2_LEAVE();
    return i;
}
#endif

static NAPA_FORCE_INLINE void sample_points_core(const image_view *im, const double H[9], const double *u, const double *v,
                                                 int n, double *out, vec2 *rawcoords, int want_coords, int want_prefetch) {
    int i = 0;
    (void)want_prefetch;
#ifdef NAPA_AVX2_DISPATCH
    if (im->avx2 && n >= 4) i = sample_points_avx2(im, H, u, v, n, out, want_coords ? rawcoords : NULL);
#endif
#ifdef NAPA_SSE2
    const __m128d h0 = _mm_set1_pd(H[0]), h1 = _mm_set1_pd(H[1]), h2 = _mm_set1_pd(H[2]), h3 = _mm_set1_pd(H[3]);
    const __m128d h4 = _mm_set1_pd(H[4]), h5 = _mm_set1_pd(H[5]), h6 = _mm_set1_pd(H[6]), h7 = _mm_set1_pd(H[7]);
    const __m128d h8 = _mm_set1_pd(H[8]), one = _mm_set1_pd(1.0);
    const int stride = im->stride, invert = im->invert;
    enum { SSE2_BATCH_PAIRS = 16 };
    while (n - i >= 2) {
        sse2_bilinear_pair samples[SSE2_BATCH_PAIRS];
        int pairs = (n - i) / 2;
        if (pairs > SSE2_BATCH_PAIRS) pairs = SSE2_BATCH_PAIRS;
        for (int j = 0; j < pairs; j++) {
            const int k = i + 2 * j;
            __m128d U = _mm_loadu_pd(u + k), V = _mm_loadu_pd(v + k);
            __m128d iz = _mm_div_pd(one, _mm_add_pd(_mm_add_pd(_mm_mul_pd(h6, U), _mm_mul_pd(h7, V)), h8));
            __m128d x = _mm_mul_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(h0, U), _mm_mul_pd(h1, V)), h2), iz);
            __m128d y = _mm_mul_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(h3, U), _mm_mul_pd(h4, V)), h5), iz);
            if (want_coords) {
                rawcoords[k].x = _mm_cvtsd_f64(x);
                rawcoords[k].y = _mm_cvtsd_f64(y);
                rawcoords[k + 1].x = _mm_cvtsd_f64(_mm_unpackhi_pd(x, x));
                rawcoords[k + 1].y = _mm_cvtsd_f64(_mm_unpackhi_pd(y, y));
            }
            samples[j] = prepare_bilinear_pair_sse2(im, x, y);
        }
        if (!invert) {
            for (int j = 0; j < pairs; j++)
                _mm_storeu_pd(out + i + 2 * j, read_bilinear_pair_sse2(stride, samples[j]));
        } else {
            const __m128d c255 = _mm_set1_pd(255.0);
            for (int j = 0; j < pairs; j++)
                _mm_storeu_pd(out + i + 2 * j, _mm_sub_pd(c255, read_bilinear_pair_sse2(stride, samples[j])));
        }
        i += 2 * pairs;
    }
#elif defined(NAPA_NEON64)
    const float64x2_t h0 = vdupq_n_f64(H[0]), h1 = vdupq_n_f64(H[1]), h2 = vdupq_n_f64(H[2]), h3 = vdupq_n_f64(H[3]);
    const float64x2_t h4 = vdupq_n_f64(H[4]), h5 = vdupq_n_f64(H[5]), h6 = vdupq_n_f64(H[6]), h7 = vdupq_n_f64(H[7]);
    const float64x2_t h8 = vdupq_n_f64(H[8]), one = vdupq_n_f64(1.0);
    const int stride = im->stride, invert = im->invert;
    if (!want_prefetch) {
        const float64x2_t c255 = vdupq_n_f64(255.0);
        for (; i + 4 <= n; i += 4) {
            const float64x2_t U0 = vld1q_f64(u + i), V0 = vld1q_f64(v + i);
            const float64x2_t U1 = vld1q_f64(u + i + 2), V1 = vld1q_f64(v + i + 2);
            const float64x2_t iz0 = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U0), vmulq_f64(h7, V0)), h8));
            const float64x2_t iz1 = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U1), vmulq_f64(h7, V1)), h8));
            const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U0), vmulq_f64(h1, V0)), h2), iz0);
            const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U0), vmulq_f64(h4, V0)), h5), iz0);
            const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U1), vmulq_f64(h1, V1)), h2), iz1);
            const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U1), vmulq_f64(h4, V1)), h5), iz1);
            if (want_coords) {
                const float64x2x2_t xy0 = {{x0, y0}}, xy1 = {{x1, y1}};
                vst2q_f64(&rawcoords[i].x, xy0);
                vst2q_f64(&rawcoords[i + 2].x, xy1);
            }
            float64x2_t r0 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x0, y0));
            float64x2_t r1 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x1, y1));
            if (invert) r0 = vsubq_f64(c255, r0), r1 = vsubq_f64(c255, r1);
            vst1q_f64(out + i, r0);
            vst1q_f64(out + i + 2, r1);
        }
        for (; i + 2 <= n; i += 2) {
            const float64x2_t U = vld1q_f64(u + i), V = vld1q_f64(v + i);
            const float64x2_t iz = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U), vmulq_f64(h7, V)), h8));
            const float64x2_t x = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U), vmulq_f64(h1, V)), h2), iz);
            const float64x2_t y = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U), vmulq_f64(h4, V)), h5), iz);
            if (want_coords) {
                const float64x2x2_t xy = {{x, y}};
                vst2q_f64(&rawcoords[i].x, xy);
            }
            float64x2_t r = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x, y));
            if (invert) r = vsubq_f64(c255, r);
            vst1q_f64(out + i, r);
        }
    } else {
        enum { BATCH_PAIRS = 16 };
        while (n - i >= 2) {
            bilinear_pair samples[BATCH_PAIRS];
            int pairs = (n - i) / 2;
            if (pairs > BATCH_PAIRS) pairs = BATCH_PAIRS;
            int j = 0;
            for (; j + 1 < pairs; j += 2) {
                const int k0 = i + 2 * j, k1 = k0 + 2;
                const float64x2_t U0 = vld1q_f64(u + k0), V0 = vld1q_f64(v + k0);
                const float64x2_t U1 = vld1q_f64(u + k1), V1 = vld1q_f64(v + k1);
                const float64x2_t iz0 = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U0), vmulq_f64(h7, V0)), h8));
                const float64x2_t iz1 = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U1), vmulq_f64(h7, V1)), h8));
                const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U0), vmulq_f64(h1, V0)), h2), iz0);
                const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U0), vmulq_f64(h4, V0)), h5), iz0);
                const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U1), vmulq_f64(h1, V1)), h2), iz1);
                const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U1), vmulq_f64(h4, V1)), h5), iz1);
                if (want_coords) {
                    const float64x2x2_t xy0 = {{x0, y0}}, xy1 = {{x1, y1}};
                    vst2q_f64(&rawcoords[k0].x, xy0);
                    vst2q_f64(&rawcoords[k1].x, xy1);
                }
                samples[j] = prepare_bilinear_pair(im, x0, y0);
                NAPA_SAMPLE_PREFETCH(samples[j].pa);
                NAPA_SAMPLE_PREFETCH(samples[j].pb);
                NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
                samples[j + 1] = prepare_bilinear_pair(im, x1, y1);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pa);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pb);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pb + stride);
            }
            if (j < pairs) {
                const int k = i + 2 * j;
                const float64x2_t U = vld1q_f64(u + k), V = vld1q_f64(v + k);
                const float64x2_t iz = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U), vmulq_f64(h7, V)), h8));
                const float64x2_t x = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U), vmulq_f64(h1, V)), h2), iz);
                const float64x2_t y = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U), vmulq_f64(h4, V)), h5), iz);
                if (want_coords) {
                    const float64x2x2_t xy = {{x, y}};
                    vst2q_f64(&rawcoords[k].x, xy);
                }
                samples[j] = prepare_bilinear_pair(im, x, y);
                NAPA_SAMPLE_PREFETCH(samples[j].pa);
                NAPA_SAMPLE_PREFETCH(samples[j].pb);
                NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
            }
            if (!invert) {
                int p = 0;
                for (; p + 1 < pairs; p += 2) {
                    const float64x2_t r0 = read_bilinear_pair_raw(stride, samples[p]);
                    const float64x2_t r1 = read_bilinear_pair_raw(stride, samples[p + 1]);
                    vst1q_f64(out + i + 2 * p, r0);
                    vst1q_f64(out + i + 2 * p + 2, r1);
                }
                if (p < pairs) vst1q_f64(out + i + 2 * p, read_bilinear_pair_raw(stride, samples[p]));
            } else {
                const float64x2_t c255 = vdupq_n_f64(255.0);
                for (int p = 0; p < pairs; p++)
                    vst1q_f64(out + i + 2 * p, vsubq_f64(c255, read_bilinear_pair_raw(stride, samples[p])));
            }
            i += 2 * pairs;
        }
    }
#endif
    for (; i < n; i++) {
        vec2 q = project(H, u[i], v[i]);
        if (want_coords) rawcoords[i] = q;
        out[i] = sample_bilinear(im, q.x, q.y);
    }
}

static void sample_points_impl(const image_view *im, const double H[9], const double *u, const double *v, int n,
                               double *out, vec2 *rawcoords) {
#if defined(NAPA_NEON64) && defined(NAPA_LINUX_AARCH64)
    const int pf = (size_t)im->h * im->stride > SIDE_PREFETCH_MIN_BYTES;
    if (rawcoords) {
        if (pf) sample_points_core(im, H, u, v, n, out, rawcoords, 1, 1);
        else sample_points_core(im, H, u, v, n, out, rawcoords, 1, 0);
    } else {
        if (pf) sample_points_core(im, H, u, v, n, out, NULL, 0, 1);
        else sample_points_core(im, H, u, v, n, out, NULL, 0, 0);
    }
#else
    if (rawcoords) sample_points_core(im, H, u, v, n, out, rawcoords, 1, 0);
    else sample_points_core(im, H, u, v, n, out, NULL, 0, 0);
#endif
}

static void sample_points(const image_view *im, const double H[9], const double *u, const double *v, int n, double *out) {
#if defined(NAPA_NEON64) && defined(NAPA_LINUX_AARCH64)
    if ((size_t)im->h * im->stride > SIDE_PREFETCH_MIN_BYTES)
        sample_points_core(im, H, u, v, n, out, NULL, 0, 1);
    else
        sample_points_core(im, H, u, v, n, out, NULL, 0, 0);
#else
    sample_points_core(im, H, u, v, n, out, NULL, 0, 0);
#endif
}

static NAPA_FORCE_INLINE void project_pair_quad(const double H[9], double u0, double v0, double u1, double v1,
                                                vec2 *p0, vec2 *p1) {
#ifdef NAPA_NEON64
    const float64x2_t U = vcombine_f64(vdup_n_f64(u0), vdup_n_f64(u1));
    const float64x2_t V = vcombine_f64(vdup_n_f64(v0), vdup_n_f64(v1));
    const float64x2_t w = vaddq_f64(vaddq_f64(vmulq_f64(vdupq_n_f64(H[6]), U), vmulq_f64(vdupq_n_f64(H[7]), V)),
                                    vdupq_n_f64(H[8]));
    const float64x2_t iz = vdivq_f64(vdupq_n_f64(1.0), w);
    const float64x2_t x = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vdupq_n_f64(H[0]), U), vmulq_f64(vdupq_n_f64(H[1]), V)),
                                              vdupq_n_f64(H[2])), iz);
    const float64x2_t y = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(vdupq_n_f64(H[3]), U), vmulq_f64(vdupq_n_f64(H[4]), V)),
                                              vdupq_n_f64(H[5])), iz);
    p0->x = vgetq_lane_f64(x, 0), p0->y = vgetq_lane_f64(y, 0);
    p1->x = vgetq_lane_f64(x, 1), p1->y = vgetq_lane_f64(y, 1);
#else
    *p0 = project(H, u0, v0);
    *p1 = project(H, u1, v1);
#endif
}

typedef struct {
    double H[9];
    int lens;
    lens_frame f;
} quad_map;

static double lens_departure(const lens_frame *f, const double Hp[9], const double H[9]) {
    static const double at[5][2] = {{0.5, 0}, {1, 0.5}, {0.5, 1}, {0, 0.5}, {0.5, 0.5}};
    double departure = 0;
    for (int k = 0; k < 5; k++) {
        const vec2 a = project(Hp, at[k][0], at[k][1]), b = project(H, at[k][0], at[k][1]);
        vec2 c;
        if (!lens_from_plane(f, a.x, a.y, &c)) return HUGE_VAL;
        departure = fmax(departure, vec_length(c.x - b.x, c.y - b.y));
    }
    return departure;
}

static void quad_map_init(const image_view *im, const vec2 q[4], quad_map *m) {
    vec2 plane[4];
    square_to_quad(q, m->H);
    m->lens = 0;
    if (im->lens == NULL || !lens_frame_init(im->lens, q, &m->f, plane, NAPA_LENS_STRAIGHT_PX)) return;
    lens_memo *memo = im->lens->memo;
    double Hp[9], departure = -1;
    square_to_quad(plane, Hp);
    lens_memo *hit = memo != NULL && memo->valid && same_corners(q, memo->key) ? memo : NULL;
    if (hit != NULL) departure = hit->departure;
    if (departure < 0) {
        departure = lens_departure(&m->f, Hp, m->H);
        if (hit != NULL) hit->departure = departure;
    }
    if (departure < NAPA_LENS_BIAS_STRAIGHT_PX) return;
    m->lens = 1;
    memcpy(m->H, Hp, sizeof Hp);
}

static int lens_bends(const image_view *im, const vec2 q[4]) {
    if (im->lens == NULL) return 0;
    quad_map m;
    quad_map_init(im, q, &m);
    return m.lens;
}

static inline vec2 quad_point(const quad_map *m, double u, double v) {
    vec2 p = project(m->H, u, v);
    if (m->lens) {
        vec2 d = {-1, -1};
        lens_from_plane(&m->f, p.x, p.y, &d);
        return d;
    }
    return p;
}

static void cubic_through(const vec2 node[4], vec2 c[4]) {
    const vec2 d1 = {node[1].x - node[0].x, node[1].y - node[0].y};
    const vec2 d2 = {node[2].x - 2 * node[1].x + node[0].x, node[2].y - 2 * node[1].y + node[0].y};
    const vec2 d3 = {node[3].x - 3 * node[2].x + 3 * node[1].x - node[0].x, node[3].y - 3 * node[2].y + 3 * node[1].y - node[0].y};
    c[0] = node[0];
    c[1].x = d1.x - d2.x / 2 + d3.x / 3, c[1].y = d1.y - d2.y / 2 + d3.y / 3;
    c[2].x = (d2.x - d3.x) / 2, c[2].y = (d2.y - d3.y) / 2;
    c[3].x = d3.x / 6, c[3].y = d3.y / 6;
}

static void quad_sample_line(const image_view *im, const quad_map *m, const double *u, const double *v, int n, double *out, vec2 *raw) {
    if (!m->lens) {
        sample_points_impl(im, m->H, u, v, n, out, raw);
        return;
    }
    vec2 node[4], c[4];
    for (int k = 0; k < 4; k++) node[k] = quad_point(m, u[0] + (u[n - 1] - u[0]) * k / 3, v[0] + (v[n - 1] - v[0]) * k / 3);
    cubic_through(node, c);
    const double h = 3.0 / (n - 1), a1x = c[1].x * h, a2x = c[2].x * h * h, a3x = c[3].x * h * h * h;
    const double a1y = c[1].y * h, a2y = c[2].y * h * h, a3y = c[3].y * h * h * h;
    double x = c[0].x, y = c[0].y, f1x = a1x + a2x + a3x, f1y = a1y + a2y + a3y, f2x = 2 * a2x + 6 * a3x, f2y = 2 * a2y + 6 * a3y;
    const double f3x = 6 * a3x, f3y = 6 * a3y;
    double xs[64], ys[64];
    for (int i = 0; i < n; i++) {
        xs[i] = x, ys[i] = y;
        x += f1x, y += f1y, f1x += f2x, f1y += f2y, f2x += f3x, f2y += f3y;
    }
    static const double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    sample_points_impl(im, identity, xs, ys, n, out, raw);
}

#define NAPA_CE(a, b) do { const double lo_ = x[a] < x[b] ? x[a] : x[b], hi_ = x[a] < x[b] ? x[b] : x[a]; \
    x[a] = lo_, x[b] = hi_; } while (0)
static double median_28(const double *v) {
    double x[28];
    memcpy(x, v, sizeof x);
    NAPA_CE(0, 1); NAPA_CE(2, 3); NAPA_CE(4, 5); NAPA_CE(6, 7); NAPA_CE(8, 9); NAPA_CE(10, 11); NAPA_CE(12, 13);
    NAPA_CE(14, 15); NAPA_CE(16, 17); NAPA_CE(18, 19); NAPA_CE(20, 21); NAPA_CE(22, 23); NAPA_CE(24, 25);
    NAPA_CE(26, 27); NAPA_CE(0, 2); NAPA_CE(1, 3); NAPA_CE(4, 6); NAPA_CE(5, 7); NAPA_CE(8, 10); NAPA_CE(9, 11);
    NAPA_CE(12, 14); NAPA_CE(13, 15); NAPA_CE(16, 18); NAPA_CE(17, 19); NAPA_CE(20, 22); NAPA_CE(21, 23);
    NAPA_CE(24, 26); NAPA_CE(25, 27); NAPA_CE(1, 2); NAPA_CE(5, 6); NAPA_CE(9, 10); NAPA_CE(13, 14);
    NAPA_CE(17, 18); NAPA_CE(21, 22); NAPA_CE(25, 26); NAPA_CE(0, 4); NAPA_CE(1, 5); NAPA_CE(2, 6); NAPA_CE(3, 7);
    NAPA_CE(8, 12); NAPA_CE(9, 13); NAPA_CE(10, 14); NAPA_CE(11, 15); NAPA_CE(16, 20); NAPA_CE(17, 21);
    NAPA_CE(18, 22); NAPA_CE(19, 23); NAPA_CE(2, 4); NAPA_CE(3, 5); NAPA_CE(10, 12); NAPA_CE(11, 13);
    NAPA_CE(18, 20); NAPA_CE(19, 21); NAPA_CE(1, 2); NAPA_CE(3, 4); NAPA_CE(5, 6); NAPA_CE(9, 10); NAPA_CE(11, 12);
    NAPA_CE(13, 14); NAPA_CE(17, 18); NAPA_CE(19, 20); NAPA_CE(21, 22); NAPA_CE(25, 26); NAPA_CE(0, 8);
    NAPA_CE(1, 9); NAPA_CE(2, 10); NAPA_CE(3, 11); NAPA_CE(4, 12); NAPA_CE(5, 13); NAPA_CE(6, 14); NAPA_CE(7, 15);
    NAPA_CE(16, 24); NAPA_CE(17, 25); NAPA_CE(18, 26); NAPA_CE(19, 27); NAPA_CE(4, 8); NAPA_CE(5, 9);
    NAPA_CE(6, 10); NAPA_CE(7, 11); NAPA_CE(20, 24); NAPA_CE(21, 25); NAPA_CE(22, 26); NAPA_CE(23, 27);
    NAPA_CE(2, 4); NAPA_CE(3, 5); NAPA_CE(6, 8); NAPA_CE(7, 9); NAPA_CE(10, 12); NAPA_CE(11, 13); NAPA_CE(18, 20);
    NAPA_CE(19, 21); NAPA_CE(22, 24); NAPA_CE(23, 25); NAPA_CE(1, 2); NAPA_CE(3, 4); NAPA_CE(5, 6); NAPA_CE(7, 8);
    NAPA_CE(9, 10); NAPA_CE(11, 12); NAPA_CE(13, 14); NAPA_CE(17, 18); NAPA_CE(19, 20); NAPA_CE(21, 22);
    NAPA_CE(23, 24); NAPA_CE(25, 26); NAPA_CE(0, 16); NAPA_CE(1, 17); NAPA_CE(2, 18); NAPA_CE(3, 19);
    NAPA_CE(4, 20); NAPA_CE(5, 21); NAPA_CE(6, 22); NAPA_CE(7, 23); NAPA_CE(8, 24); NAPA_CE(9, 25); NAPA_CE(10, 26);
    NAPA_CE(11, 27); NAPA_CE(8, 16); NAPA_CE(9, 17); NAPA_CE(10, 18); NAPA_CE(11, 19); NAPA_CE(12, 20);
    NAPA_CE(13, 21); NAPA_CE(14, 22); NAPA_CE(7, 11); NAPA_CE(12, 16); NAPA_CE(13, 17); NAPA_CE(14, 18);
    NAPA_CE(11, 13); NAPA_CE(14, 16); NAPA_CE(13, 14);
    return 0.5 * (x[13] + x[14]);
}
static double median_36(const double *v) {
    double x[36];
    memcpy(x, v, sizeof x);
    NAPA_CE(0, 1); NAPA_CE(2, 3); NAPA_CE(4, 5); NAPA_CE(6, 7); NAPA_CE(8, 9); NAPA_CE(10, 11); NAPA_CE(12, 13);
    NAPA_CE(14, 15); NAPA_CE(16, 17); NAPA_CE(18, 19); NAPA_CE(20, 21); NAPA_CE(22, 23); NAPA_CE(24, 25);
    NAPA_CE(26, 27); NAPA_CE(28, 29); NAPA_CE(30, 31); NAPA_CE(32, 33); NAPA_CE(34, 35); NAPA_CE(0, 2);
    NAPA_CE(1, 3); NAPA_CE(4, 6); NAPA_CE(5, 7); NAPA_CE(8, 10); NAPA_CE(9, 11); NAPA_CE(12, 14); NAPA_CE(13, 15);
    NAPA_CE(16, 18); NAPA_CE(17, 19); NAPA_CE(20, 22); NAPA_CE(21, 23); NAPA_CE(24, 26); NAPA_CE(25, 27);
    NAPA_CE(28, 30); NAPA_CE(29, 31); NAPA_CE(32, 34); NAPA_CE(33, 35); NAPA_CE(1, 2); NAPA_CE(5, 6);
    NAPA_CE(9, 10); NAPA_CE(13, 14); NAPA_CE(17, 18); NAPA_CE(21, 22); NAPA_CE(25, 26); NAPA_CE(29, 30);
    NAPA_CE(33, 34); NAPA_CE(0, 4); NAPA_CE(1, 5); NAPA_CE(2, 6); NAPA_CE(3, 7); NAPA_CE(8, 12); NAPA_CE(9, 13);
    NAPA_CE(10, 14); NAPA_CE(11, 15); NAPA_CE(16, 20); NAPA_CE(17, 21); NAPA_CE(18, 22); NAPA_CE(19, 23);
    NAPA_CE(24, 28); NAPA_CE(25, 29); NAPA_CE(26, 30); NAPA_CE(27, 31); NAPA_CE(2, 4); NAPA_CE(3, 5);
    NAPA_CE(10, 12); NAPA_CE(11, 13); NAPA_CE(18, 20); NAPA_CE(19, 21); NAPA_CE(26, 28); NAPA_CE(27, 29);
    NAPA_CE(1, 2); NAPA_CE(3, 4); NAPA_CE(5, 6); NAPA_CE(9, 10); NAPA_CE(11, 12); NAPA_CE(13, 14); NAPA_CE(17, 18);
    NAPA_CE(19, 20); NAPA_CE(21, 22); NAPA_CE(25, 26); NAPA_CE(27, 28); NAPA_CE(29, 30); NAPA_CE(33, 34);
    NAPA_CE(0, 8); NAPA_CE(1, 9); NAPA_CE(2, 10); NAPA_CE(3, 11); NAPA_CE(4, 12); NAPA_CE(5, 13); NAPA_CE(6, 14);
    NAPA_CE(7, 15); NAPA_CE(16, 24); NAPA_CE(17, 25); NAPA_CE(18, 26); NAPA_CE(19, 27); NAPA_CE(20, 28);
    NAPA_CE(21, 29); NAPA_CE(22, 30); NAPA_CE(23, 31); NAPA_CE(4, 8); NAPA_CE(5, 9); NAPA_CE(6, 10); NAPA_CE(7, 11);
    NAPA_CE(20, 24); NAPA_CE(21, 25); NAPA_CE(22, 26); NAPA_CE(23, 27); NAPA_CE(2, 4); NAPA_CE(3, 5); NAPA_CE(6, 8);
    NAPA_CE(7, 9); NAPA_CE(10, 12); NAPA_CE(11, 13); NAPA_CE(18, 20); NAPA_CE(19, 21); NAPA_CE(22, 24);
    NAPA_CE(23, 25); NAPA_CE(26, 28); NAPA_CE(27, 29); NAPA_CE(1, 2); NAPA_CE(3, 4); NAPA_CE(5, 6); NAPA_CE(7, 8);
    NAPA_CE(9, 10); NAPA_CE(11, 12); NAPA_CE(13, 14); NAPA_CE(17, 18); NAPA_CE(19, 20); NAPA_CE(21, 22);
    NAPA_CE(23, 24); NAPA_CE(25, 26); NAPA_CE(27, 28); NAPA_CE(29, 30); NAPA_CE(33, 34); NAPA_CE(0, 16);
    NAPA_CE(1, 17); NAPA_CE(2, 18); NAPA_CE(3, 19); NAPA_CE(4, 20); NAPA_CE(5, 21); NAPA_CE(6, 22); NAPA_CE(7, 23);
    NAPA_CE(8, 24); NAPA_CE(9, 25); NAPA_CE(10, 26); NAPA_CE(11, 27); NAPA_CE(12, 28); NAPA_CE(13, 29);
    NAPA_CE(14, 30); NAPA_CE(15, 31); NAPA_CE(8, 16); NAPA_CE(9, 17); NAPA_CE(10, 18); NAPA_CE(11, 19);
    NAPA_CE(12, 20); NAPA_CE(13, 21); NAPA_CE(14, 22); NAPA_CE(15, 23); NAPA_CE(4, 8); NAPA_CE(5, 9);
    NAPA_CE(6, 10); NAPA_CE(7, 11); NAPA_CE(12, 16); NAPA_CE(13, 17); NAPA_CE(14, 18); NAPA_CE(15, 19);
    NAPA_CE(20, 24); NAPA_CE(21, 25); NAPA_CE(22, 26); NAPA_CE(23, 27); NAPA_CE(2, 4); NAPA_CE(3, 5); NAPA_CE(7, 9);
    NAPA_CE(10, 12); NAPA_CE(11, 13); NAPA_CE(14, 16); NAPA_CE(15, 17); NAPA_CE(18, 20); NAPA_CE(19, 21);
    NAPA_CE(22, 24); NAPA_CE(23, 25); NAPA_CE(1, 2); NAPA_CE(3, 4); NAPA_CE(9, 10); NAPA_CE(11, 12);
    NAPA_CE(13, 14); NAPA_CE(15, 16); NAPA_CE(17, 18); NAPA_CE(19, 20); NAPA_CE(21, 22); NAPA_CE(23, 24);
    NAPA_CE(33, 34); NAPA_CE(0, 32); NAPA_CE(1, 33); NAPA_CE(2, 34); NAPA_CE(3, 35); NAPA_CE(16, 32);
    NAPA_CE(17, 33); NAPA_CE(18, 34); NAPA_CE(19, 35); NAPA_CE(9, 17); NAPA_CE(10, 18); NAPA_CE(11, 19);
    NAPA_CE(12, 20); NAPA_CE(13, 21); NAPA_CE(14, 22); NAPA_CE(15, 23); NAPA_CE(24, 32); NAPA_CE(13, 17);
    NAPA_CE(14, 18); NAPA_CE(15, 19); NAPA_CE(20, 24); NAPA_CE(15, 17); NAPA_CE(18, 20); NAPA_CE(17, 18);
    return 0.5 * (x[17] + x[18]);
}
#undef NAPA_CE

static double median_even(const double *v, int n) {
    if (n == 28) return median_28(v);
    if (n == 36) return median_36(v);
    double buf[3][68];
    const double *src = v;
    int m = n, k = n / 2 - 1, cur = -1;
    double above = HUGE_VAL;
    for (;;) {
        const double p = src[m / 2];
        const int lo_b = cur == 0 ? 1 : 0, hi_b = cur == 2 || cur < 0 ? 1 : 2;
        double *lo = buf[lo_b], *hi = buf[hi_b];
        int nl = 0, nh = 0;
        for (int i = 0; i < m; i++) {
            const double x = src[i];
            lo[nl] = x, hi[nh] = x;
            nl += x < p, nh += x > p;
        }
        const int ne = m - nl - nh;
        if (k < nl) {
            above = p, src = lo, m = nl, cur = lo_b;
        } else if (k < nl + ne) {
            double next = above;
            if (k + 1 < nl + ne) next = p;
            else
                for (int i = 0; i < nh; i++) next = hi[i] < next ? hi[i] : next;
            return 0.5 * (p + next);
        } else {
            k -= nl + ne, src = hi, m = nh, cur = hi_b;
        }
    }
}

static int errors_connected(const family_layout *L, uint64_t diff) {
    if (napa_popcount64(diff) <= 1) return 1;
    uint64_t reached = diff & (~diff + 1), last = 0;
    while (reached != last) {
        last = reached;
        for (int k = 0; k < L->nbits; k++)
            if (reached >> (L->nbits - 1 - k) & 1) reached |= L->near[k] & diff;
    }
    return reached == diff;
}

static NAPA_FORCE_INLINE double lobe_centroid_win(const double *prof, int from, int to, int falling, int base_idx) {
    double g[64], best = 0;
    int bj = -1;
    const int n = to - from + 1;
    for (int k = 0; k < n; k++) {
        const int j = from + k;
        g[k] = falling ? prof[j - 1] - prof[j + 1] : prof[j + 1] - prof[j - 1];
        if (g[k] > best) best = g[k], bj = k;
    }
    if (bj < 0) return -1;
    const double thr = 0.05 * best;
    int jl = bj, jr = bj;
    while (jl > 0 && g[jl - 1] > thr) jl--;
    while (jr + 1 < n && g[jr + 1] > thr) jr++;
    double sg = 0, sj = 0;
    for (int k = jl; k <= jr; k++) sg += g[k], sj += g[k] * (base_idx + from + k);
    return sj / sg;
}

static double lobe_centroid(const double *prof, int from, int to, int falling) {
    return lobe_centroid_win(prof, from, to, falling, 0);
}

static double select_kth(const double *a, int n, int k, double *scratch) {
    memcpy(scratch, a, (size_t)n * sizeof(double));
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const double p = scratch[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (scratch[i] < p) i++;
            while (scratch[j] > p) j--;
            if (i <= j) { const double t = scratch[i]; scratch[i] = scratch[j]; scratch[j] = t; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return scratch[k];
}

static double median_of(const double *a, int n, double *scratch) {
    const double upper = select_kth(a, n, n / 2, scratch);
    return n & 1 ? upper : 0.5 * (select_kth(a, n, n / 2 - 1, scratch) + upper);
}

static vec2 border_probe_point(const quad_map *M, const family_layout *L, int side, int c) {
    const double *depth = L->border_depth[side == 1 || side == 2];
    const double along = L->cell_center[L->outer + c + 1];
    const int horizontal = side == 0 || side == 2;
    return horizontal ? quad_point(M, along, depth[BORDER_PROFILE_SAMPLES - 1])
                      : quad_point(M, depth[BORDER_PROFILE_SAMPLES - 1], along);
}

static void border_profile(const image_view *im, const quad_map *M, const family_layout *L, int side, int c,
                           vec2 pc, double payload, double prof[BORDER_PROFILE_SAMPLES],
                           vec2 pts[BORDER_PROFILE_SAMPLES]) {
    enum { N = BORDER_PROFILE_SAMPLES };
    const double *depth = L->border_depth[side == 1 || side == 2];
    const double along = L->cell_center[L->outer + c + 1];
    const int horizontal = side == 0 || side == 2;
    double fixed[N - 1];
    for (int j = 0; j < N - 1; j++) fixed[j] = along;
    quad_sample_line(im, M, horizontal ? fixed : depth, horizontal ? depth : fixed, N - 1, prof, pts);
    pts[N - 1] = pc;
    prof[N - 1] = payload;
}

typedef char napa_border_cells_fit[NAPA_BORDER_CELLS_MAX >= 4 * (16 - 2) ? 1 : -1];
typedef char napa_border_profile_odd[(BORDER_PROFILE_SAMPLES & 1) ? 1 : -1];

#ifdef NAPA_NEON64
static NAPA_FORCE_INLINE int lobe_centroid_pair_neon64(const double bp[BORDER_PROFILE_SAMPLES], double *jo_out,
                                                       double *ji_out) {
    enum { N = BORDER_PROFILE_SAMPLES, HALF = N / 2, M = HALF - 1 };
    double go[M], gi[M];
    float64x2_t vo[M / 2], vi[M / 2];
    float64x2_t vmax_o = vdupq_n_f64(0.0), vmax_i = vdupq_n_f64(0.0);
    for (int i = 0; i < M / 2; i++) {
        const int k = 2 * i;
        vo[i] = vsubq_f64(vld1q_f64(bp + k), vld1q_f64(bp + k + 2));
        vi[i] = vsubq_f64(vld1q_f64(bp + HALF + 2 + k), vld1q_f64(bp + HALF + k));
        vst1q_f64(go + k, vo[i]), vst1q_f64(gi + k, vi[i]);
        vmax_o = vmaxnmq_f64(vmax_o, vo[i]), vmax_i = vmaxnmq_f64(vmax_i, vi[i]);
    }
    double best_o = vmaxvq_f64(vmax_o), best_i = vmaxvq_f64(vmax_i);
    if (M & 1) {
        go[M - 1] = bp[M - 1] - bp[M + 1];
        gi[M - 1] = bp[HALF + 1 + M] - bp[HALF - 1 + M];
        if (go[M - 1] > best_o) best_o = go[M - 1];
        if (gi[M - 1] > best_i) best_i = gi[M - 1];
    }
    if (!(best_o > 0.0) || !(best_i > 0.0)) return 0;
    const double thro = 0.05 * best_o, thri = 0.05 * best_i;
    const float64x2_t vbo = vdupq_n_f64(best_o), vbi = vdupq_n_f64(best_i);
    const float64x2_t vto = vdupq_n_f64(thro), vti = vdupq_n_f64(thri);
    static const uint64_t bpair[2] = {1u, 2u};
    uint64x2_t pko = vdupq_n_u64(0), pki = vdupq_n_u64(0);
    uint64x2_t abo = vdupq_n_u64(0), abi = vdupq_n_u64(0);
    uint64x2_t bit = vld1q_u64(bpair);
    for (int i = 0; i < M / 2; i++) {
        pko = vorrq_u64(pko, vandq_u64(vceqq_f64(vo[i], vbo), bit));
        pki = vorrq_u64(pki, vandq_u64(vceqq_f64(vi[i], vbi), bit));
        abo = vorrq_u64(abo, vandq_u64(vcgtq_f64(vo[i], vto), bit));
        abi = vorrq_u64(abi, vandq_u64(vcgtq_f64(vi[i], vti), bit));
        bit = vshlq_n_u64(bit, 2);
    }
    uint64_t pm_o = vaddvq_u64(pko), pm_i = vaddvq_u64(pki);
    uint64_t ab_o = vaddvq_u64(abo), ab_i = vaddvq_u64(abi);
    if (M & 1) {
        const uint64_t last_b = UINT64_C(1) << (M - 1);
        if (go[M - 1] == best_o) pm_o |= last_b;
        if (gi[M - 1] == best_i) pm_i |= last_b;
        if (go[M - 1] > thro) ab_o |= last_b;
        if (gi[M - 1] > thri) ab_i |= last_b;
    }
    const int bo = napa_ctz64(pm_o), bi = napa_ctz64(pm_i);
    const uint64_t zo = ~(ab_o << 1), zi = ~(ab_i << 1);
    const int jlo = 63 - napa_clz64(zo & ((UINT64_C(1) << (bo + 1)) - 1));
    const int jro = bo + napa_ctz64(zo >> (bo + 2));
    const int jli = 63 - napa_clz64(zi & ((UINT64_C(1) << (bi + 1)) - 1));
    const int jri = bi + napa_ctz64(zi >> (bi + 2));
    double sgo = 0, sjo = 0, sgi = 0, sji = 0;
    for (int k = jlo; k <= jro; k++) sgo += go[k], sjo += go[k] * (1 + k);
    for (int k = jli; k <= jri; k++) sgi += gi[k], sji += gi[k] * (HALF + 1 + k);
    const float64x2_t vnum = vcombine_f64(vdup_n_f64(sjo), vdup_n_f64(sji));
    const float64x2_t vden = vcombine_f64(vdup_n_f64(sgo), vdup_n_f64(sgi));
    const float64x2_t vres = vdivq_f64(vnum, vden);
    *jo_out = vgetq_lane_f64(vres, 0), *ji_out = vgetq_lane_f64(vres, 1);
    return 1;
}

static NAPA_FORCE_INLINE void sample_const_axis_line_neon64(
    const image_view *im, const float64x2_t vh[9], const float64x2_t vone, int const_u,
    double fixed, const double *var, int n, double *out, int pf) {
    const int stride = im->stride, invert = im->invert;
    const float64x2_t vf = vdupq_n_f64(fixed), c255 = vdupq_n_f64(255.0);
    const float64x2_t cx = vmulq_f64(const_u ? vh[0] : vh[1], vf);
    const float64x2_t cy = vmulq_f64(const_u ? vh[3] : vh[4], vf);
    const float64x2_t cw = vmulq_f64(const_u ? vh[6] : vh[7], vf);
    const float64x2_t hx = const_u ? vh[1] : vh[0];
    const float64x2_t hy = const_u ? vh[4] : vh[3];
    const float64x2_t hw = const_u ? vh[7] : vh[6];
    int i = 0;
    if (pf) {
        enum { LINE_BATCH = 16 };
        while (n - i >= 2) {
            bilinear_pair samples[LINE_BATCH];
            int pairs = (n - i) / 2;
            if (pairs > LINE_BATCH) pairs = LINE_BATCH;
            int j = 0;
            for (; j + 1 < pairs; j += 2) {
                const float64x2_t v0 = vld1q_f64(var + i + 2 * j), v1 = vld1q_f64(var + i + 2 * j + 2);
                const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, v0)), vh[8]));
                const float64x2_t iz1 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, v1)), vh[8]));
                const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, v0)), vh[2]), iz0);
                const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, v0)), vh[5]), iz0);
                const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, v1)), vh[2]), iz1);
                const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, v1)), vh[5]), iz1);
                samples[j] = prepare_bilinear_pair(im, x0, y0);
                NAPA_SAMPLE_PREFETCH(samples[j].pa);
                NAPA_SAMPLE_PREFETCH(samples[j].pb);
                NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
                samples[j + 1] = prepare_bilinear_pair(im, x1, y1);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pa);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pb);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pb + stride);
            }
            for (; j < pairs; j++) {
                const float64x2_t v0 = vld1q_f64(var + i + 2 * j);
                const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, v0)), vh[8]));
                const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, v0)), vh[2]), iz0);
                const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, v0)), vh[5]), iz0);
                samples[j] = prepare_bilinear_pair(im, x0, y0);
                NAPA_SAMPLE_PREFETCH(samples[j].pa);
                NAPA_SAMPLE_PREFETCH(samples[j].pb);
                NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
            }
            if (!invert) {
                int p = 0;
                for (; p + 1 < pairs; p += 2) {
                    const float64x2_t r0 = read_bilinear_pair_raw(stride, samples[p]);
                    const float64x2_t r1 = read_bilinear_pair_raw(stride, samples[p + 1]);
                    vst1q_f64(out + i + 2 * p, r0);
                    vst1q_f64(out + i + 2 * p + 2, r1);
                }
                if (p < pairs) vst1q_f64(out + i + 2 * p, read_bilinear_pair_raw(stride, samples[p]));
            } else {
                for (int p = 0; p < pairs; p++)
                    vst1q_f64(out + i + 2 * p, vsubq_f64(c255, read_bilinear_pair_raw(stride, samples[p])));
            }
            i += 2 * pairs;
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            const float64x2_t v0 = vld1q_f64(var + i), v1 = vld1q_f64(var + i + 2);
            const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, v0)), vh[8]));
            const float64x2_t iz1 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, v1)), vh[8]));
            const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, v0)), vh[2]), iz0);
            const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, v0)), vh[5]), iz0);
            const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, v1)), vh[2]), iz1);
            const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, v1)), vh[5]), iz1);
            float64x2_t r0 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x0, y0));
            float64x2_t r1 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x1, y1));
            if (invert) r0 = vsubq_f64(c255, r0), r1 = vsubq_f64(c255, r1);
            vst1q_f64(out + i, r0);
            vst1q_f64(out + i + 2, r1);
        }
        for (; i + 2 <= n; i += 2) {
            const float64x2_t v0 = vld1q_f64(var + i);
            const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, v0)), vh[8]));
            const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, v0)), vh[2]), iz0);
            const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, v0)), vh[5]), iz0);
            float64x2_t r0 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x0, y0));
            if (invert) r0 = vsubq_f64(c255, r0);
            vst1q_f64(out + i, r0);
        }
    }
    if (i < n) {
        const double u_last = const_u ? fixed : var[i], v_last = const_u ? var[i] : fixed;
        const double iz = 1.0 / (vgetq_lane_f64(vh[6], 0) * u_last + vgetq_lane_f64(vh[7], 0) * v_last + vgetq_lane_f64(vh[8], 0));
        const double x = (vgetq_lane_f64(vh[0], 0) * u_last + vgetq_lane_f64(vh[1], 0) * v_last + vgetq_lane_f64(vh[2], 0)) * iz;
        const double y = (vgetq_lane_f64(vh[3], 0) * u_last + vgetq_lane_f64(vh[4], 0) * v_last + vgetq_lane_f64(vh[5], 0)) * iz;
        out[i] = sample_bilinear(im, x, y);
    }
}
#endif

static int border_bias(const family_layout *L, const image_view *im, const vec2 q[4], double black, double white,
                       double *delta, double *disagreement, double *thin_cell) {
    enum { N = BORDER_PROFILE_SAMPLES, AT_OUTLINE = (N - 1) / 4, AT_ONE_CELL = 3 * (N - 1) / 4 };
    double cell_d[NAPA_BORDER_CELLS_MAX], mean_cell = 0;
    unsigned char cell_side[NAPA_BORDER_CELLS_MAX];
    quad_map M;
    double sum = 0, side_sum[4] = {0, 0, 0, 0};
    int n = 0, side_n[4] = {0, 0, 0, 0};
    quad_map_init(im, q, &M);
    double mid = 0.5 * (black + white);
    *thin_cell = HUGE_VAL;
    if (!M.lens) {
        double snx[4], sny[4];
        double pu[NAPA_BORDER_CELLS_MAX], pv[NAPA_BORDER_CELLS_MAX], pval[NAPA_BORDER_CELLS_MAX];
        unsigned char p_side[NAPA_BORDER_CELLS_MAX], p_c[NAPA_BORDER_CELLS_MAX];
        int nprobes = 0;
        for (int side = 0; side < 4; side++) {
            double nx = q[side].y - q[(side + 1) & 3].y;
            double ny = q[(side + 1) & 3].x - q[side].x;
            double side_len = vec_length(nx, ny);
            if (!(side_len > 0 && isfinite(side_len))) continue;
            nx /= side_len, ny /= side_len;
            snx[side] = nx, sny[side] = ny;
            const double *depth = L->border_depth[side == 1 || side == 2];
            const int horizontal = side == 0 || side == 2;
            for (int c = 1; c < L->width - 1; c += L->width - 3) {
                const double along = L->cell_center[L->outer + c + 1];
                vec2 e0, e1;
                if (horizontal) project_pair_quad(M.H, along, depth[AT_OUTLINE], along, depth[AT_ONE_CELL], &e0, &e1);
                else project_pair_quad(M.H, depth[AT_OUTLINE], along, depth[AT_ONE_CELL], along, &e0, &e1);
                const double cell_px = fabs((e1.x - e0.x) * nx + (e1.y - e0.y) * ny);
                if (cell_px < *thin_cell) *thin_cell = cell_px;
            }
            for (int c = 1; c < L->width - 1; c++) {
                const double along = L->cell_center[L->outer + c + 1];
                pu[nprobes] = horizontal ? along : depth[N - 1];
                pv[nprobes] = horizontal ? depth[N - 1] : along;
                p_side[nprobes] = (unsigned char)side;
                p_c[nprobes] = (unsigned char)c;
                nprobes++;
            }
        }
        if (nprobes > 0) sample_points(im, M.H, pu, pv, nprobes, pval);
        int active_idx[NAPA_BORDER_CELLS_MAX], nactive = 0;
        for (int p = 0; p < nprobes; p++) {
            active_idx[nactive] = p;
            nactive += pval[p] >= mid;
        }
#ifdef NAPA_NEON64
        const float64x2_t vh[9] = {
            vdupq_n_f64(M.H[0]), vdupq_n_f64(M.H[1]), vdupq_n_f64(M.H[2]),
            vdupq_n_f64(M.H[3]), vdupq_n_f64(M.H[4]), vdupq_n_f64(M.H[5]),
            vdupq_n_f64(M.H[6]), vdupq_n_f64(M.H[7]), vdupq_n_f64(M.H[8]),
        };
        const float64x2_t vone = vdupq_n_f64(1.0);
#ifdef NAPA_LINUX_AARCH64
        const int line_pf = (size_t)im->h * im->stride > (1u << 20);
#else
        const int line_pf = 0;
#endif
        for (int a = 0; a < nactive; a++) {
            const int p = active_idx[a], side = p_side[p], c = p_c[p];
            const double *depth = L->border_depth[side == 1 || side == 2];
            const double along = L->cell_center[L->outer + c + 1];
            const int horizontal = side == 0 || side == 2;
            const float64x2_t va = vdupq_n_f64(along);
            const float64x2_t cx = vmulq_f64(horizontal ? vh[0] : vh[1], va);
            const float64x2_t cy = vmulq_f64(horizontal ? vh[3] : vh[4], va);
            const float64x2_t cw = vmulq_f64(horizontal ? vh[6] : vh[7], va);
            const float64x2_t hx = horizontal ? vh[1] : vh[0];
            const float64x2_t hy = horizontal ? vh[4] : vh[3];
            const float64x2_t hw = horizontal ? vh[7] : vh[6];
            double bp[N];
            sample_const_axis_line_neon64(im, vh, vone, horizontal, along, depth, N - 1, bp, line_pf);
            bp[N - 1] = pval[p];
            double jo, ji;
            if (!lobe_centroid_pair_neon64(bp, &jo, &ji)) continue;
            const int io = (int)jo, ii = (int)ji;
            const float64x2_t d0 = vcombine_f64(vdup_n_f64(depth[io]), vdup_n_f64(depth[io + 1]));
            const float64x2_t d1 = vcombine_f64(vdup_n_f64(depth[ii]), vdup_n_f64(depth[ii + 1]));
            const float64x2_t d2 = vcombine_f64(vdup_n_f64(depth[AT_OUTLINE]), vdup_n_f64(depth[AT_ONE_CELL]));
            const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, d0)), vh[8]));
            const float64x2_t iz1 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, d1)), vh[8]));
            const float64x2_t iz2 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, d2)), vh[8]));
            const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, d0)), vh[2]), iz0);
            const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, d0)), vh[5]), iz0);
            const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, d1)), vh[2]), iz1);
            const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, d1)), vh[5]), iz1);
            const float64x2_t x2 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, d2)), vh[2]), iz2);
            const float64x2_t y2 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, d2)), vh[5]), iz2);
            const double fo = jo - io, fi = ji - ii;
            const double nx = snx[side], ny = sny[side];
            const double width_px = fabs((vgetq_lane_f64(x1, 0) + (vgetq_lane_f64(x1, 1) - vgetq_lane_f64(x1, 0)) * fi -
                                          vgetq_lane_f64(x0, 0) - (vgetq_lane_f64(x0, 1) - vgetq_lane_f64(x0, 0)) * fo) * nx +
                                         (vgetq_lane_f64(y1, 0) + (vgetq_lane_f64(y1, 1) - vgetq_lane_f64(y1, 0)) * fi -
                                          vgetq_lane_f64(y0, 0) - (vgetq_lane_f64(y0, 1) - vgetq_lane_f64(y0, 0)) * fo) * ny);
            const double cell_px = fabs((vgetq_lane_f64(x2, 1) - vgetq_lane_f64(x2, 0)) * nx +
                                        (vgetq_lane_f64(y2, 1) - vgetq_lane_f64(y2, 0)) * ny);
            cell_d[n] = (cell_px - width_px) / 1.75;
            cell_side[n] = (unsigned char)side;
            n++;
        }
#else
        enum { BORDER_CHUNK = 24 };
        double bu[BORDER_CHUNK * (N - 1)], bv[BORDER_CHUNK * (N - 1)], bprof[BORDER_CHUNK * (N - 1)];
        for (int base = 0; base < nactive; base += BORDER_CHUNK) {
            const int chunk = nactive - base < BORDER_CHUNK ? nactive - base : BORDER_CHUNK;
            for (int a = 0; a < chunk; a++) {
                const int p = active_idx[base + a], side = p_side[p], c = p_c[p];
                const double *depth = L->border_depth[side == 1 || side == 2];
                const double along = L->cell_center[L->outer + c + 1];
                const int horizontal = side == 0 || side == 2;
                double *u_dst = bu + a * (N - 1), *v_dst = bv + a * (N - 1);
                if (horizontal) {
                    for (int j = 0; j < N - 1; j++) u_dst[j] = along, v_dst[j] = depth[j];
                } else {
                    for (int j = 0; j < N - 1; j++) u_dst[j] = depth[j], v_dst[j] = along;
                }
            }
            sample_points(im, M.H, bu, bv, chunk * (N - 1), bprof);
            for (int a = 0; a < chunk; a++) {
                const int p = active_idx[base + a], side = p_side[p], c = p_c[p];
                const double *bp = bprof + a * (N - 1);
                const double jo = lobe_centroid_win(bp, 1, N / 2 - 1, 1, 0);
                if (jo < 0) continue;
                double prof_hi[N - (N / 2)];
                memcpy(prof_hi, bp + N / 2, (N - 1 - N / 2) * sizeof(double));
                prof_hi[N - 1 - N / 2] = pval[p];
                const double ji = lobe_centroid_win(prof_hi, 1, N - 2 - N / 2, 0, N / 2);
                if (ji < 0) continue;
                const double *depth = L->border_depth[side == 1 || side == 2];
                const double along = L->cell_center[L->outer + c + 1];
                const int horizontal = side == 0 || side == 2;
                const int io = (int)jo, ii = (int)ji;
                vec2 a0, a1, b0, b1, e0, e1;
                if (horizontal) {
                    project_pair_quad(M.H, along, depth[io], along, depth[io + 1], &a0, &a1);
                    project_pair_quad(M.H, along, depth[ii], along, depth[ii + 1], &b0, &b1);
                    project_pair_quad(M.H, along, depth[AT_OUTLINE], along, depth[AT_ONE_CELL], &e0, &e1);
                } else {
                    project_pair_quad(M.H, depth[io], along, depth[io + 1], along, &a0, &a1);
                    project_pair_quad(M.H, depth[ii], along, depth[ii + 1], along, &b0, &b1);
                    project_pair_quad(M.H, depth[AT_OUTLINE], along, depth[AT_ONE_CELL], along, &e0, &e1);
                }
                const double fo = jo - io, fi = ji - ii;
                const double nx = snx[side], ny = sny[side];
                const double width_px = fabs((b0.x + (b1.x - b0.x) * fi - a0.x - (a1.x - a0.x) * fo) * nx +
                                             (b0.y + (b1.y - b0.y) * fi - a0.y - (a1.y - a0.y) * fo) * ny);
                const double cell_px = fabs((e1.x - e0.x) * nx + (e1.y - e0.y) * ny);
                cell_d[n] = (cell_px - width_px) / 1.75;
                cell_side[n] = (unsigned char)side;
                n++;
            }
        }
#endif
    } else {
        for (int side = 0; side < 4; side++) {
            double nx = q[side].y - q[(side + 1) & 3].y;
            double ny = q[(side + 1) & 3].x - q[side].x;
            double side_len = vec_length(nx, ny);
            if (!(side_len > 0 && isfinite(side_len))) continue;
            nx /= side_len; ny /= side_len;
            const double *depth = L->border_depth[side == 1 || side == 2];
            const int horizontal = side == 0 || side == 2;
            for (int c = 1; c < L->width - 1; c++) {
                const double along = L->cell_center[L->outer + c + 1];
                const vec2 e0 = horizontal ? quad_point(&M, along, depth[AT_OUTLINE]) : quad_point(&M, depth[AT_OUTLINE], along);
                const vec2 e1 = horizontal ? quad_point(&M, along, depth[AT_ONE_CELL]) : quad_point(&M, depth[AT_ONE_CELL], along);
                const double cell_px = fabs((e1.x - e0.x) * nx + (e1.y - e0.y) * ny);
                if (cell_px < *thin_cell) *thin_cell = cell_px;
            }
            vec2 probe[16];
            double payload[16];
            for (int c = 1; c < L->width - 1; c++) {
                probe[c] = border_probe_point(&M, L, side, c);
                payload[c] = sample_bilinear(im, probe[c].x, probe[c].y);
            }
            for (int c = 1; c < L->width - 1; c++) {
                double prof[N];
                vec2 pts[N];
                if (payload[c] < mid) continue;
                border_profile(im, &M, L, side, c, probe[c], payload[c], prof, pts);
                double jo = lobe_centroid(prof, 1, N / 2 - 1, 1), ji = lobe_centroid(prof, N / 2 + 1, N - 2, 0);
                if (jo < 0 || ji < 0) continue;
                vec2 a0 = pts[(int)jo], a1 = pts[(int)jo + 1], b0 = pts[(int)ji], b1 = pts[(int)ji + 1];
                double fo = jo - (int)jo, fi = ji - (int)ji;
                double width_px = fabs((b0.x + (b1.x - b0.x) * fi - a0.x - (a1.x - a0.x) * fo) * nx +
                                       (b0.y + (b1.y - b0.y) * fi - a0.y - (a1.y - a0.y) * fo) * ny);
                vec2 e0 = pts[AT_OUTLINE], e1 = pts[AT_ONE_CELL];
                double cell_px = fabs((e1.x - e0.x) * nx + (e1.y - e0.y) * ny);
                double d = (cell_px - width_px) / 1.75;
                cell_d[n] = d, cell_side[n] = (unsigned char)side;
                n++;
            }
        }
    }
    if (!n) return 0;
    double sorted[NAPA_BORDER_CELLS_MAX];
    const double middle = median_of(cell_d, n, sorted);
    for (int k = 0; k < 4; k++) mean_cell += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y) / L->cells;
    double reach = NAPA_BORDER_CELL_REACH * mean_cell;
    if (reach < 0.1) reach = 0.1;
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (!(fabs(cell_d[i] - middle) <= reach)) continue;
        sum += cell_d[i], side_sum[cell_side[i]] += cell_d[i], side_n[cell_side[i]]++, kept++;
    }
    n = kept;
    if (!n) return 0;
    *delta = sum / n;
    *disagreement = 0;
    for (int side = 0; side < 4; side++) {
        if (!side_n[side]) continue;
        const double share = fabs(side_sum[side] / side_n[side] - *delta) / ((0.05 + 0.25 * fabs(*delta)) * L->bias_slack);
        if (share > *disagreement) *disagreement = share;
    }
    return n;
}

typedef struct {
    const quad_map *m;
    int axis;
    double across, cells, x0, inv_step;
    vec2 c[4];
} quad_line;

static void quad_line_init(quad_line *l, const quad_map *m, int axis, double across, double cells, double x0, double x1) {
    const double step = (x1 - x0) / 3;
    l->m = m, l->axis = axis, l->across = across, l->cells = cells, l->x0 = x0, l->inv_step = 1 / step;
    if (m->lens) {
        vec2 node[4];
        for (int k = 0; k < 4; k++) {
            const double x = (x0 + k * step) / cells;
            node[k] = axis ? quad_point(m, across, x) : quad_point(m, x, across);
        }
        cubic_through(node, l->c);
    }
}

static inline vec2 quad_line_point(const quad_line *l, double x) {
    if (!l->m->lens) return l->axis ? project(l->m->H, l->across, x / l->cells) : project(l->m->H, x / l->cells, l->across);
    const double s = (x - l->x0) * l->inv_step;
    const vec2 p = {l->c[0].x + s * (l->c[1].x + s * (l->c[2].x + s * l->c[3].x)), l->c[0].y + s * (l->c[1].y + s * (l->c[2].y + s * l->c[3].y))};
    return p;
}

static int payload_bias(const family_layout *L, const image_view *im, const vec2 q[4], double black, double white, double *delta) {
    enum { PER = 3, MAXC = 16 };
    quad_map M;
    double A[2][3][3] = {{{0}}}, B[2][3] = {{0}};
    int n[2] = {0, 0};
    quad_map_init(im, q, &M);
    const double mid = 0.5 * (black + white);
    const int cells = L->cells, steps = (cells - 3) * PER;
    double scan_x[MAXC * PER + 1], scan_t[MAXC * PER + 1];
    for (int j = 0; j <= steps; j++) scan_x[j] = 1.5 + (double)j / PER, scan_t[j] = scan_x[j] / cells;
    if (!M.lens) {
        enum { MAX_LINES = 2 * (MAXC - 2), MAX_SCAN = MAX_LINES * ((MAXC - 3) * PER + 1), MAX_CROSS = MAX_LINES * MAXC };
        const int line_pts = steps + 1;
#ifdef NAPA_NEON64
        const float64x2_t vh[9] = {
            vdupq_n_f64(M.H[0]), vdupq_n_f64(M.H[1]), vdupq_n_f64(M.H[2]),
            vdupq_n_f64(M.H[3]), vdupq_n_f64(M.H[4]), vdupq_n_f64(M.H[5]),
            vdupq_n_f64(M.H[6]), vdupq_n_f64(M.H[7]), vdupq_n_f64(M.H[8]),
        };
        const float64x2_t vone = vdupq_n_f64(1.0), vhalf = vdupq_n_f64(0.5), vcells = vdupq_n_f64((double)cells);
        const float64x2_t vinv_cells = vdupq_n_f64(1.0 / (double)cells), vmid = vdupq_n_f64(mid);
        const float64x2_t c255 = vdupq_n_f64(255.0);
        const int pow2_cells = (cells & (cells - 1)) == 0;
        const int stride = im->stride, invert = im->invert;
#ifdef NAPA_LINUX_AARCH64
        const int line_pf = (size_t)im->h * stride > (1u << 20);
#else
        const int line_pf = 0;
#endif
        double xa[MAX_CROSS], xb[MAX_CROSS], va[MAX_CROSS], vb[MAX_CROSS];
        double c_hx[MAX_CROSS], c_hy[MAX_CROSS], c_hw[MAX_CROSS];
        unsigned char c_dark[MAX_CROSS];
        int ax_off[3] = {0, 0, 0}, total_k = 0;
        for (int axis = 0; axis < 2; axis++) {
            const double hcx = axis ? M.H[0] : M.H[1], hcy = axis ? M.H[3] : M.H[4], hcw = axis ? M.H[6] : M.H[7];
            for (int line = 1; line < cells - 1; line++) {
                const double across = (line + 0.5) / cells;
                double scan[MAXC * PER + 1];
                sample_const_axis_line_neon64(im, vh, vone, axis, across, scan_t, line_pts, scan, line_pf);
                const double chx = hcx * across, chy = hcy * across, chw = hcw * across;
                static const uint64_t bpair[2] = {1u, 2u};
                uint64x2_t acc = vdupq_n_u64(0), bit = vld1q_u64(bpair);
                int j = 0;
                for (; j + 1 <= steps; j += 2) {
                    acc = vorrq_u64(acc, vandq_u64(vcltq_f64(vld1q_f64(scan + j), vmid), bit));
                    bit = vshlq_n_u64(bit, 2);
                }
                uint64_t dark = vaddvq_u64(acc);
                if (j <= steps && scan[j] < mid) dark |= UINT64_C(1) << j;
                uint64_t cross = (dark ^ (dark >> 1)) & ((UINT64_C(1) << steps) - 1);
                int count = 0;
                while (cross && count < MAXC) {
                    const int p = napa_ctz64(cross);
                    cross &= cross - 1;
                    xa[total_k] = scan_x[p], xb[total_k] = scan_x[p + 1];
                    va[total_k] = scan[p], vb[total_k] = scan[p + 1];
                    c_hx[total_k] = chx, c_hy[total_k] = chy, c_hw[total_k] = chw;
                    c_dark[total_k] = (unsigned char)((dark >> (p + 1)) & 1u);
                    total_k++, count++;
                }
            }
            ax_off[axis + 1] = total_k;
        }
        for (int axis = 0; axis < 2; axis++) {
            const int k0 = ax_off[axis], k1 = ax_off[axis + 1], nk = k1 - k0;
            if (nk <= 0) continue;
            const float64x2_t hx = axis ? vh[1] : vh[0], hy = axis ? vh[4] : vh[3], hw = axis ? vh[7] : vh[6];
            const double shx = axis ? M.H[1] : M.H[0], shy = axis ? M.H[4] : M.H[3], shw = axis ? M.H[7] : M.H[6];
            for (int it = 0; it < 5; it++) {
                int k = k0;
                if (line_pf) {
                    enum { BISECT_BATCH = 16 };
                    while (k1 - k >= 2) {
                        bilinear_pair samples[BISECT_BATCH];
                        float64x2_t xms[BISECT_BATCH], xas[BISECT_BATCH], xbs[BISECT_BATCH];
                        int pairs = (k1 - k) / 2;
                        if (pairs > BISECT_BATCH) pairs = BISECT_BATCH;
                        int j = 0;
                        for (; j + 1 < pairs; j += 2) {
                            const int idx0 = k + 2 * j, idx1 = idx0 + 2;
                            xas[j] = vld1q_f64(xa + idx0), xbs[j] = vld1q_f64(xb + idx0);
                            xas[j + 1] = vld1q_f64(xa + idx1), xbs[j + 1] = vld1q_f64(xb + idx1);
                            const float64x2_t xm0 = vmulq_f64(vhalf, vaddq_f64(xas[j], xbs[j]));
                            const float64x2_t xm1 = vmulq_f64(vhalf, vaddq_f64(xas[j + 1], xbs[j + 1]));
                            xms[j] = xm0, xms[j + 1] = xm1;
                            const float64x2_t t0 = pow2_cells ? vmulq_f64(xm0, vinv_cells) : vdivq_f64(xm0, vcells);
                            const float64x2_t t1 = pow2_cells ? vmulq_f64(xm1, vinv_cells) : vdivq_f64(xm1, vcells);
                            const float64x2_t cx0 = vld1q_f64(c_hx + idx0), cy0 = vld1q_f64(c_hy + idx0), cw0 = vld1q_f64(c_hw + idx0);
                            const float64x2_t cx1 = vld1q_f64(c_hx + idx1), cy1 = vld1q_f64(c_hy + idx1), cw1 = vld1q_f64(c_hw + idx1);
                            const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw0, vmulq_f64(hw, t0)), vh[8]));
                            const float64x2_t iz1 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw1, vmulq_f64(hw, t1)), vh[8]));
                            const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx0, vmulq_f64(hx, t0)), vh[2]), iz0);
                            const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy0, vmulq_f64(hy, t0)), vh[5]), iz0);
                            const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(cx1, vmulq_f64(hx, t1)), vh[2]), iz1);
                            const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(cy1, vmulq_f64(hy, t1)), vh[5]), iz1);
                            samples[j] = prepare_bilinear_pair(im, x0, y0);
                            NAPA_SAMPLE_PREFETCH(samples[j].pa);
                            NAPA_SAMPLE_PREFETCH(samples[j].pb);
                            NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                            NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
                            samples[j + 1] = prepare_bilinear_pair(im, x1, y1);
                            NAPA_SAMPLE_PREFETCH(samples[j + 1].pa);
                            NAPA_SAMPLE_PREFETCH(samples[j + 1].pb);
                            NAPA_SAMPLE_PREFETCH(samples[j + 1].pa + stride);
                            NAPA_SAMPLE_PREFETCH(samples[j + 1].pb + stride);
                        }
                        for (; j < pairs; j++) {
                            const int idx0 = k + 2 * j;
                            xas[j] = vld1q_f64(xa + idx0), xbs[j] = vld1q_f64(xb + idx0);
                            const float64x2_t xm0 = vmulq_f64(vhalf, vaddq_f64(xas[j], xbs[j]));
                            xms[j] = xm0;
                            const float64x2_t t0 = pow2_cells ? vmulq_f64(xm0, vinv_cells) : vdivq_f64(xm0, vcells);
                            const float64x2_t cx0 = vld1q_f64(c_hx + idx0), cy0 = vld1q_f64(c_hy + idx0), cw0 = vld1q_f64(c_hw + idx0);
                            const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw0, vmulq_f64(hw, t0)), vh[8]));
                            const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx0, vmulq_f64(hx, t0)), vh[2]), iz0);
                            const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy0, vmulq_f64(hy, t0)), vh[5]), iz0);
                            samples[j] = prepare_bilinear_pair(im, x0, y0);
                            NAPA_SAMPLE_PREFETCH(samples[j].pa);
                            NAPA_SAMPLE_PREFETCH(samples[j].pb);
                            NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                            NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
                        }
                        int p = 0;
                        for (; p + 1 < pairs; p += 2) {
                            const int idx0 = k + 2 * p, idx1 = idx0 + 2;
                            float64x2_t r0 = read_bilinear_pair_raw(stride, samples[p]);
                            float64x2_t r1 = read_bilinear_pair_raw(stride, samples[p + 1]);
                            if (invert) r0 = vsubq_f64(c255, r0), r1 = vsubq_f64(c255, r1);
                            const float64x2_t va0 = vld1q_f64(va + idx0), vb0 = vld1q_f64(vb + idx0);
                            const float64x2_t va1 = vld1q_f64(va + idx1), vb1 = vld1q_f64(vb + idx1);
                            const uint64x2_t sa0 = vceqq_u64(vcltq_f64(r0, vmid), vcltq_f64(va0, vmid));
                            const uint64x2_t sa1 = vceqq_u64(vcltq_f64(r1, vmid), vcltq_f64(va1, vmid));
                            vst1q_f64(xa + idx0, vbslq_f64(sa0, xms[p], xas[p]));
                            vst1q_f64(va + idx0, vbslq_f64(sa0, r0, va0));
                            vst1q_f64(xb + idx0, vbslq_f64(sa0, xbs[p], xms[p]));
                            vst1q_f64(vb + idx0, vbslq_f64(sa0, vb0, r0));
                            vst1q_f64(xa + idx1, vbslq_f64(sa1, xms[p + 1], xas[p + 1]));
                            vst1q_f64(va + idx1, vbslq_f64(sa1, r1, va1));
                            vst1q_f64(xb + idx1, vbslq_f64(sa1, xbs[p + 1], xms[p + 1]));
                            vst1q_f64(vb + idx1, vbslq_f64(sa1, vb1, r1));
                        }
                        if (p < pairs) {
                            const int idx0 = k + 2 * p;
                            float64x2_t r0 = read_bilinear_pair_raw(stride, samples[p]);
                            if (invert) r0 = vsubq_f64(c255, r0);
                            const float64x2_t va0 = vld1q_f64(va + idx0), vb0 = vld1q_f64(vb + idx0);
                            const uint64x2_t sa0 = vceqq_u64(vcltq_f64(r0, vmid), vcltq_f64(va0, vmid));
                            vst1q_f64(xa + idx0, vbslq_f64(sa0, xms[p], xas[p]));
                            vst1q_f64(va + idx0, vbslq_f64(sa0, r0, va0));
                            vst1q_f64(xb + idx0, vbslq_f64(sa0, xbs[p], xms[p]));
                            vst1q_f64(vb + idx0, vbslq_f64(sa0, vb0, r0));
                        }
                        k += 2 * pairs;
                    }
                } else {
                    for (; k + 3 < k1; k += 4) {
                        const float64x2_t xa0 = vld1q_f64(xa + k), xb0 = vld1q_f64(xb + k);
                        const float64x2_t xa1 = vld1q_f64(xa + k + 2), xb1 = vld1q_f64(xb + k + 2);
                        const float64x2_t xm0 = vmulq_f64(vhalf, vaddq_f64(xa0, xb0));
                        const float64x2_t xm1 = vmulq_f64(vhalf, vaddq_f64(xa1, xb1));
                        const float64x2_t t0 = pow2_cells ? vmulq_f64(xm0, vinv_cells) : vdivq_f64(xm0, vcells);
                        const float64x2_t t1 = pow2_cells ? vmulq_f64(xm1, vinv_cells) : vdivq_f64(xm1, vcells);
                        const float64x2_t cx0 = vld1q_f64(c_hx + k), cy0 = vld1q_f64(c_hy + k), cw0 = vld1q_f64(c_hw + k);
                        const float64x2_t cx1 = vld1q_f64(c_hx + k + 2), cy1 = vld1q_f64(c_hy + k + 2), cw1 = vld1q_f64(c_hw + k + 2);
                        const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw0, vmulq_f64(hw, t0)), vh[8]));
                        const float64x2_t iz1 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw1, vmulq_f64(hw, t1)), vh[8]));
                        const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx0, vmulq_f64(hx, t0)), vh[2]), iz0);
                        const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy0, vmulq_f64(hy, t0)), vh[5]), iz0);
                        const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(cx1, vmulq_f64(hx, t1)), vh[2]), iz1);
                        const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(cy1, vmulq_f64(hy, t1)), vh[5]), iz1);
                        float64x2_t r0 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x0, y0));
                        float64x2_t r1 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x1, y1));
                        if (invert) r0 = vsubq_f64(c255, r0), r1 = vsubq_f64(c255, r1);
                        const float64x2_t va0 = vld1q_f64(va + k), vb0 = vld1q_f64(vb + k);
                        const float64x2_t va1 = vld1q_f64(va + k + 2), vb1 = vld1q_f64(vb + k + 2);
                        const uint64x2_t sa0 = vceqq_u64(vcltq_f64(r0, vmid), vcltq_f64(va0, vmid));
                        const uint64x2_t sa1 = vceqq_u64(vcltq_f64(r1, vmid), vcltq_f64(va1, vmid));
                        vst1q_f64(xa + k, vbslq_f64(sa0, xm0, xa0));
                        vst1q_f64(va + k, vbslq_f64(sa0, r0, va0));
                        vst1q_f64(xb + k, vbslq_f64(sa0, xb0, xm0));
                        vst1q_f64(vb + k, vbslq_f64(sa0, vb0, r0));
                        vst1q_f64(xa + k + 2, vbslq_f64(sa1, xm1, xa1));
                        vst1q_f64(va + k + 2, vbslq_f64(sa1, r1, va1));
                        vst1q_f64(xb + k + 2, vbslq_f64(sa1, xb1, xm1));
                        vst1q_f64(vb + k + 2, vbslq_f64(sa1, vb1, r1));
                    }
                    for (; k + 1 < k1; k += 2) {
                        const float64x2_t xa0 = vld1q_f64(xa + k), xb0 = vld1q_f64(xb + k);
                        const float64x2_t xm0 = vmulq_f64(vhalf, vaddq_f64(xa0, xb0));
                        const float64x2_t t0 = pow2_cells ? vmulq_f64(xm0, vinv_cells) : vdivq_f64(xm0, vcells);
                        const float64x2_t cx0 = vld1q_f64(c_hx + k), cy0 = vld1q_f64(c_hy + k), cw0 = vld1q_f64(c_hw + k);
                        const float64x2_t iz0 = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw0, vmulq_f64(hw, t0)), vh[8]));
                        const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx0, vmulq_f64(hx, t0)), vh[2]), iz0);
                        const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy0, vmulq_f64(hy, t0)), vh[5]), iz0);
                        float64x2_t r0 = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, x0, y0));
                        if (invert) r0 = vsubq_f64(c255, r0);
                        const float64x2_t va0 = vld1q_f64(va + k), vb0 = vld1q_f64(vb + k);
                        const uint64x2_t sa0 = vceqq_u64(vcltq_f64(r0, vmid), vcltq_f64(va0, vmid));
                        vst1q_f64(xa + k, vbslq_f64(sa0, xm0, xa0));
                        vst1q_f64(va + k, vbslq_f64(sa0, r0, va0));
                        vst1q_f64(xb + k, vbslq_f64(sa0, xb0, xm0));
                        vst1q_f64(vb + k, vbslq_f64(sa0, vb0, r0));
                    }
                }
                if (k < k1) {
                    const double xm = 0.5 * (xa[k] + xb[k]), t = xm / cells;
                    const double iz = 1.0 / (c_hw[k] + shw * t + M.H[8]);
                    const double vm = sample_bilinear(im, (c_hx[k] + shx * t + M.H[2]) * iz,
                                                      (c_hy[k] + shy * t + M.H[5]) * iz);
                    if ((vm < mid) == (va[k] < mid)) xa[k] = xm, va[k] = vm;
                    else xb[k] = xm, vb[k] = vm;
                }
            }
            double k_xs[MAX_CROSS], k_g[MAX_CROSS], k_hx[MAX_CROSS], k_hy[MAX_CROSS], k_hw[MAX_CROSS];
            unsigned char k_dk[MAX_CROSS];
            int nv = 0;
            for (int k = k0; k < k1; k++) {
                const double xs = vb[k] != va[k] ? xa[k] + (mid - va[k]) / (vb[k] - va[k]) * (xb[k] - xa[k])
                                                 : 0.5 * (xa[k] + xb[k]);
                const double g = floor(xs + 0.5);
                if (fabs(xs - g) >= 0.35) continue;
                k_xs[nv] = xs, k_g[nv] = g, k_hx[nv] = c_hx[k], k_hy[nv] = c_hy[k], k_hw[nv] = c_hw[k];
                k_dk[nv] = c_dark[k];
                nv++;
            }
            double s0 = 0, s1 = 0, s2 = 0, s11 = 0, s12 = 0, b0v = 0, b1v = 0, b2v = 0;
            int k = 0;
            for (; k + 1 < nv; k += 2) {
                const float64x2_t vxs = vld1q_f64(k_xs + k);
                const float64x2_t ta = pow2_cells ? vmulq_f64(vsubq_f64(vxs, vhalf), vinv_cells)
                                                  : vdivq_f64(vsubq_f64(vxs, vhalf), vcells);
                const float64x2_t tb = pow2_cells ? vmulq_f64(vaddq_f64(vxs, vhalf), vinv_cells)
                                                  : vdivq_f64(vaddq_f64(vxs, vhalf), vcells);
                const float64x2_t cx = vld1q_f64(k_hx + k), cy = vld1q_f64(k_hy + k), cw = vld1q_f64(k_hw + k);
                const float64x2_t iza = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, ta)), vh[8]));
                const float64x2_t izb = vdivq_f64(vone, vaddq_f64(vaddq_f64(cw, vmulq_f64(hw, tb)), vh[8]));
                const float64x2_t x0 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, ta)), vh[2]), iza);
                const float64x2_t y0 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, ta)), vh[5]), iza);
                const float64x2_t x1 = vmulq_f64(vaddq_f64(vaddq_f64(cx, vmulq_f64(hx, tb)), vh[2]), izb);
                const float64x2_t y1 = vmulq_f64(vaddq_f64(vaddq_f64(cy, vmulq_f64(hy, tb)), vh[5]), izb);
                const float64x2_t ddx = vsubq_f64(x1, x0), ddy = vsubq_f64(y1, y0);
                const float64x2_t len = vsqrtq_f64(vaddq_f64(vmulq_f64(ddx, ddx), vmulq_f64(ddy, ddy)));
                const double lens[2] = {vgetq_lane_f64(len, 0), vgetq_lane_f64(len, 1)};
                for (int j = 0; j < 2; j++) {
                    const int idx = k + j, dk = k_dk[idx];
                    const double off = (k_xs[idx] - k_g[idx]) * lens[j];
                    const double d = k_g[idx] - 0.5 * cells, sgn = dk ? 1.0 : -1.0;
                    s0 += 1.0, s1 += d, s2 += sgn, s11 += d * d, s12 += d * sgn;
                    b0v += off, b1v += d * off, b2v += sgn * off;
                    n[dk]++;
                }
            }
            if (k < nv) {
                const int dk = k_dk[k];
                const double xs = k_xs[k], g = k_g[k], ta = (xs - 0.5) / cells, tb = (xs + 0.5) / cells;
                const double iza = 1.0 / (k_hw[k] + shw * ta + M.H[8]), izb = 1.0 / (k_hw[k] + shw * tb + M.H[8]);
                const double x0 = (k_hx[k] + shx * ta + M.H[2]) * iza, y0 = (k_hy[k] + shy * ta + M.H[5]) * iza;
                const double x1 = (k_hx[k] + shx * tb + M.H[2]) * izb, y1 = (k_hy[k] + shy * tb + M.H[5]) * izb;
                const double off = (xs - g) * vec_length(x1 - x0, y1 - y0);
                const double d = g - 0.5 * cells, sgn = dk ? 1.0 : -1.0;
                s0 += 1.0, s1 += d, s2 += sgn, s11 += d * d, s12 += d * sgn;
                b0v += off, b1v += d * off, b2v += sgn * off;
                n[dk]++;
            }
            A[axis][0][0] = A[axis][2][2] = s0;
            A[axis][0][1] = A[axis][1][0] = s1;
            A[axis][0][2] = A[axis][2][0] = s2;
            A[axis][1][1] = s11;
            A[axis][1][2] = A[axis][2][1] = s12;
            B[axis][0] = b0v, B[axis][1] = b1v, B[axis][2] = b2v;
        }
#else
        const int nlines = cells - 2;
        double su[MAX_SCAN], sv[MAX_SCAN], scan_all[MAX_SCAN];
        int sp = 0;
        for (int axis = 0; axis < 2; axis++)
            for (int line = 1; line < cells - 1; line++) {
                const double across = (line + 0.5) / cells;
                if (axis) {
                    for (int j = 0; j <= steps; j++) su[sp] = across, sv[sp] = scan_t[j], sp++;
                } else {
                    for (int j = 0; j <= steps; j++) su[sp] = scan_t[j], sv[sp] = across, sp++;
                }
            }
        sample_points(im, M.H, su, sv, sp, scan_all);
        double xa[MAX_CROSS], xb[MAX_CROSS], va[MAX_CROSS], vb[MAX_CROSS], c_across[MAX_CROSS];
        unsigned char c_axis[MAX_CROSS], c_dark[MAX_CROSS];
        int total_k = 0;
        for (int axis = 0; axis < 2; axis++)
            for (int line = 1; line < cells - 1; line++) {
                const double across = (line + 0.5) / cells;
                const double *scan = scan_all + ((axis * nlines + (line - 1)) * line_pts);
                double prev = 0, xprev = 0;
                int count = 0;
                for (int j = 0; j <= steps && count < MAXC; j++) {
                    const double x = scan_x[j], val = scan[j];
                    if (j > 0 && (prev < mid) != (val < mid)) {
                        xa[total_k] = xprev, xb[total_k] = x, va[total_k] = prev, vb[total_k] = val;
                        c_across[total_k] = across;
                        c_axis[total_k] = (unsigned char)axis;
                        c_dark[total_k] = (unsigned char)(val < mid);
                        total_k++, count++;
                    }
                    prev = val, xprev = x;
                }
            }
        if (total_k > 0) {
            double xm[MAX_CROSS];
            for (int it = 0; it < 5; it++) {
                for (int k = 0; k < total_k; k++) {
                    xm[k] = 0.5 * (xa[k] + xb[k]);
                    const double t = xm[k] / cells;
                    if (c_axis[k]) su[k] = c_across[k], sv[k] = t;
                    else su[k] = t, sv[k] = c_across[k];
                }
                sample_points_core(im, M.H, su, sv, total_k, scan_all, NULL, 0, 0);
                for (int k = 0; k < total_k; k++) {
                    if ((scan_all[k] < mid) == (va[k] < mid)) xa[k] = xm[k], va[k] = scan_all[k];
                    else xb[k] = xm[k], vb[k] = scan_all[k];
                }
            }
            double s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s11[2] = {0, 0}, s12[2] = {0, 0};
            double b0v[2] = {0, 0}, b1v[2] = {0, 0}, b2v[2] = {0, 0};
            for (int k = 0; k < total_k; k++) {
                const double xs = vb[k] != va[k] ? xa[k] + (mid - va[k]) / (vb[k] - va[k]) * (xb[k] - xa[k])
                                                 : 0.5 * (xa[k] + xb[k]);
                const double g = floor(xs + 0.5);
                if (fabs(xs - g) >= 0.35) continue;
                const int axis = c_axis[k], dk = c_dark[k];
                const double across = c_across[k];
                vec2 p0, p1;
                if (axis) project_pair_quad(M.H, across, (xs - 0.5) / cells, across, (xs + 0.5) / cells, &p0, &p1);
                else project_pair_quad(M.H, (xs - 0.5) / cells, across, (xs + 0.5) / cells, across, &p0, &p1);
                const double off = (xs - g) * vec_length(p1.x - p0.x, p1.y - p0.y);
                const double d = g - 0.5 * cells, sgn = dk ? 1.0 : -1.0;
                s0[axis] += 1.0, s1[axis] += d, s2[axis] += sgn;
                s11[axis] += d * d, s12[axis] += d * sgn;
                b0v[axis] += off, b1v[axis] += d * off, b2v[axis] += sgn * off;
                n[dk]++;
            }
            for (int axis = 0; axis < 2; axis++) {
                A[axis][0][0] = A[axis][2][2] = s0[axis];
                A[axis][0][1] = A[axis][1][0] = s1[axis];
                A[axis][0][2] = A[axis][2][0] = s2[axis];
                A[axis][1][1] = s11[axis];
                A[axis][1][2] = A[axis][2][1] = s12[axis];
                B[axis][0] = b0v[axis], B[axis][1] = b1v[axis], B[axis][2] = b2v[axis];
            }
        }
#endif
    } else {
        for (int axis = 0; axis < 2; axis++)
            for (int line = 1; line < cells - 1; line++) {
                double prev = 0, xprev = 0, xs[MAXC], xa[MAXC], xb[MAXC], va[MAXC], vb[MAXC];
                int dark_after[MAXC], count = 0;
                const double across = (line + 0.5) / cells;
                quad_line ln;
                quad_line_init(&ln, &M, axis, across, cells, 1.0, cells - 1.0);
                for (int j = 0; j <= steps && count < MAXC; j++) {
                    const double x = scan_x[j];
                    const vec2 p = quad_line_point(&ln, x);
                    const double val = sample_bilinear(im, p.x, p.y);
                    if (j > 0 && (prev < mid) != (val < mid)) {
                        xa[count] = xprev, xb[count] = x, va[count] = prev, vb[count] = val;
                        dark_after[count++] = val < mid;
                    }
                    prev = val, xprev = x;
                }
                for (int it = 0; it < 5; it++)
                    for (int k = 0; k < count; k++) {
                        const double xm = 0.5 * (xa[k] + xb[k]);
                        const vec2 pm = quad_line_point(&ln, xm);
                        const double vm = sample_bilinear(im, pm.x, pm.y);
                        if ((vm < mid) == (va[k] < mid)) xa[k] = xm, va[k] = vm; else xb[k] = xm, vb[k] = vm;
                    }
                for (int k = 0; k < count; k++)
                    xs[k] = vb[k] != va[k] ? xa[k] + (mid - va[k]) / (vb[k] - va[k]) * (xb[k] - xa[k]) : 0.5 * (xa[k] + xb[k]);
                for (int k = 0; k < count; k++) {
                    const double g = floor(xs[k] + 0.5);
                    if (fabs(xs[k] - g) >= 0.35) continue;
                    const vec2 p0 = quad_line_point(&ln, xs[k] - 0.5);
                    const vec2 p1 = quad_line_point(&ln, xs[k] + 0.5);
                    const double off = (xs[k] - g) * vec_length(p1.x - p0.x, p1.y - p0.y);
                    const double row[3] = {1, g - 0.5 * cells, dark_after[k] ? 1 : -1};
                    for (int i = 0; i < 3; i++) {
                        for (int j2 = 0; j2 < 3; j2++) A[axis][i][j2] += row[i] * row[j2];
                        B[axis][i] += row[i] * off;
                    }
                    n[dark_after[k]]++;
                }
            }
    }
    if (n[0] < 6 || n[1] < 6) return 0;
    double total = 0, weight = 0;
    for (int axis = 0; axis < 2; axis++) {
        double (*mat)[3] = A[axis], *r = B[axis];
        const double det = mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1]) - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0]) +
                           mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
        if (!(fabs(det) > 0.0 && fabs(det) >= 1e-6 * mat[0][0] * mat[1][1] * mat[2][2]) || mat[0][0] < 6) continue;
        const double d2 = mat[0][0] * (mat[1][1] * r[2] - r[1] * mat[2][1]) - mat[0][1] * (mat[1][0] * r[2] - r[1] * mat[2][0]) +
                          r[0] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
        total += mat[0][0] * d2 / det, weight += mat[0][0];
    }
    if (weight <= 0 || !isfinite(total / weight)) return 0;
    *delta = total / weight;
    return n[0] + n[1];
}

static int edge_crossing(const image_view *view, double x, double y, double nx, double ny, double *offset) {
    enum { N = 13 };
    const double start = -NAPA_LOCAL_EDGE_RADIUS, step = 2.0 * NAPA_LOCAL_EDGE_RADIUS / (N - 1);
    double v[N], xs[N], ys[N], best = 0;
    int peak = -1;
    for (int i = 0; i < N; i++) xs[i] = x + (start + step * i) * nx, ys[i] = y + (start + step * i) * ny;
    sample_at(view, xs, ys, N, v);
    for (int i = 2; i < N - 2; i++)
        if (v[i + 1] - v[i - 1] > best) best = v[i + 1] - v[i - 1], peak = i;
    if (peak < 0) return 0;
    double lo = v[peak], hi = v[peak];
    for (int i = peak > 4 ? peak - 4 : 0; i <= peak; i++) if (v[i] < lo) lo = v[i];
    for (int i = peak; i < N && i <= peak + 4; i++) if (v[i] > hi) hi = v[i];
    if (hi - lo < NAPA_LOCAL_EDGE_CONTRAST) return 0;
    const double half = 0.5 * (lo + hi);
    int j = peak;
    while (j > 0 && v[j] > half) j--;
    while (j < N - 1 && v[j + 1] <= half) j++;
    if (j >= N - 1 || v[j + 1] == v[j]) return 0;
    *offset = start + step * j + step * (half - v[j]) / (v[j + 1] - v[j]);
    return 1;
}

static int fit_edge_run(const double *t, const double *y, int n, double scale, double c[3]) {
    unsigned char keep[NAPA_LOCAL_EDGE_SAMPLES];
    memset(keep, 1, (size_t)n);
    for (int pass = 0; pass < 3; pass++) {
        double a[3][4] = {{0}};
        int used = 0;
        for (int i = 0; i < n; i++) {
            if (!keep[i]) continue;
            const double u = t[i] / scale, b[3] = {1, u, u * u};
            for (int r = 0; r < 3; r++) {
                for (int q = 0; q < 3; q++) a[r][q] += b[r] * b[q];
                a[r][3] += b[r] * y[i];
            }
            used++;
        }
        if (used < 5) return 0;
        if (!solve_linear((double *)a, 3, c)) return 0;
        if (pass == 2) break;
        double residual[NAPA_LOCAL_EDGE_SAMPLES], sorted[NAPA_LOCAL_EDGE_SAMPLES];
        for (int i = 0; i < n; i++) {
            const double u = t[i] / scale;
            residual[i] = fabs(y[i] - (c[0] + u * (c[1] + u * c[2])));
        }
        double cutoff = 1.5 * select_kth(residual, n, n / 2, sorted);
        if (cutoff < 0.08) cutoff = 0.08;
        cutoff *= 2.5;
        for (int i = 0; i < n; i++) keep[i] = residual[i] < cutoff;
    }
    return 1;
}

typedef struct {
    double ux[2], uy[2], nx[2], ny[2], near_end;
} corner_sides;

static int measure_corner_sides(const vec2 q[4], int k, double cell, corner_sides *f) {
    const vec2 c = q[k], ends[2] = {q[(k + 1) & 3], q[(k + 3) & 3]};
    const double mx = 0.25 * (q[0].x + q[1].x + q[2].x + q[3].x), my = 0.25 * (q[0].y + q[1].y + q[2].y + q[3].y);
    for (int e = 0; e < 2; e++) {
        const double len = vec_length(ends[e].x - c.x, ends[e].y - c.y);
        if (len < 1) return 0;
        f->ux[e] = (ends[e].x - c.x) / len, f->uy[e] = (ends[e].y - c.y) / len;
        f->nx[e] = -f->uy[e], f->ny[e] = f->ux[e];
        if (f->nx[e] * (c.x + 5 * f->ux[e] - mx) + f->ny[e] * (c.y + 5 * f->uy[e] - my) < 0)
            f->nx[e] = -f->nx[e], f->ny[e] = -f->ny[e];
    }
    double dot = f->ux[0] * f->ux[1] + f->uy[0] * f->uy[1];
    dot = dot > 1 ? 1 : dot < -1 ? -1 : dot;
    double wedge = 2 * sqrt((1 - dot) / (1 + dot));
    if (wedge < 0.2) wedge = 0.2;
    f->near_end = 3.5 / wedge;
    if (f->near_end < 0.45 * cell) f->near_end = 0.45 * cell;
    return 1;
}

static inline double fade(double x, double lo, double hi) { return x <= lo ? 0 : x >= hi ? 1 : (x - lo) / (hi - lo); }

static double corner_sides_offset(const image_view *view, const vec2 c, const corner_sides *f, double cell, double shift) {
    double worst = 0;
    for (int e = 0; e < 2; e++) {
        double sum = 0;
        int n = 0;
        for (int i = 0; i < 3; i++) {
            const double d = f->near_end + 1.5 * cell * i;
            double offset;
            if (edge_crossing(view, c.x + d * f->ux[e], c.y + d * f->uy[e], f->nx[e], f->ny[e], &offset))
                sum += offset + shift, n++;
        }
        if (n && fabs(sum / n) > worst) worst = fabs(sum / n);
    }
    return worst;
}

static int refit_corner(const image_view *view, const vec2 c, const corner_sides *f, double cell, double shift, double edge_width, vec2 *out) {
    double fits[2][3];
    const double scale = f->near_end + 3 * cell;
    double spacing = 3 * cell / NAPA_LOCAL_EDGE_SAMPLES;
    if (spacing < 1) spacing = 1;
    for (int e = 0; e < 2; e++) {
        double t[NAPA_LOCAL_EDGE_SAMPLES], y[NAPA_LOCAL_EDGE_SAMPLES];
        int n = 0;
        for (double d = f->near_end; d < scale && n < NAPA_LOCAL_EDGE_SAMPLES; d += spacing) {
            double offset;
            if (edge_crossing(view, c.x + d * f->ux[e], c.y + d * f->uy[e], f->nx[e], f->ny[e], &offset))
                t[n] = d, y[n] = offset, n++;
        }
        if (n < 8 || !fit_edge_run(t, y, n, scale, fits[e])) return 0;
        if (edge_width > 2 * NAPA_LOCAL_EDGE_RADIUS && fabs(fits[e][0]) > NAPA_LOCAL_EDGE_RADIUS) {
            int supported = 0;
            for (int i = 0; i < 3; i++) {
                double d = f->near_end + (i + 0.5) * spacing;
                double u = d / scale, predicted = fits[e][0] + u * (fits[e][1] + u * fits[e][2]);
                double x = c.x + d * f->ux[e] + predicted * f->nx[e];
                double y0 = c.y + d * f->uy[e] + predicted * f->ny[e];
                double offset;
                if (edge_crossing(view, x, y0, f->nx[e], f->ny[e], &offset) &&
                    fabs(offset) < fabs(predicted + offset)) supported++;
            }
            if (supported < 2) return 0;
        }
        fits[e][0] += shift;
    }
    double a = 0, b = 0;
    for (int iter = 0; iter < 10; iter++) {
        const double ua = a / scale, ub = b / scale;
        const double ya = fits[0][0] + ua * (fits[0][1] + ua * fits[0][2]), yb = fits[1][0] + ub * (fits[1][1] + ub * fits[1][2]);
        const double sa = (fits[0][1] + 2 * ua * fits[0][2]) / scale, sb = (fits[1][1] + 2 * ub * fits[1][2]) / scale;
        const double rx = b * f->ux[1] + yb * f->nx[1] - a * f->ux[0] - ya * f->nx[0];
        const double ry = b * f->uy[1] + yb * f->ny[1] - a * f->uy[0] - ya * f->ny[0];
        const double dax = f->ux[0] + sa * f->nx[0], day = f->uy[0] + sa * f->ny[0];
        const double dbx = f->ux[1] + sb * f->nx[1], dby = f->uy[1] + sb * f->ny[1];
        const double det = -dax * dby + dbx * day;
        if (fabs(det) < 1e-6) return 0;
        const double da = (-rx * dby + dbx * ry) / det, db = (dax * ry - day * rx) / det;
        a += da, b += db;
        if (fabs(da) + fabs(db) < 1e-3) break;
    }
    const double ua = a / scale, ya = fits[0][0] + ua * (fits[0][1] + ua * fits[0][2]);
    const double dx = a * f->ux[0] + ya * f->nx[0], dy = a * f->uy[0] + ya * f->ny[0];
    if (!(fabs(a) < 6 && fabs(b) < 6) || !(vec_length(dx, dy) < 4)) return 0;
    out->x = c.x + dx, out->y = c.y + dy;
    return 1;
}

static int refine_x_corner(const image_view *view, double *x, double *y) {
    enum { WINDOW = 3 };
    const double start_x = *x, start_y = *y;
    static const double weight[2 * WINDOW * WINDOW + 1] = {
        1.0, 0.8948393168143698, 0.8007374029168081, 0.7165313105737893, 0.6411803884299546, 0.5737534207374327,
        0.513417119032592, 0.45942582403592663, 0.41111229050718745, 0.36787944117144233, 0.32919298780790557,
        0.29457482831010734, 0.26359713811572677, 0.2358770829857, 0.2110720877910902, 0.18887560283756183,
        0.1690133154060661, 0.15123975969049577, 0.1353352832366127};
    double cx = start_x, cy = start_y;
    for (int iter = 0; iter < 20; iter++) {
        double a = 0, b = 0, c = 0, b1 = 0, b2 = 0;
        for (int j = -WINDOW; j <= WINDOW; j++) {
            for (int i = -WINDOW; i <= WINDOW; i++) {
                double px = cx + i, py = cy + j;
                double tx = sample_bilinear(view, px + 1, py) - sample_bilinear(view, px - 1, py);
                double ty = sample_bilinear(view, px, py + 1) - sample_bilinear(view, px, py - 1);
                double m = weight[i * i + j * j];
                double gxx = tx * tx * m, gxy = tx * ty * m, gyy = ty * ty * m;
                a += gxx, b += gxy, c += gyy;
                b1 += gxx * i + gxy * j;
                b2 += gxy * i + gyy * j;
            }
        }
        double det = a * c - b * b;
        if (fabs(det) < 1e-6) return 0;
        double dx = (c * b1 - b * b2) / det, dy = (a * b2 - b * b1) / det;
        cx += dx, cy += dy;
        if (fabs(cx - start_x) > WINDOW || fabs(cy - start_y) > WINDOW) return 0;
        if (dx * dx + dy * dy < 1e-4) break;
    }
    *x = cx, *y = cy;
    return 1;
}

static void grow_quad(const vec2 q[4], double d, vec2 out[4]) {
    double cx = 0, cy = 0, px[4], py[4], dx[4], dy[4];
    for (int k = 0; k < 4; k++) cx += 0.25 * q[k].x, cy += 0.25 * q[k].y;
    for (int k = 0; k < 4; k++) {
        vec2 a = q[k], b = q[(k + 1) & 3];
        double ex = b.x - a.x, ey = b.y - a.y, len = vec_length(ex, ey);
        ex /= len, ey /= len;
        double nx = ey, ny = -ex;
        if ((a.x - cx) * nx + (a.y - cy) * ny < 0) nx = -nx, ny = -ny;
        px[k] = a.x + nx * d, py[k] = a.y + ny * d, dx[k] = ex, dy[k] = ey;
    }
    for (int k = 0; k < 4; k++) out[k] = side_corner(px, py, dx, dy, k, side_cross(dx, dy, k));
}
