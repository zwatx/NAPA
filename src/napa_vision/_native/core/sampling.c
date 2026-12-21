/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

typedef struct image_view {
    const uint8_t *p;
    int w, h, stride, invert;
    const napa_lens *lens;
    int ssse3, sse41, avx2;
    int frame_x, frame_y, frame_w, frame_h;
} image_view;

static inline double sample_bilinear(const image_view *im, double x, double y) {
    const uint8_t *img = im->p;
    const int w = im->w, h = im->h, stride = im->stride;
    /* Negated compares clamp NaN to 0 instead of reading out of bounds. */
    if (!(x >= 0)) x = 0;
    if (!(y >= 0)) y = 0;
    if (!(x <= w - 1.001)) x = w - 1.001;
    if (!(y <= h - 1.001)) y = h - 1.001;
    int x0 = (int)x;
    int y0 = (int)y;
    double fx = x - x0;
    double fy = y - y0;
    const uint8_t *p = img + (size_t)y0 * stride + x0;
    double a = p[0] + (p[1] - p[0]) * fx;
    double b = p[stride] + ((p + stride)[1] - p[stride]) * fx;
    double v = a + (b - a) * fy;
    return im->invert ? 255.0 - v : v;
}

#ifdef NAPA_SSE2
static inline __m128i sse2_select(__m128i mask, __m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

typedef struct {
    const uint8_t *pa, *pb;
    __m128d fx, fy;
} sse2_bilinear_pair;

static inline sse2_bilinear_pair prepare_bilinear_pair_sse2(const image_view *im, __m128d x, __m128d y) {
    const uint8_t *img = im->p;
    const int stride = im->stride;
    const __m128d zero = _mm_setzero_pd(), xmax = _mm_set1_pd(im->w - 1.001), ymax = _mm_set1_pd(im->h - 1.001);
    /* Operand order matters: MAXPD returns its second operand on NaN. */
    x = _mm_min_pd(_mm_max_pd(x, zero), xmax);
    y = _mm_min_pd(_mm_max_pd(y, zero), ymax);
    __m128i xi = _mm_cvttpd_epi32(x), yi = _mm_cvttpd_epi32(y);
#if defined(__x86_64__) || defined(_M_X64)
    const uint64_t x64 = (uint64_t)_mm_cvtsi128_si64(xi), y64 = (uint64_t)_mm_cvtsi128_si64(yi);
    const uint8_t *pa = img + (size_t)(uint32_t)y64 * stride + (uint32_t)x64;
    const uint8_t *pb = img + (size_t)(uint32_t)(y64 >> 32) * stride + (uint32_t)(x64 >> 32);
#else
    const uint8_t *pa = img + (size_t)_mm_cvtsi128_si32(yi) * stride + _mm_cvtsi128_si32(xi);
    const uint8_t *pb = img + (size_t)_mm_cvtsi128_si32(_mm_srli_si128(yi, 4)) * stride +
                        _mm_cvtsi128_si32(_mm_srli_si128(xi, 4));
#endif
    sse2_bilinear_pair pair = {pa, pb, _mm_sub_pd(x, _mm_cvtepi32_pd(xi)), _mm_sub_pd(y, _mm_cvtepi32_pd(yi))};
    return pair;
}

static inline __m128d read_bilinear_pair_sse2(int stride, sse2_bilinear_pair pair) {
    uint16_t ta, tb, ba, bb;
    memcpy(&ta, pair.pa, 2), memcpy(&tb, pair.pb, 2);
    memcpy(&ba, pair.pa + stride, 2), memcpy(&bb, pair.pb + stride, 2);
#if defined(__x86_64__) || defined(_M_X64)
    const __m128i pixels = _mm_unpacklo_epi64(
        _mm_cvtsi64_si128((int64_t)((uint64_t)ta | ((uint64_t)tb << 32))),
        _mm_cvtsi64_si128((int64_t)((uint64_t)ba | ((uint64_t)bb << 32))));
#else
    const __m128i pixels = _mm_setr_epi32(ta, tb, ba, bb);
#endif
    const __m128i left = _mm_and_si128(pixels, _mm_set1_epi32(255));
    const __m128i delta = _mm_sub_epi32(_mm_srli_epi32(pixels, 8), left);
    __m128d p0 = _mm_cvtepi32_pd(left), p2 = _mm_cvtepi32_pd(_mm_srli_si128(left, 8));
    __m128d d01 = _mm_cvtepi32_pd(delta), d23 = _mm_cvtepi32_pd(_mm_srli_si128(delta, 8));
    __m128d a = _mm_add_pd(p0, _mm_mul_pd(d01, pair.fx)), b = _mm_add_pd(p2, _mm_mul_pd(d23, pair.fx));
    return _mm_add_pd(a, _mm_mul_pd(_mm_sub_pd(b, a), pair.fy));
}
#ifdef NAPA_AVX2_DISPATCH
typedef struct {
    const uint8_t *p[4];
    __m256d fx, fy;
} avx2_bilinear_quad;

NAPA_TARGET("avx2")
static NAPA_FORCE_INLINE avx2_bilinear_quad prepare_bilinear_quad_avx2(const image_view *im, __m256d x, __m256d y) {
    const uint8_t *img = im->p;
    const int stride = im->stride;
    const __m256d zero = _mm256_setzero_pd(), xmax = _mm256_set1_pd(im->w - 1.001), ymax = _mm256_set1_pd(im->h - 1.001);
    /* Operand order matters: VMAXPD returns its second operand on NaN. */
    x = _mm256_min_pd(_mm256_max_pd(x, zero), xmax);
    y = _mm256_min_pd(_mm256_max_pd(y, zero), ymax);
    const __m128i xi = _mm256_cvttpd_epi32(x), yi = _mm256_cvttpd_epi32(y);
    avx2_bilinear_quad q;
#if defined(__x86_64__) || defined(_M_X64)
    const uint64_t x01 = (uint64_t)_mm_cvtsi128_si64(xi), y01 = (uint64_t)_mm_cvtsi128_si64(yi);
    const uint64_t x23 = (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(xi, xi));
    const uint64_t y23 = (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(yi, yi));
    q.p[0] = img + (size_t)(uint32_t)y01 * stride + (uint32_t)x01;
    q.p[1] = img + (size_t)(uint32_t)(y01 >> 32) * stride + (uint32_t)(x01 >> 32);
    q.p[2] = img + (size_t)(uint32_t)y23 * stride + (uint32_t)x23;
    q.p[3] = img + (size_t)(uint32_t)(y23 >> 32) * stride + (uint32_t)(x23 >> 32);
#else
    uint32_t xv[4], yv[4];
    _mm_storeu_si128((__m128i *)xv, xi);
    _mm_storeu_si128((__m128i *)yv, yi);
    for (int k = 0; k < 4; k++) q.p[k] = img + (size_t)yv[k] * stride + xv[k];
#endif
    q.fx = _mm256_sub_pd(x, _mm256_cvtepi32_pd(xi));
    q.fy = _mm256_sub_pd(y, _mm256_cvtepi32_pd(yi));
    return q;
}

NAPA_TARGET("avx2")
static NAPA_FORCE_INLINE __m256d read_bilinear_quad_avx2(int stride, avx2_bilinear_quad q) {
    uint16_t t0, t1, t2, t3, b0, b1, b2, b3;
    memcpy(&t0, q.p[0], 2), memcpy(&t1, q.p[1], 2), memcpy(&t2, q.p[2], 2), memcpy(&t3, q.p[3], 2);
    memcpy(&b0, q.p[0] + stride, 2), memcpy(&b1, q.p[1] + stride, 2);
    memcpy(&b2, q.p[2] + stride, 2), memcpy(&b3, q.p[3] + stride, 2);
#if defined(__x86_64__) || defined(_M_X64)
    const __m128i top = _mm_unpacklo_epi64(
        _mm_cvtsi64_si128((int64_t)((uint64_t)t0 | ((uint64_t)t1 << 32))),
        _mm_cvtsi64_si128((int64_t)((uint64_t)t2 | ((uint64_t)t3 << 32))));
    const __m128i bot = _mm_unpacklo_epi64(
        _mm_cvtsi64_si128((int64_t)((uint64_t)b0 | ((uint64_t)b1 << 32))),
        _mm_cvtsi64_si128((int64_t)((uint64_t)b2 | ((uint64_t)b3 << 32))));
#else
    const __m128i top = _mm_setr_epi32(t0, t1, t2, t3);
    const __m128i bot = _mm_setr_epi32(b0, b1, b2, b3);
#endif
    const __m128i mask = _mm_set1_epi32(255);
    const __m128i tlo = _mm_and_si128(top, mask), td = _mm_sub_epi32(_mm_srli_epi32(top, 8), tlo);
    const __m128i blo = _mm_and_si128(bot, mask), bd = _mm_sub_epi32(_mm_srli_epi32(bot, 8), blo);
    const __m256d a = _mm256_add_pd(_mm256_cvtepi32_pd(tlo), _mm256_mul_pd(_mm256_cvtepi32_pd(td), q.fx));
    const __m256d b = _mm256_add_pd(_mm256_cvtepi32_pd(blo), _mm256_mul_pd(_mm256_cvtepi32_pd(bd), q.fx));
    return _mm256_add_pd(a, _mm256_mul_pd(_mm256_sub_pd(b, a), q.fy));
}

NAPA_TARGET("avx2")
static NAPA_NOINLINE int sample_at_avx2(const image_view *im, const double *x, const double *y, int n, double *out) {
    const int stride = im->stride, invert = im->invert;
    enum { AVX2_SAT_BATCH = 8 };
    int i = 0;
    while (n - i >= 4) {
        avx2_bilinear_quad samples[AVX2_SAT_BATCH];
        int quads = (n - i) / 4;
        if (quads > AVX2_SAT_BATCH) quads = AVX2_SAT_BATCH;
        for (int j = 0; j < quads; j++)
            samples[j] = prepare_bilinear_quad_avx2(im, _mm256_loadu_pd(x + i + 4 * j), _mm256_loadu_pd(y + i + 4 * j));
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
#elif defined(NAPA_NEON64)
typedef struct {
    const uint8_t *pa, *pb;
    float64x2_t fx, fy;
} bilinear_pair;

static inline bilinear_pair prepare_bilinear_pair(const image_view *im, float64x2_t x, float64x2_t y) {
    const float64x2_t zero = vdupq_n_f64(0), xmax = vdupq_n_f64(im->w - 1.001), ymax = vdupq_n_f64(im->h - 1.001);
    x = vmaxnmq_f64(x, zero);
    y = vmaxnmq_f64(y, zero);
    x = vminq_f64(x, xmax);
    y = vminq_f64(y, ymax);
    const int64x2_t xi = vcvtq_s64_f64(x), yi = vcvtq_s64_f64(y);
    const int64x2_t offset = vmlal_n_s32(xi, vmovn_s64(yi), im->stride);
    const uint8_t *pa = im->p + vgetq_lane_s64(offset, 0);
    const uint8_t *pb = im->p + vgetq_lane_s64(offset, 1);
    bilinear_pair pair = {
        pa, pb,
        vsubq_f64(x, vrndq_f64(x)),
        vsubq_f64(y, vrndq_f64(y))
    };
    return pair;
}

#if defined(NAPA_LINUX_AARCH64) && (defined(__GNUC__) || defined(__clang__))
#define NAPA_SAMPLE_PREFETCH(p) __builtin_prefetch((p), 0, 2)
#else
#define NAPA_SAMPLE_PREFETCH(p) ((void)(p))
#endif

static inline float64x2_t read_bilinear_pair_raw(int stride, bilinear_pair pair) {
    const uint8_t *pa = pair.pa, *pb = pair.pb;
#ifdef NAPA_NEON64_LE
    uint16_t u0, u1, l0, l1;
    memcpy(&u0, pa, 2), memcpy(&u1, pb, 2);
    memcpy(&l0, pa + stride, 2), memcpy(&l1, pb + stride, 2);
    const int64x2_t top = {u0, u1}, bottom = {l0, l1};
    const int64x2_t low = vdupq_n_s64(255);
    const int64x2_t a0 = vandq_s64(top, low), a1 = vshrq_n_s64(top, 8);
    const int64x2_t b0 = vandq_s64(bottom, low), b1 = vshrq_n_s64(bottom, 8);
    const float64x2_t p0 = vcvtq_f64_s64(a0), d01 = vcvtq_f64_s64(vsubq_s64(a1, a0));
    const float64x2_t p2 = vcvtq_f64_s64(b0), d23 = vcvtq_f64_s64(vsubq_s64(b1, b0));
#else
    /* Not vector initializers: on big-endian targets their element order is not NEON's lane order. */
    const float64x2_t p0 = vcombine_f64(vdup_n_f64(pa[0]), vdup_n_f64(pb[0]));
    const float64x2_t d01 = vcombine_f64(vdup_n_f64(pa[1] - pa[0]), vdup_n_f64(pb[1] - pb[0]));
    const float64x2_t p2 = vcombine_f64(vdup_n_f64(pa[stride]), vdup_n_f64(pb[stride]));
    const float64x2_t d23 = vcombine_f64(vdup_n_f64((pa + stride)[1] - pa[stride]), vdup_n_f64((pb + stride)[1] - pb[stride]));
#endif
    const float64x2_t a = vaddq_f64(p0, vmulq_f64(d01, pair.fx)), b = vaddq_f64(p2, vmulq_f64(d23, pair.fx));
    return vaddq_f64(a, vmulq_f64(vsubq_f64(b, a), pair.fy));
}
#endif

static void sample_at(const image_view *im, const double *x, const double *y, int n, double *out) {
    int i = 0;
#ifdef NAPA_AVX2_DISPATCH
    if (im->avx2 && n >= 4) i = sample_at_avx2(im, x, y, n, out);
#endif
#ifdef NAPA_SSE2
    const int stride = im->stride, invert = im->invert;
    enum { SSE2_SAT_BATCH = 16 };
    while (n - i >= 2) {
        sse2_bilinear_pair samples[SSE2_SAT_BATCH];
        int pairs = (n - i) / 2;
        if (pairs > SSE2_SAT_BATCH) pairs = SSE2_SAT_BATCH;
        for (int j = 0; j < pairs; j++)
            samples[j] = prepare_bilinear_pair_sse2(im, _mm_loadu_pd(x + i + 2 * j), _mm_loadu_pd(y + i + 2 * j));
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
    const int stride = im->stride, invert = im->invert;
#ifdef NAPA_LINUX_AARCH64
    if ((size_t)im->h * stride > (1u << 20)) {
        enum { NEON_SAT_BATCH = 16 };
        while (n - i >= 2) {
            bilinear_pair samples[NEON_SAT_BATCH];
            int pairs = (n - i) / 2;
            if (pairs > NEON_SAT_BATCH) pairs = NEON_SAT_BATCH;
            int j = 0;
            for (; j + 1 < pairs; j += 2) {
                samples[j] = prepare_bilinear_pair(im, vld1q_f64(x + i + 2 * j), vld1q_f64(y + i + 2 * j));
                NAPA_SAMPLE_PREFETCH(samples[j].pa);
                NAPA_SAMPLE_PREFETCH(samples[j].pb);
                NAPA_SAMPLE_PREFETCH(samples[j].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j].pb + stride);
                samples[j + 1] = prepare_bilinear_pair(im, vld1q_f64(x + i + 2 * j + 2), vld1q_f64(y + i + 2 * j + 2));
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pa);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pb);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pa + stride);
                NAPA_SAMPLE_PREFETCH(samples[j + 1].pb + stride);
            }
            for (; j < pairs; j++) {
                samples[j] = prepare_bilinear_pair(im, vld1q_f64(x + i + 2 * j), vld1q_f64(y + i + 2 * j));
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
    } else
#endif
    {
        const float64x2_t c255 = vdupq_n_f64(255.0);
        for (; i + 2 <= n; i += 2) {
            float64x2_t r = read_bilinear_pair_raw(stride, prepare_bilinear_pair(im, vld1q_f64(x + i), vld1q_f64(y + i)));
            if (invert) r = vsubq_f64(c255, r);
            vst1q_f64(out + i, r);
        }
    }
#endif
    for (; i < n; i++) out[i] = sample_bilinear(im, x[i], y[i]);
}
