/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * bilinear image sampling. */

/* ---------------------------------------------------------------- sampling */

/* The frame as the detector reads it. Reversed families read it inverted, one sample at a time, so the
 * frame is never copied. */
typedef struct image_view {
    const uint8_t *p;
    int w, h, stride, invert;
    const napa_lens *lens; /* NULL: fit straight sides in pixels */
} image_view;

static inline double sample_bilinear(const image_view *im, double x, double y) {
    const uint8_t *img = im->p;
    const int w = im->w, h = im->h, stride = im->stride;
    /* Negated compares also clamp NaN (from a degenerate homography) instead of reading out of bounds. */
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
/* Lanes of a where mask is set, of b elsewhere. */
static inline __m128i sse2_select(__m128i mask, __m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

typedef struct {
    const uint8_t *pa, *pb;
    __m128d fx, fy;
} sse2_bilinear_pair;

/* Separate clamping and address calculation from pixel loads so batched calls
 * overlap divisions and memory reads. Uses the scalar NaN-safe clamp order. */
static inline sse2_bilinear_pair prepare_bilinear_pair_sse2(const image_view *im, __m128d x, __m128d y) {
    const uint8_t *img = im->p;
    const int stride = im->stride;
    const __m128d zero = _mm_setzero_pd(), xmax = _mm_set1_pd(im->w - 1.001), ymax = _mm_set1_pd(im->h - 1.001);
    /* MAXPD selects its second operand for NaN, matching the scalar zero clamp. */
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
#elif defined(NAPA_NEON64)
/* Separating the clamp and address calculation lets projected samples finish their
 * divisions before the dependent pixel gathers. Each lane describes one sample. */
typedef struct {
    int64x2_t offset;
    float64x2_t fx, fy;
} bilinear_pair;

static inline bilinear_pair prepare_bilinear_pair(const image_view *im, float64x2_t x, float64x2_t y) {
    const float64x2_t zero = vdupq_n_f64(0), xmax = vdupq_n_f64(im->w - 1.001), ymax = vdupq_n_f64(im->h - 1.001);
    x = vmaxnmq_f64(x, zero); /* numeric maximum also clamps NaNs to zero */
    y = vmaxnmq_f64(y, zero);
    x = vminq_f64(x, xmax);
    y = vminq_f64(y, ymax);
    const int64x2_t xi = vcvtq_s64_f64(x), yi = vcvtq_s64_f64(y);
    /* Integer image dimensions bound each row index to 32 bits. The byte offset
     * can be larger, so multiply the row by the stride with a widening multiply. */
    bilinear_pair pair = {
        vmlal_n_s32(xi, vmovn_s64(yi), im->stride),
        vsubq_f64(x, vcvtq_f64_s64(xi)),
        vsubq_f64(y, vcvtq_f64_s64(yi))
    };
    return pair;
}

static inline float64x2_t read_bilinear_pair(const image_view *im, bilinear_pair pair) {
    const int stride = im->stride;
    const uint8_t *pa = im->p + vgetq_lane_s64(pair.offset, 0);
    const uint8_t *pb = im->p + vgetq_lane_s64(pair.offset, 1);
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
    const float64x2_t p0 = {pa[0], pb[0]}, d01 = {pa[1] - pa[0], pb[1] - pb[0]};
    const float64x2_t p2 = {pa[stride], pb[stride]};
    const float64x2_t d23 = {(pa + stride)[1] - pa[stride], (pb + stride)[1] - pb[stride]};
#endif
    const float64x2_t a = vaddq_f64(p0, vmulq_f64(d01, pair.fx)), b = vaddq_f64(p2, vmulq_f64(d23, pair.fx));
    const float64x2_t val = vaddq_f64(a, vmulq_f64(vsubq_f64(b, a), pair.fy));
    return im->invert ? vsubq_f64(vdupq_n_f64(255.0), val) : val;
}

static inline float64x2_t sample_bilinear_pair(const image_view *im, float64x2_t x, float64x2_t y) {
    return read_bilinear_pair(im, prepare_bilinear_pair(im, x, y));
}
#endif

/* sample_bilinear at n pixel positions, two at a time where the CPU allows. */
static void sample_at(const image_view *im, const double *x, const double *y, int n, double *out) {
    int i = 0;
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
    for (; i + 2 <= n; i += 2) vst1q_f64(out + i, sample_bilinear_pair(im, vld1q_f64(x + i), vld1q_f64(y + i)));
#endif
    for (; i < n; i++) out[i] = sample_bilinear(im, x[i], y[i]);
}
