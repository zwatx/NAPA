/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Four floats, two doubles or eight pixels at a time, for edge_response.c, tag_edges.c and tag_edge_blur.c: the same
 * operations, each rounded once, on every platform (no fused multiply-add, no reciprocal estimates), so results match
 * bit for bit. least and most return b when the two
 * are equal or either is not a number; NEON's own minimum and maximum would not. */

#if defined(NAPA_NEON64_LE)
typedef float32x4_t four_floats;
static inline four_floats four_zero(void) { return vdupq_n_f32(0); }
static inline four_floats four_all(float a) { return vdupq_n_f32(a); }
static inline four_floats four_load(const float *p) { return vld1q_f32(p); }
static inline four_floats four_of(float a, float b, float c, float d) {
    return vsetq_lane_f32(d, vsetq_lane_f32(c, vsetq_lane_f32(b, vdupq_n_f32(a), 1), 2), 3);
}
static inline void four_store(float *p, four_floats x) { vst1q_f32(p, x); }
static inline four_floats four_add(four_floats a, four_floats b) { return vaddq_f32(a, b); }
static inline four_floats four_sub(four_floats a, four_floats b) { return vsubq_f32(a, b); }
static inline four_floats four_mul(four_floats a, four_floats b) { return vmulq_f32(a, b); }
static inline four_floats four_div(four_floats a, four_floats b) { return vdivq_f32(a, b); }
static inline four_floats four_scaled(four_floats a, float k) { return vmulq_n_f32(a, k); }
static inline four_floats four_size(four_floats a) { return vabsq_f32(a); }
static inline four_floats four_least(four_floats a, four_floats b) { return vbslq_f32(vcltq_f32(a, b), a, b); }
static inline four_floats four_most(four_floats a, four_floats b) { return vbslq_f32(vcgtq_f32(a, b), a, b); }
/* a where x > 0, else b. */
static inline four_floats four_where(four_floats x, four_floats a, four_floats b) {
    return vbslq_f32(vcgtzq_f32(x), a, b);
}
/* The least and most of a's four, taken in the same pairs everywhere: 0 and 2, 1 and 3, then those two. */
static inline float four_lowest(four_floats a) {
    const float32x4_t b = four_least(a, vextq_f32(a, a, 2));
    return vgetq_lane_f32(four_least(b, vdupq_laneq_f32(b, 1)), 0);
}
static inline float four_highest(four_floats a) {
    const float32x4_t b = four_most(a, vextq_f32(a, a, 2));
    return vgetq_lane_f32(four_most(b, vdupq_laneq_f32(b, 1)), 0);
}
/* The whole part k of a in [0, 100], and 2^-k. */
static inline four_floats four_whole(four_floats a, four_floats *power) {
    const int32x4_t k = vcvtq_s32_f32(a);
    *power = vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(127), k), 23));
    return vcvtq_f32_s32(k);
}
static inline void four_ints(int32_t *p, four_floats a) { vst1q_s32(p, vcvtq_s32_f32(a)); }
/* m in [1, 2) with a = m 2^e, for normal a > 0. */
static inline four_floats four_split(four_floats a, int32_t e[4]) {
    const int32x4_t bits = vreinterpretq_s32_f32(a);
    vst1q_s32(e, vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127)));
    return vreinterpretq_f32_s32(vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f800000)));
}
typedef float64x2_t two_doubles;
static inline two_doubles two_load(const double *p) { return vld1q_f64(p); }
static inline two_doubles two_of(double a, double b) { return vsetq_lane_f64(b, vdupq_n_f64(a), 1); }
static inline void two_store(double *p, two_doubles x) { vst1q_f64(p, x); }
static inline two_doubles two_add(two_doubles a, two_doubles b) { return vaddq_f64(a, b); }
static inline two_doubles two_scaled(two_doubles a, double k) { return vmulq_n_f64(a, k); }
#elif defined(NAPA_SSE2)
typedef __m128 four_floats;
static inline four_floats four_zero(void) { return _mm_setzero_ps(); }
static inline four_floats four_all(float a) { return _mm_set1_ps(a); }
static inline four_floats four_load(const float *p) { return _mm_loadu_ps(p); }
static inline four_floats four_of(float a, float b, float c, float d) { return _mm_setr_ps(a, b, c, d); }
static inline void four_store(float *p, four_floats x) { _mm_storeu_ps(p, x); }
static inline four_floats four_add(four_floats a, four_floats b) { return _mm_add_ps(a, b); }
static inline four_floats four_sub(four_floats a, four_floats b) { return _mm_sub_ps(a, b); }
static inline four_floats four_mul(four_floats a, four_floats b) { return _mm_mul_ps(a, b); }
static inline four_floats four_div(four_floats a, four_floats b) { return _mm_div_ps(a, b); }
static inline four_floats four_scaled(four_floats a, float k) { return _mm_mul_ps(a, _mm_set1_ps(k)); }
static inline four_floats four_size(four_floats a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline four_floats four_least(four_floats a, four_floats b) { return _mm_min_ps(a, b); }
static inline four_floats four_most(four_floats a, four_floats b) { return _mm_max_ps(a, b); }
static inline four_floats four_where(four_floats x, four_floats a, four_floats b) {
    const __m128 over = _mm_cmpgt_ps(x, _mm_setzero_ps());
    return _mm_or_ps(_mm_and_ps(over, a), _mm_andnot_ps(over, b));
}
static inline float four_lowest(four_floats a) {
    const __m128 b = _mm_min_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_min_ss(b, _mm_shuffle_ps(b, b, 1)));
}
static inline float four_highest(four_floats a) {
    const __m128 b = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(b, _mm_shuffle_ps(b, b, 1)));
}
static inline four_floats four_whole(four_floats a, four_floats *power) {
    const __m128i k = _mm_cvttps_epi32(a);
    *power = _mm_castsi128_ps(_mm_slli_epi32(_mm_sub_epi32(_mm_set1_epi32(127), k), 23));
    return _mm_cvtepi32_ps(k);
}
static inline void four_ints(int32_t *p, four_floats a) { _mm_storeu_si128((__m128i *)p, _mm_cvttps_epi32(a)); }
static inline four_floats four_split(four_floats a, int32_t e[4]) {
    const __m128i bits = _mm_castps_si128(a);
    _mm_storeu_si128((__m128i *)e, _mm_sub_epi32(_mm_srli_epi32(bits, 23), _mm_set1_epi32(127)));
    return _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(bits, _mm_set1_epi32(0x7fffff)), _mm_set1_epi32(0x3f800000)));
}
typedef __m128d two_doubles;
static inline two_doubles two_load(const double *p) { return _mm_loadu_pd(p); }
static inline two_doubles two_of(double a, double b) { return _mm_set_pd(b, a); }
static inline void two_store(double *p, two_doubles x) { _mm_storeu_pd(p, x); }
static inline two_doubles two_add(two_doubles a, two_doubles b) { return _mm_add_pd(a, b); }
static inline two_doubles two_scaled(two_doubles a, double k) { return _mm_mul_pd(a, _mm_set1_pd(k)); }
#else
typedef struct {
    float v[4];
} four_floats;
#define NAPA_FOUR(name, args, value)                      \
    static inline four_floats name args {                 \
        four_floats r;                                    \
        for (int k = 0; k < 4; k++) r.v[k] = (value);     \
        return r;                                         \
    }
NAPA_FOUR(four_zero, (void), 0)
NAPA_FOUR(four_all, (float a), a)
NAPA_FOUR(four_load, (const float *p), p[k])
NAPA_FOUR(four_add, (four_floats a, four_floats b), a.v[k] + b.v[k])
NAPA_FOUR(four_sub, (four_floats a, four_floats b), a.v[k] - b.v[k])
NAPA_FOUR(four_mul, (four_floats a, four_floats b), a.v[k] * b.v[k])
NAPA_FOUR(four_div, (four_floats a, four_floats b), a.v[k] / b.v[k])
NAPA_FOUR(four_scaled, (four_floats a, float b), a.v[k] * b)
NAPA_FOUR(four_size, (four_floats a), (float)fabs(a.v[k]))
NAPA_FOUR(four_least, (four_floats a, four_floats b), a.v[k] < b.v[k] ? a.v[k] : b.v[k])
NAPA_FOUR(four_most, (four_floats a, four_floats b), a.v[k] > b.v[k] ? a.v[k] : b.v[k])
NAPA_FOUR(four_where, (four_floats x, four_floats a, four_floats b), x.v[k] > 0 ? a.v[k] : b.v[k])
#undef NAPA_FOUR
static inline four_floats four_of(float a, float b, float c, float d) { return (four_floats){{a, b, c, d}}; }
static inline void four_store(float *p, four_floats x) { memcpy(p, x.v, sizeof x.v); }
static inline float four_lowest(four_floats a) {
    const float b = a.v[0] < a.v[2] ? a.v[0] : a.v[2], c = a.v[1] < a.v[3] ? a.v[1] : a.v[3];
    return b < c ? b : c;
}
static inline float four_highest(four_floats a) {
    const float b = a.v[0] > a.v[2] ? a.v[0] : a.v[2], c = a.v[1] > a.v[3] ? a.v[1] : a.v[3];
    return b > c ? b : c;
}
static inline four_floats four_whole(four_floats a, four_floats *power) {
    for (int k = 0; k < 4; k++) {
        const int whole = (int)a.v[k];
        const int32_t bits = (int32_t)((uint32_t)(127 - whole) << 23);
        memcpy(&power->v[k], &bits, sizeof bits);
        a.v[k] = (float)whole;
    }
    return a;
}
static inline void four_ints(int32_t *p, four_floats a) {
    for (int k = 0; k < 4; k++) p[k] = (int32_t)a.v[k];
}
static inline four_floats four_split(four_floats a, int32_t e[4]) {
    for (int k = 0; k < 4; k++) {
        int32_t bits;
        memcpy(&bits, &a.v[k], sizeof bits);
        e[k] = (int32_t)((uint32_t)bits >> 23) - 127;
        bits = (bits & 0x7fffff) | 0x3f800000;
        memcpy(&a.v[k], &bits, sizeof bits);
    }
    return a;
}
typedef struct {
    double v[2];
} two_doubles;
static inline two_doubles two_load(const double *p) { return (two_doubles){{p[0], p[1]}}; }
static inline two_doubles two_of(double a, double b) { return (two_doubles){{a, b}}; }
static inline void two_store(double *p, two_doubles x) { memcpy(p, x.v, sizeof x.v); }
static inline two_doubles two_add(two_doubles a, two_doubles b) {
    return (two_doubles){{a.v[0] + b.v[0], a.v[1] + b.v[1]}};
}
static inline two_doubles two_scaled(two_doubles a, double k) { return (two_doubles){{a.v[0] * k, a.v[1] * k}}; }
#endif

/* sum + x k, two roundings. */
static inline four_floats four_add_scaled(four_floats sum, four_floats x, float k) {
    return four_add(sum, four_scaled(x, k));
}
static inline two_doubles two_add_scaled(two_doubles sum, two_doubles x, double k) {
    return two_add(sum, two_scaled(x, k));
}
static inline four_floats four_add_mul(four_floats sum, four_floats x, four_floats y) {
    return four_add(sum, four_mul(x, y));
}
static inline float four_total(four_floats x) {
    float v[4];
    four_store(v, x);
    return (v[0] + v[1]) + (v[2] + v[3]);
}

/* Standard normal distribution at z, and its density: exp by powers of two and a fifth-degree polynomial, the tail by
 * Abramowitz and Stegun 26.2.17. Errors under 4e-7 and 1e-7; |z| past NAPA_NORMAL_FAR counts as that. */
#define NAPA_NORMAL_FAR 5.5f
static NAPA_FORCE_INLINE four_floats four_normal(four_floats z, four_floats *density) {
    const four_floats one = four_all(1), t = four_least(four_size(z), four_all(NAPA_NORMAL_FAR));
    const four_floats half = four_scaled(t, 0.5f);
    const four_floats w = four_mul(half, t);
    four_floats power;
    const four_floats k = four_whole(four_add(four_scaled(w, 1.44269504f), four_all(0.5f)), &power);
    const four_floats r = four_sub(w, four_scaled(k, 0.693147181f));
    four_floats e = four_add_scaled(four_all(0.0419175297f), r, -0.00837512889f);
    e = four_add_mul(four_all(-0.166664155f), e, r);
    e = four_add_mul(four_all(0.499988691f), e, r);
    e = four_add_mul(four_all(-1.0f), e, r);
    e = four_add_mul(four_all(1.0000001f), e, r);
    *density = four_mul(four_mul(e, power), four_all(0.39894228f));
    const four_floats s = four_div(one, four_add_scaled(one, t, 0.2316419f));
    four_floats q = four_add_scaled(four_all(-1.821255978f), s, 1.330274429f);
    q = four_add_mul(four_all(1.781477937f), q, s);
    q = four_add_mul(four_all(-0.356563782f), q, s);
    q = four_add_mul(four_all(0.31938153f), q, s);
    const four_floats tail = four_mul(four_mul(q, s), *density);
    return four_where(z, four_sub(one, tail), tail);
}

/* Eight pixels at once in a word, the first in its low byte. */
#define NAPA_BYTES_HIGH UINT64_C(0x8080808080808080)

static NAPA_FORCE_INLINE uint64_t eight_pixels(const uint8_t *p) {
#if defined(NAPA_NEON64_LE) || defined(NAPA_SSE2)
    uint64_t v;
    memcpy(&v, p, sizeof v);
    return v;
#else
    uint64_t v = 0;
    for (int k = 0; k < 8; k++) v |= (uint64_t)p[k] << 8 * k;
    return v;
#endif
}

/* The high bit of every pixel of v at or over a level, 0 to 255, given in every byte of `levels`. */
static NAPA_FORCE_INLINE uint64_t eight_reach(uint64_t v, uint64_t levels) {
    const uint64_t low = (v | NAPA_BYTES_HIGH) - (levels & ~NAPA_BYTES_HIGH);
    return ((v & ~levels) | (~(v ^ levels) & low)) & NAPA_BYTES_HIGH;
}

static NAPA_FORCE_INLINE int eight_sum(uint64_t v) {
    const uint64_t odd = UINT64_C(0x00ff00ff00ff00ff);
    return (int)(((v & odd) + (v >> 8 & odd)) * UINT64_C(0x0001000100010001) >> 48);
}

/* Eight rows of eight pixels at src, stride apart, to columns: row k of dst, `next` apart, is column k. */
static NAPA_FORCE_INLINE void eight_turn(const uint8_t *src, ptrdiff_t stride, uint8_t *dst, ptrdiff_t next) {
#if defined(NAPA_NEON64_LE)
    uint8x16_t r[4];
    for (int k = 0; k < 4; k++) r[k] = vcombine_u8(vld1_u8(src + k * stride), vld1_u8(src + (k + 4) * stride));
    const uint8x16x2_t a = vtrnq_u8(r[0], r[1]), b = vtrnq_u8(r[2], r[3]);
    const uint16x8x2_t c = vtrnq_u16(vreinterpretq_u16_u8(a.val[0]), vreinterpretq_u16_u8(b.val[0]));
    const uint16x8x2_t d = vtrnq_u16(vreinterpretq_u16_u8(a.val[1]), vreinterpretq_u16_u8(b.val[1]));
    const uint16x8_t rows[4] = {c.val[0], d.val[0], c.val[1], d.val[1]}; /* columns k and k + 4 in 32-bit halves */
    for (int k = 0; k < 4; k++) {
        const uint32x4_t v = vreinterpretq_u32_u16(rows[k]);
        const uint32x2x2_t z = vtrn_u32(vget_low_u32(v), vget_high_u32(v));
        vst1_u8(dst + k * next, vreinterpret_u8_u32(z.val[0]));
        vst1_u8(dst + (k + 4) * next, vreinterpret_u8_u32(z.val[1]));
    }
#elif defined(NAPA_SSE2)
    __m128i r[8];
    for (int k = 0; k < 8; k++) r[k] = _mm_loadl_epi64((const __m128i *)(src + k * stride));
    const __m128i a = _mm_unpacklo_epi8(r[0], r[1]), b = _mm_unpacklo_epi8(r[2], r[3]);
    const __m128i c = _mm_unpacklo_epi8(r[4], r[5]), d = _mm_unpacklo_epi8(r[6], r[7]);
    const __m128i ab = _mm_unpacklo_epi16(a, b), ab2 = _mm_unpackhi_epi16(a, b);
    const __m128i cd = _mm_unpacklo_epi16(c, d), cd2 = _mm_unpackhi_epi16(c, d);
    const __m128i out[4] = {_mm_unpacklo_epi32(ab, cd), _mm_unpackhi_epi32(ab, cd), _mm_unpacklo_epi32(ab2, cd2),
                            _mm_unpackhi_epi32(ab2, cd2)};
    for (int k = 0; k < 4; k++) {
        _mm_storel_epi64((__m128i *)(dst + 2 * k * next), out[k]);
        _mm_storel_epi64((__m128i *)(dst + (2 * k + 1) * next), _mm_unpackhi_epi64(out[k], out[k]));
    }
#else
    for (int k = 0; k < 8; k++)
        for (int j = 0; j < 8; j++) dst[k * next + j] = src[j * stride + k];
#endif
}
