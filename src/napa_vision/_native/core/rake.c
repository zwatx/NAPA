/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

static NAPA_FORCE_INLINE uint8_t min_u8(uint8_t a, uint8_t b) { return a < b ? a : b; }
static NAPA_FORCE_INLINE uint8_t max_u8(uint8_t a, uint8_t b) { return a > b ? a : b; }
static NAPA_FORCE_INLINE uint8_t min3_at(const uint8_t *u, const uint8_t *m, const uint8_t *d, int x) {
    return min_u8(min_u8(m[x], u[x]), d[x]);
}
static NAPA_FORCE_INLINE uint8_t max3_at(const uint8_t *u, const uint8_t *m, const uint8_t *d, int x) {
    return max_u8(max_u8(m[x], u[x]), d[x]);
}

#if (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD) && defined(__aarch64__)
#define NAPA_PREFETCH(p) __builtin_prefetch((p), 0, 0)
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
#define NAPA_PREFETCH(p) __builtin_prefetch((p), 0, 3)
#elif defined(NAPA_SSE2) && defined(_MSC_VER)
#define NAPA_PREFETCH(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#else
#define NAPA_PREFETCH(p) ((void)(p))
#endif

#if (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
#define NAPA_PREFETCH_KEEP(p) __builtin_prefetch((p), 0, 3)
#else
#define NAPA_PREFETCH_KEEP(p) ((void)(p))
#endif

#if defined(__aarch64__) && !defined(NAPA_LINUX_AARCH64)
enum { GATHER_HINTS = 0 };
#else
enum { GATHER_HINTS = 1 };
#endif

static inline int gather_pf_sized(size_t px) {
#ifdef __aarch64__
    return GATHER_HINTS && px >= 500000;
#else
    (void)px;
    return 1;
#endif
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_NOINLINE int gather2_avx2(uint8_t *dst, const uint8_t *src, const uint8_t *ahead, int n) {
    const __m256i even = _mm256_set1_epi16(0x00ff);
    int x = 0;
    for (; x + 32 <= n; x += 32) {
        if (ahead) NAPA_PREFETCH(ahead + 2 * x);
        __m256i a = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(src + 2 * x)), even);
        __m256i b = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)(src + 2 * x + 32)), even);
        _mm256_storeu_si256((__m256i *)(dst + x), _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    }
    NAPA_AVX2_LEAVE();
    return x;
}
#endif

static void gather2(uint8_t *dst, const uint8_t *src, int n, int avx2) {
    int x = 0;
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2) x = gather2_avx2(dst, src, NULL, n);
#endif
#ifdef NAPA_SSE2
    const __m128i even = _mm_set1_epi16(0x00ff);
    for (; x + 16 <= n; x += 16) {
        __m128i a = _mm_and_si128(_mm_loadu_si128((const __m128i *)(src + 2 * x)), even);
        __m128i b = _mm_and_si128(_mm_loadu_si128((const __m128i *)(src + 2 * x + 16)), even);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packus_epi16(a, b));
    }
#elif defined(NAPA_NEON64)
    for (; x + 32 <= n; x += 32) {
        const uint8_t *p = src + 2 * x;
        uint8x16_t a0 = vld1q_u8(p), a1 = vld1q_u8(p + 16);
        uint8x16_t b0 = vld1q_u8(p + 32), b1 = vld1q_u8(p + 48);
        vst1q_u8(dst + x, vuzp1q_u8(a0, a1));
        vst1q_u8(dst + x + 16, vuzp1q_u8(b0, b1));
    }
    for (; x + 16 <= n; x += 16) vst1q_u8(dst + x, vuzp1q_u8(vld1q_u8(src + 2 * x), vld1q_u8(src + 2 * x + 16)));
#elif defined(NAPA_NEON)
    for (; x + 16 <= n; x += 16) vst1q_u8(dst + x, vld2q_u8(src + 2 * x).val[0]);
#endif
    for (; x < n; x++) dst[x] = src[2 * x];
}

static void gather2_pf(uint8_t *NAPA_RESTRICT dst, const uint8_t *NAPA_RESTRICT src, const uint8_t *ahead, int n, int avx2) {
    int x = 0;
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2) x = gather2_avx2(dst, src, ahead, n);
#endif
#ifdef NAPA_SSE2
    const __m128i even = _mm_set1_epi16(0x00ff);
    for (; x + 32 <= n; x += 32) {
        NAPA_PREFETCH(ahead + 2 * x);
        const __m128i *p = (const __m128i *)(src + 2 * x);
        __m128i a0 = _mm_and_si128(_mm_loadu_si128(p), even), a1 = _mm_and_si128(_mm_loadu_si128(p + 1), even);
        __m128i b0 = _mm_and_si128(_mm_loadu_si128(p + 2), even), b1 = _mm_and_si128(_mm_loadu_si128(p + 3), even);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packus_epi16(a0, a1));
        _mm_storeu_si128((__m128i *)(dst + x + 16), _mm_packus_epi16(b0, b1));
    }
#elif defined(NAPA_NEON64)
    for (; x + 32 <= n; x += 32) {
        NAPA_PREFETCH(ahead + 2 * x);
        const uint8_t *p = src + 2 * x;
        uint8x16_t a0 = vld1q_u8(p), a1 = vld1q_u8(p + 16);
        uint8x16_t b0 = vld1q_u8(p + 32), b1 = vld1q_u8(p + 48);
        vst1q_u8(dst + x, vuzp1q_u8(a0, a1));
        vst1q_u8(dst + x + 16, vuzp1q_u8(b0, b1));
    }
#else
    (void)ahead;
#endif
    gather2(dst + x, src + 2 * x, n - x, 0);
}

#ifdef NAPA_SSSE3_DISPATCH
NAPA_TARGET("ssse3") static NAPA_NOINLINE int gather3_ssse3(uint8_t *dst, const uint8_t *src, int n) {
    const __m128i m0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    const __m128i m2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
    int x = 0;
    for (; x + 16 <= n; x += 16) {
        const uint8_t *p = src + 3 * x;
        __m128i v = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), m0),
                                 _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 16)), m1));
        v = _mm_or_si128(v, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 32)), m2));
        _mm_storeu_si128((__m128i *)(dst + x), v);
    }
    return x;
}
#endif

static void gather_row(uint8_t *dst, const uint8_t *src, int n, int s, int ssse3, int avx2) {
    int x = 0;
    if (s == 1) {
        memcpy(dst, src, (size_t)n);
        return;
    }
    if (s == 2) {
        x = n > 1 ? n - 1 : 0;
        gather2(dst, src, x, avx2);
    } else if (s == 3) {
#ifdef NAPA_SSSE3_DISPATCH
        if (ssse3 && n > 1) x = gather3_ssse3(dst, src, n - 1);
#elif defined(NAPA_NEON)
        for (; x + 16 <= n - 1; x += 16) vst1q_u8(dst + x, vld3q_u8(src + 3 * x).val[0]);
#endif
    }
    (void)ssse3;
    for (; x < n; x++) dst[x] = src[(size_t)x * s];
}

static inline void gather_image_row(uint8_t *dst, const uint8_t *src, int n, int s, int width, int ssse3, int avx2) {
#if defined(NAPA_NEON64) || defined(NAPA_SSE2)
    if (s == 2 && n <= width / 2) {
        gather2(dst, src, n, avx2);
        return;
    }
#else
    (void)width;
#endif
    gather_row(dst, src, n, s, ssse3, avx2);
}

static void block_sums(const uint8_t *row, uint16_t *sum, int count, int kernel) {
    int i = 0;
#ifdef NAPA_SSE2
    const __m128i zero = _mm_setzero_si128(), low = _mm_set1_epi16(0x00ff), one = _mm_set1_epi16(1);
    if (kernel == 2) {
        for (; i + 8 <= count; i += 8) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 2 * i));
            _mm_storeu_si128((__m128i *)(sum + i), _mm_add_epi16(_mm_and_si128(a, low), _mm_srli_epi16(a, 8)));
        }
    } else if (kernel == 4) {
        for (; i + 8 <= count; i += 8) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 4 * i)), b = _mm_loadu_si128((const __m128i *)(row + 4 * i + 16));
            a = _mm_madd_epi16(_mm_add_epi16(_mm_and_si128(a, low), _mm_srli_epi16(a, 8)), one);
            b = _mm_madd_epi16(_mm_add_epi16(_mm_and_si128(b, low), _mm_srli_epi16(b, 8)), one);
            _mm_storeu_si128((__m128i *)(sum + i), _mm_packs_epi32(a, b));
        }
    } else if (kernel == 8) {
        for (; i + 2 <= count; i += 2) {
            __m128i a = _mm_sad_epu8(_mm_loadu_si128((const __m128i *)(row + 8 * i)), zero);
            sum[i] = (uint16_t)_mm_cvtsi128_si32(a), sum[i + 1] = (uint16_t)_mm_extract_epi16(a, 4);
        }
    } else if (kernel == 16) {
        for (; i < count; i++) {
            __m128i a = _mm_sad_epu8(_mm_loadu_si128((const __m128i *)(row + 16 * i)), zero);
            sum[i] = (uint16_t)(_mm_cvtsi128_si32(a) + _mm_extract_epi16(a, 4));
        }
    }
#elif defined(NAPA_NEON)
    if (kernel == 2) {
        for (; i + 8 <= count; i += 8) vst1q_u16(sum + i, vpaddlq_u8(vld1q_u8(row + 2 * i)));
    } else {
        int per = 32 / kernel;
        for (; i + per <= count; i += per) {
            uint16x8_t a = vpaddlq_u8(vld1q_u8(row + kernel * i)), b = vpaddlq_u8(vld1q_u8(row + kernel * i + 16));
            uint16x8_t fours = vcombine_u16(vpadd_u16(vget_low_u16(a), vget_high_u16(a)), vpadd_u16(vget_low_u16(b), vget_high_u16(b)));
            if (kernel == 4) {
                vst1q_u16(sum + i, fours);
                continue;
            }
            uint16x4_t eights = vpadd_u16(vget_low_u16(fours), vget_high_u16(fours));
            if (kernel == 8) {
                vst1_u16(sum + i, eights);
            } else {
                uint16x4_t sixteens = vpadd_u16(eights, eights);
                sum[i] = vget_lane_u16(sixteens, 0), sum[i + 1] = vget_lane_u16(sixteens, 1);
            }
        }
    }
#endif
    for (; i < count; i++) {
        unsigned total = 0;
        for (int k = 0; k < kernel; k++) total += row[kernel * i + k];
        sum[i] = (uint16_t)total;
    }
}

#if defined(NAPA_NEON) || defined(NAPA_SSE2)
#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_NOINLINE int box_rake2_row_avx2(uint8_t *out, const uint8_t *a, const uint8_t *b, int whole) {
    const __m256i low = _mm256_set1_epi16(0x00ff), two = _mm256_set1_epi16(2);
    int x = 0;
    for (; x + 32 <= whole; x += 32) {
        const uint8_t *pa = a + x * 2, *pb = b + x * 2;
        const __m256i a0 = _mm256_loadu_si256((const __m256i *)pa);
        const __m256i a1 = _mm256_loadu_si256((const __m256i *)(pa + 32));
        const __m256i b0 = _mm256_loadu_si256((const __m256i *)pb);
        const __m256i b1 = _mm256_loadu_si256((const __m256i *)(pb + 32));
        const __m256i s0 = _mm256_add_epi16(_mm256_add_epi16(_mm256_and_si256(a0, low), _mm256_srli_epi16(a0, 8)),
                                            _mm256_add_epi16(_mm256_and_si256(b0, low), _mm256_srli_epi16(b0, 8)));
        const __m256i s1 = _mm256_add_epi16(_mm256_add_epi16(_mm256_and_si256(a1, low), _mm256_srli_epi16(a1, 8)),
                                            _mm256_add_epi16(_mm256_and_si256(b1, low), _mm256_srli_epi16(b1, 8)));
        const __m256i packed = _mm256_packus_epi16(_mm256_srli_epi16(_mm256_add_epi16(s0, two), 2),
                                                   _mm256_srli_epi16(_mm256_add_epi16(s1, two), 2));
        _mm256_storeu_si256((__m256i *)(out + x), _mm256_permute4x64_epi64(packed, 0xd8));
    }
    NAPA_AVX2_LEAVE();
    return x;
}
#endif

static void box_rake2_rows(uint8_t *level, int lw, const uint8_t *img, int w, int h, int stride, int begin, int end, int avx2) {
    (void)avx2;
    const int whole = w / 2;
#ifdef NAPA_SSE2
    const __m128i low = _mm_set1_epi16(0x00ff), two = _mm_set1_epi16(2);
#endif
    for (int y = begin; y < end; y++) {
        const int yy = 2 * y;
        const uint8_t *a = img + (size_t)yy * stride;
        const uint8_t *b = yy + 1 < h ? a + stride : a;
        uint8_t *out = level + (size_t)y * lw;
        int x = 0;
#ifdef NAPA_AVX2_DISPATCH
        if (avx2 && whole >= 32) x = box_rake2_row_avx2(out, a, b, whole);
#endif
#ifdef NAPA_NEON
        for (; x + 16 <= whole; x += 16) {
            const uint8_t *pa = a + x * 2, *pb = b + x * 2;
            const uint16x8_t lo = vpadalq_u8(vpaddlq_u8(vld1q_u8(pa)), vld1q_u8(pb));
            const uint16x8_t hi = vpadalq_u8(vpaddlq_u8(vld1q_u8(pa + 16)), vld1q_u8(pb + 16));
            vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
        }
#elif defined(NAPA_SSE2)
        for (; x + 16 <= whole; x += 16) {
            const uint8_t *pa = a + x * 2, *pb = b + x * 2;
            const __m128i a0 = _mm_loadu_si128((const __m128i *)pa);
            const __m128i a1 = _mm_loadu_si128((const __m128i *)(pa + 16));
            const __m128i b0 = _mm_loadu_si128((const __m128i *)pb);
            const __m128i b1 = _mm_loadu_si128((const __m128i *)(pb + 16));
            const __m128i s0 = _mm_add_epi16(_mm_add_epi16(_mm_and_si128(a0, low), _mm_srli_epi16(a0, 8)),
                                             _mm_add_epi16(_mm_and_si128(b0, low), _mm_srli_epi16(b0, 8)));
            const __m128i s1 = _mm_add_epi16(_mm_add_epi16(_mm_and_si128(a1, low), _mm_srli_epi16(a1, 8)),
                                             _mm_add_epi16(_mm_and_si128(b1, low), _mm_srli_epi16(b1, 8)));
            _mm_storeu_si128((__m128i *)(out + x),
                             _mm_packus_epi16(_mm_srli_epi16(_mm_add_epi16(s0, two), 2),
                                              _mm_srli_epi16(_mm_add_epi16(s1, two), 2)));
        }
#endif
        for (; x < whole; x++)
            out[x] = (uint8_t)((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) / 4);
        if (x < lw) out[x] = (uint8_t)((a[2 * x] + b[2 * x] + 1) / 2);
    }
}

enum { BOX_RAKE_ROWS = 64 };

typedef struct {
    uint8_t *level;
    const uint8_t *img;
    int lw, lh, w, h, stride, avx2;
} box_rake2_job;

static void box_rake2_part(void *arg, int k, int worker) {
    (void)worker;
    const box_rake2_job *job = (const box_rake2_job *)arg;
    const int begin = k * BOX_RAKE_ROWS;
    int end = begin + BOX_RAKE_ROWS;
    if (end > job->lh) end = job->lh;
    box_rake2_rows(job->level, job->lw, job->img, job->w, job->h, job->stride, begin, end, job->avx2);
}
#endif

static void box_rake(uint8_t *level, int lw, int lh, const uint8_t *img, int w, int h, int stride, int s, int kernel,
                     uint16_t *acc, uint16_t *hs) {
    int half = (kernel - 1) / 2;
    uint32_t count = (uint32_t)(kernel * kernel);
    uint64_t m = ((UINT64_C(1) << 32) + count - 1) / count;
    int shift = 0;
    if (kernel == s && (s == 2 || s == 4 || s == 8 || s == 16)) shift = s == 2 ? 2 : s == 4 ? 4 : s == 8 ? 6 : 8;
    int whole_lo = (half + s - 1) / s, whole_hi = (w - kernel + half) / s + 1;
    if (whole_hi > lw) whole_hi = lw;
    for (int y = 0; y < lh; y++) {
        int r0 = y * s - half, r1 = r0 + kernel;
        if (r0 < 0) r0 = 0;
        if (r1 > h) r1 = h;
        uint8_t *dst = level + (size_t)y * lw;
        if (shift && r1 - r0 == kernel && whole_hi > whole_lo) {
            const int block_count = whole_hi - whole_lo;
            const size_t first = (size_t)whole_lo * s - half;
            block_sums(img + (size_t)r0 * stride + first, acc, block_count, kernel);
            for (int r = r0 + 1; r < r1; r++) {
                block_sums(img + (size_t)r * stride + first, hs, block_count, kernel);
                for (int i = 0; i < block_count; i++) acc[i] = (uint16_t)(acc[i] + hs[i]);
            }
            const uint16_t round = (uint16_t)(1u << (shift - 1));
            uint8_t *whole = dst + whole_lo;
            for (int i = 0; i < block_count; i++) whole[i] = (uint8_t)((uint16_t)(acc[i] + round) >> shift);
            for (int x = 0; x < lw; x++) {
                if (x == whole_lo) x = whole_hi;
                if (x >= lw) break;
                int c0 = x * s - half, c1 = c0 + kernel, sum = 0;
                if (c0 < 0) c0 = 0;
                if (c1 > w) c1 = w;
                for (int r = r0; r < r1; r++) {
                    const uint8_t *p = img + (size_t)r * stride;
                    for (int c = c0; c < c1; c++) sum += p[c];
                }
                int cnt = (c1 - c0) * (r1 - r0);
                dst[x] = (uint8_t)((sum + cnt / 2) / cnt);
            }
            continue;
        }
        const uint8_t *row = img + (size_t)r0 * stride;
        for (int x = 0; x < w; x++) acc[x] = row[x];
        for (int r = r0 + 1; r < r1; r++) {
            row = img + (size_t)r * stride;
            for (int x = 0; x < w; x++) acc[x] = (uint16_t)(acc[x] + row[x]);
        }
        for (int c = 0; c < w; c++) hs[c] = acc[c];
        int span = 1;
        for (int bit = 3; bit >= 0; bit--) {
            if ((kernel >> (bit + 1)) == 0) continue;
            int doubled = 2 * span;
            for (int c = 0; c + doubled <= w; c++) hs[c] = (uint16_t)(hs[c] + hs[c + span]);
            span = doubled;
            if ((kernel >> bit) & 1) {
                for (int c = 0; c + span < w; c++) hs[c] = (uint16_t)(hs[c] + acc[c + span]);
                span++;
            }
        }
        int x_lo = whole_lo, x_hi = whole_hi;
        if (r1 - r0 < kernel) x_lo = x_hi = 0;
        for (int x = x_lo; x < x_hi; x++) dst[x] = (uint8_t)(((hs[x * s - half] + count / 2) * m) >> 32);
        for (int x = 0; x < lw; x++) {
            if (x == x_lo && x_lo < x_hi) x = x_hi;
            if (x >= lw) break;
            int c0 = x * s - half, c1 = c0 + kernel, sum = 0;
            if (c0 < 0) c0 = 0;
            if (c1 > w) c1 = w;
            for (int c = c0; c < c1; c++) sum += acc[c];
            int cnt = (c1 - c0) * (r1 - r0);
            dst[x] = (uint8_t)((sum + cnt / 2) / cnt);
        }
    }
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_NOINLINE void dark_bits_avx2(const uint8_t *row, const uint8_t *thr, int lw, uint64_t *bits) {
    const int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8_t *r = row + 64 * w, *t = thr + 64 * w;
        const __m256i t0 = _mm256_loadu_si256((const __m256i *)t), t1 = _mm256_loadu_si256((const __m256i *)(t + 32));
        const __m256i any = _mm256_or_si256(t0, t1);
        if (_mm256_testz_si256(any, any)) {
            bits[w] = 0;
            continue;
        }
        const __m256i a0 = _mm256_loadu_si256((const __m256i *)r), a1 = _mm256_loadu_si256((const __m256i *)(r + 32));
        const uint32_t g0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a0, t0), a0));
        const uint32_t g1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a1, t1), a1));
        bits[w] = ~((uint64_t)g1 << 32 | g0);
    }
    NAPA_AVX2_LEAVE();
}

NAPA_TARGET("avx2") static NAPA_NOINLINE void dark_bits_pair_avx2(const uint8_t *NAPA_RESTRICT r0,
                                                                  const uint8_t *NAPA_RESTRICT r1,
                                                                  const uint8_t *NAPA_RESTRICT thr, int lw,
                                                                  uint64_t *NAPA_RESTRICT b0,
                                                                  uint64_t *NAPA_RESTRICT b1) {
    const int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8_t *t = thr + 64 * w, *p0 = r0 + 64 * w, *p1 = r1 + 64 * w;
        const __m256i t0 = _mm256_loadu_si256((const __m256i *)t), t1 = _mm256_loadu_si256((const __m256i *)(t + 32));
        const __m256i any = _mm256_or_si256(t0, t1);
        if (_mm256_testz_si256(any, any)) {
            b0[w] = 0;
            b1[w] = 0;
            continue;
        }
        const __m256i a0 = _mm256_loadu_si256((const __m256i *)p0), a1 = _mm256_loadu_si256((const __m256i *)(p0 + 32));
        const __m256i c0 = _mm256_loadu_si256((const __m256i *)p1), c1 = _mm256_loadu_si256((const __m256i *)(p1 + 32));
        const uint32_t g0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a0, t0), a0));
        const uint32_t g1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a1, t1), a1));
        const uint32_t g2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(c0, t0), c0));
        const uint32_t g3 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(c1, t1), c1));
        b0[w] = ~((uint64_t)g1 << 32 | g0);
        b1[w] = ~((uint64_t)g3 << 32 | g2);
    }
    NAPA_AVX2_LEAVE();
}
#endif

#if defined(NAPA_NEON64_LE)
static NAPA_FORCE_INLINE int neon_is_zero_u8(uint8x16_t v) {
    return vget_lane_u64(vreinterpret_u64_u8(vorr_u8(vget_low_u8(v), vget_high_u8(v))), 0) == 0;
}

static NAPA_FORCE_INLINE uint8x16_t dark_word_q_neon(const uint8_t *r, uint8x16_t t0, uint8x16_t t1, uint8x16_t t2,
                                                     uint8x16_t t3, uint8x16_t wv) {
    uint8x16_t a = vandq_u8(vcltq_u8(vld1q_u8(r), t0), wv);
    uint8x16_t b = vandq_u8(vcltq_u8(vld1q_u8(r + 16), t1), wv);
    uint8x16_t c = vandq_u8(vcltq_u8(vld1q_u8(r + 32), t2), wv);
    uint8x16_t d = vandq_u8(vcltq_u8(vld1q_u8(r + 48), t3), wv);
    return vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
}

static NAPA_FORCE_INLINE uint64_t dark_word_neon(const uint8_t *r, uint8x16_t t0, uint8x16_t t1, uint8x16_t t2,
                                                 uint8x16_t t3) {
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t q = dark_word_q_neon(r, t0, t1, t2, t3, vld1q_u8(weights));
    return vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(vpaddq_u8(q, q))), 0);
}
#endif

static void dark_bits(const uint8_t *row, const uint8_t *thr, int lw, uint64_t *bits, int avx2) {
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2) {
        dark_bits_avx2(row, thr, lw, bits);
        return;
    }
#endif
    int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8_t *r = row + 64 * w, *t = thr + 64 * w;
        uint64_t word = 0;
#ifdef NAPA_SSE2
        for (int k = 0; k < 4; k++) {
            __m128i a = _mm_loadu_si128((const __m128i *)(r + 16 * k));
            __m128i b = _mm_loadu_si128((const __m128i *)(t + 16 * k));
            __m128i ge = _mm_cmpeq_epi8(_mm_max_epu8(a, b), a);
            word |= (uint64_t)_mm_movemask_epi8(ge) << (16 * k);
        }
        word = ~word;
#elif defined(NAPA_NEON64_LE)
        const uint8x16_t t0 = vld1q_u8(t), t1 = vld1q_u8(t + 16), t2 = vld1q_u8(t + 32), t3 = vld1q_u8(t + 48);
        if (neon_is_zero_u8(vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)))) {
            bits[w] = 0;
            continue;
        }
        word = dark_word_neon(r, t0, t1, t2, t3);
#elif defined(NAPA_NEON)
        static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t wv = vld1q_u8(weights);
        for (int k = 0; k < 4; k++) {
            uint8x16_t lt = vandq_u8(vcltq_u8(vld1q_u8(r + 16 * k), vld1q_u8(t + 16 * k)), wv);
            uint8x8_t sum = vpadd_u8(vget_low_u8(lt), vget_high_u8(lt));
            sum = vpadd_u8(sum, sum);
            sum = vpadd_u8(sum, sum);
            word |= (uint64_t)(vget_lane_u8(sum, 0) | (vget_lane_u8(sum, 1) << 8)) << (16 * k);
        }
#else
        for (int k = 0; k < 64; k++) word |= (uint64_t)(r[k] < t[k]) << k;
#endif
        bits[w] = word;
    }
}

#if defined(NAPA_NEON64_LE)
static void dark_bits_pair(const uint8_t *r0, const uint8_t *r1, const uint8_t *thr, int lw, uint64_t *b0, uint64_t *b1) {
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t wv = vld1q_u8(weights);
    const int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8_t *t = thr + 64 * w;
        const uint8x16_t t0 = vld1q_u8(t), t1 = vld1q_u8(t + 16), t2 = vld1q_u8(t + 32), t3 = vld1q_u8(t + 48);
        if (neon_is_zero_u8(vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)))) {
            b0[w] = b1[w] = 0;
            continue;
        }
        const uint8x16_t q0 = dark_word_q_neon(r0 + 64 * w, t0, t1, t2, t3, wv);
        const uint8x16_t q1 = dark_word_q_neon(r1 + 64 * w, t0, t1, t2, t3, wv);
        const uint64x2_t w01 = vreinterpretq_u64_u8(vpaddq_u8(q0, q1));
        b0[w] = vgetq_lane_u64(w01, 0);
        b1[w] = vgetq_lane_u64(w01, 1);
    }
}

static void dark_bits_pair_tiles(const uint8_t *r0, const uint8_t *r1, const uint8_t *tt, int lw, uint64_t *b0,
                                 uint64_t *b1) {
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t wv = vld1q_u8(weights);
    const int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8x16_t v = vld1q_u8(tt + 16 * w);
        if (neon_is_zero_u8(v)) {
            b0[w] = b1[w] = 0;
            continue;
        }
        const uint8x16_t lo = vzip1q_u8(v, v), hi = vzip2q_u8(v, v);
        const uint8x16_t t0 = vzip1q_u8(lo, lo), t1 = vzip2q_u8(lo, lo);
        const uint8x16_t t2 = vzip1q_u8(hi, hi), t3 = vzip2q_u8(hi, hi);
        const uint8x16_t q0 = dark_word_q_neon(r0 + 64 * w, t0, t1, t2, t3, wv);
        const uint8x16_t q1 = dark_word_q_neon(r1 + 64 * w, t0, t1, t2, t3, wv);
        const uint64x2_t w01 = vreinterpretq_u64_u8(vpaddq_u8(q0, q1));
        b0[w] = vgetq_lane_u64(w01, 0);
        b1[w] = vgetq_lane_u64(w01, 1);
    }
}
#elif defined(NAPA_SSE2)
static void dark_bits_pair_x86(const uint8_t *r0, const uint8_t *r1, const uint8_t *thr, int lw, uint64_t *b0,
                               uint64_t *b1, int avx2) {
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2) {
        dark_bits_pair_avx2(r0, r1, thr, lw, b0, b1);
        return;
    }
#endif
    const int words = (lw + 63) / 64;
    const __m128i zero = _mm_setzero_si128();
    for (int w = 0; w < words; w++) {
        const uint8_t *t = thr + 64 * w;
        const __m128i t0 = _mm_loadu_si128((const __m128i *)t), t1 = _mm_loadu_si128((const __m128i *)(t + 16));
        const __m128i t2 = _mm_loadu_si128((const __m128i *)(t + 32)), t3 = _mm_loadu_si128((const __m128i *)(t + 48));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(_mm_or_si128(t0, t1), _mm_or_si128(t2, t3)), zero)) == 0xffff) {
            b0[w] = b1[w] = 0;
            continue;
        }
        const __m128i tv[4] = {t0, t1, t2, t3};
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w;
        uint64_t w0 = 0, w1 = 0;
        for (int k = 0; k < 4; k++) {
            const __m128i a0 = _mm_loadu_si128((const __m128i *)(p0 + 16 * k));
            const __m128i a1 = _mm_loadu_si128((const __m128i *)(p1 + 16 * k));
            w0 |= (uint64_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(a0, tv[k]), a0)) << (16 * k);
            w1 |= (uint64_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(a1, tv[k]), a1)) << (16 * k);
        }
        b0[w] = ~w0;
        b1[w] = ~w1;
    }
}
#endif

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_NOINLINE void dark_bits_half_pair_avx2(const uint8_t *NAPA_RESTRICT r0,
                                                                     const uint8_t *NAPA_RESTRICT r1,
                                                                     const uint8_t *NAPA_RESTRICT hthr, int lw,
                                                                     uint64_t *NAPA_RESTRICT b0,
                                                                     uint64_t *NAPA_RESTRICT b1) {
    const int words = (lw + 63) / 64, full = lw / 64;
    const uint64_t tail_mask = (lw & 63) ? (((uint64_t)1 << (lw & 63)) - 1) : ~(uint64_t)0;
    const __m256i twice = _mm256_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,
                                           8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        const __m256i h = _mm256_loadu_si256((const __m256i *)ht);
        if (_mm256_testz_si256(h, h)) {
            b0[w] = 0;
            b1[w] = 0;
            continue;
        }
        const __m256i t0 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(h, 0x50), twice);
        const __m256i t1 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(h, 0xfa), twice);
        const __m256i x0 = _mm256_loadu_si256((const __m256i *)p0), x1 = _mm256_loadu_si256((const __m256i *)(p0 + 32));
        const __m256i y0 = _mm256_loadu_si256((const __m256i *)p1), y1 = _mm256_loadu_si256((const __m256i *)(p1 + 32));
        const uint32_t g0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(x0, t0), x0));
        const uint32_t g1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(x1, t1), x1));
        const uint32_t g2 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(y0, t0), y0));
        const uint32_t g3 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(y1, t1), y1));
        uint64_t w0 = ~((uint64_t)g1 << 32 | g0), w1 = ~((uint64_t)g3 << 32 | g2);
        if (w == full) w0 &= tail_mask, w1 &= tail_mask;
        b0[w] = w0;
        b1[w] = w1;
    }
    NAPA_AVX2_LEAVE();
}
#endif

/* Requires r0/r1 readable to 64-byte multiple and hthr zero-padded 32 bytes past (lw + 1) / 2. */
static void dark_bits_half_pair(const uint8_t *NAPA_RESTRICT r0, const uint8_t *NAPA_RESTRICT r1,
                                const uint8_t *NAPA_RESTRICT hthr, int lw,
                                uint64_t *NAPA_RESTRICT b0, uint64_t *NAPA_RESTRICT b1, int avx2) {
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2) {
        dark_bits_half_pair_avx2(r0, r1, hthr, lw, b0, b1);
        return;
    }
#endif
    const int words = (lw + 63) / 64, full = lw / 64;
#if defined(NAPA_NEON64_LE) || defined(NAPA_SSE2)
    const uint64_t tail_mask = (lw & 63) ? (((uint64_t)1 << (lw & 63)) - 1) : ~(uint64_t)0;
#endif
#ifdef NAPA_NEON64_LE
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t wv = vld1q_u8(weights);
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        uint8x16_t h0 = vld1q_u8(ht), h1 = vld1q_u8(ht + 16);
        if (neon_is_zero_u8(vorrq_u8(h0, h1))) {
            b0[w] = b1[w] = 0;
            continue;
        }
        uint8x16_t t0 = vzip1q_u8(h0, h0), t1 = vzip2q_u8(h0, h0);
        uint8x16_t t2 = vzip1q_u8(h1, h1), t3 = vzip2q_u8(h1, h1);
        uint8x16_t q0 = dark_word_q_neon(p0, t0, t1, t2, t3, wv);
        uint8x16_t q1 = dark_word_q_neon(p1, t0, t1, t2, t3, wv);
        uint64x2_t w01 = vreinterpretq_u64_u8(vpaddq_u8(q0, q1));
        uint64_t w0 = vgetq_lane_u64(w01, 0), w1 = vgetq_lane_u64(w01, 1);
        if (w == full) w0 &= tail_mask, w1 &= tail_mask;
        b0[w] = w0;
        b1[w] = w1;
    }
#elif defined(NAPA_SSE2)
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        __m128i h0 = _mm_loadu_si128((const __m128i *)ht);
        __m128i h1 = _mm_loadu_si128((const __m128i *)(ht + 16));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(h0, h1), _mm_setzero_si128())) == 0xffff) {
            b0[w] = b1[w] = 0;
            continue;
        }
        __m128i t[4] = {_mm_unpacklo_epi8(h0, h0), _mm_unpackhi_epi8(h0, h0),
                        _mm_unpacklo_epi8(h1, h1), _mm_unpackhi_epi8(h1, h1)};
        uint64_t w0 = 0, w1 = 0;
        for (int k = 0; k < 4; k++) {
            __m128i x0 = _mm_loadu_si128((const __m128i *)(p0 + 16 * k));
            __m128i x1 = _mm_loadu_si128((const __m128i *)(p1 + 16 * k));
            __m128i g0 = _mm_cmpeq_epi8(_mm_max_epu8(x0, t[k]), x0);
            __m128i g1 = _mm_cmpeq_epi8(_mm_max_epu8(x1, t[k]), x1);
            w0 |= (uint64_t)_mm_movemask_epi8(g0) << (16 * k);
            w1 |= (uint64_t)_mm_movemask_epi8(g1) << (16 * k);
        }
        w0 = ~w0, w1 = ~w1;
        if (w == full) w0 &= tail_mask, w1 &= tail_mask;
        b0[w] = w0;
        b1[w] = w1;
    }
#else
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        uint64_t w0 = 0, w1 = 0;
        const int lim = w == full ? (lw & 63) : 64;
        for (int k = 0; k < lim; k++) {
            const uint8_t tv = ht[k >> 1];
            w0 |= (uint64_t)(p0[k] < tv) << k;
            w1 |= (uint64_t)(p1[k] < tv) << k;
        }
        b0[w] = w0;
        b1[w] = w1;
    }
#endif
}

static int extract_runs(const uint64_t *bits, int lw, int y, napa_run *R, int n) {
    int open = 0, x0 = 0;
    for (int w = 0; w * 64 < lw; w++) {
        uint64_t edges = bits[w] ^ ((bits[w] << 1) | (uint64_t)open);
        while (edges) {
            int b = napa_ctz64(edges);
            edges &= edges - 1;
            if (!open) {
                x0 = 64 * w + b, open = 1;
            } else {
                R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(64 * w + b - 1), R[n].y = (uint16_t)y;
                n++, open = 0;
            }
        }
    }
    if (open) {
        R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(lw - 1), R[n].y = (uint16_t)y;
        n++;
    }
    return n;
}

static void expand4(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#ifdef NAPA_SSE2
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i lo = _mm_unpacklo_epi8(v, v), hi = _mm_unpackhi_epi8(v, v);
        _mm_storeu_si128((__m128i *)(dst + 4 * i), _mm_unpacklo_epi16(lo, lo));
        _mm_storeu_si128((__m128i *)(dst + 4 * i + 16), _mm_unpackhi_epi16(lo, lo));
        _mm_storeu_si128((__m128i *)(dst + 4 * i + 32), _mm_unpacklo_epi16(hi, hi));
        _mm_storeu_si128((__m128i *)(dst + 4 * i + 48), _mm_unpackhi_epi16(hi, hi));
    }
#elif defined(NAPA_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(src + i);
        uint8x16x2_t a = vzipq_u8(v, v);
        uint8x16x2_t b = vzipq_u8(a.val[0], a.val[0]), c = vzipq_u8(a.val[1], a.val[1]);
        vst1q_u8(dst + 4 * i, b.val[0]);
        vst1q_u8(dst + 4 * i + 16, b.val[1]);
        vst1q_u8(dst + 4 * i + 32, c.val[0]);
        vst1q_u8(dst + 4 * i + 48, c.val[1]);
    }
#endif
    for (; i < n; i++) memset(dst + 4 * i, src[i], 4);
}

static void expand2(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#ifdef NAPA_SSE2
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + i));
        _mm_storeu_si128((__m128i *)(dst + 2 * i), _mm_unpacklo_epi8(v, v));
        _mm_storeu_si128((__m128i *)(dst + 2 * i + 16), _mm_unpackhi_epi8(v, v));
    }
#elif defined(NAPA_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(src + i);
        uint8x16x2_t a = vzipq_u8(v, v);
        vst1q_u8(dst + 2 * i, a.val[0]);
        vst1q_u8(dst + 2 * i + 16, a.val[1]);
    }
#endif
    for (; i < n; i++) dst[2 * i] = dst[2 * i + 1] = src[i];
}

#ifdef NAPA_SSE2
static NAPA_FORCE_INLINE void sse2_pair_extrema(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d,
                                                int i, __m128i *lo, __m128i *hi) {
    const __m128i low = _mm_set1_epi16(0x00ff);
    __m128i mn0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(a + i)), _mm_loadu_si128((const __m128i *)(b + i)));
    __m128i mn1 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(a + i + 16)), _mm_loadu_si128((const __m128i *)(b + i + 16)));
    __m128i mx0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(c + i)), _mm_loadu_si128((const __m128i *)(d + i)));
    __m128i mx1 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(c + i + 16)), _mm_loadu_si128((const __m128i *)(d + i + 16)));
    mn0 = _mm_min_epu8(mn0, _mm_srli_epi16(mn0, 8));
    mn1 = _mm_min_epu8(mn1, _mm_srli_epi16(mn1, 8));
    mx0 = _mm_and_si128(_mm_max_epu8(mx0, _mm_srli_epi16(mx0, 8)), low);
    mx1 = _mm_and_si128(_mm_max_epu8(mx1, _mm_srli_epi16(mx1, 8)), low);
    *lo = _mm_packus_epi16(mn0, mn1), *hi = _mm_packus_epi16(mx0, mx1);
}
#endif

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_FORCE_INLINE void avx2_pair_extrema(const uint8_t *a, const uint8_t *b,
                                                                                const uint8_t *c, const uint8_t *d,
                                                                                int i, __m256i *lo, __m256i *hi) {
    const __m256i low = _mm256_set1_epi16(0x00ff);
    __m256i mn0 = _mm256_min_epu8(_mm256_loadu_si256((const __m256i *)(a + i)), _mm256_loadu_si256((const __m256i *)(b + i)));
    __m256i mn1 = _mm256_min_epu8(_mm256_loadu_si256((const __m256i *)(a + i + 32)), _mm256_loadu_si256((const __m256i *)(b + i + 32)));
    __m256i mx0 = _mm256_max_epu8(_mm256_loadu_si256((const __m256i *)(c + i)), _mm256_loadu_si256((const __m256i *)(d + i)));
    __m256i mx1 = _mm256_max_epu8(_mm256_loadu_si256((const __m256i *)(c + i + 32)), _mm256_loadu_si256((const __m256i *)(d + i + 32)));
    mn0 = _mm256_min_epu8(mn0, _mm256_srli_epi16(mn0, 8));
    mn1 = _mm256_min_epu8(mn1, _mm256_srli_epi16(mn1, 8));
    mx0 = _mm256_and_si256(_mm256_max_epu8(mx0, _mm256_srli_epi16(mx0, 8)), low);
    mx1 = _mm256_and_si256(_mm256_max_epu8(mx1, _mm256_srli_epi16(mx1, 8)), low);
    *lo = _mm256_permute4x64_epi64(_mm256_packus_epi16(mn0, mn1), 0xd8);
    *hi = _mm256_permute4x64_epi64(_mm256_packus_epi16(mx0, mx1), 0xd8);
}

NAPA_TARGET("avx2") static NAPA_NOINLINE int pair_extrema_avx2(const uint8_t *a, const uint8_t *b, const uint8_t *c,
                                                              const uint8_t *d, int n, uint8_t *NAPA_RESTRICT lo,
                                                              uint8_t *NAPA_RESTRICT hi) {
    const int remainder = n & 62;
    int i = 0;
    for (int next = remainder ? remainder : 64; i + 64 <= n; i = next, next += 64) {
        __m256i l, h;
        avx2_pair_extrema(a, b, c, d, i, &l, &h);
        _mm256_storeu_si256((__m256i *)(lo + i / 2), l);
        _mm256_storeu_si256((__m256i *)(hi + i / 2), h);
    }
    NAPA_AVX2_LEAVE();
    return i;
}

NAPA_TARGET("avx2") static NAPA_NOINLINE int tile_and_half_row_minmax_avx2(
    const uint8_t *a0, const uint8_t *a1, const uint8_t *a2, const uint8_t *a3, int lw,
    uint8_t *NAPA_RESTRICT hlo0, uint8_t *NAPA_RESTRICT hhi0, uint8_t *NAPA_RESTRICT hlo1,
    uint8_t *NAPA_RESTRICT hhi1, uint8_t *NAPA_RESTRICT tmin, uint8_t *NAPA_RESTRICT tmax) {
    const __m256i low = _mm256_set1_epi16(0x00ff);
    const int remainder = lw & 60;
    int i = 0;
    for (int next = remainder ? remainder : 64; i + 64 <= lw; i = next, next += 64) {
        __m256i lo0, hi0, lo1, hi1;
        avx2_pair_extrema(a0, a1, a0, a1, i, &lo0, &hi0);
        _mm256_storeu_si256((__m256i *)(hlo0 + i / 2), lo0);
        _mm256_storeu_si256((__m256i *)(hhi0 + i / 2), hi0);
        avx2_pair_extrema(a2, a3, a2, a3, i, &lo1, &hi1);
        _mm256_storeu_si256((__m256i *)(hlo1 + i / 2), lo1);
        _mm256_storeu_si256((__m256i *)(hhi1 + i / 2), hi1);
        __m256i lo01 = _mm256_min_epu8(lo0, lo1), hi01 = _mm256_max_epu8(hi0, hi1);
        lo01 = _mm256_min_epu8(lo01, _mm256_srli_epi16(lo01, 8));
        hi01 = _mm256_and_si256(_mm256_max_epu8(hi01, _mm256_srli_epi16(hi01, 8)), low);
        const __m256i t = _mm256_permute4x64_epi64(_mm256_packus_epi16(lo01, hi01), 0xd8);
        _mm_storeu_si128((__m128i *)(tmin + i / 4), _mm256_castsi256_si128(t));
        _mm_storeu_si128((__m128i *)(tmax + i / 4), _mm256_extracti128_si256(t, 1));
    }
    NAPA_AVX2_LEAVE();
    return i;
}
#endif

static NAPA_FORCE_INLINE void pair_extrema_tail(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d,
                                                int n, int t, uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi) {
#if !defined(NAPA_SSE2) && !defined(NAPA_NEON64)
    for (; t < n / 2; t++) {
        const int k = 2 * t;
        lo[t] = min_u8(min_u8(a[k], b[k]), min_u8(a[k + 1], b[k + 1]));
        hi[t] = max_u8(max_u8(c[k], d[k]), max_u8(c[k + 1], d[k + 1]));
    }
#endif
    for (; 2 * t < n; t++) {
        const int k = 2 * t, k1 = k + 1 < n ? k + 1 : k;
        lo[t] = min_u8(min_u8(a[k], b[k]), min_u8(a[k1], b[k1]));
        hi[t] = max_u8(max_u8(c[k], d[k]), max_u8(c[k1], d[k1]));
    }
}

static void pair_extrema(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, int n,
                         uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi, int avx2) {
    int i = 0;
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2 && n >= 64) i = pair_extrema_avx2(a, b, c, d, n, lo, hi);
#endif
#ifdef NAPA_SSE2
    const int remainder = n & 30;
    for (int next = remainder ? remainder : 32; i + 32 <= n; i = next, next += 32) {
        __m128i l, h;
        sse2_pair_extrema(a, b, c, d, i, &l, &h);
        _mm_storeu_si128((__m128i *)(lo + i / 2), l);
        _mm_storeu_si128((__m128i *)(hi + i / 2), h);
    }
#elif defined(NAPA_NEON64)
    for (; i + 32 <= n; i += 32) {
        vst1q_u8(lo + i / 2, vpminq_u8(vminq_u8(vld1q_u8(a + i), vld1q_u8(b + i)), vminq_u8(vld1q_u8(a + i + 16), vld1q_u8(b + i + 16))));
        vst1q_u8(hi + i / 2, vpmaxq_u8(vmaxq_u8(vld1q_u8(c + i), vld1q_u8(d + i)), vmaxq_u8(vld1q_u8(c + i + 16), vld1q_u8(d + i + 16))));
    }
#endif
    pair_extrema_tail(a, b, c, d, n, i / 2, lo, hi);
}

static void tile_and_half_row_minmax(const uint8_t *L, int lw, int lh, int ty,
                                     uint8_t *NAPA_RESTRICT hlo0, uint8_t *NAPA_RESTRICT hhi0,
                                     uint8_t *NAPA_RESTRICT hlo1, uint8_t *NAPA_RESTRICT hhi1,
                                     uint8_t *NAPA_RESTRICT tmin, uint8_t *NAPA_RESTRICT tmax, int avx2) {
    const int y0 = ty * TILE;
    const uint8_t *a0 = L + (size_t)y0 * lw;
    const uint8_t *a1 = a0 + lw;
    const uint8_t *a2 = a1 + lw;
    const uint8_t *a3 = y0 + 3 < lh ? a2 + lw : a2;
    const int hw2 = (lw + 1) / 2;
    int i = 0;
    (void)avx2;
#ifdef NAPA_NEON64
    for (; i + 32 <= lw; i += 32) {
        uint8x16_t r0a = vld1q_u8(a0 + i), r0b = vld1q_u8(a0 + i + 16);
        uint8x16_t r1a = vld1q_u8(a1 + i), r1b = vld1q_u8(a1 + i + 16);
        uint8x16_t lo0 = vpminq_u8(vminq_u8(r0a, r1a), vminq_u8(r0b, r1b));
        uint8x16_t hi0 = vpmaxq_u8(vmaxq_u8(r0a, r1a), vmaxq_u8(r0b, r1b));
        vst1q_u8(hlo0 + i / 2, lo0);
        vst1q_u8(hhi0 + i / 2, hi0);
        uint8x16_t r2a = vld1q_u8(a2 + i), r2b = vld1q_u8(a2 + i + 16);
        uint8x16_t r3a = vld1q_u8(a3 + i), r3b = vld1q_u8(a3 + i + 16);
        uint8x16_t lo1 = vpminq_u8(vminq_u8(r2a, r3a), vminq_u8(r2b, r3b));
        uint8x16_t hi1 = vpmaxq_u8(vmaxq_u8(r2a, r3a), vmaxq_u8(r2b, r3b));
        vst1q_u8(hlo1 + i / 2, lo1);
        vst1q_u8(hhi1 + i / 2, hi1);
        uint8x16_t lo01 = vminq_u8(lo0, lo1), hi01 = vmaxq_u8(hi0, hi1);
        vst1_u8(tmin + i / 4, vpmin_u8(vget_low_u8(lo01), vget_high_u8(lo01)));
        vst1_u8(tmax + i / 4, vpmax_u8(vget_low_u8(hi01), vget_high_u8(hi01)));
    }
    if (lw >= 32 && (lw & ~3) > i) {
        const int j = (lw & ~3) - 32;
        uint8x16_t r0a = vld1q_u8(a0 + j), r0b = vld1q_u8(a0 + j + 16);
        uint8x16_t r1a = vld1q_u8(a1 + j), r1b = vld1q_u8(a1 + j + 16);
        uint8x16_t lo0 = vpminq_u8(vminq_u8(r0a, r1a), vminq_u8(r0b, r1b));
        uint8x16_t hi0 = vpmaxq_u8(vmaxq_u8(r0a, r1a), vmaxq_u8(r0b, r1b));
        vst1q_u8(hlo0 + j / 2, lo0);
        vst1q_u8(hhi0 + j / 2, hi0);
        uint8x16_t r2a = vld1q_u8(a2 + j), r2b = vld1q_u8(a2 + j + 16);
        uint8x16_t r3a = vld1q_u8(a3 + j), r3b = vld1q_u8(a3 + j + 16);
        uint8x16_t lo1 = vpminq_u8(vminq_u8(r2a, r3a), vminq_u8(r2b, r3b));
        uint8x16_t hi1 = vpmaxq_u8(vmaxq_u8(r2a, r3a), vmaxq_u8(r2b, r3b));
        vst1q_u8(hlo1 + j / 2, lo1);
        vst1q_u8(hhi1 + j / 2, hi1);
        uint8x16_t lo01 = vminq_u8(lo0, lo1), hi01 = vmaxq_u8(hi0, hi1);
        vst1_u8(tmin + j / 4, vpmin_u8(vget_low_u8(lo01), vget_high_u8(lo01)));
        vst1_u8(tmax + j / 4, vpmax_u8(vget_low_u8(hi01), vget_high_u8(hi01)));
        i = lw & ~3;
    }
#elif defined(NAPA_SSE2)
#ifdef NAPA_AVX2_DISPATCH
    if (avx2 && lw >= 64) i = tile_and_half_row_minmax_avx2(a0, a1, a2, a3, lw, hlo0, hhi0, hlo1, hhi1, tmin, tmax);
#endif
    const __m128i low = _mm_set1_epi16(0x00ff);
    const int remainder = lw & 28;
    for (int next = remainder ? remainder : 32; i + 32 <= lw; i = next, next += 32) {
        __m128i lo0, hi0, lo1, hi1;
        sse2_pair_extrema(a0, a1, a0, a1, i, &lo0, &hi0);
        _mm_storeu_si128((__m128i *)(hlo0 + i / 2), lo0);
        _mm_storeu_si128((__m128i *)(hhi0 + i / 2), hi0);
        sse2_pair_extrema(a2, a3, a2, a3, i, &lo1, &hi1);
        _mm_storeu_si128((__m128i *)(hlo1 + i / 2), lo1);
        _mm_storeu_si128((__m128i *)(hhi1 + i / 2), hi1);
        __m128i lo01 = _mm_min_epu8(lo0, lo1), hi01 = _mm_max_epu8(hi0, hi1);
        lo01 = _mm_min_epu8(lo01, _mm_srli_epi16(lo01, 8));
        hi01 = _mm_and_si128(_mm_max_epu8(hi01, _mm_srli_epi16(hi01, 8)), low);
        _mm_storel_epi64((__m128i *)(tmin + i / 4), _mm_packus_epi16(lo01, lo01));
        _mm_storel_epi64((__m128i *)(tmax + i / 4), _mm_packus_epi16(hi01, hi01));
    }
#endif
    pair_extrema_tail(a0, a1, a0, a1, lw, i / 2, hlo0, hhi0);
    pair_extrema_tail(a2, a3, a2, a3, lw, i / 2, hlo1, hhi1);
    pair_extrema_tail(hlo0, hlo1, hhi0, hhi1, hw2, i / 4, tmin, tmax);
}

static void half_row_minmax(const uint8_t *L, int lw, int lh, int r,
                            uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi, int avx2) {
    const uint8_t *a = L + (size_t)(2 * r) * lw, *b = 2 * r + 1 < lh ? a + lw : a;
    int i = 0;
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2 && lw >= 64) i = pair_extrema_avx2(a, b, a, b, lw, lo, hi);
#endif
#ifdef NAPA_SSE2
    const int remainder = lw & 30;
    for (int next = remainder ? remainder : 32; i + 32 <= lw; i = next, next += 32) {
        __m128i l, h;
        sse2_pair_extrema(a, b, a, b, i, &l, &h);
        _mm_storeu_si128((__m128i *)(lo + i / 2), l);
        _mm_storeu_si128((__m128i *)(hi + i / 2), h);
    }
#elif defined(NAPA_NEON64)
    for (; i + 32 <= lw; i += 32) {
        uint8x16_t a0 = vld1q_u8(a + i), b0 = vld1q_u8(b + i);
        uint8x16_t a1 = vld1q_u8(a + i + 16), b1 = vld1q_u8(b + i + 16);
        vst1q_u8(lo + i / 2, vpminq_u8(vminq_u8(a0, b0), vminq_u8(a1, b1)));
        vst1q_u8(hi + i / 2, vpmaxq_u8(vmaxq_u8(a0, b0), vmaxq_u8(a1, b1)));
    }
#endif
    pair_extrema_tail(a, b, a, b, lw, i / 2, lo, hi);
}
