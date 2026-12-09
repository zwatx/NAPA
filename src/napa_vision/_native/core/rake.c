/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * rake sampling: level rows, box filtering, dark-sample bits, runs and tile extrema. */

/* ---------------------------------------------------------------- rake */

#ifdef _MSC_VER
#define NAPA_RESTRICT __restrict
#else
#define NAPA_RESTRICT restrict
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NAPA_FORCE_INLINE inline __attribute__((always_inline))
#define NAPA_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define NAPA_FORCE_INLINE __forceinline
#define NAPA_NOINLINE __declspec(noinline)
#else
#define NAPA_FORCE_INLINE inline
#define NAPA_NOINLINE
#endif

/* The lesser and greater of two samples. */
static NAPA_FORCE_INLINE uint8_t min_u8(uint8_t a, uint8_t b) { return a < b ? a : b; }
static NAPA_FORCE_INLINE uint8_t max_u8(uint8_t a, uint8_t b) { return a > b ? a : b; }
/* The least or greatest of rows u, m and d at column x. */
static NAPA_FORCE_INLINE uint8_t min3_at(const uint8_t *u, const uint8_t *m, const uint8_t *d, int x) {
    return min_u8(min_u8(m[x], u[x]), d[x]);
}
static NAPA_FORCE_INLINE uint8_t max3_at(const uint8_t *u, const uint8_t *m, const uint8_t *d, int x) {
    return max_u8(max_u8(m[x], u[x]), d[x]);
}

/* dst[x] = src[2x] for x < n. Coarser levels are every second sample of the level before. Not restrict:
 * building a level in place passes dst == src for the first row, which a forward pass reads before writing. */
static void gather2(uint8_t *dst, const uint8_t *src, int n) {
    int x = 0;
#ifdef NAPA_SSE2
    const __m128i even = _mm_set1_epi16(0x00ff);
    for (; x + 16 <= n; x += 16) {
        __m128i a = _mm_and_si128(_mm_loadu_si128((const __m128i *)(src + 2 * x)), even);
        __m128i b = _mm_and_si128(_mm_loadu_si128((const __m128i *)(src + 2 * x + 16)), even);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packus_epi16(a, b));
    }
#elif defined(NAPA_NEON)
    for (; x + 16 <= n; x += 16) vst1q_u8(dst + x, vld2q_u8(src + 2 * x).val[0]);
#endif
    for (; x < n; x++) dst[x] = src[2 * x];
}

#if defined(NAPA_LINUX_AARCH64) && defined(NAPA_NEON64)
/* gather2 while streaming-prefetching a source row two steps ahead, one cache line per 32 output bytes. */
static void gather2_pf(uint8_t *NAPA_RESTRICT dst, const uint8_t *NAPA_RESTRICT src,
                       const uint8_t *ahead, int n) {
    int x = 0;
    for (; x + 32 <= n; x += 32) {
        __builtin_prefetch(ahead + 2 * x, 0, 0);
        const uint8_t *p = src + 2 * x;
        uint8x16_t a0 = vld1q_u8(p), a1 = vld1q_u8(p + 16);
        uint8x16_t b0 = vld1q_u8(p + 32), b1 = vld1q_u8(p + 48);
        vst1q_u8(dst + x, vuzp1q_u8(a0, a1));
        vst1q_u8(dst + x + 16, vuzp1q_u8(b0, b1));
    }
    for (; x + 16 <= n; x += 16) vst1q_u8(dst + x, vld2q_u8(src + 2 * x).val[0]);
    for (; x < n; x++) dst[x] = src[2 * x];
}
#endif

#ifdef NAPA_SSSE3_DISPATCH
__attribute__((target("ssse3"))) static int gather3_ssse3(uint8_t *dst, const uint8_t *src, int n) {
    /* Bytes 0, 3, ..., 45 of three 16-byte loads, each shuffled into its slice of the output. */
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

/* dst[x] = src[s * x] for x < n, the rake along one image row. src must be readable to
 * src[s * (n - 1)] only, so vector paths stop a full vector before the end. */
static void gather_row(uint8_t *dst, const uint8_t *src, int n, int s, int ssse3) {
    int x = 0;
    if (s == 1) {
        memcpy(dst, src, (size_t)n);
        return;
    }
    if (s == 2) {
        x = n > 1 ? n - 1 : 0; /* the SIMD loads read src[2x + 1] */
        gather2(dst, src, x);
    } else if (s == 3) {
#ifdef NAPA_SSSE3_DISPATCH
        if (ssse3 && n > 1) x = gather3_ssse3(dst, src, n - 1); /* the loads read up to src[3x + 47] */
#elif defined(NAPA_NEON)
        for (; x + 16 <= n - 1; x += 16) vst1q_u8(dst + x, vld3q_u8(src + 3 * x).val[0]);
#endif
    }
    (void)ssse3;
    for (; x < n; x++) dst[x] = src[(size_t)x * s];
}

/* Full-width source rows, including the last row, have exactly width valid bytes.
 * When the last stride-two sample has a following byte, use the full vectors. */
static inline void gather_image_row(uint8_t *dst, const uint8_t *src, int n, int s, int width, int ssse3) {
#if defined(NAPA_NEON64) || defined(NAPA_SSE2)
    if (s == 2 && n <= width / 2) {
        gather2(dst, src, n);
        return;
    }
#else
    (void)width;
#endif
    gather_row(dst, src, n, s, ssse3);
}

/* The sums of `count` adjacent blocks of `kernel` bytes (2, 4, 8 or 16), reading each byte once. */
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
        /* Each step halves the count from two bytes per sum: 16 x 2 bytes make 8 sums of 4, then 4 of 8, then 2 of 16. */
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

#if defined(NAPA_LINUX_AARCH64) && defined(NAPA_NEON)
/* Each two-by-two average is independent, so the rows need no shared scratch. */
static void box_rake2_rows(uint8_t *level, int lw, const uint8_t *img, int w, int h, int stride, int begin, int end) {
    const int whole = w / 2;
    for (int y = begin; y < end; y++) {
        const int yy = 2 * y;
        const uint8_t *a = img + (size_t)yy * stride;
        const uint8_t *b = yy + 1 < h ? a + stride : a;
        uint8_t *out = level + (size_t)y * lw;
        int x = 0;
        for (; x + 16 <= whole; x += 16) {
            const uint8_t *pa = a + x * 2, *pb = b + x * 2;
            const uint16x8_t lo = vpadalq_u8(vpaddlq_u8(vld1q_u8(pa)), vld1q_u8(pb));
            const uint16x8_t hi = vpadalq_u8(vpaddlq_u8(vld1q_u8(pa + 16)), vld1q_u8(pb + 16));
            vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
        }
        for (; x < whole; x++)
            out[x] = (uint8_t)((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) / 4);
        if (x < lw) out[x] = (uint8_t)((a[2 * x] + b[2 * x] + 1) / 2);
    }
}

enum { BOX_RAKE_ROWS = 64 };

typedef struct {
    uint8_t *level;
    const uint8_t *img;
    int lw, lh, w, h, stride;
} box_rake2_job;

static void box_rake2_part(void *arg, int k, int worker) {
    (void)worker;
    const box_rake2_job *job = (const box_rake2_job *)arg;
    const int begin = k * BOX_RAKE_ROWS;
    int end = begin + BOX_RAKE_ROWS;
    if (end > job->lh) end = job->lh;
    box_rake2_rows(job->level, job->lw, job->img, job->w, job->h, job->stride, begin, end);
}
#endif

/* The averaging rake: level[y][x] = mean of the kernel x kernel image block centred on (x * s, y * s), clipped
 * to the image. kernel is s, or 3 at stride 2 when the base stride is 1. Sensor noise drops by a factor of kernel. Needs
 * kernel <= 16 (16-bit sums) and two scratch rows of w samples: acc (column sums) and hs (horizontal box sums). */
static void box_rake(uint8_t *level, int lw, int lh, const uint8_t *img, int w, int h, int stride, int s, int kernel,
                     uint16_t *acc, uint16_t *hs) {
    int half = (kernel - 1) / 2;
    uint32_t count = (uint32_t)(kernel * kernel);
    /* ceil(2^32 / count): for n = sum + count/2 <= 65408, reciprocal error
     * is < n/2^32 < 1/count, so floor(n*m/2^32) equals floor(n/count). */
    uint64_t m = ((UINT64_C(1) << 32) + count - 1) / count;
    /* Blocks of a power-of-two width that tile the row are summed along the row first, which reads each pixel once. */
    int shift = 0;
    if (kernel == s && (s == 2 || s == 4 || s == 8 || s == 16)) shift = s == 2 ? 2 : s == 4 ? 4 : s == 8 ? 6 : 8;
    /* Whole blocks are whole_lo <= x < whole_hi; the rest are clipped by the image edge. */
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
        /* hs[c] = acc[c] + ... + acc[c + kernel - 1], for every block start c that fits in the row. */
        /* Built by doubling, so a kernel of k takes about log2(k) passes instead of k. */
        for (int c = 0; c < w; c++) hs[c] = acc[c];
        int span = 1;
        for (int bit = 3; bit >= 0; bit--) {
            if ((kernel >> (bit + 1)) == 0) continue; /* bits at or above the top one */
            int doubled = 2 * span;
            for (int c = 0; c + doubled <= w; c++) hs[c] = (uint16_t)(hs[c] + hs[c + span]);
            span = doubled;
            if ((kernel >> bit) & 1) {
                for (int c = 0; c + span < w; c++) hs[c] = (uint16_t)(hs[c] + acc[c + span]);
                span++;
            }
        }
        int x_lo = whole_lo, x_hi = whole_hi;
        if (r1 - r0 < kernel) x_lo = x_hi = 0; /* a clipped row band: every block is partial */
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

/* Bit x of bits[x / 64] is set where row[x] < thr[x], for x < lw; thr is zero (no sample is dark)
 * from lw up to the next multiple of 64, and both rows are readable that far. */
static void dark_bits(const uint8_t *row, const uint8_t *thr, int lw, uint64_t *bits) {
    int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8_t *r = row + 64 * w, *t = thr + 64 * w;
        uint64_t word = 0;
#ifdef NAPA_SSE2
        for (int k = 0; k < 4; k++) {
            __m128i a = _mm_loadu_si128((const __m128i *)(r + 16 * k));
            __m128i b = _mm_loadu_si128((const __m128i *)(t + 16 * k));
            __m128i ge = _mm_cmpeq_epi8(_mm_max_epu8(a, b), a); /* a >= b, unsigned */
            word |= (uint64_t)_mm_movemask_epi8(ge) << (16 * k);
        }
        word = ~word;
#elif defined(NAPA_NEON64_LE)
        /* Fold all four comparisons together: each final byte holds eight consecutive bits.
         * Disjoint weights keep every pairwise sum exact in an unsigned byte. The lane-to-word
         * cast is little-endian; other NEON targets use the path below. */
        static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t wv = vld1q_u8(weights);
        uint8x16_t t0 = vld1q_u8(t), t1 = vld1q_u8(t + 16), t2 = vld1q_u8(t + 32), t3 = vld1q_u8(t + 48);
        if (!vmaxvq_u8(vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)))) {
            bits[w] = 0;
            continue;
        }
        uint8x16_t a = vandq_u8(vcltq_u8(vld1q_u8(r), t0), wv);
        uint8x16_t b = vandq_u8(vcltq_u8(vld1q_u8(r + 16), t1), wv);
        uint8x16_t c = vandq_u8(vcltq_u8(vld1q_u8(r + 32), t2), wv);
        uint8x16_t d = vandq_u8(vcltq_u8(vld1q_u8(r + 48), t3), wv);
        uint8x16_t pairs = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
        uint8x16_t octets = vpaddq_u8(pairs, pairs);
        word = vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(octets)), 0);
#elif defined(NAPA_NEON)
        static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t wv = vld1q_u8(weights);
        for (int k = 0; k < 4; k++) {
            uint8x16_t lt = vandq_u8(vcltq_u8(vld1q_u8(r + 16 * k), vld1q_u8(t + 16 * k)), wv);
            uint8x8_t sum = vpadd_u8(vget_low_u8(lt), vget_high_u8(lt));
            sum = vpadd_u8(sum, sum);
            sum = vpadd_u8(sum, sum); /* lane 0: bits of samples 0-7, lane 1: samples 8-15 */
            word |= (uint64_t)(vget_lane_u8(sum, 0) | (vget_lane_u8(sum, 1) << 8)) << (16 * k);
        }
#else
        for (int k = 0; k < 64; k++) word |= (uint64_t)(r[k] < t[k]) << k;
#endif
        bits[w] = word;
    }
}

/* dark_bits for two adjacent level rows against one half-tile threshold row hthr (2 samples per hthr byte,
 * zero-padded by 32 bytes past (lw + 1) / 2), read once for both. */
static void dark_bits_half_pair(const uint8_t *NAPA_RESTRICT r0, const uint8_t *NAPA_RESTRICT r1,
                                const uint8_t *NAPA_RESTRICT hthr, int lw,
                                uint64_t *NAPA_RESTRICT b0, uint64_t *NAPA_RESTRICT b1) {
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
        if (!vmaxvq_u8(vorrq_u8(h0, h1))) {
            b0[w] = b1[w] = 0;
            continue;
        }
        uint8x16_t t0 = vzip1q_u8(h0, h0), t1 = vzip2q_u8(h0, h0);
        uint8x16_t t2 = vzip1q_u8(h1, h1), t3 = vzip2q_u8(h1, h1);
        uint8x16_t a0 = vandq_u8(vcltq_u8(vld1q_u8(p0), t0), wv);
        uint8x16_t a1 = vandq_u8(vcltq_u8(vld1q_u8(p0 + 16), t1), wv);
        uint8x16_t a2 = vandq_u8(vcltq_u8(vld1q_u8(p0 + 32), t2), wv);
        uint8x16_t a3 = vandq_u8(vcltq_u8(vld1q_u8(p0 + 48), t3), wv);
        uint8x16_t q0 = vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(a2, a3));
        uint64_t w0 = vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(vpaddq_u8(q0, q0))), 0);
        uint8x16_t c0 = vandq_u8(vcltq_u8(vld1q_u8(p1), t0), wv);
        uint8x16_t c1 = vandq_u8(vcltq_u8(vld1q_u8(p1 + 16), t1), wv);
        uint8x16_t c2 = vandq_u8(vcltq_u8(vld1q_u8(p1 + 32), t2), wv);
        uint8x16_t c3 = vandq_u8(vcltq_u8(vld1q_u8(p1 + 48), t3), wv);
        uint8x16_t q1 = vpaddq_u8(vpaddq_u8(c0, c1), vpaddq_u8(c2, c3));
        uint64_t w1 = vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(vpaddq_u8(q1, q1))), 0);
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

/* Append row y's runs of set bits as napa_runs. Run starts and ends are the set bits of
 * bits ^ (bits << 1), found with count-trailing-zeros, so the cost is per run, not per sample. */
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

/* dst[4i..4i+3] = src[i] for i < n: each tile's threshold for its four sample columns. */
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

/* dst[2i], dst[2i + 1] = src[i] for i < n: each half tile's value for its two sample columns. */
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
/* Columns i to i + 31's 16 pair extrema: the least of each column pair over rows a and b (*lo) and the greatest over
 * c and d (*hi). Each sample's min and max down the two rows, then across each 16-bit lane's two bytes, left in its
 * low byte. */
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

/* lo[t] = the least of a[2t], a[2t + 1], b[2t], b[2t + 1] and hi[t] = the greatest of the same four of c and d, from
 * the given t up to (n + 1) / 2; an odd n's last pair is its last column alone. With two half rows' minima and maxima
 * this gives the 4x4 tiles' extrema (exactly tile_row_minmax's). The SIMD kernels below finish their rows with it. */
static NAPA_FORCE_INLINE void pair_extrema_tail(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d,
                                                int n, int t, uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi) {
#if !defined(NAPA_SSE2) && !defined(NAPA_NEON64)
    /* Whole pairs without the edge clamp, which compilers vectorise; the loop below finishes an odd last column. */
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

/* pair_extrema_tail from t = 0. */
static void pair_extrema(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, int n,
                         uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi) {
    int i = 0;
#ifdef NAPA_SSE2
    /* Overlap the first two vectors when a row ends between full blocks.
     * Both stores agree on the overlap; the scalar tail handles partial tiles. */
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

/* One tile row's two half rows' 2x2 extrema (hlo0/hhi0 and hlo1/hhi1) and its 4x4 tile extrema (tmin/tmax) in one
 * pass over its four level rows. */
static void tile_and_half_row_minmax(const uint8_t *L, int lw, int lh, int ty,
                                     uint8_t *NAPA_RESTRICT hlo0, uint8_t *NAPA_RESTRICT hhi0,
                                     uint8_t *NAPA_RESTRICT hlo1, uint8_t *NAPA_RESTRICT hhi1,
                                     uint8_t *NAPA_RESTRICT tmin, uint8_t *NAPA_RESTRICT tmax) {
    const int y0 = ty * TILE;
    const uint8_t *a0 = L + (size_t)y0 * lw;
    const uint8_t *a1 = a0 + lw;
    const uint8_t *a2 = a1 + lw;
    const uint8_t *a3 = y0 + 3 < lh ? a2 + lw : a2;
    const int hw2 = (lw + 1) / 2;
    int i = 0;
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
    const __m128i low = _mm_set1_epi16(0x00ff);
    /* The first two blocks overlap as in pair_extrema's loop. */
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

/* Half row r of a level: the extrema of its 2x2 half tiles, over level rows 2r and 2r + 1 (an odd level's last row
 * alone). Loads each input row once for both min and max. */
static void half_row_minmax(const uint8_t *L, int lw, int lh, int r,
                            uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi) {
    const uint8_t *a = L + (size_t)(2 * r) * lw, *b = 2 * r + 1 < lh ? a + lw : a;
    int i = 0;
#ifdef NAPA_SSE2
    /* The first two blocks overlap as in pair_extrema's loop. */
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
