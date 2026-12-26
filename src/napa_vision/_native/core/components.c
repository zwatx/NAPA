/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
static const int16_t comp_dirs[16][2] = {{1, 0},  {2, 1},   {1, 1},   {1, 2},  {0, 1},  {-1, 2}, {-1, 1}, {-2, 1},
                                     {-1, 0}, {-2, -1}, {-1, -1}, {-1, -2}, {0, -1}, {1, -2}, {1, -1}, {2, -1}};

#ifdef NAPA_NEON64
static const int16_t comp_dirs_x[16] = {1, 2, 1, 1, 0, -1, -1, -2, -1, -2, -1, -1, 0, 1, 1, 2};
static const int16_t comp_dirs_y[16] = {0, 1, 1, 2, 1, 2, 1, 1, 0, -1, -1, -2, -1, -2, -1, -1};
static const uint16_t comp_dirs_pos[2][8] = {
    {0xffff, 0xffff, 0xffff, 0xffff, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0xffff, 0xffff, 0xffff}
};
#endif

static inline void update_extrema(component *c, int y, int lx, int rx, int ly, int lx2, int rx2, int aspect) {
    int xscale = aspect > 0 ? aspect : 1, yscale = aspect < 0 ? -aspect : 1;
#ifdef NAPA_NEON64
    /* |dx| + |dy| <= 3, so diffs < 8192 keep dot products within int16_t. */
    if (!aspect && c->maxx - c->minx < 8192 && c->maxy - c->miny < 8192) {
        const int16x8_t vrx = vdupq_n_s16((int16_t)rx), vlx = vdupq_n_s16((int16_t)lx);
        const int16x8_t vy = vdupq_n_s16((int16_t)y), vly = vdupq_n_s16((int16_t)ly);
        const int16x8_t vrx2 = vdupq_n_s16((int16_t)rx2), vlx2 = vdupq_n_s16((int16_t)lx2);
        const int16x8_t zero = vdupq_n_s16(0);
        for (int g = 0; g < 2; g++) {
            const int k = 8 * g;
            const int16x8_t dirx = vld1q_s16(comp_dirs_x + k);
            const int16x8_t diry = vld1q_s16(comp_dirs_y + k);
            const uint16x8_t positive = vld1q_u16(comp_dirs_pos[g]);
            int16x8_t xt = vbslq_s16(positive, vrx, vlx);
            int16x8_t yt = vy;
            if (ly != y) {
                int16x8_t xb = vbslq_s16(positive, vrx2, vlx2);
                int16x8_t gain = vmlaq_s16(diry, dirx, vsubq_s16(xb, xt));
                uint16x8_t lower = vcgtq_s16(gain, zero);
                xt = vbslq_s16(lower, xb, xt);
                yt = vbslq_s16(lower, vly, yt);
            }
            uint16x8x2_t best = {{vreinterpretq_u16_s16(xt), vreinterpretq_u16_s16(yt)}};
            if (c->has_extrema) {
                uint16x8x2_t old = vld2q_u16(&c->ext[k][0]);
                int16x8_t dx = vreinterpretq_s16_u16(vsubq_u16(best.val[0], old.val[0]));
                int16x8_t dy = vreinterpretq_s16_u16(vsubq_u16(best.val[1], old.val[1]));
                uint16x8_t up = vcgtq_s16(vmlaq_s16(vmulq_s16(dirx, dx), diry, dy), zero);
                best.val[0] = vbslq_u16(up, best.val[0], old.val[0]);
                best.val[1] = vbslq_u16(up, best.val[1], old.val[1]);
            }
            vst2q_u16(&c->ext[k][0], best);
        }
        c->has_extrema = 1;
        return;
    }
#elif defined(NAPA_SSE2)
    if (!aspect) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i left = _mm_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)lx));
        const __m128i right = _mm_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)rx));
        const __m128i d0 = _mm_loadu_si128((const __m128i *)&comp_dirs[0][0]);
        const __m128i d1 = _mm_loadu_si128((const __m128i *)&comp_dirs[4][0]);
        const __m128i d2 = _mm_loadu_si128((const __m128i *)&comp_dirs[8][0]);
        const __m128i d3 = _mm_loadu_si128((const __m128i *)&comp_dirs[12][0]);
        /* Hardcoded to comp_dirs dx signs: 0..3 >0, 4..11 <=0, 12..15 {<=0, >0, >0, >0}. */
        __m128i p0 = right, p1 = left, p2 = left;
        __m128i p3 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(left, right), right);
        if (ly != y) {
            const __m128i left2 = _mm_set1_epi32((int)((uint32_t)ly << 16 | (uint16_t)lx2));
            const __m128i right2 = _mm_set1_epi32((int)((uint32_t)ly << 16 | (uint16_t)rx2));
            const __m128i b3 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(left2, right2), right2);
            p0 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(right2, p0), d0), zero), right2, p0);
            p1 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(left2, p1), d1), zero), left2, p1);
            p2 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(left2, p2), d2), zero), left2, p2);
            p3 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(b3, p3), d3), zero), b3, p3);
        }
        if (c->has_extrema) {
            const __m128i o0 = _mm_loadu_si128((const __m128i *)&c->ext[0][0]);
            const __m128i o1 = _mm_loadu_si128((const __m128i *)&c->ext[4][0]);
            const __m128i o2 = _mm_loadu_si128((const __m128i *)&c->ext[8][0]);
            const __m128i o3 = _mm_loadu_si128((const __m128i *)&c->ext[12][0]);
            p0 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p0, o0), d0), zero), p0, o0);
            p1 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p1, o1), d1), zero), p1, o1);
            p2 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p2, o2), d2), zero), p2, o2);
            p3 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p3, o3), d3), zero), p3, o3);
        }
        _mm_storeu_si128((__m128i *)&c->ext[0][0], p0);
        _mm_storeu_si128((__m128i *)&c->ext[4][0], p1);
        _mm_storeu_si128((__m128i *)&c->ext[8][0], p2);
        _mm_storeu_si128((__m128i *)&c->ext[12][0], p3);
        c->has_extrema = 1;
        return;
    }
#endif
    for (int k = 0; k < 16; k++) {
        int dx = comp_dirs[k][0] * xscale, dy = comp_dirs[k][1] * yscale;
        int x = dx > 0 ? rx : lx, yy = y;
        int x2 = dx > 0 ? rx2 : lx2;
        if (dx * (x2 - x) + dy * (ly - y) > 0) x = x2, yy = ly;
        if (!c->has_extrema || dx * (x - c->ext[k][0]) + dy * (yy - c->ext[k][1]) > 0) {
            c->ext[k][0] = (uint16_t)x;
            c->ext[k][1] = (uint16_t)yy;
        }
    }
    c->has_extrema = 1;
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2")
static NAPA_FORCE_INLINE void update_extrema_avx2(component *c, int y, int lx, int rx, int ly, int lx2, int rx2, int aspect) {
    if (!aspect) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i left = _mm256_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)lx));
        const __m256i right = _mm256_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)rx));
        const __m256i d01 = _mm256_loadu_si256((const __m256i *)&comp_dirs[0][0]);
        const __m256i d23 = _mm256_loadu_si256((const __m256i *)&comp_dirs[8][0]);
        const __m256i sel23 = _mm256_setr_epi32(0, 0, 0, 0, 0, -1, -1, -1);
        __m256i p01 = _mm256_permute2x128_si256(right, left, 0x20);
        __m256i p23 = _mm256_blendv_epi8(left, right, sel23);
        if (ly != y) {
            const __m256i left2 = _mm256_set1_epi32((int)((uint32_t)ly << 16 | (uint16_t)lx2));
            const __m256i right2 = _mm256_set1_epi32((int)((uint32_t)ly << 16 | (uint16_t)rx2));
            const __m256i b01 = _mm256_permute2x128_si256(right2, left2, 0x20);
            const __m256i b23 = _mm256_blendv_epi8(left2, right2, sel23);
            p01 = _mm256_blendv_epi8(p01, b01, _mm256_cmpgt_epi32(_mm256_madd_epi16(_mm256_sub_epi16(b01, p01), d01), zero));
            p23 = _mm256_blendv_epi8(p23, b23, _mm256_cmpgt_epi32(_mm256_madd_epi16(_mm256_sub_epi16(b23, p23), d23), zero));
        }
        if (c->has_extrema) {
            const __m256i o01 = _mm256_loadu_si256((const __m256i *)&c->ext[0][0]);
            const __m256i o23 = _mm256_loadu_si256((const __m256i *)&c->ext[8][0]);
            p01 = _mm256_blendv_epi8(o01, p01, _mm256_cmpgt_epi32(_mm256_madd_epi16(_mm256_sub_epi16(p01, o01), d01), zero));
            p23 = _mm256_blendv_epi8(o23, p23, _mm256_cmpgt_epi32(_mm256_madd_epi16(_mm256_sub_epi16(p23, o23), d23), zero));
        }
        _mm256_storeu_si256((__m256i *)&c->ext[0][0], p01);
        _mm256_storeu_si256((__m256i *)&c->ext[8][0], p23);
        c->has_extrema = 1;
        return;
    }
    update_extrema(c, y, lx, rx, ly, lx2, rx2, aspect);
}
#endif

static void comp_flush_row(component *c) {
    int x0 = c->work.rows.x0, x1 = c->work.rows.x1, y = c->work.rows.y;
    update_extrema(c, y, x0, x1, y, x0, x1, c->work.rows.aspect);
}

static void comp_add_run(component *c, const napa_run *r) {
    if (r->y != c->work.rows.y) {
        if (c->work.rows.y >= 0) comp_flush_row(c);
        c->work.rows.y = r->y, c->work.rows.x0 = r->x0;
    }
    c->work.rows.x1 = r->x1;
    c->count += r->x1 - r->x0 + 1;
}

static int first_bit(const uint64_t *b, int x) {
    int w = x >> 6;
    uint64_t v = b[w] & (~(uint64_t)0 << (x & 63));
    while (!v) v = b[++w];
    return 64 * w + napa_ctz64(v);
}

static int last_bit(const uint64_t *b, int x) {
    int w = x >> 6;
    uint64_t v = b[w] & (~(uint64_t)0 >> (63 - (x & 63)));
    while (!v) v = b[--w];
    return 64 * w + 63 - napa_clz64(v);
}

#if defined(NAPA_SSE2) || defined(NAPA_NEON64_LE)
static NAPA_FORCE_INLINE int bits_count_both_impl(const uint64_t *a, const uint64_t *b, int x0, int x1, const int hw) {
    int high = x1 - (x0 & ~7);
    if (high < 64) {
        /* Unaligned 8-byte load relies on the row's trailing zero word. */
        uint64_t va, vb;
        memcpy(&va, (const uint8_t *)a + (x0 >> 3), sizeof va);
        memcpy(&vb, (const uint8_t *)b + (x0 >> 3), sizeof vb);
        uint64_t v = ((va & vb) << (63 - high)) >> (63 - (x1 - x0));
        return INDEX_POPCOUNT(hw, v);
    }
    int w = x0 >> 6, last = x1 >> 6, count = 0;
    uint64_t v = a[w] & b[w] & (~(uint64_t)0 << (x0 & 63));
    for (; w < last; w++, v = a[w] & b[w]) count += INDEX_POPCOUNT(hw, v);
    return count + INDEX_POPCOUNT(hw, v & (~(uint64_t)0 >> (63 - (x1 & 63))));
}
static int bits_count_both(const uint64_t *a, const uint64_t *b, int x0, int x1) {
    return bits_count_both_impl(a, b, x0, x1, 0);
}
#else
static int bits_count_both(const uint64_t *a, const uint64_t *b, int x0, int x1) {
    int w = x0 >> 6, last = x1 >> 6, count = 0;
    uint64_t v = a[w] & b[w] & (~(uint64_t)0 << (x0 & 63));
    for (; w < last; w++, v = a[w] & b[w]) count += napa_popcount64(v);
    return count + napa_popcount64(v & (~(uint64_t)0 >> (63 - (x1 & 63))));
}
#endif
#ifdef NAPA_SSSE3_DISPATCH
#define PAIR_COUNT_BOTH(hw, a, b, x0, x1) ((hw) ? bits_count_both_impl(a, b, x0, x1, 1) : bits_count_both(a, b, x0, x1))
#else
#define PAIR_COUNT_BOTH(hw, a, b, x0, x1) ((void)(hw), bits_count_both(a, b, x0, x1))
#endif

/* pair_y == -2 marks a solid full-width rectangle; negative top_x1/bot_x1 defer last_bit(-x - 1). */
static void comp_flush_pair(component *c, const uint64_t *bits, int stride) {
    if (c->work.rows.pair_y == -2) {
        const int bottom = c->work.rows.y;
        for (int k = 0; k < 16; k++) {
            c->ext[k][0] = (uint16_t)(comp_dirs[k][0] > 0 ? c->maxx : c->minx);
            c->ext[k][1] = (uint16_t)(comp_dirs[k][1] > 0 ? bottom : c->miny);
        }
        c->has_extrema = 1;
        c->work.rows.pair_y = -1;
        return;
    }
    if (c->work.rows.pair_y < 0) return;
    const uint64_t *t = bits + (size_t)c->work.rows.pair_y * stride;
    const int y = c->work.rows.pair_y;
    const int tx0 = c->work.rows.top_x0, bx0 = c->work.rows.bot_x0;
    const int top_x1 = c->work.rows.top_x1, bot_x1 = c->work.rows.bot_x1;
    const int tx1 = tx0 < 0 ? 0 : top_x1 >= 0 ? top_x1 : last_bit(t, -top_x1 - 1);
    const int bx1 = bx0 < 0 ? 0 : bot_x1 >= 0 ? bot_x1 : last_bit(t + stride, -bot_x1 - 1);
    if (tx0 >= 0 && bx0 >= 0) {
        update_extrema(c, y, tx0, tx1, y + 1, bx0, bx1, c->work.rows.aspect);
        c->work.rows.y = y + 1, c->work.rows.x0 = bx0, c->work.rows.x1 = bx1;
        return;
    }
    if (tx0 >= 0) c->work.rows.y = y, c->work.rows.x0 = tx0, c->work.rows.x1 = tx1;
    else if (bx0 >= 0) c->work.rows.y = y + 1, c->work.rows.x0 = bx0, c->work.rows.x1 = bx1;
    else return;
    comp_flush_row(c);
}

#if defined(NAPA_SSE2) || defined(NAPA_NEON64_LE)
/* Unaligned 64-bit loads rely on each bitset row's trailing zero padding word. */
static NAPA_FORCE_INLINE int comp_add_short_pair(component *c, const napa_run *r, const uint64_t *t, const uint64_t *b,
                                                 const int hw) {
    const int base = r->x0 & ~7, high = r->x1 - base;
    if (high >= 64) return 0;
    uint64_t va, vb;
    memcpy(&va, (const uint8_t *)t + (r->x0 >> 3), sizeof va);
    memcpy(&vb, (const uint8_t *)b + (r->x0 >> 3), sizeof vb);
    const int len = r->x1 - r->x0 + 1;
    const uint64_t mask = (~(uint64_t)0 >> (64 - len)) << (r->x0 & 7);
    /* rows == 3 guarantees both top (ta) and bottom (tb) have at least one bit set, so ctz64/clz64 are defined. */
    const uint64_t ta = va & mask, tb = vb & mask;
    c->count += len + INDEX_POPCOUNT(hw, ta & tb);
    if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = base + napa_ctz64(ta);
    c->work.rows.top_x1 = base + 63 - napa_clz64(ta);
    if (c->work.rows.bot_x0 < 0) c->work.rows.bot_x0 = base + napa_ctz64(tb);
    c->work.rows.bot_x1 = base + 63 - napa_clz64(tb);
    return 1;
}
#endif

static NAPA_FORCE_INLINE void comp_add_pair_run_impl(component *c, const napa_run *r, const uint64_t *bits, int stride,
                                                     const int hw) {
    const int pair_y = r->y & ~1;
    if (c->count == 0 || c->work.rows.pair_y == -2) {
        const int first_y = r->y + (r->rows == 2);
        const int expected_y = c->count ? c->work.rows.y + 1 : c->miny;
        if (first_y == expected_y && r->x0 == c->minx && r->x1 == c->maxx) {
            const int width = r->x1 - r->x0 + 1;
            const uint64_t *top = bits + (size_t)r->y * stride;
            if (r->rows != 3 || PAIR_COUNT_BOTH(hw, top, top + stride, r->x0, r->x1) == width) {
                c->count += r->rows == 3 ? 2 * width : width;
                c->work.rows.y = first_y + (r->rows == 3);
                c->work.rows.pair_y = -2;
                return;
            }
        }
    }
    if (pair_y != c->work.rows.pair_y) {
        comp_flush_pair(c, bits, stride);
        c->work.rows.pair_y = pair_y, c->work.rows.top_x0 = c->work.rows.bot_x0 = -1;
    }
    if (r->rows == 3) {
        const uint64_t *t = bits + (size_t)r->y * stride, *b = t + stride;
#if defined(NAPA_SSE2) || defined(NAPA_NEON64_LE)
        if (comp_add_short_pair(c, r, t, b, hw)) return;
#endif
        c->count += r->x1 - r->x0 + 1 + PAIR_COUNT_BOTH(hw, t, b, r->x0, r->x1);
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = first_bit(t, r->x0);
        c->work.rows.top_x1 = -r->x1 - 1;
        if (c->work.rows.bot_x0 < 0) c->work.rows.bot_x0 = first_bit(b, r->x0);
        c->work.rows.bot_x1 = -r->x1 - 1;
        return;
    }
    c->count += r->x1 - r->x0 + 1;
    if (!(r->y & 1) && r->rows == 1) {
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = r->x0;
        c->work.rows.top_x1 = r->x1;
    } else if (c->work.rows.bot_x0 < 0) {
        c->work.rows.bot_x0 = r->x0, c->work.rows.bot_x1 = r->x1;
    } else {
        if (r->x0 < c->work.rows.bot_x0) c->work.rows.bot_x0 = r->x0;
        if (r->x1 > (c->work.rows.bot_x1 >= 0 ? c->work.rows.bot_x1 : -c->work.rows.bot_x1 - 1)) c->work.rows.bot_x1 = r->x1;
    }
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2")
static NAPA_FORCE_INLINE void comp_flush_pair_avx2(component *c, const uint64_t *bits, int stride) {
    if (c->work.rows.pair_y == -2) {
        const int bottom = c->work.rows.y;
        for (int k = 0; k < 16; k++) {
            c->ext[k][0] = (uint16_t)(comp_dirs[k][0] > 0 ? c->maxx : c->minx);
            c->ext[k][1] = (uint16_t)(comp_dirs[k][1] > 0 ? bottom : c->miny);
        }
        c->has_extrema = 1;
        c->work.rows.pair_y = -1;
        return;
    }
    if (c->work.rows.pair_y < 0) return;
    const uint64_t *t = bits + (size_t)c->work.rows.pair_y * stride;
    const int y = c->work.rows.pair_y;
    const int tx0 = c->work.rows.top_x0, bx0 = c->work.rows.bot_x0;
    const int top_x1 = c->work.rows.top_x1, bot_x1 = c->work.rows.bot_x1;
    const int tx1 = tx0 < 0 ? 0 : top_x1 >= 0 ? top_x1 : last_bit(t, -top_x1 - 1);
    const int bx1 = bx0 < 0 ? 0 : bot_x1 >= 0 ? bot_x1 : last_bit(t + stride, -bot_x1 - 1);
    if (tx0 >= 0 && bx0 >= 0) {
        update_extrema_avx2(c, y, tx0, tx1, y + 1, bx0, bx1, c->work.rows.aspect);
        c->work.rows.y = y + 1, c->work.rows.x0 = bx0, c->work.rows.x1 = bx1;
        return;
    }
    if (tx0 >= 0) c->work.rows.y = y, c->work.rows.x0 = tx0, c->work.rows.x1 = tx1;
    else if (bx0 >= 0) c->work.rows.y = y + 1, c->work.rows.x0 = bx0, c->work.rows.x1 = bx1;
    else return;
    update_extrema_avx2(c, c->work.rows.y, c->work.rows.x0, c->work.rows.x1, c->work.rows.y, c->work.rows.x0, c->work.rows.x1, c->work.rows.aspect);
}

NAPA_TARGET("avx2,popcnt,bmi2")
static NAPA_FORCE_INLINE void comp_add_pair_run_avx2(component *c, const napa_run *r, const uint64_t *bits, int stride) {
    const int pair_y = r->y & ~1;
    if (c->count == 0 || c->work.rows.pair_y == -2) {
        const int first_y = r->y + (r->rows == 2);
        const int expected_y = c->count ? c->work.rows.y + 1 : c->miny;
        if (first_y == expected_y && r->x0 == c->minx && r->x1 == c->maxx) {
            const int width = r->x1 - r->x0 + 1;
            const uint64_t *top = bits + (size_t)r->y * stride;
            if (r->rows != 3 || PAIR_COUNT_BOTH(1, top, top + stride, r->x0, r->x1) == width) {
                c->count += r->rows == 3 ? 2 * width : width;
                c->work.rows.y = first_y + (r->rows == 3);
                c->work.rows.pair_y = -2;
                return;
            }
        }
    }
    if (pair_y != c->work.rows.pair_y) {
        comp_flush_pair_avx2(c, bits, stride);
        c->work.rows.pair_y = pair_y, c->work.rows.top_x0 = c->work.rows.bot_x0 = -1;
    }
    if (r->rows == 3) {
        const uint64_t *t = bits + (size_t)r->y * stride, *b = t + stride;
        if (comp_add_short_pair(c, r, t, b, 1)) return;
        c->count += r->x1 - r->x0 + 1 + PAIR_COUNT_BOTH(1, t, b, r->x0, r->x1);
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = first_bit(t, r->x0);
        c->work.rows.top_x1 = -r->x1 - 1;
        if (c->work.rows.bot_x0 < 0) c->work.rows.bot_x0 = first_bit(b, r->x0);
        c->work.rows.bot_x1 = -r->x1 - 1;
        return;
    }
    c->count += r->x1 - r->x0 + 1;
    if (!(r->y & 1) && r->rows == 1) {
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = r->x0;
        c->work.rows.top_x1 = r->x1;
    } else if (c->work.rows.bot_x0 < 0) {
        c->work.rows.bot_x0 = r->x0, c->work.rows.bot_x1 = r->x1;
    } else {
        if (r->x0 < c->work.rows.bot_x0) c->work.rows.bot_x0 = r->x0;
        if (r->x1 > (c->work.rows.bot_x1 >= 0 ? c->work.rows.bot_x1 : -c->work.rows.bot_x1 - 1)) c->work.rows.bot_x1 = r->x1;
    }
}
#endif

static NAPA_FORCE_INLINE void comp_add_pair_run(component *c, const napa_run *r, const uint64_t *bits, int stride) {
    comp_add_pair_run_impl(c, r, bits, stride, 0);
}

#ifdef NAPA_NEON64
typedef struct {
    int16x8_t dirx0, diry0, dirx1, diry1;
    uint16x8_t pos0, pos1;
    int16x8_t bd0, bx0, by0, bd1, bx1, by1;
    int minx, maxx, miny;
    int count, pair_y, rect_y;
    int top_x0, top_x1, bot_x0, bot_x1;
} neon_extrema_acc;

static NAPA_FORCE_INLINE void neon_extrema_row(const neon_extrema_acc *dir, int16x8_t dy0, int16x8_t dy1,
                                               int16x8_t vry, int16x8_t vrlx, int16x8_t vrrx, neon_extrema_acc *st) {
    {
        const int16x8_t xr = vbslq_s16(dir->pos0, vrrx, vrlx);
        const int16x8_t dot = vmlaq_s16(dy0, dir->dirx0, xr);
        const uint16x8_t up = vcgtq_s16(dot, st->bd0);
        st->bd0 = vmaxq_s16(dot, st->bd0);
        st->bx0 = vbslq_s16(up, xr, st->bx0);
        st->by0 = vbslq_s16(up, vry, st->by0);
    }
    {
        const int16x8_t xr = vbslq_s16(dir->pos1, vrrx, vrlx);
        const int16x8_t dot = vmlaq_s16(dy1, dir->dirx1, xr);
        const uint16x8_t up = vcgtq_s16(dot, st->bd1);
        st->bd1 = vmaxq_s16(dot, st->bd1);
        st->bx1 = vbslq_s16(up, xr, st->bx1);
        st->by1 = vbslq_s16(up, vry, st->by1);
    }
}

static NAPA_FORCE_INLINE void neon_extrema_init(neon_extrema_acc *st, const component *c) {
    st->dirx0 = vld1q_s16(comp_dirs_x);
    st->diry0 = vld1q_s16(comp_dirs_y);
    st->dirx1 = vld1q_s16(comp_dirs_x + 8);
    st->diry1 = vld1q_s16(comp_dirs_y + 8);
    st->pos0 = vld1q_u16(comp_dirs_pos[0]);
    st->pos1 = vld1q_u16(comp_dirs_pos[1]);
    st->bd0 = st->bd1 = vdupq_n_s16(-32768);
    st->bx0 = st->by0 = st->bx1 = st->by1 = vdupq_n_s16(0);
    st->minx = c->minx;
    st->maxx = c->maxx;
    st->miny = c->miny;
    st->count = 0;
    st->pair_y = -1;
    st->rect_y = -1;
    st->top_x0 = st->top_x1 = st->bot_x0 = st->bot_x1 = -1;
}

static NAPA_FORCE_INLINE void neon_extrema_flush_pair(neon_extrema_acc *st, const uint64_t *bits, int stride) {
    if (st->pair_y == -2) {
        const int16x8_t zero = vdupq_n_s16(0);
        const int16x8_t vrw = vdupq_n_s16((int16_t)(st->maxx - st->minx));
        const int16x8_t vrh = vdupq_n_s16((int16_t)(st->rect_y - st->miny));
        st->bx0 = vbslq_s16(st->pos0, vrw, zero);
        st->by0 = vbslq_s16(vcgtq_s16(st->diry0, zero), vrh, zero);
        st->bd0 = vmlaq_s16(vmulq_s16(st->diry0, st->by0), st->dirx0, st->bx0);
        st->bx1 = vbslq_s16(st->pos1, vrw, zero);
        st->by1 = vbslq_s16(vcgtq_s16(st->diry1, zero), vrh, zero);
        st->bd1 = vmlaq_s16(vmulq_s16(st->diry1, st->by1), st->dirx1, st->bx1);
        return;
    }
    if (st->pair_y < 0) return;
    const uint64_t *t = bits + (size_t)st->pair_y * stride;
    const int tx0 = st->top_x0, bx0_s = st->bot_x0;
    const int tx1 = tx0 < 0 ? 0 : st->top_x1 >= 0 ? st->top_x1 : last_bit(t, -st->top_x1 - 1);
    const int bx1_s = bx0_s < 0 ? 0 : st->bot_x1 >= 0 ? st->bot_x1 : last_bit(t + stride, -st->bot_x1 - 1);
    if (tx0 >= 0) {
        const int16x8_t vry = vdupq_n_s16((int16_t)(st->pair_y - st->miny));
        const int16x8_t dy0 = vmulq_s16(st->diry0, vry);
        const int16x8_t dy1 = vmulq_s16(st->diry1, vry);
        neon_extrema_row(st, dy0, dy1, vry,
                         vdupq_n_s16((int16_t)(tx0 - st->minx)), vdupq_n_s16((int16_t)(tx1 - st->minx)), st);
        if (bx0_s >= 0) {
            neon_extrema_row(st, vaddq_s16(dy0, st->diry0), vaddq_s16(dy1, st->diry1),
                             vdupq_n_s16((int16_t)(st->pair_y + 1 - st->miny)),
                             vdupq_n_s16((int16_t)(bx0_s - st->minx)), vdupq_n_s16((int16_t)(bx1_s - st->minx)), st);
        }
    } else if (bx0_s >= 0) {
        const int16x8_t vry = vdupq_n_s16((int16_t)(st->pair_y + 1 - st->miny));
        neon_extrema_row(st, vmulq_s16(st->diry0, vry), vmulq_s16(st->diry1, vry), vry,
                         vdupq_n_s16((int16_t)(bx0_s - st->minx)), vdupq_n_s16((int16_t)(bx1_s - st->minx)), st);
    }
}

static NAPA_FORCE_INLINE void neon_extrema_add_run(neon_extrema_acc *st, const napa_run *r,
                                                   const uint64_t *bits, int stride) {
    const int r_pair_y = r->y & ~1;
    if (st->count == 0 || st->pair_y == -2) {
        const int first_y = r->y + (r->rows == 2);
        const int expected_y = st->count ? st->rect_y + 1 : st->miny;
        if (first_y == expected_y && r->x0 == st->minx && r->x1 == st->maxx) {
            const int width = r->x1 - r->x0 + 1;
            const uint64_t *top = bits + (size_t)r->y * stride;
            if (r->rows != 3 || bits_count_both(top, top + stride, r->x0, r->x1) == width) {
                st->count += r->rows == 3 ? 2 * width : width;
                st->rect_y = first_y + (r->rows == 3);
                st->pair_y = -2;
                return;
            }
        }
    }
    if (r_pair_y != st->pair_y) {
        neon_extrema_flush_pair(st, bits, stride);
        st->pair_y = r_pair_y;
        st->top_x0 = st->bot_x0 = -1;
    }
    if (r->rows == 3) {
        const uint64_t *t = bits + (size_t)r->y * stride, *b = t + stride;
#ifdef NAPA_NEON64_LE
        const int base = r->x0 & ~7, high = r->x1 - base;
        if (high < 64) {
            uint64_t va, vb;
            memcpy(&va, (const uint8_t *)t + (r->x0 >> 3), sizeof va);
            memcpy(&vb, (const uint8_t *)b + (r->x0 >> 3), sizeof vb);
            const int len = r->x1 - r->x0 + 1;
            const uint64_t mask = (~(uint64_t)0 >> (64 - len)) << (r->x0 & 7);
            const uint64_t ta = va & mask, tb = vb & mask;
            st->count += len + napa_popcount64(ta & tb);
            if (st->top_x0 < 0) st->top_x0 = base + napa_ctz64(ta);
            st->top_x1 = base + 63 - napa_clz64(ta);
            if (st->bot_x0 < 0) st->bot_x0 = base + napa_ctz64(tb);
            st->bot_x1 = base + 63 - napa_clz64(tb);
            return;
        }
#endif
        st->count += r->x1 - r->x0 + 1 + bits_count_both(t, b, r->x0, r->x1);
        if (st->top_x0 < 0) st->top_x0 = first_bit(t, r->x0);
        st->top_x1 = -r->x1 - 1;
        if (st->bot_x0 < 0) st->bot_x0 = first_bit(b, r->x0);
        st->bot_x1 = -r->x1 - 1;
        return;
    }
    st->count += r->x1 - r->x0 + 1;
    if (!(r->y & 1) && r->rows == 1) {
        if (st->top_x0 < 0) st->top_x0 = r->x0;
        st->top_x1 = r->x1;
    } else if (st->bot_x0 < 0) {
        st->bot_x0 = r->x0, st->bot_x1 = r->x1;
    } else {
        if (r->x0 < st->bot_x0) st->bot_x0 = r->x0;
        if (r->x1 > (st->bot_x1 >= 0 ? st->bot_x1 : -st->bot_x1 - 1)) st->bot_x1 = r->x1;
    }
}

static NAPA_FORCE_INLINE void neon_extrema_store(neon_extrema_acc *st, component *c, const uint64_t *bits, int stride) {
    neon_extrema_flush_pair(st, bits, stride);
    const uint16x8_t vox = vdupq_n_u16((uint16_t)st->minx);
    const uint16x8_t voy = vdupq_n_u16((uint16_t)st->miny);
    uint16x8x2_t out0 = {{vaddq_u16(vreinterpretq_u16_s16(st->bx0), vox), vaddq_u16(vreinterpretq_u16_s16(st->by0), voy)}};
    uint16x8x2_t out1 = {{vaddq_u16(vreinterpretq_u16_s16(st->bx1), vox), vaddq_u16(vreinterpretq_u16_s16(st->by1), voy)}};
    vst2q_u16(&c->ext[0][0], out0);
    vst2q_u16(&c->ext[8][0], out1);
    c->count = st->count;
    c->has_extrema = 1;
    c->work.rows.pair_y = -1;
}

static void finish_candidate_extrema_slice(component *c, const napa_run *runs, int nruns,
                                           const uint64_t *bits, int stride) {
    if (nruns <= 0) return;
    if (!c->work.rows.aspect && c->maxx - c->minx < 8192 && c->maxy - c->miny < 8192) {
        neon_extrema_acc st;
        neon_extrema_init(&st, c);
        for (int k = 0; k < nruns; k++) {
#if defined(__GNUC__) || defined(__clang__)
            if (k + 4 < nruns) {
                const napa_run *pf = &runs[k + 4];
                if (pf->rows == 3) {
                    const uint64_t *pt = bits + (size_t)pf->y * stride;
                    __builtin_prefetch((const uint8_t *)pt + (pf->x0 >> 3), 0, 3);
                    __builtin_prefetch((const uint8_t *)(pt + stride) + (pf->x0 >> 3), 0, 3);
                }
            }
#endif
            neon_extrema_add_run(&st, &runs[k], bits, stride);
        }
        neon_extrema_store(&st, c, bits, stride);
        return;
    }
    for (int k = 0; k < nruns; k++) comp_add_pair_run(c, &runs[k], bits, stride);
    comp_flush_pair(c, bits, stride);
}
#endif

static double quad_area_pts(int p[4][2]) {
    int acx = p[2][0] - p[0][0], acy = p[2][1] - p[0][1];
    int bdx = p[3][0] - p[1][0], bdy = p[3][1] - p[1][1];
    return 0.5 * fabs((double)((int64_t)acx * bdy - (int64_t)acy * bdx));
}

static int32_t joined_root(blob_box *B, int32_t r) {
    while (B[r].count < 0) {
        int32_t p = -B[r].count - 1;
        if (B[p].count < 0) B[r].count = B[p].count;
        r = p;
    }
    return r;
}

static int grow_pieces(napa_detector *det, size_t n) {
    if (n <= det->piece_capacity) return 0;
    size_t cap = det->piece_capacity ? 2 * det->piece_capacity : 64, room;
    void *p;
    if ((p = grown(det->pieces, &room, cap, sizeof(component))) == NULL) return -1;
    det->pieces = (component *)p;
    if ((p = grown(det->piece_root, &room, cap, sizeof(int32_t))) == NULL) return -1;
    det->piece_root = (int32_t *)p;
    if ((p = grown(det->piece_cand, &room, cap, sizeof(int32_t))) == NULL) return -1;
    det->piece_cand = (int32_t *)p;
    if ((p = grown(det->piece_next, &det->piece_capacity, cap, sizeof(int32_t))) == NULL) return -1;
    det->piece_next = (int32_t *)p;
    return 0;
}

#define PIECE_SEEN 0x8000u
typedef char napa_side_fits_15_bits[NAPA_MAX_SIDE < 0x8000 ? 1 : -1];

static int box_is_sparse(int count, int width, int height) {
    return (double)count / ((double)width * height) < 0.2;
}

static int ordinary_box_in_band(int small, int big, int min_size, int max_size) {
    return small >= min_size && big <= max_size && big <= 8 * small;
}

#define NAPA_DENSE_WHOLE_PX 72
#if NAPA_FINE_BAND_PX > NAPA_DENSE_WHOLE_PX
#error "the fine search has no terminal level to read deferred dense wholes"
#endif

static int dense_whole_needs_deferral(int base, int s, int last, int width, int height) {
    return base == 1 && s <= 2 && !last && width > NAPA_DENSE_WHOLE_PX && height > NAPA_DENSE_WHOLE_PX;
}

static int whole_set_aside(int base, int lo, int s, int last, int width, int height) {
    return (base > 1 && (width < lo || height < lo)) || dense_whole_needs_deferral(base, s, last, width, height);
}

struct fine_whole {
    component shape;
    int stride, terminal;
};

static int remember_fine_whole(napa_detector *det, size_t index, const component *shape, int step, int terminal) {
    if (index >= det->fine_whole_capacity) {
        size_t cap = det->fine_whole_capacity ? 2 * det->fine_whole_capacity : 64;
        if (cap < det->fine_whole_capacity || cap <= index) return 0;
        fine_whole *p = (fine_whole *)grown(det->fine_wholes, &det->fine_whole_capacity, cap, sizeof(fine_whole));
        if (p == NULL) return 0;
        det->fine_wholes = p;
    }
    det->fine_wholes[index].shape = *shape;
    det->fine_wholes[index].stride = step;
    det->fine_wholes[index].terminal = terminal;
    return 1;
}

static int propose_piece(napa_detector *det, int32_t r, int n, int lo, int hi, int dense) {
    blob_box *B = det->boxes;
    if (B[r].minx & PIECE_SEEN) return n;
    int w = B[r].maxx - B[r].minx + 1, h = B[r].maxy - B[r].miny + 1;
    B[r].minx |= PIECE_SEEN;
    int small = w < h ? w : h, big = w > h ? w : h;
    if (!ordinary_box_in_band(small, big, lo, hi) || (dense && small > NAPA_DENSE_WHOLE_PX) ||
        (double)B[r].count < 0.2 * (double)w * h)
        return n;
    if (grow_pieces(det, (size_t)n + 1) != 0) return -1;
    component *c = &det->pieces[n];
    c->boxed_outline = 0;
    c->count = 0;
    c->has_extrema = 0;
    c->work.rows.aspect = 0;
    c->work.rows.y = -1;
    c->minx = B[r].minx & ~PIECE_SEEN, c->maxx = B[r].maxx, c->miny = B[r].miny, c->maxy = B[r].maxy;
    det->piece_root[n] = r;
    return n + 1;
}

static int join_pairs(napa_detector *det, int32_t *E, size_t *n_pairs, int n, int lo, int hi, int dense) {
    blob_box *B = det->boxes;
    const int32_t *P = det->parent;
    size_t ne = 0;
    for (size_t e = 0; e < *n_pairs; e += 2) {
        int32_t ra = joined_root(B, -P[E[e]] - 1), rb = joined_root(B, -P[E[e + 1]] - 1);
        if (ra == rb) continue;
        E[ne++] = ra;
        E[ne++] = rb;
        if ((n = propose_piece(det, ra, n, lo, hi, dense)) < 0 || (n = propose_piece(det, rb, n, lo, hi, dense)) < 0)
            return -1;
    }
    *n_pairs = ne;
    for (size_t e = 0; e < ne; e += 2) {
        B[E[e]].minx &= ~PIECE_SEEN;
        B[E[e + 1]].minx &= ~PIECE_SEEN;
        int32_t ra = joined_root(B, E[e]), rb = joined_root(B, E[e + 1]);
        if (ra == rb) continue;
        int32_t root = ra < rb ? ra : rb, child = ra < rb ? rb : ra;
        blob_box *t = &B[root], *c = &B[child];
        t->count += c->count;
        if (c->minx < t->minx) t->minx = c->minx;
        if (c->miny < t->miny) t->miny = c->miny;
        if (c->maxx > t->maxx) t->maxx = c->maxx;
        if (c->maxy > t->maxy) t->maxy = c->maxy;
        c->count = -root - 1;
    }
    return n;
}

static int split_pieces(napa_detector *det, int lo, int hi, int dense, int *fine) {
    int n = join_pairs(det, det->neck, &det->neck_n, 0, lo, hi, dense);
    if (n < 0) return -1;
    *fine = n;
    for (size_t e = 0; e < det->neck_n; e++) det->neck_root[e] = joined_root(det->boxes, det->neck[e]);
    return join_pairs(det, det->diag, &det->diag_n, n, lo, hi, dense);
}

static int corners_touch(const image_view *view, const napa_detection *d, double cells) {
    const double *c = d->corners;
    int dark = 0;
    for (int k = 0; k < 4; k++) {
        int a = (k + 3) & 3, b = (k + 1) & 3, opposite = (k + 2) & 3;
        double ux = (c[2 * k] - c[2 * b]) / cells, uy = (c[2 * k + 1] - c[2 * b + 1]) / cells;
        double vx = (c[2 * k] - c[2 * a]) / cells, vy = (c[2 * k + 1] - c[2 * a + 1]) / cells;
        double x = c[2 * k] - view->frame_x, y = c[2 * k + 1] - view->frame_y;
        double outside = sample_bilinear(view, x + 0.6 * (ux + vx), y + 0.6 * (uy + vy));
        double border = sample_bilinear(view, x - 0.5 * (ux + vx), y - 0.5 * (uy + vy));
        double qx = 0.5 * (c[2 * k] + c[2 * b]) + 0.6 * 0.5 * (vx + (c[2 * b] - c[2 * opposite]) / cells);
        double qy = 0.5 * (c[2 * k + 1] + c[2 * b + 1]) + 0.6 * 0.5 * (vy + (c[2 * b + 1] - c[2 * opposite + 1]) / cells);
        dark += outside < 0.5 * (border + sample_bilinear(view, qx - view->frame_x, qy - view->frame_y));
    }
    return dark >= 3;
}

static vec2 detection_center(const napa_detection *d) {
    vec2 c = {0, 0};
    for (int k = 0; k < 4; k++) {
        c.x += d->corners[2 * k] * 0.25;
        c.y += d->corners[2 * k + 1] * 0.25;
    }
    return c;
}

static int save_center(vec2 **centers, size_t *capacity, int index, const napa_detection *d) {
    if ((size_t)index >= *capacity) {
        size_t cap = *capacity ? 2 * *capacity : 64;
        if (cap <= (size_t)index) cap = (size_t)index + 1;
        vec2 *p = (vec2 *)grown(*centers, capacity, cap, sizeof(vec2));
        if (p == NULL) return 0;
        *centers = p;
    }
    (*centers)[index] = detection_center(d);
    return 1;
}

static NAPA_FORCE_INLINE int detection_contains(const napa_detection *d, double x, double y) {
    int positive = 0, negative = 0;
    for (int k = 0; k < 4; k++) {
        int j = (k + 1) & 3;
        double ax = d->corners[2 * k], ay = d->corners[2 * k + 1];
        double bx = d->corners[2 * j], by = d->corners[2 * j + 1];
        double cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
        if (!isfinite(cross)) return 0;
        positive |= cross > 0;
        negative |= cross < 0;
        if (positive && negative) return 0;
    }
    return positive || negative;
}

static NAPA_FORCE_INLINE int first_near(const vec2 *centers, int n, double x, double y, double radius) {
    int i = 0;
#ifdef NAPA_NEON64
    const float64x2_t xx = vdupq_n_f64(x), yy = vdupq_n_f64(y), rr = vdupq_n_f64(radius);
    for (; sizeof(vec2) == 2 * sizeof(double) && n - i >= 4; i += 4) {
        double xy[8];
        memcpy(xy, centers + i, sizeof xy);
        float64x2x2_t a = vld2q_f64(xy), b = vld2q_f64(xy + 4);
        uint64x2_t ma = vcltq_f64(vaddq_f64(vabdq_f64(a.val[0], xx), vabdq_f64(a.val[1], yy)), rr);
        uint64x2_t mb = vcltq_f64(vaddq_f64(vabdq_f64(b.val[0], xx), vabdq_f64(b.val[1], yy)), rr);
        if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(ma, mb)))) break;
    }
#elif defined(NAPA_SSE2)
    const __m128d xx = _mm_set1_pd(x), yy = _mm_set1_pd(y), rr = _mm_set1_pd(radius);
    const __m128d neg_zero = _mm_set1_pd(-0.0);
    for (; sizeof(vec2) == 2 * sizeof(double) && n - i >= 2; i += 2) {
        __m128d p0 = _mm_loadu_pd(&centers[i].x), p1 = _mm_loadu_pd(&centers[i + 1].x);
        __m128d xs = _mm_unpacklo_pd(p0, p1), ys = _mm_unpackhi_pd(p0, p1);
        __m128d dx = _mm_andnot_pd(neg_zero, _mm_sub_pd(xs, xx));
        __m128d dy = _mm_andnot_pd(neg_zero, _mm_sub_pd(ys, yy));
        if (_mm_movemask_pd(_mm_cmplt_pd(_mm_add_pd(dx, dy), rr))) break;
    }
#endif
    for (; i < n; i++)
        if (fabs(centers[i].x - x) + fabs(centers[i].y - y) < radius) return i + 1;
    return 0;
}

static NAPA_NOINLINE int covered_tail(const napa_detection *out, const vec2 *centers, int n, int start,
                                     double x, double y, double radius) {
    for (int i = start; i < n;) {
        if (detection_contains(&out[i], x, y)) return 1;
        int next = first_near(centers + i + 1, n - i - 1, x, y, radius);
        if (!next) return 0;
        i += next;
    }
    return 0;
}

static NAPA_FORCE_INLINE int covered_footprint(const napa_detection *out, const vec2 *centers, int n,
                                              double x, double y, double radius) {
    int first = first_near(centers, n, x, y, radius);
    return first && covered_tail(out, centers, n, first - 1, x, y, radius);
}

static void duplicate_query(const napa_detection *d, vec2 *point, double *radius) {
    *point = detection_center(d);
    *radius = 0.25 * (fabs(d->corners[0] - d->corners[4]) + fabs(d->corners[1] - d->corners[5])) + 2.0;
}

static int already_found_footprint(const napa_detection *out, const vec2 *centers, int n, const napa_detection *d) {
    vec2 point;
    double radius;
    duplicate_query(d, &point, &radius);
    return covered_footprint(out, centers, n, point.x, point.y, radius);
}
