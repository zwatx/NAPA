/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
#ifdef NAPA_SSE2
static inline __m128i sse2_close_bytes(__m128i a, __m128i b, __m128i limit) {
    __m128i diff = _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b));
    return _mm_cmpeq_epi8(_mm_min_epu8(diff, limit), diff);
}
#endif

static NAPA_NOINLINE void tile_row_calm(const uint8_t *L, size_t pitch, int lw, int lh, int ty, int tw, uint8_t delta_lim,
                                        uint8_t *calm, uint8_t *tot) {
    const int y0 = ty * TILE;
    const int y1 = y0 + TILE < lh ? y0 + TILE : lh;
    const int h = y1 - y0, vpairs = h / 2;
    const unsigned span = 2u * delta_lim;
    int tx = 0;
#ifdef NAPA_NEON64_LE
    if (h == 4) {
        const uint8_t *row0 = L + (size_t)y0 * pitch, *row1 = row0 + pitch, *row2 = row1 + pitch, *row3 = row2 + pitch;
        const uint8x16_t vlim = vdupq_n_u8(delta_lim), vone = vdupq_n_u8(1);
        static const uint8_t tot4[4] = {16, 16, 16, 16};
        for (; 4 * tx + 16 <= lw; tx += 4) {
            const int x = 4 * tx;
            uint8x16_t r0 = vld1q_u8(row0 + x), r1 = vld1q_u8(row1 + x);
            uint8x16_t r2 = vld1q_u8(row2 + x), r3 = vld1q_u8(row3 + x);
            uint8x16_t h01 = vandq_u8(vcleq_u8(vabdq_u8(vuzp1q_u8(r0, r1), vuzp2q_u8(r0, r1)), vlim), vone);
            uint8x16_t h23 = vandq_u8(vcleq_u8(vabdq_u8(vuzp1q_u8(r2, r3), vuzp2q_u8(r2, r3)), vlim), vone);
            uint8x8_t hsum = vadd_u8(vadd_u8(vget_low_u8(h01), vget_high_u8(h01)),
                                     vadd_u8(vget_low_u8(h23), vget_high_u8(h23)));
            hsum = vpadd_u8(hsum, hsum);
            uint8x16_t v01 = vandq_u8(vcleq_u8(vabdq_u8(r0, r1), vlim), vone);
            uint8x16_t v23 = vandq_u8(vcleq_u8(vabdq_u8(r2, r3), vlim), vone);
            uint8x16_t vs8 = vpaddq_u8(vaddq_u8(v01, v23), vdupq_n_u8(0));
            uint8x8_t vsum = vpadd_u8(vget_low_u8(vs8), vget_low_u8(vs8));
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(vadd_u8(hsum, vsum)), 0);
            memcpy(calm + tx, &out4, 4);
            memcpy(tot + tx, tot4, 4);
        }
    }
#elif defined(NAPA_SSE2)
    if (h == 4) {
        const __m128i limit = _mm_set1_epi8((char)delta_lim);
        const __m128i low_byte = _mm_set1_epi16(255), one = _mm_set1_epi16(1);
        const __m128i zero = _mm_setzero_si128();
        const uint8_t *row = L + (size_t)y0 * pitch;
        for (; 4 * tx + 16 <= lw; tx += 4) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 4 * tx));
            __m128i b = _mm_loadu_si128((const __m128i *)(row + 4 * tx + pitch));
            __m128i c = _mm_loadu_si128((const __m128i *)(row + 4 * tx + 2 * pitch));
            __m128i d = _mm_loadu_si128((const __m128i *)(row + 4 * tx + 3 * pitch));
            __m128i ab = _mm_add_epi8(sse2_close_bytes(a, _mm_srli_epi16(a, 8), limit),
                                      sse2_close_bytes(b, _mm_srli_epi16(b, 8), limit));
            __m128i cd = _mm_add_epi8(sse2_close_bytes(c, _mm_srli_epi16(c, 8), limit),
                                      sse2_close_bytes(d, _mm_srli_epi16(d, 8), limit));
            __m128i horizontal = _mm_and_si128(_mm_add_epi8(ab, cd), low_byte);
            __m128i vertical = _mm_add_epi8(sse2_close_bytes(a, b, limit), sse2_close_bytes(c, d, limit));
            __m128i counts = _mm_sub_epi8(zero, _mm_add_epi8(horizontal, vertical));
            __m128i pairs = _mm_add_epi16(_mm_and_si128(counts, low_byte), _mm_srli_epi16(counts, 8));
            __m128i tiles = _mm_madd_epi16(pairs, one);
            tiles = _mm_packus_epi16(_mm_packs_epi32(tiles, zero), zero);
            int sums = _mm_cvtsi128_si32(tiles);
            memcpy(calm + tx, &sums, 4);
            memset(tot + tx, 16, 4);
        }
    }
#endif
    for (; tx < tw; tx++) {
        const int x0 = tx * TILE;
        const int x1 = x0 + TILE < lw ? x0 + TILE : lw;
        const int w = x1 - x0, hpairs = w / 2;
        unsigned c = 0;
        for (int y = y0; y < y1; y++) {
            const uint8_t *row = L + (size_t)y * pitch + x0;
            for (int k = 0; k < hpairs; k++) {
                const int d = row[2 * k + 1] - row[2 * k];
                c += (unsigned)(d + (int)delta_lim) <= span;
            }
        }
        for (int k = 0; k < vpairs; k++) {
            const uint8_t *a = L + (size_t)(y0 + 2 * k) * pitch + x0;
            const uint8_t *b = a + pitch;
            for (int x = 0; x < w; x++) {
                const int d = b[x] - a[x];
                c += (unsigned)(d + (int)delta_lim) <= span;
            }
        }
        calm[tx] = (uint8_t)c;
        tot[tx] = (uint8_t)(h * hpairs + vpairs * w);
    }
}

static NAPA_NOINLINE int rescue_calm_tiles(const uint8_t *L, size_t pitch, int lw, int lh, int ty, int tw, int th,
                                           int shadow, int half, uint8_t contrast_min, uint8_t rescue_floor,
                                           uint8_t delta_lim, const uint8_t *nlo, const uint8_t *nhi,
                                           uint8_t *fl, uint8_t *tt,
                                           uint8_t *calm_ring, uint8_t *tot_ring, int *calm_valid) {
    const int r_lo = ty > 0 ? ty - 1 : 0;
    const int r_hi = ty + 1 < th ? ty + 1 : th - 1;
    for (int r = r_lo; r <= r_hi; r++) {
        if (calm_valid[r & 3] != r) {
            tile_row_calm(L, pitch, lw, lh, r, tw, delta_lim, calm_ring + (size_t)(r & 3) * tw, tot_ring + (size_t)(r & 3) * tw);
            calm_valid[r & 3] = r;
        }
    }
    const uint8_t *c0 = calm_ring + (size_t)(r_lo & 3) * tw;
    const uint8_t *c1 = calm_ring + (size_t)(ty & 3) * tw;
    const uint8_t *c2 = calm_ring + (size_t)(r_hi & 3) * tw;
    const uint8_t *t0 = tot_ring + (size_t)(r_lo & 3) * tw;
    const uint8_t *t1 = tot_ring + (size_t)(ty & 3) * tw;
    const uint8_t *t2 = tot_ring + (size_t)(r_hi & 3) * tw;
    const int same_up = r_lo == ty, same_dn = r_hi == ty;
    int rescued = 0;
    for (int tx = 0; tx < tw; tx++) {
        if ((!half && tt[tx]) || fl[tx] <= rescue_floor) continue;
        uint8_t l = nlo[tx + 1], h = nhi[tx + 1];
        l = nlo[tx] < l ? nlo[tx] : l;
        l = nlo[tx + 2] < l ? nlo[tx + 2] : l;
        h = nhi[tx] > h ? nhi[tx] : h;
        h = nhi[tx + 2] > h ? nhi[tx + 2] : h;
        const uint8_t c = (uint8_t)(h - l);
        if (!tt[tx] && (c < rescue_floor || c < contrast_min)) continue;
        const int x_lo = tx > 0 ? tx - 1 : 0, x_hi = tx + 1 < tw ? tx + 1 : tw - 1;
        unsigned cs = 0, ts = 0;
        for (int x = x_lo; x <= x_hi; x++) {
            cs += c1[x], ts += t1[x];
            if (!same_up) cs += c0[x], ts += t0[x];
            if (!same_dn) cs += c2[x], ts += t2[x];
        }
        if (ts >= 16 && cs * 4 >= ts) {
            if (!tt[tx]) tt[tx] = (uint8_t)(shadow ? l + ((c + 2) >> 2) : (l + h + 1) >> 1);
            fl[tx] = rescue_floor;
            rescued = 1;
        }
    }
    return rescued;
}

enum { QUIET_BASE_BUDGET = 11, QUIET_MAX_BUDGET = 36 };
enum { QUIET_TILE = 1, QUIET_HALF = 2 };

static unsigned quiet_strip_sum(const uint8_t *a, const uint8_t *b) {
    unsigned sum = 0;
    for (int i = 0; i < 8; i += 2)
        sum += (unsigned)abs((a[i] - b[i]) - (a[i + 1] - b[i + 1]));
    return sum;
}

#ifdef NAPA_NEON64
static NAPA_FORCE_INLINE int16x8_t quiet_strip_pair(const uint8_t *a, const uint8_t *b) {
    const uint8x8x2_t top = vld2_u8(a), bottom = vld2_u8(b);
    const int16x8_t u = vreinterpretq_s16_u16(vsubl_u8(top.val[0], top.val[1]));
    const int16x8_t v = vreinterpretq_s16_u16(vsubl_u8(bottom.val[0], bottom.val[1]));
    return vabdq_s16(u, v);
}

static NAPA_FORCE_INLINE uint64x2_t quiet_pair_sums(int16x8_t sums) {
    return vpaddlq_u32(vpaddlq_u16(vreinterpretq_u16_s16(sums)));
}
#endif

#ifdef NAPA_SSE2
static inline __m128i quiet_strip_four(const uint8_t *a, const uint8_t *b) {
    const __m128i low = _mm_set1_epi16(255), one = _mm_set1_epi16(1);
    __m128i sums[2];
    for (int j = 0; j < 2; j++) {
        __m128i t = _mm_loadu_si128((const __m128i *)(a + 16 * j));
        __m128i u = _mm_loadu_si128((const __m128i *)(b + 16 * j));
        __m128i even = _mm_sub_epi16(_mm_and_si128(t, low), _mm_and_si128(u, low));
        __m128i odd = _mm_sub_epi16(_mm_srli_epi16(t, 8), _mm_srli_epi16(u, 8));
        __m128i diff = _mm_sub_epi16(even, odd);
        sums[j] = _mm_madd_epi16(_mm_max_epi16(diff, _mm_sub_epi16(_mm_setzero_si128(), diff)), one);
    }
    return _mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(sums[0]), _mm_castsi128_ps(sums[1]),
                                                          _MM_SHUFFLE(2, 0, 2, 0))),
                         _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(sums[0]), _mm_castsi128_ps(sums[1]),
                                                          _MM_SHUFFLE(3, 1, 3, 1))));
}
#endif

static unsigned quiet_strip_limit(unsigned budget) {
    return 4 * (budget + (budget + 2) / 4);
}

static uint8_t quiet_patch(unsigned first, unsigned total, unsigned strip_limit, unsigned patch_limit, unsigned half_budget) {
    if (first > strip_limit || total > patch_limit) return 0;
    if (first <= quiet_strip_limit(half_budget) && total <= 16 * half_budget)
        return QUIET_TILE | QUIET_HALF;
    return QUIET_TILE;
}

static NAPA_NOINLINE int native_quiet_row(const image_view *src, int ty, int tw, uint8_t *quiet, unsigned budget) {
    const unsigned strip_limit = quiet_strip_limit(budget), patch_limit = 16 * budget;
    const unsigned half_budget = QUIET_BASE_BUDGET + (budget - QUIET_BASE_BUDGET) / 4;
    const int y = 8 * ty, whole = src->w / 8;
    memset(quiet, 0, (size_t)tw);
    if (y + 8 > src->h) return 0;
    const uint8_t *row = src->p + (size_t)y * src->stride;
    int any = 0, tx = 0;
#ifdef NAPA_NEON64
    for (; tx + 2 <= whole; tx += 2) {
        const uint8_t *a = row + 8 * tx;
        int16x8_t sums = quiet_strip_pair(a, a + src->stride);
        const uint64x2_t first = quiet_pair_sums(sums);
        const unsigned left = (unsigned)vgetq_lane_u64(first, 0), right = (unsigned)vgetq_lane_u64(first, 1);
        if (left > strip_limit && right > strip_limit) continue;
        for (int j = 2; j < 8; j += 2) {
            const uint8_t *p = a + (size_t)j * src->stride;
            sums = vaddq_s16(sums, quiet_strip_pair(p, p + src->stride));
        }
        const uint64x2_t total = quiet_pair_sums(sums);
        quiet[tx] = quiet_patch(left, (unsigned)vgetq_lane_u64(total, 0), strip_limit, patch_limit, half_budget);
        quiet[tx + 1] = quiet_patch(right, (unsigned)vgetq_lane_u64(total, 1), strip_limit, patch_limit, half_budget);
        any |= quiet[tx] | quiet[tx + 1];
    }
#elif defined(NAPA_SSE2)
    const __m128i strip = _mm_set1_epi32((int)strip_limit), patch = _mm_set1_epi32((int)patch_limit);
    const __m128i half_strip = _mm_set1_epi32((int)quiet_strip_limit(half_budget));
    const __m128i half_patch = _mm_set1_epi32((int)(16 * half_budget));
    for (; tx + 4 <= whole; tx += 4) {
        const uint8_t *a = row + 8 * tx;
        __m128i first = quiet_strip_four(a, a + src->stride);
        __m128i loud = _mm_cmpgt_epi32(first, strip);
        if (_mm_movemask_epi8(loud) == 0xffff) continue;
        __m128i total = first;
        for (int j = 2; j < 8; j += 2) {
            const uint8_t *p = a + (size_t)j * src->stride;
            total = _mm_add_epi32(total, quiet_strip_four(p, p + src->stride));
        }
        loud = _mm_or_si128(loud, _mm_cmpgt_epi32(total, patch));
        __m128i half_loud = _mm_or_si128(_mm_cmpgt_epi32(first, half_strip), _mm_cmpgt_epi32(total, half_patch));
        __m128i flags = _mm_andnot_si128(loud, _mm_or_si128(_mm_set1_epi32(QUIET_TILE),
                                                _mm_andnot_si128(half_loud, _mm_set1_epi32(QUIET_HALF))));
        flags = _mm_packs_epi32(flags, flags);
        int result = _mm_cvtsi128_si32(_mm_packus_epi16(flags, flags));
        memcpy(quiet + tx, &result, 4);
        any |= result;
    }
#endif
    for (; tx < whole; tx++) {
        const uint8_t *a = row + 8 * tx;
        const unsigned first = quiet_strip_sum(a, a + src->stride);
        if (first > strip_limit) continue;
        unsigned sum = first;
        for (int j = 2; j < 8; j += 2) {
            const uint8_t *p = a + (size_t)j * src->stride;
            sum += quiet_strip_sum(p, p + src->stride);
        }
        quiet[tx] = quiet_patch(first, sum, strip_limit, patch_limit, half_budget);
        any |= quiet[tx];
    }
    return any;
}

static NAPA_NOINLINE int native_quiet_floors(const label_context *ctx, int ty, int tw, int th, uint8_t floor,
                                             const uint8_t *original, uint8_t *tiles, uint8_t *halves,
                                             int valid[4], int occupied[4]) {
    uint8_t *ring = ctx->scratch->calm;
    const int first = ty > 0 ? ty - 1 : ty, last = ty + 1 < th ? ty + 1 : ty;
    int any = 0;
    for (int r = first; r <= last; r++) {
        const int slot = r & 3;
        if (valid[slot] != r) {
            occupied[slot] = native_quiet_row(ctx->boxed_source, r, tw, ring + (size_t)slot * tw, ctx->quiet_budget);
            valid[slot] = r;
        }
        any |= occupied[slot];
    }
    if (!any) return 0;
    const uint8_t *up = ring + (size_t)(first & 3) * tw;
    const uint8_t *mid = ring + (size_t)(ty & 3) * tw;
    const uint8_t *dn = ring + (size_t)(last & 3) * tw;
    uint8_t *merged = ring + 4 * (size_t)tw;
    for (int x = 0; x < tw; x++) merged[x] = up[x] | mid[x] | dn[x];
    for (int x = 0; x < tw; x++) {
        const int left = x > 0 ? x - 1 : x, right = x + 1 < tw ? x + 1 : x;
        const uint8_t evidence = merged[left] | merged[x] | merged[right];
        tiles[x] = evidence & QUIET_TILE ? floor : original[x];
        halves[x] = evidence & QUIET_HALF ? floor : original[x];
    }
    return 1;
}

static size_t doubled_capacity(size_t cap, size_t need) {
    size_t grow = cap ? 2 * cap : 4096;
    while (grow < need) grow *= 2;
    return grow;
}

static NAPA_NOINLINE int reserve_contacts(const label_contacts *contacts, size_t most, int split) {
    if (*contacts->diag_n + most > *contacts->diag_capacity) {
        const size_t cap = doubled_capacity(*contacts->diag_capacity, *contacts->diag_n + most);
        int32_t *p = (int32_t *)grown(*contacts->diag, contacts->diag_capacity, cap, sizeof(int32_t));
        if (p == NULL) return -1;
        *contacts->diag = p;
    }
    if (split == 2 && *contacts->neck_n + most > *contacts->neck_capacity) {
        size_t cap = doubled_capacity(*contacts->neck_capacity, *contacts->neck_n + most), room;
        int32_t *p = (int32_t *)grown(*contacts->neck, &room, cap, sizeof(int32_t));
        if (p == NULL) return -1;
        *contacts->neck = p;
        p = (int32_t *)grown(*contacts->neck_root, contacts->neck_capacity, cap, sizeof(int32_t));
        if (p == NULL) return -1;
        *contacts->neck_root = p;
    }
    return 0;
}

static NAPA_FORCE_INLINE void fill_floor_row(const label_context *ctx, uint8_t *fl, int ry, int tw, int factor) {
    const int cols = ctx->floor_cols;
    const uint8_t *frow = ctx->floors + (size_t)ry * cols;
    for (int tx = 0; tx < tw;) {
        int rx = tx * TILE * factor / NAPA_REGION;
        int end = ((rx + 1) * NAPA_REGION + TILE * factor - 1) / (TILE * factor);
        if (end > tw || rx >= cols - 1) end = tw;
        memset(fl + tx, frow[rx < cols ? rx : cols - 1], (size_t)(end - tx));
        tx = end;
    }
}

static NAPA_FORCE_INLINE void gather_tile_row(const label_context *ctx, int lw, int lh, int ty,
                                              uint8_t *dst_rows, size_t dst_stride, int hint) {
    const int y0 = ty * TILE;
    const int y1 = y0 + TILE < lh ? y0 + TILE : lh;
    const int full_pairs = lw <= ctx->gather_sw / 2;
    const uint8_t *gsrc = ctx->gather_src;
    const size_t gpitch = ctx->gather_pitch;
    for (int y = y0; y < y1; y++) {
        uint8_t *dst = dst_rows + (size_t)(y - y0) * dst_stride;
        const uint8_t *src = gsrc + (size_t)(2 * y) * gpitch;
        if (full_pairs) {
            if (hint && y + 2 < lh) gather2_pf(dst, src, src + 4 * gpitch, lw, ctx->avx2);
            else gather2(dst, src, lw, ctx->avx2);
        } else {
            gather_row(dst, src, lw, 2, ctx->ssse3, ctx->avx2);
        }
        if (dst_stride > (size_t)lw) memset(dst + lw, 0, dst_stride - (size_t)lw);
    }
}

static NAPA_FORCE_INLINE int threshold_index_impl(const label_context *ctx, const label_contacts *contacts,
                                                  int lw, int lh, int factor, const int split, int shadow, const int hw,
                                                  int ty0, int ty1, int base, const int masked, const int fused) {
    const uint8_t *L = ctx->level;
    const size_t pitch = level_pitch(ctx, lw);
    const size_t ring_stride = ((size_t)lw + 63u) & ~(size_t)63u;
    const int gather_hint = fused && lw <= ctx->gather_sw / 2 && gather_pf_sized((size_t)ctx->gather_sw * (size_t)lh);
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    uint64_t masks[3][INDEX_WORDS];
    int32_t prefixes[3][INDEX_WORDS];
    uint64_t flags[2][INDEX_WORDS];
    uint64_t *pair_scratch[3] = {flags[0], flags[1], masks[2]};
    const int paired = !split && !shadow, lifted = masked && ctx->lifted;
    int n = 0, prev_y = -2, prev_start = 0, prev_end = 0;
    if (contacts) *contacts->diag_n = *contacts->neck_n = 0;
    int tw = (lw + TILE - 1) / TILE;
    int th = (lh + TILE - 1) / TILE;
    uint8_t *vmin = ctx->scratch->row_min, *vmax = ctx->scratch->row_max, *trow = ctx->scratch->row_thr;

    uint8_t *nlo = ctx->scratch->nb_lo, *nhi = ctx->scratch->nb_hi, *fl = ctx->scratch->nb_f;
    const uint8_t contrast_min = ctx->level_contrast_min;
    const int rows = ctx->floor_rows;
    if (ctx->floor_uniform) memset(fl, ctx->floors[0], (size_t)tw);
    int floor_row = -1, calm_valid[4] = {-1, -1, -1, -1}, occupied[4] = {0};
    const uint8_t *saved = ctx->level_extrema_in;
    const size_t tile_count = (size_t)tw * th;
    if (saved) base = 0;
    const int row_mask = saved ? INT32_MAX : 3;
    const uint8_t *tile_min = saved ? saved : ctx->scratch->tile_min;
    const uint8_t *tile_max = saved ? saved + tile_count : ctx->scratch->tile_max;
    const int half = !fused && ctx->level_half && !shadow, hw2 = (lw + 1) / 2, hh2 = (lh + 1) / 2;
    const size_t hs = half_row_bytes((size_t)lw);
    uint8_t *const hmin = ctx->scratch->half, *const hmax = hmin + 8 * hs;
    uint8_t *const ring = ctx->scratch->half;
    if (half)
        for (int r = ty0 > 0 ? 2 * ty0 - 2 : 0; r < 2 * ty0 + 2 && r < hh2; r++)
            half_row_minmax(L, lw, lh, r, hmin + (r & 7) * hs, hmax + (r & 7) * hs, ctx->avx2);
    if (!saved)
        for (int r = ty0 > 0 ? ty0 - 1 : 0; r <= ty0 && r < th; r++) {
            const size_t offset = (size_t)((r - base) & 3) * tw;
            uint8_t *tmin = ctx->scratch->tile_min + offset, *tmax = ctx->scratch->tile_max + offset;
            if (fused) {
                uint8_t *slot = ring + (size_t)((r & 1) * TILE) * ring_stride;
                const int rh = (r + 1) * TILE < lh ? TILE : lh - r * TILE;
                gather_tile_row(ctx, lw, lh, r, slot, ring_stride, gather_hint);
                tile_row_minmax(slot, ring_stride, lw, rh, 0, tw, vmin, vmax, tmin, tmax, ctx->avx2);
            } else if (half) {
                const int a = (2 * r) & 7, b = 2 * r + 1 < hh2 ? (2 * r + 1) & 7 : a;
                pair_extrema(hmin + a * hs, hmin + b * hs, hmax + a * hs, hmax + b * hs, hw2, tmin, tmax, ctx->avx2);
            } else tile_row_minmax(L, pitch, lw, lh, r, tw, vmin, vmax, tmin, tmax, ctx->avx2);
        }
    const uint8_t rfloor = ctx->rescue_floor ? ctx->rescue_floor : 255;
    const int filter_bridges = !fused && ctx->boxed_source && ctx->quiet_budget > QUIET_BASE_BUDGET;
    for (int ty = ty0; ty < ty1; ty++) {
        if (ctx->yield_pool != NULL && ty > ty0 && (ty & 3) == 0 && ty <= ctx->yield_limit &&
            pool_others_done(ctx->yield_pool)) {
            *ctx->yield_ty = ty;
            break;
        }
        const size_t next_slot = (size_t)((ty + 1 - base) & 3) * tw;
        uint8_t *tt = ctx->scratch->nb_t, *hthr = hmax + 8 * hs;
        if (ctx->contour_tiles) {
            tt = ctx->contour_tiles + (size_t)ty * tw;
            if (!paired) hthr = (uint8_t *)ctx->level_bits + (size_t)(2 * ty) * hs;
        }
        uint8_t *const ring_cur = fused ? ring + (size_t)((ty & 1) * TILE) * ring_stride : NULL;
        if (fused) {
            if (saved) {
                gather_tile_row(ctx, lw, lh, ty, ring_cur, ring_stride, gather_hint);
            } else if (ty + 1 < th) {
                uint8_t *tmin = ctx->scratch->tile_min + next_slot, *tmax = ctx->scratch->tile_max + next_slot;
                uint8_t *slot = ring + (size_t)(((ty + 1) & 1) * TILE) * ring_stride;
                const int rh = (ty + 2) * TILE < lh ? TILE : lh - (ty + 1) * TILE;
                gather_tile_row(ctx, lw, lh, ty + 1, slot, ring_stride, gather_hint);
                tile_row_minmax(slot, ring_stride, lw, rh, 0, tw, vmin, vmax, tmin, tmax, ctx->avx2);
            }
            if (ctx->gather_next) {
                const int next_lw = (lw + 1) / 2;
                const int full_next = next_lw <= lw / 2;
                uint8_t *ndst0 = ctx->gather_next + (size_t)(2 * ty) * (size_t)next_lw;
                if (full_next) gather2(ndst0, ring_cur, next_lw, ctx->avx2);
                else gather_row(ndst0, ring_cur, next_lw, 2, ctx->ssse3, ctx->avx2);
                if (ty * TILE + 2 < lh) {
                    uint8_t *ndst1 = ndst0 + next_lw;
                    if (full_next) gather2(ndst1, ring_cur + 2 * ring_stride, next_lw, ctx->avx2);
                    else gather_row(ndst1, ring_cur + 2 * ring_stride, next_lw, 2, ctx->ssse3, ctx->avx2);
                }
            }
        } else if (half && !saved && ty + 1 < th && 2 * ty + 3 < hh2) {
            const int a = (2 * ty + 2) & 7, b = (2 * ty + 3) & 7;
            uint8_t *tmin = ctx->scratch->tile_min + next_slot;
            uint8_t *tmax = ctx->scratch->tile_max + next_slot;
            tile_and_half_row_minmax(L, lw, lh, ty + 1, hmin + a * hs, hmax + a * hs, hmin + b * hs, hmax + b * hs,
                                     tmin, tmax, ctx->avx2);
        } else {
            if (half)
                for (int r = 2 * ty + 2; r < 2 * ty + 4 && r < hh2; r++)
                    half_row_minmax(L, lw, lh, r, hmin + (r & 7) * hs, hmax + (r & 7) * hs, ctx->avx2);
            if (!saved && ty + 1 < th) {
                uint8_t *tmin = ctx->scratch->tile_min + next_slot, *tmax = ctx->scratch->tile_max + next_slot;
                if (half) {
                    const int a = (2 * ty + 2) & 7, b = 2 * ty + 3 < hh2 ? (2 * ty + 3) & 7 : a;
                    pair_extrema(hmin + a * hs, hmin + b * hs, hmax + a * hs, hmax + b * hs, hw2, tmin, tmax, ctx->avx2);
                } else tile_row_minmax(L, pitch, lw, lh, ty + 1, tw, vmin, vmax, tmin, tmax, ctx->avx2);
            }
        }
        int ry = ty * TILE * factor / NAPA_REGION;
        ry = ry < rows ? ry : rows - 1;
        if (!ctx->floor_uniform && ry != floor_row) {
            floor_row = ry;
            fill_floor_row(ctx, fl, ry, tw, factor);
        }
        const size_t up = (size_t)(((ty > 0 ? ty - 1 : ty) - base) & row_mask) * tw;
        const size_t mid = (size_t)((ty - base) & row_mask) * tw;
        const size_t dn = (size_t)(((ty + 1 < th ? ty + 1 : ty) - base) & row_mask) * tw;
        const uint8_t *lo_up = tile_min + up, *lo_mid = tile_min + mid, *lo_dn = tile_min + dn;
        const uint8_t *hi_up = tile_max + up, *hi_mid = tile_max + mid, *hi_dn = tile_max + dn;
        if (ctx->level_extrema_out && !saved) {
            const size_t at = (size_t)ty * tw;
            memcpy(ctx->level_extrema_out + at, lo_mid, (size_t)tw);
            memcpy(ctx->level_extrema_out + tile_count + at, hi_mid, (size_t)tw);
        }
        int fl_dirty = 0;
        const uint8_t *tile_floors = fl, *half_floors = fl;
        if (ctx->boxed_source && native_quiet_floors(ctx, ty, tw, th, rfloor, fl, nlo, nhi, calm_valid, occupied)) {
            tile_floors = nlo;
            half_floors = nhi;
        }
        uint8_t any = 0, high_floor = 0;
        if (!shadow && !lifted) {
            const unsigned flags_t = tile_row_threshold_plain(lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn,
                                                              tile_floors, tt, tw, contrast_min, rfloor, ctx->avx2);
            any = (uint8_t)(flags_t & 1u);
            high_floor = (uint8_t)((flags_t >> 1) & 1u);
        } else {
            min3_max3(nlo + 1, nhi + 1, lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn, tw);
            nlo[0] = nlo[1], nhi[0] = nhi[1], nlo[tw + 1] = nlo[tw], nhi[tw + 1] = nhi[tw];
            for (int tx = 0; tx < tw; tx++) {
                uint8_t l = nlo[tx + 1], h = nhi[tx + 1];
                l = nlo[tx] < l ? nlo[tx] : l;
                l = nlo[tx + 2] < l ? nlo[tx + 2] : l;
                h = nhi[tx] > h ? nhi[tx] : h;
                h = nhi[tx + 2] > h ? nhi[tx + 2] : h;
                const int up_by = lifted ? ((h - l) * NAPA_FINE_LIFT + 8) >> 4 : (h - l + 2) >> 2;
                uint8_t t = (uint8_t)(h - l) >= fl[tx] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)(l + up_by) : 0;
                tt[tx] = t;
                any |= t;
                high_floor |= fl[tx] > rfloor;
            }
        }
        if (high_floor && !ctx->boxed_source) {
            if (!shadow) {
                min3_max3(nlo + 1, nhi + 1, lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn, tw);
                nlo[0] = nlo[1], nhi[0] = nhi[1], nlo[tw + 1] = nlo[tw], nhi[tw + 1] = nhi[tw];
            }
            fl_dirty = rescue_calm_tiles(L, pitch, lw, lh, ty, tw, th, shadow, half, contrast_min, rfloor, ctx->rescue_delta,
                                         nlo, nhi, fl, tt, ctx->scratch->calm, ctx->scratch->calm + 4 * (size_t)tw,
                                         calm_valid);
            if (fl_dirty) any = 1;
        }
        if (masked && any) {
            const uint8_t *keep = ctx->tile_mask + (size_t)ty * tw;
            any = 0;
            for (int tx = 0; tx < tw; tx++) any |= tt[tx] &= keep[tx];
        }

        int y0 = ty * TILE;
        int y1 = y0 + TILE < lh ? y0 + TILE : lh;
#ifdef NAPA_NEON64_LE
        const int direct_tiles = paired && !half && !ctx->contour_tiles && (lw & 3) == 0;
        int trow_ready = 0;
#else
        const int direct_tiles = 0;
#endif
        if (any && half) {
            const int r0 = 2 * ty, has_two = r0 + 1 < hh2;
            const int u = (r0 > 0 ? r0 - 1 : r0) & 7;
            const int m0 = r0 & 7;
            const int m1 = (has_two ? r0 + 1 : r0) & 7;
            const int d = (r0 + 2 < hh2 ? r0 + 2 : has_two ? r0 + 1 : r0) & 7;
            half_rows_threshold(hmin + u * hs, hmin + m0 * hs, hmin + m1 * hs, hmin + d * hs,
                                hmax + u * hs, hmax + m0 * hs, hmax + m1 * hs, hmax + d * hs,
                                tt, half_floors, hthr, hthr + hs, hw2, has_two, contrast_min, ctx->limit_half_cap, ctx->avx2);
        } else if (any && direct_tiles) {
            const int pad = ((lw + 63) / 64) * 16 - tw;
            if (pad > 0) memset(tt + tw, 0, (size_t)pad);
        } else if (any) {
            expand4(trow, tt, tw);
            memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
        } else if (half && ctx->contour_tiles && !paired) {
            const int r0 = 2 * ty;
            memset(hthr, 0, (size_t)(r0 + 1 < hh2 ? 2 * hs : hs));
        }
        if (fl_dirty) {
            if (ctx->floor_uniform) memset(fl, ctx->floors[0], (size_t)tw);
            else floor_row = -1;
        }
        if (!any) continue;
        if (paired) {
            const int words = (lw + 63) / 64, stride = words + 1;
            for (int y = y0; y < y1; y += 2) {
                const int has_bottom = y + 1 < y1, side = (y >> 1) & 1;
                uint64_t *top = ctx->level_bits + (size_t)y * stride;
                if (fused) {
                    const uint8_t *r0 = ring_cur + (size_t)(y - y0) * ring_stride;
#if defined(NAPA_NEON64_LE) || defined(NAPA_SSE2)
                    if (has_bottom) {
#ifdef NAPA_NEON64_LE
                        if (direct_tiles) dark_bits_pair_tiles(r0, r0 + ring_stride, tt, lw, top, top + stride);
                        else dark_bits_pair(r0, r0 + ring_stride, trow, lw, top, top + stride);
#else
                        dark_bits_pair_x86(r0, r0 + ring_stride, trow, lw, top, top + stride, ctx->avx2);
#endif
                        top[words] = top[stride + words] = 0;
                    } else
#endif
                    {
#ifdef NAPA_NEON64_LE
                        if (direct_tiles && !trow_ready) {
                            expand4(trow, tt, tw);
                            memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
                            trow_ready = 1;
                        }
#endif
                        dark_bits(r0, trow, lw, top, ctx->avx2);
                        top[words] = 0;
                        if (has_bottom) {
                            dark_bits(r0 + ring_stride, trow, lw, top + stride, ctx->avx2);
                            top[stride + words] = 0;
                        }
                    }
                } else if (half) {
                    const uint8_t *thresholds = hthr + ((y - y0) >> 1) * hs;
                    level_pair_bits_half(ctx, L, lw, lh, y, has_bottom, thresholds, top, stride);
                    if (filter_bridges) {
                        filter_boxed_bridges(ctx, lw, lh, y, thresholds, top);
                        if (has_bottom) filter_boxed_bridges(ctx, lw, lh, y + 1, thresholds, top + stride);
                    }
                } else {
#if defined(NAPA_NEON64_LE) || defined(NAPA_SSE2)
                    if (has_bottom &&
#ifdef NAPA_NEON64_LE
                        (direct_tiles ? level_pair_row_bits_tiles(ctx, L, lw, lh, y, tt, top, top + stride)
                                      : level_pair_row_bits(ctx, L, lw, lh, y, trow, top, top + stride))
#else
                        level_pair_row_bits(ctx, L, lw, lh, y, trow, top, top + stride)
#endif
                        ) {
                        top[words] = top[stride + words] = 0;
                    } else
#endif
                    {
#ifdef NAPA_NEON64_LE
                        if (direct_tiles && !trow_ready) {
                            expand4(trow, tt, tw);
                            memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
                            trow_ready = 1;
                        }
#endif
                        level_row_bits(ctx, L, lw, lh, y, trow, top);
                        top[words] = 0;
                        if (has_bottom) {
                            level_row_bits(ctx, L, lw, lh, y + 1, trow, top + stride);
                            top[stride + words] = 0;
                        }
                    }
                }
                row_link *rank = ctx->scratch->pair_rank + (size_t)side * (lw / 2 + 2);
                const row_link *prank = prev_y == y - 1 ? ctx->scratch->pair_rank + (size_t)(side ^ 1) * (lw / 2 + 2) : NULL;
#ifdef NAPA_SSSE3_DISPATCH
                if (hw) {
#ifndef NAPA_MSVC
                    if (ctx->popcnt & 2)
                        n = label_row_pair_x86_bmi2(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                                    masks[side], prefixes[side], masks[side ^ 1], prefixes[side ^ 1],
                                                    pair_scratch, prefixes[2]);
                    else
#endif
                        n = label_row_pair_x86(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                               masks[side], prefixes[side], masks[side ^ 1], prefixes[side ^ 1],
                                               pair_scratch, prefixes[2]);
                } else {
                    n = label_row_pair(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                       masks[side], prefixes[side], pair_scratch, prefixes[2]);
                }
#elif defined(NAPA_NEON64_LE)
                n = label_row_pair_neon(ctx, lw, lh, factor, y, has_bottom, n, prank, rank, masks, prefixes, side,
                                        pair_scratch);
#else
                n = label_row_pair(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                   masks[side], prefixes[side], pair_scratch, prefixes[2]);
#endif
                prev_y = y + has_bottom;
            }
            continue;
        }
        uint64_t *bits = ctx->scratch->row_bits;
        for (int y = y0; y < y1; y++) {
            if (half && !((y - y0) & 1)) {
                expand2(trow, hthr + ((y - y0) >> 1) * hs, hw2);
                memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
            }
            level_row_bits(ctx, L, lw, lh, y, trow, bits);
            if (half && filter_bridges)
                filter_boxed_bridges(ctx, lw, lh, y, hthr + ((y - y0) >> 1) * hs, bits);
            if (!split) index_edges(bits, bits, (lw + 63) / 64, masks[y & 1], prefixes[y & 1], hw);
            int start = n;
            if (!split && prev_y == y - 1 && prev_start < prev_end)
                n = extract_labeled_runs(ctx, bits, lw, lh, factor, y, n, prev_start,
                                        masks[(y & 1) ^ 1], prefixes[(y & 1) ^ 1], shadow, hw);
            else n = extract_runs(bits, lw, y, R, n);
            if (split || prev_y != y - 1 || prev_start == prev_end)
                for (int i = start; i < n; i++) P[i] = i;
            if (prev_y == y - 1 && split) {
                size_t most = 2 * ((size_t)(prev_end - prev_start) + (size_t)(n - start));
                if (reserve_contacts(contacts, most, split) != 0) return -1;
                if (split == 2) join_rows(ctx, contacts, prev_start, prev_end, start, n, 2, lw, lh, factor, shadow);
                else join_rows(ctx, contacts, prev_start, prev_end, start, n, 1, lw, lh, factor, shadow);
            }
            prev_y = y, prev_start = start, prev_end = n;
        }
    }
    return n;
}
static int threshold_index_generic(const label_context *ctx, const label_contacts *contacts,
                                   int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
    if (!split && !shadow) {
        if (ctx->gather_src) return threshold_index_impl(ctx, contacts, lw, lh, factor, 0, 0, 0, ty0, ty1, base, 0, 1);
        return threshold_index_impl(ctx, contacts, lw, lh, factor, 0, 0, 0, ty0, ty1, base, 0, 0);
    }
    return threshold_index_impl(ctx, contacts, lw, lh, factor, split, shadow, 0, ty0, ty1, base, 0, 0);
}
#ifdef NAPA_SSSE3_DISPATCH
NAPA_TARGET("popcnt") static NAPA_NOINLINE int threshold_index_popcnt(const label_context *ctx, const label_contacts *contacts,
                                   int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
    if (!split && !shadow) {
        if (ctx->gather_src) return threshold_index_impl(ctx, contacts, lw, lh, factor, 0, 0, 1, ty0, ty1, base, 0, 1);
        return threshold_index_impl(ctx, contacts, lw, lh, factor, 0, 0, 1, ty0, ty1, base, 0, 0);
    }
    return threshold_index_impl(ctx, contacts, lw, lh, factor, split, shadow, 1, ty0, ty1, base, 0, 0);
}
#endif
static int threshold_context(const label_context *ctx, const label_contacts *contacts,
                                   int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
#ifdef NAPA_SSSE3_DISPATCH
    if (ctx->popcnt) return threshold_index_popcnt(ctx, contacts, lw, lh, factor, split, shadow, ty0, ty1, base);
#endif
    return threshold_index_generic(ctx, contacts, lw, lh, factor, split, shadow, ty0, ty1, base);
}

static int threshold_masked_generic(const label_context *ctx, int lw, int lh, int ty0, int ty1, int base) {
    return threshold_index_impl(ctx, NULL, lw, lh, 1, 0, 0, 0, ty0, ty1, base, 1, 0);
}
#ifdef NAPA_SSSE3_DISPATCH
NAPA_TARGET("popcnt") static NAPA_NOINLINE int threshold_masked_popcnt(const label_context *ctx, int lw, int lh,
                                                                     int ty0, int ty1, int base) {
    return threshold_index_impl(ctx, NULL, lw, lh, 1, 0, 0, 1, ty0, ty1, base, 1, 0);
}
#endif
static int threshold_masked(const label_context *ctx, int lw, int lh, int ty0, int ty1, int base) {
#ifdef NAPA_SSSE3_DISPATCH
    if (ctx->popcnt) return threshold_masked_popcnt(ctx, lw, lh, ty0, ty1, base);
#endif
    return threshold_masked_generic(ctx, lw, lh, ty0, ty1, base);
}
