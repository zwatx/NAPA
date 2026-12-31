/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
static inline int32_t find_root(int32_t *P, int32_t i) {
    while (P[i] != i) {
        P[i] = P[P[i]];
        i = P[i];
    }
    return i;
}

/* Always link larger root under smaller so a component's root is its earliest run. */
static NAPA_FORCE_INLINE void union_roots(int32_t *P, int32_t a, int32_t b) {
    const int32_t ra = find_root(P, a), rb = find_root(P, b);
    if (ra < rb) P[rb] = ra;
    else if (rb < ra) P[ra] = rb;
}

static NAPA_FORCE_INLINE int filled_corner_contact(const uint8_t *L, size_t pitch, int w, int h, int y, int x,
                                                   int upper_left_dark, int floor) {
    if (x < 1 || x + 2 >= w || y < 2 || y + 1 >= h) return 0;
    int a = L[(size_t)(y - 1) * pitch + x], b = L[(size_t)(y - 1) * pitch + x + 1];
    int c = L[(size_t)y * pitch + x], d = L[(size_t)y * pitch + x + 1];
    int dark1 = upper_left_dark ? a : b, dark2 = upper_left_dark ? d : c;
    int white1 = upper_left_dark ? b : a, white2 = upper_left_dark ? c : d;
    int dark = dark1 > dark2 ? dark1 : dark2;
    int white = white1 < white2 ? white1 : white2;
    if (white - dark < floor) return 0;
    int limit = dark;
    int ax = upper_left_dark ? x : x + 1;
    int bx = upper_left_dark ? x + 1 : x;
    int da = upper_left_dark ? -1 : 1, db = -da;
    return L[(size_t)(y - 1) * pitch + ax + da] <= limit &&
           L[(size_t)(y - 2) * pitch + ax] <= limit &&
           L[(size_t)(y - 2) * pitch + ax + da] <= limit &&
           L[(size_t)y * pitch + bx + db] <= limit &&
           L[(size_t)(y + 1) * pitch + bx] <= limit &&
           L[(size_t)(y + 1) * pitch + bx + db] <= limit;
}

static NAPA_FORCE_INLINE int filled_corner_contact_step2(const uint8_t *src, size_t pitch, int w, int h, int y, int x,
                                                         int upper_left_dark, int floor) {
    if (x < 1 || x + 2 >= w || y < 2 || y + 1 >= h) return 0;
    const size_t p2 = 2 * pitch;
    const int x2 = 2 * x;
    int a = src[(size_t)(y - 1) * p2 + x2], b = src[(size_t)(y - 1) * p2 + x2 + 2];
    int c = src[(size_t)y * p2 + x2], d = src[(size_t)y * p2 + x2 + 2];
    int dark1 = upper_left_dark ? a : b, dark2 = upper_left_dark ? d : c;
    int white1 = upper_left_dark ? b : a, white2 = upper_left_dark ? c : d;
    int dark = dark1 > dark2 ? dark1 : dark2;
    int white = white1 < white2 ? white1 : white2;
    if (white - dark < floor) return 0;
    int limit = dark;
    int ax = upper_left_dark ? x2 : x2 + 2;
    int bx = upper_left_dark ? x2 + 2 : x2;
    int da = upper_left_dark ? -2 : 2, db = -da;
    return src[(size_t)(y - 1) * p2 + ax + da] <= limit &&
           src[(size_t)(y - 2) * p2 + ax] <= limit &&
           src[(size_t)(y - 2) * p2 + ax + da] <= limit &&
           src[(size_t)y * p2 + bx + db] <= limit &&
           src[(size_t)(y + 1) * p2 + bx] <= limit &&
           src[(size_t)(y + 1) * p2 + bx + db] <= limit;
}

static NAPA_FORCE_INLINE size_t level_pitch(const label_context *ctx, int lw) {
    return ctx->borrowed ? ctx->borrowed : (size_t)lw;
}

static label_context label_context_for(napa_detector *det) {
    label_context ctx = {
        .level = det->level_view ? det->level_view : det->level,
        .borrowed = det->level_view ? det->level_view_pitch : 0,
        .gather_src = det->gather_src, .gather_pitch = det->gather_pitch,
        .gather_sw = det->gather_sw, .gather_next = det->gather_next,
        .floors = det->floors,
        .floor_cols = det->floor_cols, .floor_rows = det->floor_rows, .floor_uniform = det->floor_uniform,
        .level_contrast_min = det->level_contrast_min, .rescue_floor = det->rescue_floor, .rescue_delta = det->rescue_delta,
        .level_half = det->level_half, .limit_half_cap = det->limit_half_cap,
        .boxed_source = det->boxed_source, .quiet_budget = det->quiet_budget,
        .contour_tiles = det->contour_width ? det->contour_tiles : NULL,
        .level_extrema_in = det->level_extrema_in, .level_extrema_out = det->level_extrema_out,
        .runs = det->runs, .parent = det->parent, .scratch = &det->scratch, .level_bits = det->level_bits,
        .ssse3 = det->ssse3, .popcnt = det->popcnt, .avx2 = det->avx2
    };
    return ctx;
}

static label_contacts label_contacts_for(napa_detector *det) {
    label_contacts contacts = {
        &det->diag, &det->neck, &det->neck_root,
        &det->diag_n, &det->neck_n, &det->diag_capacity, &det->neck_capacity
    };
    return contacts;
}

static NAPA_FORCE_INLINE int corner_contact_at(const label_context *ctx, int lw, int lh, int factor, int x, int y,
                                               int left) {
    int floor = ctx->floors[0];
    if (!ctx->floor_uniform) {
        int cols = ctx->floor_cols, rows = ctx->floor_rows;
        int x0 = (x / TILE) * TILE * factor / NAPA_REGION;
        int x1 = ((x + 1) / TILE) * TILE * factor / NAPA_REGION;
        int y0 = ((y - 1) / TILE) * TILE * factor / NAPA_REGION;
        int y1 = (y / TILE) * TILE * factor / NAPA_REGION;
        if (x0 >= cols) x0 = cols - 1;
        if (x1 >= cols) x1 = cols - 1;
        if (y0 >= rows) y0 = rows - 1;
        if (y1 >= rows) y1 = rows - 1;
        const uint8_t *up = ctx->floors + (size_t)y0 * cols;
        const uint8_t *dn = ctx->floors + (size_t)y1 * cols;
        floor = up[x0] > up[x1] ? up[x0] : up[x1];
        if (dn[x0] > floor) floor = dn[x0];
        if (dn[x1] > floor) floor = dn[x1];
    }
    if (ctx->rescue_floor && floor > ctx->rescue_floor) floor = ctx->rescue_floor;
    if (ctx->gather_src)
        return filled_corner_contact_step2(ctx->gather_src, ctx->gather_pitch, lw, lh, y, x, left, floor);
    return filled_corner_contact(ctx->level, level_pitch(ctx, lw), lw, lh, y, x, left, floor);
}

static NAPA_NOINLINE int separate_corner_contact(const label_context *ctx, int lw, int lh, int factor, int a, int b) {
    const napa_run *R = ctx->runs;
    if (R[a].x1 <= R[a].x0 || R[b].x1 <= R[b].x0) return 0;
    int left = R[a].x1 + 1 == R[b].x0;
    return corner_contact_at(ctx, lw, lh, factor, left ? R[b].x0 - 1 : R[b].x1, R[b].y, left);
}

static NAPA_FORCE_INLINE int bit_at(const uint64_t *bits, int x) { return (int)(bits[x >> 6] >> (x & 63)) & 1; }

static NAPA_NOINLINE int separate_bit_contact(const label_context *ctx, int lw, int lh, int factor,
                                              const uint64_t *upper, const uint64_t *lower, int x, int y, int left) {
    const uint64_t *ends = left ? upper : lower, *starts = left ? lower : upper;
    if (x < 1 || x + 2 >= lw || !bit_at(ends, x - 1) || !bit_at(starts, x + 2)) return 0;
    return corner_contact_at(ctx, lw, lh, factor, x, y, left);
}

static NAPA_FORCE_INLINE void join_rows(const label_context *ctx, const label_contacts *contacts, int a, int a_end,
                                        int b, int b_end, const int split, int lw, int lh, int factor, int shadow) {
    const napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    while (a < a_end && b < b_end) {
        if (R[a].x1 + 1 < R[b].x0) {
            a++;
        } else if (R[b].x1 + 1 < R[a].x0) {
            b++;
        } else if (split && !shadow && (R[a].x1 + 1 == R[b].x0 || R[b].x1 + 1 == R[a].x0) &&
                   separate_corner_contact(ctx, lw, lh, factor, a, b)) {
            if (R[a].x1 < R[b].x1) a++;
            else b++;
        } else if (split == 2 ? (R[a].x1 < R[b].x1 ? R[a].x1 : R[b].x1) <= (R[a].x0 > R[b].x0 ? R[a].x0 : R[b].x0)
                              : split && (R[a].x1 + 1 == R[b].x0 || R[b].x1 + 1 == R[a].x0)) {
            int corner = R[a].x1 + 1 == R[b].x0 || R[b].x1 + 1 == R[a].x0;
            int32_t *pairs = corner ? *contacts->diag : *contacts->neck;
            size_t *count = corner ? contacts->diag_n : contacts->neck_n;
            pairs[(*count)++] = a;
            pairs[(*count)++] = b;
            if (R[a].x1 < R[b].x1) a++;
            else b++;
        } else {
            if (P[b] == b) P[b] = P[a];
            else if (P[b] != P[a]) union_roots(P, a, b);
            if (R[a].x1 < R[b].x1) a++;
            else b++;
        }
    }
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_NOINLINE int tile_row_minmax_avx2(const uint8_t *const *row, int lw, uint8_t *tmin,
                                                                 uint8_t *tmax) {
    const __m256i low = _mm256_set1_epi32(0xff), order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const int remainder = lw & 124;
    int x = 0;
    for (int next = remainder ? remainder : 128; x + 128 <= lw; x = next, next += 128) {
        __m256i lo[4], hi[4];
        for (int c = 0; c < 4; c++) {
            const int at = x + 32 * c;
            __m256i a = _mm256_loadu_si256((const __m256i *)(row[0] + at)), b = _mm256_loadu_si256((const __m256i *)(row[1] + at));
            __m256i d = _mm256_loadu_si256((const __m256i *)(row[2] + at)), e = _mm256_loadu_si256((const __m256i *)(row[3] + at));
            __m256i mn = _mm256_min_epu8(_mm256_min_epu8(a, b), _mm256_min_epu8(d, e));
            __m256i mx = _mm256_max_epu8(_mm256_max_epu8(a, b), _mm256_max_epu8(d, e));
            mn = _mm256_min_epu8(mn, _mm256_srli_epi32(mn, 8));
            mx = _mm256_max_epu8(mx, _mm256_srli_epi32(mx, 8));
            lo[c] = _mm256_and_si256(_mm256_min_epu8(mn, _mm256_srli_epi32(mn, 16)), low);
            hi[c] = _mm256_and_si256(_mm256_max_epu8(mx, _mm256_srli_epi32(mx, 16)), low);
        }
        __m256i l = _mm256_packus_epi16(_mm256_packs_epi32(lo[0], lo[1]), _mm256_packs_epi32(lo[2], lo[3]));
        __m256i h = _mm256_packus_epi16(_mm256_packs_epi32(hi[0], hi[1]), _mm256_packs_epi32(hi[2], hi[3]));
        _mm256_storeu_si256((__m256i *)(tmin + x / 4), _mm256_permutevar8x32_epi32(l, order));
        _mm256_storeu_si256((__m256i *)(tmax + x / 4), _mm256_permutevar8x32_epi32(h, order));
    }
    NAPA_AVX2_LEAVE();
    return x;
}
#endif

static void tile_row_minmax(const uint8_t *L, size_t lstride, int lw, int lh, int ty, int tw, uint8_t *vmin,
                            uint8_t *vmax, uint8_t *tmin, uint8_t *tmax, int avx2) {
    int y0 = ty * TILE;
    int y1 = y0 + TILE < lh ? y0 + TILE : lh;
    int x = 0;
    (void)avx2;
#ifdef NAPA_SSE2
    const uint8_t *row[TILE];
    for (int k = 0; k < TILE; k++) row[k] = L + (size_t)(y0 + (y0 + k < y1 ? k : 0)) * lstride;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2 && lw >= 128) x = tile_row_minmax_avx2(row, lw, tmin, tmax);
#endif
    const __m128i low = _mm_set1_epi32(0xff);
    const int remainder = lw & 60;
    for (int next = remainder ? remainder : 64; x + 64 <= lw; x = next, next += 64) {
        __m128i lo[4], hi[4];
        for (int c = 0; c < 4; c++) {
            const int at = x + 16 * c;
            __m128i a = _mm_loadu_si128((const __m128i *)(row[0] + at)), b = _mm_loadu_si128((const __m128i *)(row[1] + at));
            __m128i d = _mm_loadu_si128((const __m128i *)(row[2] + at)), e = _mm_loadu_si128((const __m128i *)(row[3] + at));
            __m128i mn = _mm_min_epu8(_mm_min_epu8(a, b), _mm_min_epu8(d, e));
            __m128i mx = _mm_max_epu8(_mm_max_epu8(a, b), _mm_max_epu8(d, e));
            mn = _mm_min_epu8(mn, _mm_srli_epi32(mn, 8));
            mx = _mm_max_epu8(mx, _mm_srli_epi32(mx, 8));
            lo[c] = _mm_and_si128(_mm_min_epu8(mn, _mm_srli_epi32(mn, 16)), low);
            hi[c] = _mm_and_si128(_mm_max_epu8(mx, _mm_srli_epi32(mx, 16)), low);
        }
        _mm_storeu_si128((__m128i *)(tmin + x / 4),
                         _mm_packus_epi16(_mm_packs_epi32(lo[0], lo[1]), _mm_packs_epi32(lo[2], lo[3])));
        _mm_storeu_si128((__m128i *)(tmax + x / 4),
                         _mm_packus_epi16(_mm_packs_epi32(hi[0], hi[1]), _mm_packs_epi32(hi[2], hi[3])));
    }
    if (x >= lw) return;
#elif defined(NAPA_NEON64)
    const uint8_t *row[TILE], *ahead[TILE];
    for (int k = 0; k < TILE; k++) {
        row[k] = L + (size_t)(y0 + (y0 + k < y1 ? k : 0)) * lstride;
        ahead[k] = L + (size_t)(y1 + k < lh ? y1 + k : lh - 1) * lstride;
    }
    const int do_pf = GATHER_HINTS && y1 < lh;
    for (; x + 64 <= lw; x += 64) {
        if (do_pf)
            for (int k = 0; k < TILE; k++) NAPA_PREFETCH_KEEP(ahead[k] + x);
        uint8x16_t mn[4], mx[4];
        for (int c = 0; c < 4; c++) {
            const int at = x + 16 * c;
            uint8x16_t a = vld1q_u8(row[0] + at), b = vld1q_u8(row[1] + at);
            uint8x16_t d = vld1q_u8(row[2] + at), e = vld1q_u8(row[3] + at);
            mn[c] = vminq_u8(vminq_u8(a, b), vminq_u8(d, e));
            mx[c] = vmaxq_u8(vmaxq_u8(a, b), vmaxq_u8(d, e));
        }
        vst1q_u8(tmin + x / 4, vpminq_u8(vpminq_u8(mn[0], mn[1]), vpminq_u8(mn[2], mn[3])));
        vst1q_u8(tmax + x / 4, vpmaxq_u8(vpmaxq_u8(mx[0], mx[1]), vpmaxq_u8(mx[2], mx[3])));
    }
    if (x >= lw) return;
#endif
    const int n = lw - x, tiles = tw - x / TILE;
    memcpy(vmin, L + (size_t)y0 * lstride + x, (size_t)n);
    memcpy(vmax, L + (size_t)y0 * lstride + x, (size_t)n);
    for (int y = y0 + 1; y < y1; y++) {
        const uint8_t *src = L + (size_t)y * lstride + x;
        for (int i = 0; i < n; i++) {
            uint8_t v = src[i];
            vmin[i] = v < vmin[i] ? v : vmin[i];
            vmax[i] = v > vmax[i] ? v : vmax[i];
        }
    }
    for (int i = n; i < TILE * tiles; i++) vmin[i] = vmin[n - 1], vmax[i] = vmax[n - 1];
    for (int t = 0; t < tiles; t++) {
        const uint8_t *a = vmin + 4 * t, *b = vmax + 4 * t;
        tmin[x / TILE + t] = min_u8(min_u8(a[0], a[1]), min_u8(a[2], a[3]));
        tmax[x / TILE + t] = max_u8(max_u8(b[0], b[1]), max_u8(b[2], b[3]));
    }
}

static void min3_max3(uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi, const uint8_t *a, const uint8_t *b,
                      const uint8_t *c, const uint8_t *d, const uint8_t *e, const uint8_t *f, int n) {
    for (int i = 0; i < n; i++) {
        uint8_t l = b[i], h = e[i];
        l = a[i] < l ? a[i] : l;
        l = c[i] < l ? c[i] : l;
        h = d[i] > h ? d[i] : h;
        h = f[i] > h ? f[i] : h;
        lo[i] = l;
        hi[i] = h;
    }
}

#ifdef NAPA_SSSE3_DISPATCH
#define INDEX_POPCOUNT(hw, x) ((hw) ? NAPA_HW_POPCOUNT64(x) : napa_popcount64(x))
#else
#define INDEX_POPCOUNT(hw, x) ((void)(hw), napa_popcount64(x))
#endif
enum { INDEX_WORDS = (NAPA_MAX_SIDE + 63) / 64 + 2 };

static NAPA_FORCE_INLINE void index_edges(const uint64_t *a, const uint64_t *b, int words, uint64_t *mask,
                                          int32_t *prefix, const int hw) {
    uint64_t carry = 0;
    int count = 0;
    for (int w = 0; w < words; w++) {
        uint64_t x = a[w] | b[w], e = x ^ ((x << 1) | carry);
        carry = x >> 63;
        mask[w] = e;
        count += INDEX_POPCOUNT(hw, e);
        prefix[w] = count;
    }
    mask[words] = 0;
    prefix[words] = count;
}

static NAPA_FORCE_INLINE int edges_before(const uint64_t *mask, const int32_t *prefix, int q, const int hw) {
    return prefix[q >> 6] - INDEX_POPCOUNT(hw, mask[q >> 6] >> (q & 63));
}

static NAPA_FORCE_INLINE void label_indexed_run(const label_context *ctx, int lw, int lh, int factor, int b,
                                                int prev_start, const uint64_t *mask, const int32_t *prefix, int shadow,
                                                int hw) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    int f = prev_start + (edges_before(mask, prefix, R[b].x0, hw) >> 1);
    int g = prev_start + ((edges_before(mask, prefix, R[b].x1 + 2, hw) + 1) >> 1);
    if (!shadow && f < g) {
        if (R[f].x1 + 1 == R[b].x0 && separate_corner_contact(ctx, lw, lh, factor, f, b)) f++;
        if (f < g && R[g - 1].x0 == R[b].x1 + 1 && separate_corner_contact(ctx, lw, lh, factor, g - 1, b)) g--;
    }
    P[b] = f < g ? P[f] : b;
    for (int a = f + 1; a < g; a++)
        if (P[b] != P[a]) union_roots(P, a, b);
}

static NAPA_FORCE_INLINE int extract_labeled_runs(const label_context *ctx, const uint64_t *bits,
                                                  int lw, int lh, int factor, int y, int n, int prev_start,
                                                  const uint64_t *mask, const int32_t *prefix, const int shadow, int hw) {
    napa_run *R = ctx->runs;
    int open = 0, x0 = 0;
    for (int w = 0; w * 64 < lw; w++) {
        uint64_t edges = bits[w] ^ ((bits[w] << 1) | (uint64_t)open);
        while (edges) {
            int bit = napa_ctz64(edges);
            edges &= edges - 1;
            if (!open) {
                x0 = 64 * w + bit, open = 1;
            } else {
                R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(64 * w + bit - 1), R[n].y = (uint16_t)y;
                label_indexed_run(ctx, lw, lh, factor, n, prev_start, mask, prefix, shadow, hw);
                n++, open = 0;
            }
        }
    }
    if (open) {
        R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(lw - 1), R[n].y = (uint16_t)y;
        label_indexed_run(ctx, lw, lh, factor, n, prev_start, mask, prefix, shadow, hw);
        n++;
    }
    return n;
}

static NAPA_FORCE_INLINE void level_row_bits(const label_context *ctx, const uint8_t *L, int lw, int lh, int y,
                                             const uint8_t *trow, uint64_t *bits) {
    const size_t pitch = level_pitch(ctx, lw);
    const uint8_t *row = L + (size_t)y * pitch;
    if (ctx->borrowed && (size_t)(lh - 1 - y) * pitch + (size_t)lw < ((size_t)lw + 63) / 64 * 64) {
        int whole = lw & ~63;
        uint8_t tail[64] = {0};
        memcpy(tail, row + whole, (size_t)(lw - whole));
        dark_bits(row, trow, whole, bits, ctx->avx2);
        dark_bits(tail, trow + whole, 64, bits + whole / 64, ctx->avx2);
    } else dark_bits(row, trow, lw, bits, ctx->avx2);
}

#if defined(NAPA_NEON64_LE) || defined(NAPA_SSE2)
static NAPA_FORCE_INLINE int level_pair_row_bits(const label_context *ctx, const uint8_t *L, int lw, int lh, int y,
                                                 const uint8_t *trow, uint64_t *top, uint64_t *bot) {
    const size_t pitch = level_pitch(ctx, lw);
    if (ctx->borrowed && (size_t)(lh - 2 - y) * pitch + (size_t)lw < ((size_t)lw + 63) / 64 * 64) return 0;
#ifdef NAPA_NEON64_LE
    dark_bits_pair(L + (size_t)y * pitch, L + (size_t)(y + 1) * pitch, trow, lw, top, bot);
#else
    dark_bits_pair_x86(L + (size_t)y * pitch, L + (size_t)(y + 1) * pitch, trow, lw, top, bot, ctx->avx2);
#endif
    return 1;
}
#endif

#ifdef NAPA_NEON64_LE
static NAPA_FORCE_INLINE int level_pair_row_bits_tiles(const label_context *ctx, const uint8_t *L, int lw, int lh,
                                                       int y, const uint8_t *tt, uint64_t *top, uint64_t *bot) {
    const size_t pitch = level_pitch(ctx, lw);
    if (ctx->borrowed && (size_t)(lh - 2 - y) * pitch + (size_t)lw < ((size_t)lw + 63) / 64 * 64) return 0;
    dark_bits_pair_tiles(L + (size_t)y * pitch, L + (size_t)(y + 1) * pitch, tt, lw, top, bot);
    return 1;
}
#endif

static NAPA_NOINLINE void filter_boxed_bridges(const label_context *ctx, int lw, int lh, int y,
                                               const uint8_t *half_thr, uint64_t *bits) {
    const image_view *src = ctx->boxed_source;
    if (y == 0 || y + 1 >= lh || 2 * y + 1 >= src->h) return;
    const uint8_t *row = ctx->level + (size_t)y * lw;
    const uint8_t *native = src->p + (size_t)(2 * y) * src->stride;
    const int end = src->w / 2 < lw - 1 ? src->w / 2 : lw - 1;
    for (int w = 0; 64 * w < end; w++) {
        uint64_t dark = bits[w];
        uint64_t pairs = dark & (dark >> 1) & UINT64_C(0x5555555555555555);
        for (uint64_t possible = dark & ~(pairs | (pairs << 1)); possible; possible &= possible - 1) {
            int x = 64 * w + napa_ctz64(possible);
            if (x == 0 || x >= end) continue;
            const int t = half_thr[x / 2];
            const uint8_t *p = row + x;
            if (p[-1] < t || p[1] < t || p[-lw] < t || p[lw] < t) continue;
            int diagonals = (p[-lw - 1] < t) + (p[-lw + 1] < t) + (p[lw - 1] < t) + (p[lw + 1] < t);
            if (diagonals < 2) continue;
            const uint8_t *a = native + 2 * x, *b = a + src->stride;
            if ((a[0] < t) + (a[1] < t) + (b[0] < t) + (b[1] < t) < 3)
                bits[w] &= ~(UINT64_C(1) << (x & 63));
        }
    }
}

static NAPA_FORCE_INLINE void level_pair_bits_half(const label_context *ctx, const uint8_t *L, int lw, int lh, int y,
                                                   int has_bottom, const uint8_t *hthr, uint64_t *top, int stride) {
    assert(!ctx->borrowed);
    const int words = (lw + 63) / 64;
    if (has_bottom) {
        dark_bits_half_pair(L + (size_t)y * lw, L + (size_t)(y + 1) * lw, hthr, lw, top, top + stride, ctx->avx2);
        top[words] = 0;
        top[stride + words] = 0;
        return;
    }
    uint8_t *trow = ctx->scratch->row_thr;
    const int tw = (lw + TILE - 1) / TILE, hw2 = (lw + 1) / 2;
    expand2(trow, hthr, hw2);
    memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
    level_row_bits(ctx, L, lw, lh, y, trow, top);
    top[words] = 0;
}

#ifdef NAPA_SSE2
static inline __m128i sse2_left(__m128i prev, __m128i cur) {
    return _mm_or_si128(_mm_srli_si128(prev, 15), _mm_slli_si128(cur, 1));
}
static inline __m128i sse2_right(__m128i cur, __m128i next) {
    return _mm_or_si128(_mm_srli_si128(cur, 1), _mm_slli_si128(next, 15));
}
static inline __m128i sse2_ge_u8(__m128i a, __m128i b) { return _mm_cmpeq_epi8(_mm_max_epu8(a, b), a); }
static inline __m128i sse2_before(uint8_t v) { return _mm_slli_si128(_mm_cvtsi32_si128(v), 15); }
static inline __m128i sse2_after(uint8_t v) { return _mm_cvtsi32_si128(v); }
static inline __m128i sse2_min3_h(__m128i prev, __m128i cur, __m128i next) {
    return _mm_min_epu8(_mm_min_epu8(sse2_left(prev, cur), cur), sse2_right(cur, next));
}
static inline __m128i sse2_max3_h(__m128i prev, __m128i cur, __m128i next) {
    return _mm_max_epu8(_mm_max_epu8(sse2_left(prev, cur), cur), sse2_right(cur, next));
}

static inline __m128i sse2_tile_threshold(__m128i l, __m128i h, __m128i floor) {
    return _mm_and_si128(sse2_ge_u8(_mm_sub_epi8(h, l), floor), _mm_avg_epu8(l, h));
}

/* tile by pointer for 32-bit MSVC (max 3 __m128i by value); nested avg computes hi - 6/16*range and hi - range/8. */
static inline __m128i sse2_half_threshold(__m128i lo, __m128i hi, __m128i floor,
                                          const __m128i *tile, int limit_half_cap) {
    const __m128i range = _mm_sub_epi8(hi, lo);
    const __m128i cap = _mm_avg_epu8(hi, _mm_avg_epu8(lo, _mm_avg_epu8(hi, lo)));
    __m128i use_cap = sse2_ge_u8(range, floor);
    if (limit_half_cap) {
        const __m128i bright = _mm_avg_epu8(hi, _mm_avg_epu8(hi, _mm_avg_epu8(hi, lo)));
        use_cap = _mm_and_si128(use_cap, sse2_ge_u8(*tile, bright));
    }
    const __m128i no_cap = _mm_cmpeq_epi8(use_cap, _mm_setzero_si128());
    return _mm_min_epu8(*tile, _mm_or_si128(cap, no_cap));
}

static inline void sse2_column_extrema(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d,
                                       const uint8_t *e, const uint8_t *f, int x, __m128i *lo, __m128i *hi) {
    *lo = _mm_min_epu8(_mm_min_epu8(_mm_loadu_si128((const __m128i *)(a + x)), _mm_loadu_si128((const __m128i *)(b + x))),
                       _mm_loadu_si128((const __m128i *)(c + x)));
    *hi = _mm_max_epu8(_mm_max_epu8(_mm_loadu_si128((const __m128i *)(d + x)), _mm_loadu_si128((const __m128i *)(e + x))),
                       _mm_loadu_si128((const __m128i *)(f + x)));
}

static NAPA_FORCE_INLINE void sse2_half_column_extrema(const uint8_t *lu, const uint8_t *lm0, const uint8_t *lm1,
                                                       const uint8_t *ld, const uint8_t *hu, const uint8_t *hm0,
                                                       const uint8_t *hm1, const uint8_t *hd, int x, __m128i *l0,
                                                       __m128i *h0, __m128i *l1, __m128i *h1) {
    const __m128i ml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lm0 + x)), _mm_loadu_si128((const __m128i *)(lm1 + x)));
    const __m128i mh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hm0 + x)), _mm_loadu_si128((const __m128i *)(hm1 + x)));
    *l0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lu + x)), ml);
    *l1 = _mm_min_epu8(ml, _mm_loadu_si128((const __m128i *)(ld + x)));
    *h0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hu + x)), mh);
    *h1 = _mm_max_epu8(mh, _mm_loadu_si128((const __m128i *)(hd + x)));
}
#endif

#if !defined(NAPA_NEON64) && !defined(NAPA_SSE2)
enum { THRESHOLD_CHUNK = 128 };

static void half_column_extrema(const uint8_t *NAPA_RESTRICT lu, const uint8_t *NAPA_RESTRICT lm0,
                                const uint8_t *NAPA_RESTRICT lm1, const uint8_t *NAPA_RESTRICT ld,
                                const uint8_t *NAPA_RESTRICT hu, const uint8_t *NAPA_RESTRICT hm0,
                                const uint8_t *NAPA_RESTRICT hm1, const uint8_t *NAPA_RESTRICT hd,
                                uint8_t *NAPA_RESTRICT l0, uint8_t *NAPA_RESTRICT h0, uint8_t *NAPA_RESTRICT l1,
                                uint8_t *NAPA_RESTRICT h1, int n) {
    for (int i = 0; i < n; i++) {
        const uint8_t ml = lm0[i] < lm1[i] ? lm0[i] : lm1[i], mh = hm0[i] > hm1[i] ? hm0[i] : hm1[i];
        l0[i] = lu[i] < ml ? lu[i] : ml, h0[i] = hu[i] > mh ? hu[i] : mh;
        l1[i] = ml < ld[i] ? ml : ld[i], h1[i] = mh > hd[i] ? mh : hd[i];
    }
}
#endif

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static inline __m256i avx2_left(__m256i prev, __m256i cur) {
    return _mm256_alignr_epi8(cur, _mm256_permute2x128_si256(prev, cur, 0x21), 15);
}
NAPA_TARGET("avx2") static inline __m256i avx2_right(__m256i cur, __m256i next) {
    return _mm256_alignr_epi8(_mm256_permute2x128_si256(cur, next, 0x21), cur, 1);
}

NAPA_TARGET("avx2") static NAPA_FORCE_INLINE void avx2_column_extrema(
    const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, const uint8_t *e, const uint8_t *f, int x,
    __m256i *lo, __m256i *hi) {
    *lo = _mm256_min_epu8(_mm256_min_epu8(_mm256_loadu_si256((const __m256i *)(a + x)), _mm256_loadu_si256((const __m256i *)(b + x))),
                          _mm256_loadu_si256((const __m256i *)(c + x)));
    *hi = _mm256_max_epu8(_mm256_max_epu8(_mm256_loadu_si256((const __m256i *)(d + x)), _mm256_loadu_si256((const __m256i *)(e + x))),
                          _mm256_loadu_si256((const __m256i *)(f + x)));
}

NAPA_TARGET("avx2") static NAPA_FORCE_INLINE __m256i avx2_tile_block(
    __m256i prev_l, __m256i cl, __m256i next_l, __m256i prev_h, __m256i ch, __m256i next_h, __m256i fv, __m256i vcmin) {
    const __m256i l = _mm256_min_epu8(_mm256_min_epu8(avx2_left(prev_l, cl), cl), avx2_right(cl, next_l));
    const __m256i h = _mm256_max_epu8(_mm256_max_epu8(avx2_left(prev_h, ch), ch), avx2_right(ch, next_h));
    const __m256i c = _mm256_sub_epi8(h, l), floor = _mm256_max_epu8(fv, vcmin);
    return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_max_epu8(c, floor), c), _mm256_avg_epu8(l, h));
}

/* Requires tw >= 32. */
NAPA_TARGET("avx2") static NAPA_NOINLINE unsigned tile_row_threshold_avx2(
    const uint8_t *NAPA_RESTRICT lo_u, const uint8_t *NAPA_RESTRICT lo_m, const uint8_t *NAPA_RESTRICT lo_d,
    const uint8_t *NAPA_RESTRICT hi_u, const uint8_t *NAPA_RESTRICT hi_m, const uint8_t *NAPA_RESTRICT hi_d,
    const uint8_t *NAPA_RESTRICT fl, uint8_t *NAPA_RESTRICT tt, int tw, uint8_t contrast_min, uint8_t rfloor) {
    const __m256i vcmin = _mm256_set1_epi8((char)contrast_min), vrf = _mm256_set1_epi8((char)rfloor);
    __m256i vany = _mm256_setzero_si256(), vhf = vany, cur_l, cur_h;
    avx2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, 0, &cur_l, &cur_h);
    __m256i prev_l = _mm256_broadcastb_epi8(_mm256_castsi256_si128(cur_l));
    __m256i prev_h = _mm256_broadcastb_epi8(_mm256_castsi256_si128(cur_h));
    int tx = 0;
    for (; tx + 32 <= tw; tx += 32) {
        __m256i nxt_l, nxt_h;
        if (tx + 64 <= tw) avx2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, tx + 32, &nxt_l, &nxt_h);
        else {
            const int c1 = tx + 32 < tw ? tx + 32 : tw - 1;
            nxt_l = _mm256_set1_epi8((char)min3_at(lo_u, lo_m, lo_d, c1));
            nxt_h = _mm256_set1_epi8((char)max3_at(hi_u, hi_m, hi_d, c1));
        }
        const __m256i fv = _mm256_loadu_si256((const __m256i *)(fl + tx));
        const __m256i t = avx2_tile_block(prev_l, cur_l, nxt_l, prev_h, cur_h, nxt_h, fv, vcmin);
        _mm256_storeu_si256((__m256i *)(tt + tx), t);
        vany = _mm256_or_si256(vany, t);
        vhf = _mm256_or_si256(vhf, _mm256_subs_epu8(fv, vrf));
        prev_l = cur_l, cur_l = nxt_l;
        prev_h = cur_h, cur_h = nxt_h;
    }
    if (tx < tw) {
        const int j = tw - 32, p = j - 1, r = tw - 1;
        __m256i cl, ch;
        avx2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, j, &cl, &ch);
        const __m256i fv = _mm256_loadu_si256((const __m256i *)(fl + j));
        const __m256i t = avx2_tile_block(_mm256_set1_epi8((char)min3_at(lo_u, lo_m, lo_d, p)), cl,
                                          _mm256_set1_epi8((char)min3_at(lo_u, lo_m, lo_d, r)),
                                          _mm256_set1_epi8((char)max3_at(hi_u, hi_m, hi_d, p)), ch,
                                          _mm256_set1_epi8((char)max3_at(hi_u, hi_m, hi_d, r)), fv, vcmin);
        _mm256_storeu_si256((__m256i *)(tt + j), t);
        vany = _mm256_or_si256(vany, t);
        vhf = _mm256_or_si256(vhf, _mm256_subs_epu8(fv, vrf));
    }
    const unsigned flags = (unsigned)!_mm256_testz_si256(vany, vany) | (unsigned)!_mm256_testz_si256(vhf, vhf) << 1;
    NAPA_AVX2_LEAVE();
    return flags;
}
#endif

static NAPA_NOINLINE unsigned tile_row_threshold_plain(const uint8_t *NAPA_RESTRICT lo_u,
                                                       const uint8_t *NAPA_RESTRICT lo_m,
                                                       const uint8_t *NAPA_RESTRICT lo_d,
                                                       const uint8_t *NAPA_RESTRICT hi_u,
                                                       const uint8_t *NAPA_RESTRICT hi_m,
                                                       const uint8_t *NAPA_RESTRICT hi_d,
                                                       const uint8_t *NAPA_RESTRICT fl,
                                                       uint8_t *NAPA_RESTRICT tt, int tw,
                                                       uint8_t contrast_min, uint8_t rfloor, int avx2) {
    int tx = 0;
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2 && tw >= 32) return tile_row_threshold_avx2(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, fl, tt, tw, contrast_min, rfloor);
#endif
    uint8_t any = 0, high_floor = 0;
#ifdef NAPA_NEON64
    if (tw >= 16) {
        const uint8x16_t vcmin = vdupq_n_u8(contrast_min), vrf = vdupq_n_u8(rfloor);
        uint8x16_t vany = vdupq_n_u8(0), vhf = vdupq_n_u8(0);
        uint8x16_t cur_l = vminq_u8(vminq_u8(vld1q_u8(lo_u), vld1q_u8(lo_m)), vld1q_u8(lo_d));
        uint8x16_t cur_h = vmaxq_u8(vmaxq_u8(vld1q_u8(hi_u), vld1q_u8(hi_m)), vld1q_u8(hi_d));
        uint8x16_t prev_l = vdupq_n_u8(vgetq_lane_u8(cur_l, 0));
        uint8x16_t prev_h = vdupq_n_u8(vgetq_lane_u8(cur_h, 0));
        for (; tx + 16 <= tw; tx += 16) {
            uint8x16_t nxt_l, nxt_h;
            if (tx + 32 <= tw) {
                nxt_l = vminq_u8(vminq_u8(vld1q_u8(lo_u + tx + 16), vld1q_u8(lo_m + tx + 16)), vld1q_u8(lo_d + tx + 16));
                nxt_h = vmaxq_u8(vmaxq_u8(vld1q_u8(hi_u + tx + 16), vld1q_u8(hi_m + tx + 16)), vld1q_u8(hi_d + tx + 16));
            } else {
                const int c1 = tx + 16 < tw ? tx + 16 : tw - 1;
                nxt_l = vdupq_n_u8(min3_at(lo_u, lo_m, lo_d, c1));
                nxt_h = vdupq_n_u8(max3_at(hi_u, hi_m, hi_d, c1));
            }
            uint8x16_t l = vminq_u8(vminq_u8(vextq_u8(prev_l, cur_l, 15), cur_l), vextq_u8(cur_l, nxt_l, 1));
            uint8x16_t h = vmaxq_u8(vmaxq_u8(vextq_u8(prev_h, cur_h, 15), cur_h), vextq_u8(cur_h, nxt_h, 1));
            uint8x16_t c = vsubq_u8(h, l);
            uint8x16_t fv = vld1q_u8(fl + tx);
            uint8x16_t ok = vandq_u8(vcgeq_u8(c, fv), vcgeq_u8(c, vcmin));
            uint8x16_t t = vandq_u8(ok, vrhaddq_u8(l, h));
            vst1q_u8(tt + tx, t);
            vany = vorrq_u8(vany, t);
            vhf = vorrq_u8(vhf, vcgtq_u8(fv, vrf));
            prev_l = cur_l, cur_l = nxt_l;
            prev_h = cur_h, cur_h = nxt_h;
        }
        if (tx < tw) {
            const int j = tw - 16, p = j - 1;
            const uint8_t pl = min3_at(lo_u, lo_m, lo_d, p), ph = max3_at(hi_u, hi_m, hi_d, p);
            uint8x16_t cl = vminq_u8(vminq_u8(vld1q_u8(lo_u + j), vld1q_u8(lo_m + j)), vld1q_u8(lo_d + j));
            uint8x16_t ch = vmaxq_u8(vmaxq_u8(vld1q_u8(hi_u + j), vld1q_u8(hi_m + j)), vld1q_u8(hi_d + j));
            uint8x16_t nl = vdupq_n_u8(vgetq_lane_u8(cl, 15));
            uint8x16_t nh = vdupq_n_u8(vgetq_lane_u8(ch, 15));
            uint8x16_t l = vminq_u8(vminq_u8(vextq_u8(vdupq_n_u8(pl), cl, 15), cl), vextq_u8(cl, nl, 1));
            uint8x16_t h = vmaxq_u8(vmaxq_u8(vextq_u8(vdupq_n_u8(ph), ch, 15), ch), vextq_u8(ch, nh, 1));
            uint8x16_t c = vsubq_u8(h, l);
            uint8x16_t fv = vld1q_u8(fl + j);
            uint8x16_t ok = vandq_u8(vcgeq_u8(c, fv), vcgeq_u8(c, vcmin));
            uint8x16_t t = vandq_u8(ok, vrhaddq_u8(l, h));
            vst1q_u8(tt + j, t);
            vany = vorrq_u8(vany, t);
            vhf = vorrq_u8(vhf, vcgtq_u8(fv, vrf));
            tx = tw;
        }
        any = vmaxvq_u8(vany);
        high_floor = vmaxvq_u8(vhf);
    }
#elif defined(NAPA_SSE2)
    if (tw >= 16) {
        const __m128i vcmin = _mm_set1_epi8((char)contrast_min), vrf = _mm_set1_epi8((char)rfloor);
        const __m128i zero = _mm_setzero_si128();
        __m128i vany = zero, vhf = zero, cur_l, cur_h;
        sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, 0, &cur_l, &cur_h);
        __m128i prev_l = _mm_slli_si128(cur_l, 15), prev_h = _mm_slli_si128(cur_h, 15);
        for (; tx + 16 <= tw; tx += 16) {
            __m128i nxt_l, nxt_h;
            if (tx + 32 <= tw) sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, tx + 16, &nxt_l, &nxt_h);
            else {
                const int c1 = tx + 16 < tw ? tx + 16 : tw - 1;
                nxt_l = sse2_after(min3_at(lo_u, lo_m, lo_d, c1));
                nxt_h = sse2_after(max3_at(hi_u, hi_m, hi_d, c1));
            }
            const __m128i fv = _mm_loadu_si128((const __m128i *)(fl + tx));
            const __m128i t = sse2_tile_threshold(sse2_min3_h(prev_l, cur_l, nxt_l), sse2_max3_h(prev_h, cur_h, nxt_h),
                                                  _mm_max_epu8(fv, vcmin));
            _mm_storeu_si128((__m128i *)(tt + tx), t);
            vany = _mm_or_si128(vany, t);
            vhf = _mm_or_si128(vhf, _mm_subs_epu8(fv, vrf));
            prev_l = cur_l, cur_l = nxt_l;
            prev_h = cur_h, cur_h = nxt_h;
        }
        if (tx < tw) {
            const int j = tw - 16, p = j - 1;
            const uint8_t pl = min3_at(lo_u, lo_m, lo_d, p), ph = max3_at(hi_u, hi_m, hi_d, p);
            __m128i cl, ch;
            sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, j, &cl, &ch);
            const __m128i fv = _mm_loadu_si128((const __m128i *)(fl + j));
            const __m128i t = sse2_tile_threshold(sse2_min3_h(sse2_before(pl), cl, _mm_srli_si128(cl, 15)),
                                                  sse2_max3_h(sse2_before(ph), ch, _mm_srli_si128(ch, 15)),
                                                  _mm_max_epu8(fv, vcmin));
            _mm_storeu_si128((__m128i *)(tt + j), t);
            vany = _mm_or_si128(vany, t);
            vhf = _mm_or_si128(vhf, _mm_subs_epu8(fv, vrf));
            tx = tw;
        }
        any = _mm_movemask_epi8(_mm_cmpeq_epi8(vany, zero)) != 0xffff;
        high_floor = _mm_movemask_epi8(_mm_cmpeq_epi8(vhf, zero)) != 0xffff;
    }
#else
    uint8_t cl[THRESHOLD_CHUNK + 2], ch[THRESHOLD_CHUNK + 2];
    for (; tx < tw; tx += THRESHOLD_CHUNK) {
        const int n = tw - tx < THRESHOLD_CHUNK ? tw - tx : THRESHOLD_CHUNK;
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + n < tw ? tx + n : tw - 1;
        min3_max3(cl, ch, lo_u + x0, lo_m + x0, lo_d + x0, hi_u + x0, hi_m + x0, hi_d + x0, 1);
        min3_max3(cl + 1, ch + 1, lo_u + tx, lo_m + tx, lo_d + tx, hi_u + tx, hi_m + tx, hi_d + tx, n);
        min3_max3(cl + n + 1, ch + n + 1, lo_u + x2, lo_m + x2, lo_d + x2, hi_u + x2, hi_m + x2, hi_d + x2, 1);
        for (int i = 0; i < n; i++) {
            const uint8_t l = min_u8(min_u8(cl[i], cl[i + 1]), cl[i + 2]);
            const uint8_t h = max_u8(max_u8(ch[i], ch[i + 1]), ch[i + 2]);
            uint8_t t = (uint8_t)(h - l) >= fl[tx + i] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)((l + h + 1) >> 1) : 0;
            tt[tx + i] = t;
            any |= t;
            high_floor |= fl[tx + i] > rfloor;
        }
    }
#endif
    for (; tx < tw; tx++) {
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + 1 < tw ? tx + 1 : tw - 1;
        const uint8_t l = min_u8(min_u8(min3_at(lo_u, lo_m, lo_d, tx), min3_at(lo_u, lo_m, lo_d, x0)),
                                 min3_at(lo_u, lo_m, lo_d, x2));
        const uint8_t h = max_u8(max_u8(max3_at(hi_u, hi_m, hi_d, tx), max3_at(hi_u, hi_m, hi_d, x0)),
                                 max3_at(hi_u, hi_m, hi_d, x2));
        uint8_t t = (uint8_t)(h - l) >= fl[tx] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)((l + h + 1) >> 1) : 0;
        tt[tx] = t;
        any |= t;
        high_floor |= fl[tx] > rfloor;
    }
    return (unsigned)(any != 0) | ((unsigned)(high_floor != 0) << 1);
}

#ifdef NAPA_NEON64
static inline uint8x16_t capped_half_threshold(uint8x16_t lo, uint8x16_t hi, uint8x16_t tile,
                                               uint8x16_t floor, int limit_half_cap) {
    uint8x16_t range = vsubq_u8(hi, lo);
    uint8x16_t cap = vrhaddq_u8(hi, vrhaddq_u8(lo, vrhaddq_u8(hi, lo)));
    uint8x16_t use_cap = vcgeq_u8(range, floor);
    if (limit_half_cap) {
        uint8x16_t bright = vrhaddq_u8(hi, vrhaddq_u8(hi, vrhaddq_u8(hi, lo)));
        use_cap = vandq_u8(use_cap, vcgeq_u8(tile, bright));
    }
    return vbslq_u8(use_cap, vminq_u8(tile, cap), tile);
}
#endif

static inline uint8_t half_threshold(uint8_t lo, uint8_t hi, uint8_t tile, uint8_t floor,
                                     uint8_t contrast_min, int limit_half_cap) {
    const int range = hi - lo;
    if (range < floor || range < contrast_min ||
        (limit_half_cap && hi - (range >> 3) > tile)) return tile;
    const uint8_t cap = (uint8_t)(hi - ((range * NAPA_HALF_CAP) >> 4));
    return cap < tile ? cap : tile;
}

#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2") static NAPA_FORCE_INLINE __m256i avx2_half_threshold(
    __m256i lo, __m256i hi, __m256i floor, __m256i tile, int limit_half_cap) {
    const __m256i range = _mm256_sub_epi8(hi, lo);
    const __m256i cap = _mm256_avg_epu8(hi, _mm256_avg_epu8(lo, _mm256_avg_epu8(hi, lo)));
    __m256i use_cap = _mm256_cmpeq_epi8(_mm256_max_epu8(range, floor), range);
    if (limit_half_cap) {
        const __m256i bright = _mm256_avg_epu8(hi, _mm256_avg_epu8(hi, _mm256_avg_epu8(hi, lo)));
        use_cap = _mm256_and_si256(use_cap, _mm256_cmpeq_epi8(_mm256_max_epu8(tile, bright), tile));
    }
    const __m256i no_cap = _mm256_cmpeq_epi8(use_cap, _mm256_setzero_si256());
    return _mm256_min_epu8(tile, _mm256_or_si256(cap, no_cap));
}

NAPA_TARGET("avx2") static NAPA_FORCE_INLINE void avx2_half_column_extrema(
    const uint8_t *lu, const uint8_t *lm0, const uint8_t *lm1, const uint8_t *ld,
    const uint8_t *hu, const uint8_t *hm0, const uint8_t *hm1, const uint8_t *hd, int x,
    __m256i *l0, __m256i *h0, __m256i *l1, __m256i *h1) {
    const __m256i ml = _mm256_min_epu8(_mm256_loadu_si256((const __m256i *)(lm0 + x)), _mm256_loadu_si256((const __m256i *)(lm1 + x)));
    const __m256i mh = _mm256_max_epu8(_mm256_loadu_si256((const __m256i *)(hm0 + x)), _mm256_loadu_si256((const __m256i *)(hm1 + x)));
    *l0 = _mm256_min_epu8(_mm256_loadu_si256((const __m256i *)(lu + x)), ml);
    *l1 = _mm256_min_epu8(ml, _mm256_loadu_si256((const __m256i *)(ld + x)));
    *h0 = _mm256_max_epu8(_mm256_loadu_si256((const __m256i *)(hu + x)), mh);
    *h1 = _mm256_max_epu8(mh, _mm256_loadu_si256((const __m256i *)(hd + x)));
}

NAPA_TARGET("avx2") static NAPA_NOINLINE int half_rows_threshold_avx2(
    const uint8_t *NAPA_RESTRICT lu, const uint8_t *NAPA_RESTRICT lm0,
    const uint8_t *NAPA_RESTRICT lm1, const uint8_t *NAPA_RESTRICT ld,
    const uint8_t *NAPA_RESTRICT hu, const uint8_t *NAPA_RESTRICT hm0,
    const uint8_t *NAPA_RESTRICT hm1, const uint8_t *NAPA_RESTRICT hd,
    const uint8_t *NAPA_RESTRICT tt, const uint8_t *NAPA_RESTRICT fl,
    uint8_t *NAPA_RESTRICT out0, uint8_t *NAPA_RESTRICT out1,
    int hw2, uint8_t contrast_min, int limit_half_cap) {
    const __m256i vcmin = _mm256_set1_epi8((char)contrast_min), zero = _mm256_setzero_si256();
    __m256i cur_l0, cur_h0, cur_l1, cur_h1;
    avx2_half_column_extrema(lu, lm0, lm1, ld, hu, hm0, hm1, hd, 0, &cur_l0, &cur_h0, &cur_l1, &cur_h1);
    __m256i prev_l0 = _mm256_broadcastb_epi8(_mm256_castsi256_si128(cur_l0));
    __m256i prev_l1 = _mm256_broadcastb_epi8(_mm256_castsi256_si128(cur_l1));
    __m256i prev_h0 = _mm256_broadcastb_epi8(_mm256_castsi256_si128(cur_h0));
    __m256i prev_h1 = _mm256_broadcastb_epi8(_mm256_castsi256_si128(cur_h1));
    int tx = 0;
    for (; tx + 32 <= hw2; tx += 32) {
        __m256i nxt_l0, nxt_l1, nxt_h0, nxt_h1;
        if (tx + 64 <= hw2) {
            avx2_half_column_extrema(lu, lm0, lm1, ld, hu, hm0, hm1, hd, tx + 32, &nxt_l0, &nxt_h0, &nxt_l1, &nxt_h1);
        } else {
            const int c1 = tx + 32 < hw2 ? tx + 32 : hw2 - 1;
            const uint8_t nml = min_u8(lm0[c1], lm1[c1]), nmh = max_u8(hm0[c1], hm1[c1]);
            nxt_l0 = _mm256_set1_epi8((char)min_u8(lu[c1], nml));
            nxt_l1 = _mm256_set1_epi8((char)min_u8(nml, ld[c1]));
            nxt_h0 = _mm256_set1_epi8((char)max_u8(hu[c1], nmh));
            nxt_h1 = _mm256_set1_epi8((char)max_u8(nmh, hd[c1]));
        }
        const __m128i tt16 = _mm_loadu_si128((const __m128i *)(tt + (tx >> 1)));
        if (_mm_testz_si128(tt16, tt16)) {
            _mm256_storeu_si256((__m256i *)(out0 + tx), zero);
            _mm256_storeu_si256((__m256i *)(out1 + tx), zero);
        } else {
            const __m256i l0 = _mm256_min_epu8(_mm256_min_epu8(avx2_left(prev_l0, cur_l0), cur_l0), avx2_right(cur_l0, nxt_l0));
            const __m256i h0 = _mm256_max_epu8(_mm256_max_epu8(avx2_left(prev_h0, cur_h0), cur_h0), avx2_right(cur_h0, nxt_h0));
            const __m256i l1 = _mm256_min_epu8(_mm256_min_epu8(avx2_left(prev_l1, cur_l1), cur_l1), avx2_right(cur_l1, nxt_l1));
            const __m256i h1 = _mm256_max_epu8(_mm256_max_epu8(avx2_left(prev_h1, cur_h1), cur_h1), avx2_right(cur_h1, nxt_h1));
            const __m128i fl16 = _mm_loadu_si128((const __m128i *)(fl + (tx >> 1)));
            const __m256i tt256 = _mm256_permute4x64_epi64(_mm256_castsi128_si256(tt16), 0x50);
            const __m256i fl256 = _mm256_permute4x64_epi64(_mm256_castsi128_si256(fl16), 0x50);
            const __m256i htile = _mm256_unpacklo_epi8(tt256, tt256);
            const __m256i floor = _mm256_max_epu8(_mm256_unpacklo_epi8(fl256, fl256), vcmin);
            _mm256_storeu_si256((__m256i *)(out0 + tx), avx2_half_threshold(l0, h0, floor, htile, limit_half_cap));
            _mm256_storeu_si256((__m256i *)(out1 + tx), avx2_half_threshold(l1, h1, floor, htile, limit_half_cap));
        }
        prev_l0 = cur_l0, cur_l0 = nxt_l0;
        prev_h0 = cur_h0, cur_h0 = nxt_h0;
        prev_l1 = cur_l1, cur_l1 = nxt_l1;
        prev_h1 = cur_h1, cur_h1 = nxt_h1;
    }
    if ((hw2 & ~1) > tx) {
        const int j = (hw2 & ~1) - 32, p = j - 1, r = j + 32 < hw2 ? j + 32 : hw2 - 1;
        const uint8_t pml = min_u8(lm0[p], lm1[p]), pmh = max_u8(hm0[p], hm1[p]);
        const uint8_t rml = min_u8(lm0[r], lm1[r]), rmh = max_u8(hm0[r], hm1[r]);
        __m256i cl0, ch0, cl1, ch1;
        avx2_half_column_extrema(lu, lm0, lm1, ld, hu, hm0, hm1, hd, j, &cl0, &ch0, &cl1, &ch1);
        const __m256i l0 = _mm256_min_epu8(_mm256_min_epu8(avx2_left(_mm256_set1_epi8((char)min_u8(lu[p], pml)), cl0), cl0),
                                           avx2_right(cl0, _mm256_set1_epi8((char)min_u8(lu[r], rml))));
        const __m256i h0 = _mm256_max_epu8(_mm256_max_epu8(avx2_left(_mm256_set1_epi8((char)max_u8(hu[p], pmh)), ch0), ch0),
                                           avx2_right(ch0, _mm256_set1_epi8((char)max_u8(hu[r], rmh))));
        const __m256i l1 = _mm256_min_epu8(_mm256_min_epu8(avx2_left(_mm256_set1_epi8((char)min_u8(pml, ld[p])), cl1), cl1),
                                           avx2_right(cl1, _mm256_set1_epi8((char)min_u8(rml, ld[r]))));
        const __m256i h1 = _mm256_max_epu8(_mm256_max_epu8(avx2_left(_mm256_set1_epi8((char)max_u8(pmh, hd[p])), ch1), ch1),
                                           avx2_right(ch1, _mm256_set1_epi8((char)max_u8(rmh, hd[r]))));
        const __m128i tt16 = _mm_loadu_si128((const __m128i *)(tt + (j >> 1)));
        const __m128i fl16 = _mm_loadu_si128((const __m128i *)(fl + (j >> 1)));
        const __m256i tt256 = _mm256_permute4x64_epi64(_mm256_castsi128_si256(tt16), 0x50);
        const __m256i fl256 = _mm256_permute4x64_epi64(_mm256_castsi128_si256(fl16), 0x50);
        const __m256i htile = _mm256_unpacklo_epi8(tt256, tt256);
        const __m256i floor = _mm256_max_epu8(_mm256_unpacklo_epi8(fl256, fl256), vcmin);
        _mm256_storeu_si256((__m256i *)(out0 + j), avx2_half_threshold(l0, h0, floor, htile, limit_half_cap));
        _mm256_storeu_si256((__m256i *)(out1 + j), avx2_half_threshold(l1, h1, floor, htile, limit_half_cap));
        tx = hw2 & ~1;
    }
    NAPA_AVX2_LEAVE();
    return tx;
}
#endif

static NAPA_NOINLINE void half_rows_threshold(const uint8_t *NAPA_RESTRICT lu, const uint8_t *NAPA_RESTRICT lm0,
                                              const uint8_t *NAPA_RESTRICT lm1, const uint8_t *NAPA_RESTRICT ld,
                                              const uint8_t *NAPA_RESTRICT hu, const uint8_t *NAPA_RESTRICT hm0,
                                              const uint8_t *NAPA_RESTRICT hm1, const uint8_t *NAPA_RESTRICT hd,
                                              const uint8_t *NAPA_RESTRICT tt, const uint8_t *NAPA_RESTRICT fl,
                                              uint8_t *NAPA_RESTRICT out0, uint8_t *NAPA_RESTRICT out1,
                                              int hw2, int has_two, uint8_t contrast_min, int limit_half_cap, int avx2) {
    int tx = 0;
    (void)avx2;
#ifdef NAPA_AVX2_DISPATCH
    if (avx2 && has_two && hw2 >= 32)
        tx = half_rows_threshold_avx2(lu, lm0, lm1, ld, hu, hm0, hm1, hd, tt, fl, out0, out1, hw2, contrast_min, limit_half_cap);
#endif
#ifdef NAPA_NEON64
    if (has_two && hw2 >= 16) {
        const uint8x16_t vcmin = vdupq_n_u8(contrast_min);
        uint8x16_t ml = vminq_u8(vld1q_u8(lm0), vld1q_u8(lm1));
        uint8x16_t mh = vmaxq_u8(vld1q_u8(hm0), vld1q_u8(hm1));
        uint8x16_t cur_l0 = vminq_u8(vld1q_u8(lu), ml), cur_l1 = vminq_u8(ml, vld1q_u8(ld));
        uint8x16_t cur_h0 = vmaxq_u8(vld1q_u8(hu), mh), cur_h1 = vmaxq_u8(mh, vld1q_u8(hd));
        uint8x16_t prev_l0 = vdupq_n_u8(vgetq_lane_u8(cur_l0, 0)), prev_l1 = vdupq_n_u8(vgetq_lane_u8(cur_l1, 0));
        uint8x16_t prev_h0 = vdupq_n_u8(vgetq_lane_u8(cur_h0, 0)), prev_h1 = vdupq_n_u8(vgetq_lane_u8(cur_h1, 0));
        for (; tx + 16 <= hw2; tx += 16) {
            uint8x16_t nxt_l0, nxt_l1, nxt_h0, nxt_h1;
            if (tx + 32 <= hw2) {
                uint8x16_t nml = vminq_u8(vld1q_u8(lm0 + tx + 16), vld1q_u8(lm1 + tx + 16));
                uint8x16_t nmh = vmaxq_u8(vld1q_u8(hm0 + tx + 16), vld1q_u8(hm1 + tx + 16));
                nxt_l0 = vminq_u8(vld1q_u8(lu + tx + 16), nml);
                nxt_l1 = vminq_u8(nml, vld1q_u8(ld + tx + 16));
                nxt_h0 = vmaxq_u8(vld1q_u8(hu + tx + 16), nmh);
                nxt_h1 = vmaxq_u8(nmh, vld1q_u8(hd + tx + 16));
            } else {
                const int c1 = tx + 16 < hw2 ? tx + 16 : hw2 - 1;
                const uint8_t nml = lm0[c1] < lm1[c1] ? lm0[c1] : lm1[c1];
                const uint8_t nmh = hm0[c1] > hm1[c1] ? hm0[c1] : hm1[c1];
                nxt_l0 = vdupq_n_u8(lu[c1] < nml ? lu[c1] : nml);
                nxt_l1 = vdupq_n_u8(nml < ld[c1] ? nml : ld[c1]);
                nxt_h0 = vdupq_n_u8(hu[c1] > nmh ? hu[c1] : nmh);
                nxt_h1 = vdupq_n_u8(nmh > hd[c1] ? nmh : hd[c1]);
            }
            uint8x8_t tt8 = vld1_u8(tt + (tx >> 1));
            if (!vget_lane_u64(vreinterpret_u64_u8(tt8), 0)) {
                vst1q_u8(out0 + tx, vdupq_n_u8(0));
                vst1q_u8(out1 + tx, vdupq_n_u8(0));
            } else {
                uint8x16_t l0 = vminq_u8(vminq_u8(vextq_u8(prev_l0, cur_l0, 15), cur_l0), vextq_u8(cur_l0, nxt_l0, 1));
                uint8x16_t h0 = vmaxq_u8(vmaxq_u8(vextq_u8(prev_h0, cur_h0, 15), cur_h0), vextq_u8(cur_h0, nxt_h0, 1));
                uint8x16_t l1 = vminq_u8(vminq_u8(vextq_u8(prev_l1, cur_l1, 15), cur_l1), vextq_u8(cur_l1, nxt_l1, 1));
                uint8x16_t h1 = vmaxq_u8(vmaxq_u8(vextq_u8(prev_h1, cur_h1, 15), cur_h1), vextq_u8(cur_h1, nxt_h1, 1));
                uint8x8_t fl8 = vld1_u8(fl + (tx >> 1));
                uint8x8x2_t ttz = vzip_u8(tt8, tt8), flz = vzip_u8(fl8, fl8);
                uint8x16_t htile_v = vcombine_u8(ttz.val[0], ttz.val[1]);
                uint8x16_t floor = vmaxq_u8(vcombine_u8(flz.val[0], flz.val[1]), vcmin);
                vst1q_u8(out0 + tx, capped_half_threshold(l0, h0, htile_v, floor, limit_half_cap));
                vst1q_u8(out1 + tx, capped_half_threshold(l1, h1, htile_v, floor, limit_half_cap));
            }
            prev_l0 = cur_l0, cur_l0 = nxt_l0;
            prev_h0 = cur_h0, cur_h0 = nxt_h0;
            prev_l1 = cur_l1, cur_l1 = nxt_l1;
            prev_h1 = cur_h1, cur_h1 = nxt_h1;
        }
        if ((hw2 & ~1) > tx) {
            const int j = (hw2 & ~1) - 16, p = j - 1, r = j + 16 < hw2 ? j + 16 : hw2 - 1;
            const uint8_t pml = lm0[p] < lm1[p] ? lm0[p] : lm1[p], pmh = hm0[p] > hm1[p] ? hm0[p] : hm1[p];
            const uint8_t rml = lm0[r] < lm1[r] ? lm0[r] : lm1[r], rmh = hm0[r] > hm1[r] ? hm0[r] : hm1[r];
            uint8x16_t cml = vminq_u8(vld1q_u8(lm0 + j), vld1q_u8(lm1 + j));
            uint8x16_t cmh = vmaxq_u8(vld1q_u8(hm0 + j), vld1q_u8(hm1 + j));
            uint8x16_t cl0 = vminq_u8(vld1q_u8(lu + j), cml), cl1 = vminq_u8(cml, vld1q_u8(ld + j));
            uint8x16_t ch0 = vmaxq_u8(vld1q_u8(hu + j), cmh), ch1 = vmaxq_u8(cmh, vld1q_u8(hd + j));
            uint8x16_t l0 = vminq_u8(vminq_u8(vextq_u8(vdupq_n_u8(lu[p] < pml ? lu[p] : pml), cl0, 15), cl0),
                                     vextq_u8(cl0, vdupq_n_u8(lu[r] < rml ? lu[r] : rml), 1));
            uint8x16_t h0 = vmaxq_u8(vmaxq_u8(vextq_u8(vdupq_n_u8(hu[p] > pmh ? hu[p] : pmh), ch0, 15), ch0),
                                     vextq_u8(ch0, vdupq_n_u8(hu[r] > rmh ? hu[r] : rmh), 1));
            uint8x16_t l1 = vminq_u8(vminq_u8(vextq_u8(vdupq_n_u8(pml < ld[p] ? pml : ld[p]), cl1, 15), cl1),
                                     vextq_u8(cl1, vdupq_n_u8(rml < ld[r] ? rml : ld[r]), 1));
            uint8x16_t h1 = vmaxq_u8(vmaxq_u8(vextq_u8(vdupq_n_u8(pmh > hd[p] ? pmh : hd[p]), ch1, 15), ch1),
                                     vextq_u8(ch1, vdupq_n_u8(rmh > hd[r] ? rmh : hd[r]), 1));
            uint8x8_t tt8 = vld1_u8(tt + (j >> 1)), fl8 = vld1_u8(fl + (j >> 1));
            uint8x8x2_t ttz = vzip_u8(tt8, tt8), flz = vzip_u8(fl8, fl8);
            uint8x16_t htile_v = vcombine_u8(ttz.val[0], ttz.val[1]);
            uint8x16_t floor = vmaxq_u8(vcombine_u8(flz.val[0], flz.val[1]), vcmin);
            vst1q_u8(out0 + j, capped_half_threshold(l0, h0, htile_v, floor, limit_half_cap));
            vst1q_u8(out1 + j, capped_half_threshold(l1, h1, htile_v, floor, limit_half_cap));
            tx = hw2 & ~1;
        }
    }
#elif defined(NAPA_SSE2)
    if (tx == 0 && has_two && hw2 >= 16) {
        const __m128i vcmin = _mm_set1_epi8((char)contrast_min), zero = _mm_setzero_si128();
        __m128i cur_l0, cur_h0, cur_l1, cur_h1;
        sse2_half_column_extrema(lu, lm0, lm1, ld, hu, hm0, hm1, hd, 0, &cur_l0, &cur_h0, &cur_l1, &cur_h1);
        __m128i prev_l0 = _mm_slli_si128(cur_l0, 15), prev_l1 = _mm_slli_si128(cur_l1, 15);
        __m128i prev_h0 = _mm_slli_si128(cur_h0, 15), prev_h1 = _mm_slli_si128(cur_h1, 15);
        for (; tx + 16 <= hw2; tx += 16) {
            __m128i nxt_l0, nxt_l1, nxt_h0, nxt_h1;
            if (tx + 32 <= hw2) {
                sse2_half_column_extrema(lu, lm0, lm1, ld, hu, hm0, hm1, hd, tx + 16, &nxt_l0, &nxt_h0, &nxt_l1, &nxt_h1);
            } else {
                const int c1 = tx + 16 < hw2 ? tx + 16 : hw2 - 1;
                const uint8_t nml = min_u8(lm0[c1], lm1[c1]), nmh = max_u8(hm0[c1], hm1[c1]);
                nxt_l0 = sse2_after(min_u8(lu[c1], nml));
                nxt_l1 = sse2_after(min_u8(nml, ld[c1]));
                nxt_h0 = sse2_after(max_u8(hu[c1], nmh));
                nxt_h1 = sse2_after(max_u8(nmh, hd[c1]));
            }
            uint64_t tt64;
            memcpy(&tt64, tt + (tx >> 1), sizeof tt64);
            if (!tt64) {
                _mm_storeu_si128((__m128i *)(out0 + tx), zero);
                _mm_storeu_si128((__m128i *)(out1 + tx), zero);
            } else {
                const __m128i l0 = sse2_min3_h(prev_l0, cur_l0, nxt_l0), h0 = sse2_max3_h(prev_h0, cur_h0, nxt_h0);
                const __m128i l1 = sse2_min3_h(prev_l1, cur_l1, nxt_l1), h1 = sse2_max3_h(prev_h1, cur_h1, nxt_h1);
                const __m128i fl8 = _mm_loadl_epi64((const __m128i *)(fl + (tx >> 1)));
                const __m128i tt8 = _mm_loadl_epi64((const __m128i *)(tt + (tx >> 1)));
                const __m128i htile = _mm_unpacklo_epi8(tt8, tt8);
                const __m128i floor = _mm_max_epu8(_mm_unpacklo_epi8(fl8, fl8), vcmin);
                _mm_storeu_si128((__m128i *)(out0 + tx), sse2_half_threshold(l0, h0, floor, &htile, limit_half_cap));
                _mm_storeu_si128((__m128i *)(out1 + tx), sse2_half_threshold(l1, h1, floor, &htile, limit_half_cap));
            }
            prev_l0 = cur_l0, cur_l0 = nxt_l0;
            prev_h0 = cur_h0, cur_h0 = nxt_h0;
            prev_l1 = cur_l1, cur_l1 = nxt_l1;
            prev_h1 = cur_h1, cur_h1 = nxt_h1;
        }
        if ((hw2 & ~1) > tx) {
            const int j = (hw2 & ~1) - 16, p = j - 1, r = j + 16 < hw2 ? j + 16 : hw2 - 1;
            const uint8_t pml = min_u8(lm0[p], lm1[p]), pmh = max_u8(hm0[p], hm1[p]);
            const uint8_t rml = min_u8(lm0[r], lm1[r]), rmh = max_u8(hm0[r], hm1[r]);
            __m128i cl0, ch0, cl1, ch1;
            sse2_half_column_extrema(lu, lm0, lm1, ld, hu, hm0, hm1, hd, j, &cl0, &ch0, &cl1, &ch1);
            const __m128i l0 = sse2_min3_h(sse2_before(min_u8(lu[p], pml)), cl0, sse2_after(min_u8(lu[r], rml)));
            const __m128i h0 = sse2_max3_h(sse2_before(max_u8(hu[p], pmh)), ch0, sse2_after(max_u8(hu[r], rmh)));
            const __m128i l1 = sse2_min3_h(sse2_before(min_u8(pml, ld[p])), cl1, sse2_after(min_u8(rml, ld[r])));
            const __m128i h1 = sse2_max3_h(sse2_before(max_u8(pmh, hd[p])), ch1, sse2_after(max_u8(rmh, hd[r])));
            const __m128i tt8 = _mm_loadl_epi64((const __m128i *)(tt + (j >> 1)));
            const __m128i fl8 = _mm_loadl_epi64((const __m128i *)(fl + (j >> 1)));
            const __m128i htile = _mm_unpacklo_epi8(tt8, tt8);
            const __m128i floor = _mm_max_epu8(_mm_unpacklo_epi8(fl8, fl8), vcmin);
            _mm_storeu_si128((__m128i *)(out0 + j), sse2_half_threshold(l0, h0, floor, &htile, limit_half_cap));
            _mm_storeu_si128((__m128i *)(out1 + j), sse2_half_threshold(l1, h1, floor, &htile, limit_half_cap));
            tx = hw2 & ~1;
        }
    }
#else
    {
        uint8_t l0[THRESHOLD_CHUNK + 2], h0[THRESHOLD_CHUNK + 2], l1[THRESHOLD_CHUNK + 2], h1[THRESHOLD_CHUNK + 2];
        uint8_t tv[THRESHOLD_CHUNK + 1], fv[THRESHOLD_CHUNK + 1];
        for (; tx < hw2; tx += THRESHOLD_CHUNK) {
            const int n = hw2 - tx < THRESHOLD_CHUNK ? hw2 - tx : THRESHOLD_CHUNK;
            const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + n < hw2 ? tx + n : hw2 - 1;
            const int at[3] = {x0, tx, x2}, to[3] = {0, 1, n + 1}, len[3] = {1, n, 1};
            for (int k = 0; k < 3; k++)
                half_column_extrema(lu + at[k], lm0 + at[k], lm1 + at[k], ld + at[k], hu + at[k], hm0 + at[k],
                                    hm1 + at[k], hd + at[k], l0 + to[k], h0 + to[k], l1 + to[k], h1 + to[k], len[k]);
            expand2(tv, tt + (tx >> 1), (n + 1) >> 1);
            expand2(fv, fl + (tx >> 1), (n + 1) >> 1);
            for (int i = 0; i < n; i++) {
                const uint8_t l = min_u8(min_u8(l0[i], l0[i + 1]), l0[i + 2]);
                const uint8_t h = max_u8(max_u8(h0[i], h0[i + 1]), h0[i + 2]);
                out0[tx + i] = half_threshold(l, h, tv[i], fv[i], contrast_min, limit_half_cap);
            }
            if (has_two)
                for (int i = 0; i < n; i++) {
                    const uint8_t l = min_u8(min_u8(l1[i], l1[i + 1]), l1[i + 2]);
                    const uint8_t h = max_u8(max_u8(h1[i], h1[i + 1]), h1[i + 2]);
                    out1[tx + i] = half_threshold(l, h, tv[i], fv[i], contrast_min, limit_half_cap);
                }
        }
    }
#endif
    for (; tx < hw2; tx++) {
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + 1 < hw2 ? tx + 1 : hw2 - 1;
        const uint8_t ml0 = min_u8(lm0[x0], lm1[x0]), mh0 = max_u8(hm0[x0], hm1[x0]);
        const uint8_t ml1 = min_u8(lm0[tx], lm1[tx]), mh1 = max_u8(hm0[tx], hm1[tx]);
        const uint8_t ml2 = min_u8(lm0[x2], lm1[x2]), mh2 = max_u8(hm0[x2], hm1[x2]);
        const uint8_t fv = fl[tx >> 1], tv = tt[tx >> 1];
        const uint8_t l0 = min_u8(min_u8(min_u8(lu[tx], ml1), min_u8(lu[x0], ml0)), min_u8(lu[x2], ml2));
        const uint8_t h0 = max_u8(max_u8(max_u8(hu[tx], mh1), max_u8(hu[x0], mh0)), max_u8(hu[x2], mh2));
        out0[tx] = half_threshold(l0, h0, tv, fv, contrast_min, limit_half_cap);
        if (has_two) {
            const uint8_t l1 = min_u8(min_u8(min_u8(ml1, ld[tx]), min_u8(ml0, ld[x0])), min_u8(ml2, ld[x2]));
            const uint8_t h1 = max_u8(max_u8(max_u8(mh1, hd[tx]), max_u8(mh0, hd[x0])), max_u8(mh2, hd[x2]));
            out1[tx] = half_threshold(l1, h1, tv, fv, contrast_min, limit_half_cap);
        }
    }
    memset(out0 + hw2, 0, 32);
    if (has_two) memset(out1 + hw2, 0, 32);
}
