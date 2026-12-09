/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * blob components: extrema, rough-quad seeds, split pieces and duplicate coverage. */

/* ---------------------------------------------------------------- components */

/* Directions (dx, dy) whose extreme points seed the rough quad, in clockwise angular order (y points
 * down), 18 to 27 degrees apart: a corner lies within about 13 degrees of one of them, so its extreme
 * can't slide far along a shallow side. */
static const int16_t comp_dirs[16][2] = {{1, 0},  {2, 1},   {1, 1},   {1, 2},  {0, 1},  {-1, 2}, {-1, 1}, {-2, 1},
                                     {-1, 0}, {-2, -1}, {-1, -1}, {-1, -2}, {0, -1}, {1, -2}, {1, -1}, {2, -1}};


/* Each row supplies one supporting endpoint per direction. Compare two
 * rows, then compare the winner to the saved point by projecting their
 * coordinate difference. With two rows, y (lx..rx) then ly (lx2..rx2), the
 * second row's value replaces the first's only when strictly greater, so the
 * winner is the one two strict updates in raster order would keep. */
static inline void update_extrema(component *c, int y, int lx, int rx, int ly, int lx2, int rx2, int aspect) {
    int xscale = aspect > 0 ? aspect : 1, yscale = aspect < 0 ? -aspect : 1;
#ifdef NAPA_NEON64
    /* In these boxes every difference projected on (dx, dy) fits a halfword:
     * the largest sum of absolute direction coefficients is three. */
    if (!aspect && c->maxx - c->minx < 8192 && c->maxy - c->miny < 8192) {
        for (int k = 0; k < 16; k += 8) {
            int16x8x2_t dir = vld2q_s16(&comp_dirs[k][0]);
            uint16x8_t positive = vcgtq_s16(dir.val[0], vdupq_n_s16(0));
            int16x8_t xt = vbslq_s16(positive, vdupq_n_s16(rx), vdupq_n_s16(lx));
            int16x8_t yt = vdupq_n_s16(y);
            if (ly != y) {
                int16x8_t xb = vbslq_s16(positive, vdupq_n_s16(rx2), vdupq_n_s16(lx2));
                int16x8_t gain = vmlaq_s16(dir.val[1], dir.val[0], vsubq_s16(xb, xt));
                uint16x8_t lower = vcgtq_s16(gain, vdupq_n_s16(0));
                xt = vbslq_s16(lower, xb, xt);
                yt = vbslq_s16(lower, vdupq_n_s16(ly), yt);
            }
            uint16x8x2_t best = {{vreinterpretq_u16_s16(xt), vreinterpretq_u16_s16(yt)}};
            if (c->has_extrema) {
                uint16x8x2_t old = vld2q_u16(&c->ext[k][0]);
                int16x8_t dx = vreinterpretq_s16_u16(vsubq_u16(best.val[0], old.val[0]));
                int16x8_t dy = vreinterpretq_s16_u16(vsubq_u16(best.val[1], old.val[1]));
                uint16x8_t up = vcgtq_s16(vmlaq_s16(vmulq_s16(dir.val[0], dx), dir.val[1], dy), vdupq_n_s16(0));
                best.val[0] = vbslq_u16(up, best.val[0], old.val[0]);
                best.val[1] = vbslq_u16(up, best.val[1], old.val[1]);
            }
            vst2q_u16(&c->ext[k][0], best);
        }
        c->has_extrema = 1;
        return;
    }
#elif defined(NAPA_SSE2)
    /* Keep (x,y) together: pmaddwd projects four coordinate differences
     * directly onto their directions. comp_dirs signs are constant per group:
     * 0..3 all dx>0, 4..7 and 8..11 all dx<=0, 12..15 only lane 0 has dx<=0. */
    if (!aspect) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i left = _mm_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)lx));
        const __m128i right = _mm_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)rx));
        const __m128i d0 = _mm_loadu_si128((const __m128i *)&comp_dirs[0][0]);
        const __m128i d1 = _mm_loadu_si128((const __m128i *)&comp_dirs[4][0]);
        const __m128i d2 = _mm_loadu_si128((const __m128i *)&comp_dirs[8][0]);
        const __m128i d3 = _mm_loadu_si128((const __m128i *)&comp_dirs[12][0]);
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

static void comp_flush_row(component *c) {
    int x0 = c->work.rows.x0, x1 = c->work.rows.x1, y = c->work.rows.y;
    update_extrema(c, y, x0, x1, y, x0, x1, c->work.rows.aspect);
}

/* Runs arrive in raster order with the pending row initially at -1. */
static void comp_add_run(component *c, const napa_run *r) {
    if (r->y != c->work.rows.y) {
        if (c->work.rows.y >= 0) comp_flush_row(c);
        c->work.rows.y = r->y, c->work.rows.x0 = r->x0;
    }
    c->work.rows.x1 = r->x1;
    c->count += r->x1 - r->x0 + 1;
}

/* Row-pair runs (label_row_pair). The first dark bit at or after x, and the last at or before x, of a
 * row known to have one there. */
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

/* Samples x0..x1 dark in both rows a and b. */
#ifdef NAPA_SSE2
static NAPA_FORCE_INLINE int bits_count_both_impl(const uint64_t *a, const uint64_t *b, int x0, int x1, const int hw) {
    int high = x1 - (x0 & ~7);
    if (high < 64) {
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
/* bits_count_both for comp_add_pair_run_impl: inlined with the POPCNT instruction when hw is 1, as INDEX_POPCOUNT. */
#ifdef NAPA_SSSE3_DISPATCH
#define PAIR_COUNT_BOTH(hw, a, b, x0, x1) ((hw) ? bits_count_both_impl(a, b, x0, x1, 1) : bits_count_both(a, b, x0, x1))
#else
#define PAIR_COUNT_BOTH(hw, a, b, x0, x1) ((void)(hw), bits_count_both(a, b, x0, x1))
#endif

/* Fold the pending row pair into the extremes: its top row, then its bottom row, as comp_add_run's
 * flushes would. A negative x1 is -x1 - 1 of a union run whose last dark sample is still to find. */
static void comp_flush_pair(component *c, const uint64_t *bits, int stride) {
    if (c->work.rows.pair_y == -2) {
        /* The runs read so far fill a rectangle across the component's width.
         * Its first or last row supplies each exact extremum. */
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

/* comp_add_run for row-pair runs, which arrive pair by pair: runs dark in the top row left to right,
 * then the rest left to right (label_row_pair). A union run dark in one row only is exactly that row's
 * run. One dark in both counts its samples as its length plus the columns dark in both rows, and its
 * rows' extents come from the dark bits: the top row's last only at the flush. Runs dark in the bottom
 * row arrive in two sweeps, so its extents take the outermost. */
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
        c->count += r->x1 - r->x0 + 1 + PAIR_COUNT_BOTH(hw, t, b, r->x0, r->x1);
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = first_bit(t, r->x0);
        c->work.rows.top_x1 = -r->x1 - 1;
        /* The first such run is the leftmost dark in the bottom row so far: only top-row runs came before. */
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
        /* Runs are disjoint: compare with the range of the run holding the current extreme. */
        if (r->x0 < c->work.rows.bot_x0) c->work.rows.bot_x0 = r->x0;
        if (r->x1 > (c->work.rows.bot_x1 >= 0 ? c->work.rows.bot_x1 : -c->work.rows.bot_x1 - 1)) c->work.rows.bot_x1 = r->x1;
    }
}
/* hw is a constant 1 in the copies built for the POPCNT instruction (comp_add_pair_runs_popcnt) and 0 here. */
static NAPA_FORCE_INLINE void comp_add_pair_run(component *c, const napa_run *r, const uint64_t *bits, int stride) {
    comp_add_pair_run_impl(c, r, bits, stride, 0);
}

static double quad_area_pts(int p[4][2]) {
    int acx = p[2][0] - p[0][0], acy = p[2][1] - p[0][1];
    int bdx = p[3][0] - p[1][0], bdy = p[3][1] - p[1][1];
    return 0.5 * fabs((double)((int64_t)acx * bdy - (int64_t)acy * bdx));
}

/* The component holding piece r, once split_pieces has joined pieces: a joined piece's count holds
 * -(parent + 1), and parents are earlier pieces, so the root is the component's first. */
static int32_t joined_root(blob_box *B, int32_t r) {
    while (B[r].count < 0) {
        int32_t p = -B[r].count - 1;
        if (B[p].count < 0) B[r].count = B[p].count; /* path halving */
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

/* Level coordinates stay below NAPA_MAX_SIDE, so a box's minx has a spare top bit: it marks a component seen this stage. */
#define PIECE_SEEN 0x8000u
typedef char napa_side_fits_15_bits[NAPA_MAX_SIDE < 0x8000 ? 1 : -1];

/* Less than a fifth of the box dark: too sparse for a tag outline. */
static int box_is_sparse(int count, int width, int height) {
    return (double)count / ((double)width * height) < 0.2;
}

static int ordinary_box_in_band(int small, int big, int min_size, int max_size) {
    return small >= min_size && big <= max_size && big <= 8 * small;
}

/* Outlines on the finest grids wider and taller than this, in level samples, are large: they are not proposed as
 * split pieces, and a whole is held back (dense_whole_needs_deferral). */
#define NAPA_DENSE_WHOLE_PX 72

/* Large outlines on the finest grids can merge into the background at coarser levels, so they are held back and
 * fitted from the fine outline with the last level's candidates. */
static int dense_whole_needs_deferral(int base, int s, int last, int width, int height) {
    return base == 1 && s <= 2 && !last && width > NAPA_DENSE_WHOLE_PX && height > NAPA_DENSE_WHOLE_PX;
}

/* Whether the candidate loop sets an ordinary whole aside for the terminal replay (remember_fine_whole) instead of
 * trying it now: undersized for the search, or dense on a fine level. The threaded pre-pass numbers the wholes it works
 * out ahead by this same test (whole_index), so the two must agree. */
static int whole_set_aside(int base, int lo, int s, int last, int width, int height) {
    return (base > 1 && (width < lo || height < lo)) || dense_whole_needs_deferral(base, s, last, width, height);
}

/* A whole set aside for the terminal replay, with the stride and fit policy of the level that found it. */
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

/* Propose component r as piece n if it passes the candidate size and shape test on its own, the first time it
 * is seen this stage. Returns the new piece count, or -1 when out of memory. */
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

/* One stage of split_pieces: E holds *n_pairs run pairs. Rewrite them as pairs of the components they
 * join so far (dropping pairs already joined), propose each such component that passes the candidate
 * size and shape test on its own, then join the pairs. Returns the new piece count, or -1. */
static int join_pairs(napa_detector *det, int32_t *E, size_t *n_pairs, int n, int lo, int hi, int dense) {
    blob_box *B = det->boxes;
    const int32_t *P = det->parent;
    size_t ne = 0;
    for (size_t e = 0; e < *n_pairs; e += 2) {
        int32_t ra = joined_root(B, -P[E[e]] - 1), rb = joined_root(B, -P[E[e + 1]] - 1);
        if (ra == rb) continue; /* joined another way */
        E[ne++] = ra;
        E[ne++] = rb;
        if ((n = propose_piece(det, ra, n, lo, hi, dense)) < 0 || (n = propose_piece(det, rb, n, lo, hi, dense)) < 0)
            return -1;
    }
    *n_pairs = ne;
    /* The later component merges into the earlier one. Every component a join touches is the root of a pair
     * already reached here, so clearing marks pair by pair leaves none in a box that is read. */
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

/* split_touching: the level was labelled with necks and corner contacts left unjoined. A tag whose border
 * touches another dark shape only at a corner (an AprilGrid's corner squares, a checkerboard) is one
 * eight-connected blob with it, which isn't tag-shaped; anti-aliasing often leaves a one-sample neck at
 * such a corner instead. Join the necks, then the corners, proposing the pieces on either side of each
 * before it is joined: the finest pieces separate tags at necks, the next keep a tag whole where its own
 * thin border has necks. Supported filled-corner edges were never recorded, so afterwards the boxes
 * are the same blobs as ordinary detection. Returns the number of pieces, neck-stage pieces first (*fine of
 * them), or -1 when out of memory. */
static int split_pieces(napa_detector *det, int lo, int hi, int dense, int *fine) {
    int n = join_pairs(det, det->neck, &det->neck_n, 0, lo, hi, dense);
    if (n < 0) return -1;
    *fine = n;
    /* Each neck pair's components' roots now, before corner joins (and path halving) pass them by. */
    for (size_t e = 0; e < det->neck_n; e++) det->neck_root[e] = joined_root(det->boxes, det->neck[e]);
    return join_pairs(det, det->diag, &det->diag_n, n, lo, hi, dense);
}

/* Whether a found tag touches dark shapes at its corners, as grid tags do: just outside at least three corners,
 * diagonally, the image is darker than halfway between the tag's border there and its quiet zone. (A tag lying on
 * grass or against an edge has dark beyond one or two corners.) Families with data cells outside the border have them
 * where these samples fall, so their boards may not be recognised. */
static int corners_touch(const image_view *view, const napa_detection *d, double cells) {
    const double *c = d->corners;
    int dark = 0;
    for (int k = 0; k < 4; k++) {
        int a = (k + 3) & 3, b = (k + 1) & 3, opposite = (k + 2) & 3;
        /* One cell along each side, away from the corner's two neighbours. */
        double ux = (c[2 * k] - c[2 * b]) / cells, uy = (c[2 * k + 1] - c[2 * b + 1]) / cells;
        double vx = (c[2 * k] - c[2 * a]) / cells, vy = (c[2 * k + 1] - c[2 * a + 1]) / cells;
        double outside = sample_bilinear(view, c[2 * k] + 0.6 * (ux + vx), c[2 * k + 1] + 0.6 * (uy + vy));
        double border = sample_bilinear(view, c[2 * k] - 0.5 * (ux + vx), c[2 * k + 1] - 0.5 * (uy + vy));
        /* The quiet zone beside the side from this corner to the next. */
        double qx = 0.5 * (c[2 * k] + c[2 * b]) + 0.6 * 0.5 * (vx + (c[2 * b] - c[2 * opposite]) / cells);
        double qy = 0.5 * (c[2 * k + 1] + c[2 * b + 1]) + 0.6 * 0.5 * (vy + (c[2 * b + 1] - c[2 * opposite + 1]) / cells);
        dark += outside < 0.5 * (border + sample_bilinear(view, qx, qy));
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

/* Stores detection index's centre, growing *centers as needed: coverage tests read it for every proposal. */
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

/* Whether (x, y) lies inside the detection's quad, either winding. A nearby centre alone isn't enough: an
 * oblique tag's centre can be close to a point outside it. */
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

/* 1 + the index of the first centre within radius of (x, y), or 0. */
static NAPA_FORCE_INLINE int first_near(const vec2 *centers, int n, double x, double y, double radius) {
    int i = 0;
#ifdef NAPA_NEON64
    const float64x2_t xx = vdupq_n_f64(x), yy = vdupq_n_f64(y), rr = vdupq_n_f64(radius);
    /* Skip four distant centres together, then locate the first hit in scalar order. */
    for (; sizeof(vec2) == 2 * sizeof(double) && n - i >= 4; i += 4) {
        double xy[8];
        memcpy(xy, centers + i, sizeof xy);
        float64x2x2_t a = vld2q_f64(xy), b = vld2q_f64(xy + 4);
        uint64x2_t ma = vcltq_f64(vaddq_f64(vabdq_f64(a.val[0], xx), vabdq_f64(a.val[1], yy)), rr);
        uint64x2_t mb = vcltq_f64(vaddq_f64(vabdq_f64(b.val[0], xx), vabdq_f64(b.val[1], yy)), rr);
        if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(ma, mb)))) break;
    }
#endif
    for (; i < n; i++)
        if (fabs(centers[i].x - x) + fabs(centers[i].y - y) < radius) return i + 1;
    return 0;
}

/* Whether a detection from index start on, with its centre within radius, contains (x, y). */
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

/* Where to look for an earlier copy of d: its centre, within a quarter of its diagonal's taxicab length plus two
 * pixels. */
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
