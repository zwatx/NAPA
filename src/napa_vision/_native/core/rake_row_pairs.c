/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
static NAPA_FORCE_INLINE int runs_from_edges(const uint64_t *mask, int lw, int words, int y, napa_run *R, int n) {
    int open = 0, x0 = 0;
    for (int w = 0; w < words; w++) {
        for (uint64_t e = mask[w]; e; e &= e - 1) {
            int x = 64 * w + napa_ctz64(e);
            if (!open) {
                x0 = x, open = 1;
            } else {
                R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(x - 1), R[n].y = (uint16_t)y, R[n].rows = 1;
                n++, open = 0;
            }
        }
    }
    if (open) {
        R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(lw - 1), R[n].y = (uint16_t)y, R[n].rows = 1;
        n++;
    }
    return n;
}

static NAPA_FORCE_INLINE int bits_any(const uint64_t *b, int lo, int hi) {
#if defined(NAPA_SSE2) || defined(NAPA_NEON64_LE)
    /* Unaligned 8-byte load relies on the row's trailing zero word. */
    int high = hi - (lo & ~7);
    if (high < 64) {
        uint64_t v;
        memcpy(&v, (const uint8_t *)b + (lo >> 3), sizeof(v));
        return ((v << (63 - high)) >> (63 - (hi - lo))) != 0;
    }
#endif
    int w = lo >> 6, last = hi >> 6;
    uint64_t v = b[w] & (~(uint64_t)0 << (lo & 63));
    while (w < last && !v) v = b[++w];
    if (w == last) v &= ~(uint64_t)0 >> (63 - (hi & 63));
    return v != 0;
}

/* Bit x marks a valid 8-connected contact in cols {x-1, x}; carry packs prev bit 63 (up:0, dn:1); reads trailing zero word. */
static NAPA_FORCE_INLINE uint64_t boundary_word(const label_context *ctx, int lw, int lh, int factor,
                                                const uint64_t *up, const uint64_t *dn, int w, int y, int *carry) {
    const uint64_t u = up[w], d = dn[w], ul = u << 1 | (uint64_t)(*carry & 1), dl = d << 1 | (uint64_t)(*carry >> 1);
    *carry = (int)(u >> 63) | (int)(d >> 63) << 1;
    uint64_t win = (u | ul) & (d | dl);
    if (!win) return 0;
    uint64_t diagonals = (u ^ d) & (ul ^ dl) & (u ^ ul);
    if (!diagonals) return win;
    const uint64_t u2 = u << 2 | (w ? up[w - 1] >> 62 : 0), d2 = d << 2 | (w ? dn[w - 1] >> 62 : 0);
    const uint64_t u1 = u >> 1 | up[w + 1] << 63, d1 = d >> 1 | dn[w + 1] << 63;
    const uint64_t kept = ((ul & u2 & d1) | (dl & d2 & u1)) & diagonals;
    for (uint64_t diag = kept; diag; diag &= diag - 1) {
        const int x = 64 * w + napa_ctz64(diag);
        if (separate_bit_contact(ctx, lw, lh, factor, up, dn, x - 1, y, (int)(ul >> (x & 63)) & 1))
            win &= ~((uint64_t)1 << (x & 63));
    }
    return win;
}

static NAPA_FORCE_INLINE void boundary_windows(const label_context *ctx, int lw, int lh, int factor,
                                               const uint64_t *up, const uint64_t *dn, int words, int y,
                                               uint64_t *junction) {
    int carry = 0;
    for (int w = 0; w < words; w++) junction[w] = boundary_word(ctx, lw, lh, factor, up, dn, w, y, &carry);
    junction[words] = 0;
}

static NAPA_FORCE_INLINE int index_pair(const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
                                        const uint64_t *top, const uint64_t *bot, int has_bottom, int words, int y,
                                        uint16_t *edges, uint64_t *ft, uint64_t *fb,
                                        uint64_t *junction, int *top_runs, int *has_junc, const int hw) {
    uint64_t carry = 0, ct = 0, cb = 0, any_junc = 0;
    int count = 0, n_top = 0, boundary = 0;
    for (int w = 0; w < words; w++) {
        const uint64_t t = top[w], b = has_bottom ? bot[w] : 0, x = t | b;
        if (!x) {
            if (carry) edges[count++] = (uint16_t)(64 * w);
            ft[w] = ct;
            n_top += (int)ct;
            fb[w] = cb;
            carry = ct = cb = 0;
            if (up) {
                if (!(boundary & 2)) {
                    boundary = (int)(up[w] >> 63);
                    junction[w] = 0;
                } else {
                    const uint64_t jw = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
                    junction[w] = jw;
                    any_junc |= jw;
                }
            }
            continue;
        }
        const uint64_t tn = t >> 1 | top[w + 1] << 63, bn = has_bottom ? b >> 1 | bot[w + 1] << 63 : 0;
        uint64_t diagonal = (t ^ b) & (tn ^ bn) & (t ^ tn);
        if (diagonal) {
            const uint64_t tp = t << 1 | (w ? top[w - 1] >> 63 : 0), t2 = t >> 2 | top[w + 1] << 62;
            const uint64_t bp = has_bottom ? b << 1 | (w ? bot[w - 1] >> 63 : 0) : 0;
            const uint64_t b2 = has_bottom ? b >> 2 | bot[w + 1] << 62 : 0;
            for (uint64_t d = diagonal & ((t & tp & b2) | (b & bp & t2)); d; d &= d - 1) {
                const int at = 64 * w + napa_ctz64(d);
                if (separate_bit_contact(ctx, lw, lh, factor, top, bot, at, y + 1, (int)(t >> (at & 63)) & 1)) return -1;
            }
        }
        const uint64_t e = x ^ (x << 1 | carry);
        carry = x >> 63;
        if (e) {
            uint64_t remaining = e;
            uint16_t *out = edges + count;
            do {
                for (int lane = 0; lane < 4; lane++) {
                    out[lane] = (uint16_t)(64 * w + napa_ctz64(remaining | (UINT64_C(1) << 63)));
                    remaining &= remaining - 1;
                }
                out += 4;
            } while (remaining);
            count += INDEX_POPCOUNT(hw, e);
        }
        /* Since t,b <= x, x + t propagates a carry to the 0 bit after each run iff t is nonzero in it. */
        uint64_t sum = x + t, v = sum + ct;
        ct = (uint64_t)((sum < x) | (v < sum));
        ft[w] = v & ~x;
        n_top += INDEX_POPCOUNT(hw, ft[w]);
        sum = x + b, v = sum + cb;
        cb = (uint64_t)((sum < x) | (v < sum));
        fb[w] = v & ~x;
        if (up) {
            const uint64_t jw = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
            junction[w] = jw;
            any_junc |= jw;
        }
    }
    ft[words] = ct, fb[words] = cb;
    if (up) junction[words] = 0;
    *top_runs = n_top + (int)ct;
    *has_junc = any_junc != 0;
    return count;
}

static NAPA_FORCE_INLINE int join_above(const label_context *ctx, int c, int parent, const row_link **cursor,
                                         const uint64_t *junction) {
    const int x0 = ctx->runs[c].x0, x1 = ctx->runs[c].x1;
    if (!bits_any(junction, x0, x1 + 1)) return parent;
    const row_link *link = *cursor;
    while (link->x1 + 1 < x0) link++;
    *cursor = link;
    if (link[1].x0 > x1 + 1 && parent == c) return link->parent;
    for (; link->x0 <= x1 + 1; link++) {
        int lo = link->x0 > x0 ? link->x0 : x0;
        int hi = (link->x1 < x1 ? link->x1 : x1) + 1;
        if (!bits_any(junction, lo, hi)) continue;
        if (parent == c) parent = link->parent;
        else if (parent != link->parent) union_roots(ctx->parent, parent, link->parent);
    }
    return parent;
}

static NAPA_FORCE_INLINE int label_single_rows(const label_context *ctx, int lw, int lh, int factor, int y, int n,
                                               const uint64_t *up, const uint64_t *top, const uint64_t *bot, int words,
                                               const row_link *prank, row_link *rank, uint64_t *mask, int32_t *prefix,
                                               uint64_t *tmask, int32_t *tprefix, uint64_t *junction, const int hw) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int start = n;
    if (prank) boundary_windows(ctx, lw, lh, factor, up, top, words, y, junction);
    index_edges(top, top, words, tmask, tprefix, hw);
    n = runs_from_edges(tmask, lw, words, y, R, n);
    for (int c = start; c < n; c++)
        P[c] = prank ? join_above(ctx, c, c, &prank, junction) : c;
    const int mid = n;
    index_edges(bot, bot, words, mask, prefix, hw);
    n = runs_from_edges(mask, lw, words, y + 1, R, n);
    for (int b = mid; b < n; b++) {
        label_indexed_run(ctx, lw, lh, factor, b, start, tmask, tprefix, 0, hw);
        rank[b - mid] = (row_link){R[b].x0, R[b].x1, P[b]};
    }
    rank[n - mid] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    return n;
}

static NAPA_FORCE_INLINE int label_row_pair(const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
                                            const row_link *prank, row_link *rank, uint64_t *mask, int32_t *prefix, uint64_t *scratch[3],
                                            int32_t *tprefix) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int words = (lw + 63) / 64, stride = words + 1;
    const uint64_t *top = ctx->level_bits + (size_t)y * stride, *bot = top + stride;
    const uint64_t *up = prank ? top - stride : NULL;
    uint64_t *junction = ctx->scratch->row_bits, *ft = scratch[0], *fb = scratch[1];
    uint16_t *edge = ctx->scratch->row_edges;
    int top_runs, has_junc = 0;
    int ne = index_pair(ctx, lw, lh, factor, up, top, bot, has_bottom, words, y, edge, ft, fb, junction, &top_runs, &has_junc, 0);
    if (ne >= 0) {
        /* Place top-bearing runs before bottom-only runs to preserve single-row raster order for roots. */
        int bottom_slot = n + top_runs;
        if (ne & 1) edge[ne++] = (uint16_t)lw;
        if (!prank || !has_junc) {
            for (int k = 0; k < ne; k += 2) {
                const int x0 = edge[k], end = edge[k + 1], x1 = end - 1;
                const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
                const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
                const int id = top_bit ? n++ : bottom_slot++;
                R[id] = (napa_run){(uint16_t)x0, (uint16_t)x1, (uint16_t)y, (uint16_t)(top_bit | bottom_bit << 1)};
                P[id] = id;
                rank[k / 2] = (row_link){(uint16_t)x0, (uint16_t)x1, id};
            }
        } else {
            for (int k = 0; k < ne; k += 2) {
                const int x0 = edge[k], end = edge[k + 1], x1 = end - 1;
                const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
                const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
                const int id = top_bit ? n++ : bottom_slot++;
                R[id] = (napa_run){(uint16_t)x0, (uint16_t)x1, (uint16_t)y, (uint16_t)(top_bit | bottom_bit << 1)};
                P[id] = top_bit ? join_above(ctx, id, id, &prank, junction) : id;
                rank[k / 2] = (row_link){(uint16_t)x0, (uint16_t)x1, P[id]};
            }
        }
        n = bottom_slot;
        rank[ne / 2] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    } else {
        n = label_single_rows(ctx, lw, lh, factor, y, n, up, top, bot, words, prank, rank, mask, prefix, scratch[2],
                              tprefix, junction, 0);
    }
    return n;
}

#if defined(NAPA_SSSE3_DISPATCH) || defined(NAPA_NEON64_LE)
typedef char napa_run_pack_check[(sizeof(napa_run) == 8 && offsetof(napa_run, x0) == 0 && offsetof(napa_run, x1) == 2 &&
                                  offsetof(napa_run, y) == 4 && offsetof(napa_run, rows) == 6) ? 1 : -1];
typedef char napa_link_pack_check[(sizeof(row_link) == 8 && offsetof(row_link, x0) == 0 && offsetof(row_link, x1) == 2 &&
                                   offsetof(row_link, parent) == 4) ? 1 : -1];
NAPA_ALIGN64 static const uint16_t napa_edge_pos16_lut[256][8] = {
    {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {1,0,0,0,0,0,0,0}, {0,1,0,0,0,0,0,0},
    {2,0,0,0,0,0,0,0}, {0,2,0,0,0,0,0,0}, {1,2,0,0,0,0,0,0}, {0,1,2,0,0,0,0,0},
    {3,0,0,0,0,0,0,0}, {0,3,0,0,0,0,0,0}, {1,3,0,0,0,0,0,0}, {0,1,3,0,0,0,0,0},
    {2,3,0,0,0,0,0,0}, {0,2,3,0,0,0,0,0}, {1,2,3,0,0,0,0,0}, {0,1,2,3,0,0,0,0},
    {4,0,0,0,0,0,0,0}, {0,4,0,0,0,0,0,0}, {1,4,0,0,0,0,0,0}, {0,1,4,0,0,0,0,0},
    {2,4,0,0,0,0,0,0}, {0,2,4,0,0,0,0,0}, {1,2,4,0,0,0,0,0}, {0,1,2,4,0,0,0,0},
    {3,4,0,0,0,0,0,0}, {0,3,4,0,0,0,0,0}, {1,3,4,0,0,0,0,0}, {0,1,3,4,0,0,0,0},
    {2,3,4,0,0,0,0,0}, {0,2,3,4,0,0,0,0}, {1,2,3,4,0,0,0,0}, {0,1,2,3,4,0,0,0},
    {5,0,0,0,0,0,0,0}, {0,5,0,0,0,0,0,0}, {1,5,0,0,0,0,0,0}, {0,1,5,0,0,0,0,0},
    {2,5,0,0,0,0,0,0}, {0,2,5,0,0,0,0,0}, {1,2,5,0,0,0,0,0}, {0,1,2,5,0,0,0,0},
    {3,5,0,0,0,0,0,0}, {0,3,5,0,0,0,0,0}, {1,3,5,0,0,0,0,0}, {0,1,3,5,0,0,0,0},
    {2,3,5,0,0,0,0,0}, {0,2,3,5,0,0,0,0}, {1,2,3,5,0,0,0,0}, {0,1,2,3,5,0,0,0},
    {4,5,0,0,0,0,0,0}, {0,4,5,0,0,0,0,0}, {1,4,5,0,0,0,0,0}, {0,1,4,5,0,0,0,0},
    {2,4,5,0,0,0,0,0}, {0,2,4,5,0,0,0,0}, {1,2,4,5,0,0,0,0}, {0,1,2,4,5,0,0,0},
    {3,4,5,0,0,0,0,0}, {0,3,4,5,0,0,0,0}, {1,3,4,5,0,0,0,0}, {0,1,3,4,5,0,0,0},
    {2,3,4,5,0,0,0,0}, {0,2,3,4,5,0,0,0}, {1,2,3,4,5,0,0,0}, {0,1,2,3,4,5,0,0},
    {6,0,0,0,0,0,0,0}, {0,6,0,0,0,0,0,0}, {1,6,0,0,0,0,0,0}, {0,1,6,0,0,0,0,0},
    {2,6,0,0,0,0,0,0}, {0,2,6,0,0,0,0,0}, {1,2,6,0,0,0,0,0}, {0,1,2,6,0,0,0,0},
    {3,6,0,0,0,0,0,0}, {0,3,6,0,0,0,0,0}, {1,3,6,0,0,0,0,0}, {0,1,3,6,0,0,0,0},
    {2,3,6,0,0,0,0,0}, {0,2,3,6,0,0,0,0}, {1,2,3,6,0,0,0,0}, {0,1,2,3,6,0,0,0},
    {4,6,0,0,0,0,0,0}, {0,4,6,0,0,0,0,0}, {1,4,6,0,0,0,0,0}, {0,1,4,6,0,0,0,0},
    {2,4,6,0,0,0,0,0}, {0,2,4,6,0,0,0,0}, {1,2,4,6,0,0,0,0}, {0,1,2,4,6,0,0,0},
    {3,4,6,0,0,0,0,0}, {0,3,4,6,0,0,0,0}, {1,3,4,6,0,0,0,0}, {0,1,3,4,6,0,0,0},
    {2,3,4,6,0,0,0,0}, {0,2,3,4,6,0,0,0}, {1,2,3,4,6,0,0,0}, {0,1,2,3,4,6,0,0},
    {5,6,0,0,0,0,0,0}, {0,5,6,0,0,0,0,0}, {1,5,6,0,0,0,0,0}, {0,1,5,6,0,0,0,0},
    {2,5,6,0,0,0,0,0}, {0,2,5,6,0,0,0,0}, {1,2,5,6,0,0,0,0}, {0,1,2,5,6,0,0,0},
    {3,5,6,0,0,0,0,0}, {0,3,5,6,0,0,0,0}, {1,3,5,6,0,0,0,0}, {0,1,3,5,6,0,0,0},
    {2,3,5,6,0,0,0,0}, {0,2,3,5,6,0,0,0}, {1,2,3,5,6,0,0,0}, {0,1,2,3,5,6,0,0},
    {4,5,6,0,0,0,0,0}, {0,4,5,6,0,0,0,0}, {1,4,5,6,0,0,0,0}, {0,1,4,5,6,0,0,0},
    {2,4,5,6,0,0,0,0}, {0,2,4,5,6,0,0,0}, {1,2,4,5,6,0,0,0}, {0,1,2,4,5,6,0,0},
    {3,4,5,6,0,0,0,0}, {0,3,4,5,6,0,0,0}, {1,3,4,5,6,0,0,0}, {0,1,3,4,5,6,0,0},
    {2,3,4,5,6,0,0,0}, {0,2,3,4,5,6,0,0}, {1,2,3,4,5,6,0,0}, {0,1,2,3,4,5,6,0},
    {7,0,0,0,0,0,0,0}, {0,7,0,0,0,0,0,0}, {1,7,0,0,0,0,0,0}, {0,1,7,0,0,0,0,0},
    {2,7,0,0,0,0,0,0}, {0,2,7,0,0,0,0,0}, {1,2,7,0,0,0,0,0}, {0,1,2,7,0,0,0,0},
    {3,7,0,0,0,0,0,0}, {0,3,7,0,0,0,0,0}, {1,3,7,0,0,0,0,0}, {0,1,3,7,0,0,0,0},
    {2,3,7,0,0,0,0,0}, {0,2,3,7,0,0,0,0}, {1,2,3,7,0,0,0,0}, {0,1,2,3,7,0,0,0},
    {4,7,0,0,0,0,0,0}, {0,4,7,0,0,0,0,0}, {1,4,7,0,0,0,0,0}, {0,1,4,7,0,0,0,0},
    {2,4,7,0,0,0,0,0}, {0,2,4,7,0,0,0,0}, {1,2,4,7,0,0,0,0}, {0,1,2,4,7,0,0,0},
    {3,4,7,0,0,0,0,0}, {0,3,4,7,0,0,0,0}, {1,3,4,7,0,0,0,0}, {0,1,3,4,7,0,0,0},
    {2,3,4,7,0,0,0,0}, {0,2,3,4,7,0,0,0}, {1,2,3,4,7,0,0,0}, {0,1,2,3,4,7,0,0},
    {5,7,0,0,0,0,0,0}, {0,5,7,0,0,0,0,0}, {1,5,7,0,0,0,0,0}, {0,1,5,7,0,0,0,0},
    {2,5,7,0,0,0,0,0}, {0,2,5,7,0,0,0,0}, {1,2,5,7,0,0,0,0}, {0,1,2,5,7,0,0,0},
    {3,5,7,0,0,0,0,0}, {0,3,5,7,0,0,0,0}, {1,3,5,7,0,0,0,0}, {0,1,3,5,7,0,0,0},
    {2,3,5,7,0,0,0,0}, {0,2,3,5,7,0,0,0}, {1,2,3,5,7,0,0,0}, {0,1,2,3,5,7,0,0},
    {4,5,7,0,0,0,0,0}, {0,4,5,7,0,0,0,0}, {1,4,5,7,0,0,0,0}, {0,1,4,5,7,0,0,0},
    {2,4,5,7,0,0,0,0}, {0,2,4,5,7,0,0,0}, {1,2,4,5,7,0,0,0}, {0,1,2,4,5,7,0,0},
    {3,4,5,7,0,0,0,0}, {0,3,4,5,7,0,0,0}, {1,3,4,5,7,0,0,0}, {0,1,3,4,5,7,0,0},
    {2,3,4,5,7,0,0,0}, {0,2,3,4,5,7,0,0}, {1,2,3,4,5,7,0,0}, {0,1,2,3,4,5,7,0},
    {6,7,0,0,0,0,0,0}, {0,6,7,0,0,0,0,0}, {1,6,7,0,0,0,0,0}, {0,1,6,7,0,0,0,0},
    {2,6,7,0,0,0,0,0}, {0,2,6,7,0,0,0,0}, {1,2,6,7,0,0,0,0}, {0,1,2,6,7,0,0,0},
    {3,6,7,0,0,0,0,0}, {0,3,6,7,0,0,0,0}, {1,3,6,7,0,0,0,0}, {0,1,3,6,7,0,0,0},
    {2,3,6,7,0,0,0,0}, {0,2,3,6,7,0,0,0}, {1,2,3,6,7,0,0,0}, {0,1,2,3,6,7,0,0},
    {4,6,7,0,0,0,0,0}, {0,4,6,7,0,0,0,0}, {1,4,6,7,0,0,0,0}, {0,1,4,6,7,0,0,0},
    {2,4,6,7,0,0,0,0}, {0,2,4,6,7,0,0,0}, {1,2,4,6,7,0,0,0}, {0,1,2,4,6,7,0,0},
    {3,4,6,7,0,0,0,0}, {0,3,4,6,7,0,0,0}, {1,3,4,6,7,0,0,0}, {0,1,3,4,6,7,0,0},
    {2,3,4,6,7,0,0,0}, {0,2,3,4,6,7,0,0}, {1,2,3,4,6,7,0,0}, {0,1,2,3,4,6,7,0},
    {5,6,7,0,0,0,0,0}, {0,5,6,7,0,0,0,0}, {1,5,6,7,0,0,0,0}, {0,1,5,6,7,0,0,0},
    {2,5,6,7,0,0,0,0}, {0,2,5,6,7,0,0,0}, {1,2,5,6,7,0,0,0}, {0,1,2,5,6,7,0,0},
    {3,5,6,7,0,0,0,0}, {0,3,5,6,7,0,0,0}, {1,3,5,6,7,0,0,0}, {0,1,3,5,6,7,0,0},
    {2,3,5,6,7,0,0,0}, {0,2,3,5,6,7,0,0}, {1,2,3,5,6,7,0,0}, {0,1,2,3,5,6,7,0},
    {4,5,6,7,0,0,0,0}, {0,4,5,6,7,0,0,0}, {1,4,5,6,7,0,0,0}, {0,1,4,5,6,7,0,0},
    {2,4,5,6,7,0,0,0}, {0,2,4,5,6,7,0,0}, {1,2,4,5,6,7,0,0}, {0,1,2,4,5,6,7,0},
    {3,4,5,6,7,0,0,0}, {0,3,4,5,6,7,0,0}, {1,3,4,5,6,7,0,0}, {0,1,3,4,5,6,7,0},
    {2,3,4,5,6,7,0,0}, {0,2,3,4,5,6,7,0}, {1,2,3,4,5,6,7,0}, {0,1,2,3,4,5,6,7}
};
static const uint8_t napa_edge_cnt_lut[256] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8};
#endif

#ifdef NAPA_NEON64_LE
/* Apple cores move GPRs to SIMD in a cycle or two and find the run above by a popcount of its row's edges. Cortex-A
   cores pay several cycles each way on that dependent path, so Linux AArch64 builds, which mostly run on them, walk
   a cursor and skip the edge index. */
#ifdef NAPA_LINUX_AARCH64
enum { LINK_CURSOR = 1 };
#else
enum { LINK_CURSOR = 0 };
#endif

static NAPA_NOINLINE int label_row_pair_fallback_neon(
    const label_context *ctx, int lw, int lh, int factor, int y, int n,
    const uint64_t *up, const uint64_t *top, const uint64_t *bot, int words,
    const row_link *prank, row_link *rank, uint64_t *mask, int32_t *prefix,
    uint64_t *tmask, int32_t *tprefix, uint64_t *junction) {
    return label_single_rows(ctx, lw, lh, factor, y, n, up, top, bot, words, prank, rank, mask, prefix, tmask, tprefix,
                             junction, 0);
}

/* The NEON and x86 pair labellers (label_row_pair_neon, label_row_pair_x86_impl) repeat label_row_pair's connectivity,
 * junction and run-order rules: change all three together. native_contact_kernels.c checks them against a flood fill. */
static NAPA_FORCE_INLINE int index_pair_neon_both(
    const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
    const uint64_t *top, const uint64_t *bot, int words, int y,
    uint16_t *edges, uint64_t *ft, uint64_t *fb,
    uint64_t *junction, uint64_t *mask, int32_t *prefix, int *top_runs, int *has_junc) {
    uint64_t carry = 0, ct = 0, cb = 0, any_junc = 0;
    int count = 0, n_top = 0, boundary = 0;
    const uint16x8_t v8 = vdupq_n_u16(8);
    for (int w = 0; w < words; w++) {
        const uint64_t t = top[w], b = bot[w], x = t | b;
        if (!x) {
            if (carry) edges[count++] = (uint16_t)(64 * w);
            if (!LINK_CURSOR) mask[w] = carry != 0, prefix[w] = count;
            ft[w] = ct;
            n_top += (int)ct;
            fb[w] = cb;
            carry = ct = cb = 0;
            if (!(boundary & 2)) {
                boundary = (int)(up[w] >> 63);
                junction[w] = 0;
            } else {
                const uint64_t jw = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
                junction[w] = jw;
                any_junc |= jw;
            }
            continue;
        }
        const uint64_t diff = t ^ b;
        if (diff) {
            uint64_t diagonal = diff & (diff >> 1) & (t ^ (t >> 1));
            if ((int64_t)diff < 0) {
                const uint64_t t1 = top[w + 1] & 1, b1 = bot[w + 1] & 1;
                diagonal |= ((t1 ^ b1) & ((t >> 63) ^ t1)) << 63;
            }
            if (diagonal) {
                const uint64_t tp = t << 1 | (w ? top[w - 1] >> 63 : 0), t2 = t >> 2 | top[w + 1] << 62;
                const uint64_t bp = b << 1 | (w ? bot[w - 1] >> 63 : 0), b2 = b >> 2 | bot[w + 1] << 62;
                for (uint64_t d = diagonal & ((t & tp & b2) | (b & bp & t2)); d; d &= d - 1) {
                    const int at = 64 * w + napa_ctz64(d);
                    if (separate_bit_contact(ctx, lw, lh, factor, top, bot, at, y + 1, (int)(t >> (at & 63)) & 1)) return -1;
                }
            }
        }
        const uint64_t e = x ^ (x << 1 | carry);
        carry = x >> 63;
        if (!LINK_CURSOR) mask[w] = e;
        if (e) {
            const uint64_t e1 = e & (e - 1);
            if (!(e1 & (e1 - 1))) {
                const int base = 64 * w;
                edges[count] = (uint16_t)(base + napa_ctz64(e));
                edges[count + 1] = (uint16_t)(base + napa_ctz64(e1 | (uint64_t)(e1 == 0)));
                count += 1 + (e1 != 0);
            } else {
                uint16_t *out = edges + count;
                uint16x8_t vbase = vdupq_n_u16((uint16_t)(64 * w));
                if ((uint32_t)e) {
                    uint32_t lo = (uint32_t)e;
                    for (int j = 0; j < 4; j++, lo >>= 8, vbase = vaddq_u16(vbase, v8)) {
                        const unsigned byte = lo & 0xffu;
                        vst1q_u16(out, vaddq_u16(vld1q_u16(napa_edge_pos16_lut[byte]), vbase));
                        out += napa_edge_cnt_lut[byte];
                    }
                } else {
                    vbase = vaddq_u16(vbase, vdupq_n_u16(32));
                }
                if (e >> 32) {
                    uint32_t hi = (uint32_t)(e >> 32);
                    for (int j = 0; j < 4; j++, hi >>= 8, vbase = vaddq_u16(vbase, v8)) {
                        const unsigned byte = hi & 0xffu;
                        vst1q_u16(out, vaddq_u16(vld1q_u16(napa_edge_pos16_lut[byte]), vbase));
                        out += napa_edge_cnt_lut[byte];
                    }
                }
                count = (int)(out - edges);
            }
        }
        if (!LINK_CURSOR) prefix[w] = count;
        uint64_t sum = x + t, v = sum + ct;
        ct = (uint64_t)((sum < x) | (v < sum));
        ft[w] = v & ~x;
        n_top += napa_popcount64(ft[w]);
        sum = x + b, v = sum + cb;
        cb = (uint64_t)((sum < x) | (v < sum));
        fb[w] = v & ~x;
        const uint64_t jw = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
        junction[w] = jw;
        any_junc |= jw;
    }
    if (!LINK_CURSOR) mask[words] = 0, prefix[words] = count;
    ft[words] = ct, fb[words] = cb;
    junction[words] = 0;
    *top_runs = n_top + (int)ct;
    *has_junc = any_junc != 0;
    return count;
}

/* masks[side] and prefixes[side] index this pair, [side ^ 1] the pair above; [2] is scratch. */
static NAPA_NOINLINE int label_row_pair_neon(
    const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
    const row_link *prank, row_link *rank, uint64_t (*masks)[INDEX_WORDS], int32_t (*prefixes)[INDEX_WORDS], int side,
    uint64_t *scratch[3]) {
    uint64_t *mask = masks[side];
    int32_t *prefix = prefixes[side], *tprefix = prefixes[2];
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int words = (lw + 63) / 64, stride = words + 1;
    const uint64_t *top = ctx->level_bits + (size_t)y * stride, *bot = top + stride;
    const uint64_t *up = prank ? top - stride : NULL;
    uint64_t *junction = ctx->scratch->row_bits, *ft = scratch[0], *fb = scratch[1];
    uint16_t *edge = ctx->scratch->row_edges;
    int top_runs, has_junc = 0;
    int ne;
    if (has_bottom && up) {
        ne = index_pair_neon_both(ctx, lw, lh, factor, up, top, bot, words, y, edge, ft, fb, junction, mask, prefix, &top_runs, &has_junc);
    } else {
        ne = index_pair(ctx, lw, lh, factor, up, top, bot, has_bottom, words, y, edge, ft, fb, junction, &top_runs, &has_junc, 0);
        if (!LINK_CURSOR && ne >= 0) index_edges(top, has_bottom ? bot : top, words, mask, prefix, 0);
    }
    if (ne < 0) {
        return label_row_pair_fallback_neon(ctx, lw, lh, factor, y, n, up, top, bot, words,
                                            prank, rank, mask, prefix, scratch[2], tprefix, junction);
    }
    const row_link *above = prank;
    int bottom_slot = n + top_runs;
    if (ne & 1) edge[ne++] = (uint16_t)lw;
    const uint64_t y_high = (uint64_t)(uint16_t)y << 32;
    const uint64_t y_top_high = y_high | (UINT64_C(1) << 48);
    if (!prank || !has_junc) {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            const int id = top_bit ? n++ : bottom_slot++;
            const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)(top_bit | (bottom_bit << 1)) << 48);
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
            memcpy(&R[id], &r64, 8);
            P[id] = id;
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    } else {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int x0 = (int)(pair_e & 0xffffu), end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            if (!top_bit) {
                const int id = bottom_slot++;
                const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)bottom_bit << 49);
                const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
                memcpy(&R[id], &r64, 8);
                P[id] = id;
                memcpy(&rank[k >> 1], &lk64, 8);
                continue;
            }
            const int id = n++;
            const uint64_t r64 = (uint64_t)span | y_top_high | ((uint64_t)bottom_bit << 49);
            memcpy(&R[id], &r64, 8);
            int parent = id;
            if (bits_any(junction, x0, end)) {
                const row_link *link;
                if (LINK_CURSOR) {
                    /* The links above are sorted, disjoint and end in a sentinel, and x0 only grows along the pair. A
                       junction means a run above reaches x0 - 1 or beyond, so the walk stops on a real link. */
                    while (above->x1 + 1 < x0) above++;
                    link = above;
                } else link = above + (edges_before(masks[side ^ 1], prefixes[side ^ 1], x0, 0) >> 1);
                if (link[1].x0 > end) {
                    parent = link->parent;
                } else {
                    const int x1 = end - 1;
                    for (; link->x0 <= end; link++) {
                        if (link->parent == parent) continue;
                        int lo = link->x0 > x0 ? link->x0 : x0;
                        int hi = (link->x1 < x1 ? link->x1 : x1) + 1;
                        if (!bits_any(junction, lo, hi)) continue;
                        if (parent == id) parent = link->parent;
                        else union_roots(P, parent, link->parent);
                    }
                }
            }
            P[id] = parent;
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)parent << 32);
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    }
    rank[ne >> 1] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    return bottom_slot;
}
#endif

#ifdef NAPA_SSSE3_DISPATCH

NAPA_TARGET("popcnt") static NAPA_NOINLINE int label_row_pair_fallback_x86(
    const label_context *ctx, int lw, int lh, int factor, int y, int n,
    const uint64_t *up, const uint64_t *top, const uint64_t *bot, int words,
    const row_link *prank, row_link *rank, uint64_t *mask, int32_t *prefix,
    uint64_t *tmask, int32_t *tprefix, uint64_t *junction) {
    return label_single_rows(ctx, lw, lh, factor, y, n, up, top, bot, words, prank, rank, mask, prefix, tmask, tprefix,
                             junction, 1);
}

static NAPA_FORCE_INLINE int index_pair_both(
    const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
    const uint64_t *top, const uint64_t *bot, int words, int y,
    uint16_t *edges, uint64_t *ft, uint64_t *fb,
    uint64_t *junction, uint64_t *mask, int32_t *prefix, int *top_runs, int *has_junc) {
    uint64_t carry = 0, ct = 0, cb = 0, any_junc = 0;
    int count = 0, n_top = 0, boundary = 0;
    const __m128i v8 = _mm_set1_epi16(8);
    for (int w = 0; w < words; w++) {
        const uint64_t t = top[w], b = bot[w], x = t | b;
        if (!x) {
            if (carry) {
                edges[count++] = (uint16_t)(64 * w);
                mask[w] = 1;
            } else {
                mask[w] = 0;
            }
            prefix[w] = count;
            ft[w] = ct;
            n_top += (int)ct;
            fb[w] = cb;
            carry = ct = cb = 0;
            if (!(boundary & 2)) {
                boundary = (int)(up[w] >> 63);
                junction[w] = 0;
            } else {
                const uint64_t jw = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
                junction[w] = jw;
                any_junc |= jw;
            }
            continue;
        }
        const uint64_t diff = t ^ b;
        if (diff) {
            uint64_t diagonal = diff & (diff >> 1) & (t ^ (t >> 1));
            if ((int64_t)diff < 0) {
                const uint64_t t1 = top[w + 1] & 1, b1 = bot[w + 1] & 1;
                diagonal |= ((t1 ^ b1) & ((t >> 63) ^ t1)) << 63;
            }
            if (diagonal) {
                const uint64_t tp = t << 1 | (w ? top[w - 1] >> 63 : 0), t2 = t >> 2 | top[w + 1] << 62;
                const uint64_t bp = b << 1 | (w ? bot[w - 1] >> 63 : 0), b2 = b >> 2 | bot[w + 1] << 62;
                for (uint64_t d = diagonal & ((t & tp & b2) | (b & bp & t2)); d; d &= d - 1) {
                    const int at = 64 * w + napa_ctz64(d);
                    if (separate_bit_contact(ctx, lw, lh, factor, top, bot, at, y + 1, (int)(t >> (at & 63)) & 1)) return -1;
                }
            }
        }
        const uint64_t e = x ^ (x << 1 | carry);
        carry = x >> 63;
        mask[w] = e;
        if (e) {
            const uint64_t e1 = e & (e - 1);
            if (!(e1 & (e1 - 1))) {
                const int base = 64 * w;
                edges[count] = (uint16_t)(base + napa_ctz64(e));
                edges[count + 1] = (uint16_t)(base + napa_ctz64(e1 | (uint64_t)(e1 == 0)));
                count += 1 + (e1 != 0);
            } else {
                uint16_t *out = edges + count;
                __m128i vbase = _mm_set1_epi16((short)(64 * w));
                if ((uint32_t)e) {
                    uint32_t lo = (uint32_t)e;
                    for (int j = 0; j < 4; j++, lo >>= 8, vbase = _mm_add_epi16(vbase, v8)) {
                        const unsigned byte = lo & 0xffu;
                        _mm_storeu_si128((__m128i *)out, _mm_add_epi16(_mm_loadu_si128((const __m128i *)napa_edge_pos16_lut[byte]), vbase));
                        out += napa_edge_cnt_lut[byte];
                    }
                } else {
                    vbase = _mm_add_epi16(vbase, _mm_set1_epi16(32));
                }
                if (e >> 32) {
                    uint32_t hi = (uint32_t)(e >> 32);
                    for (int j = 0; j < 4; j++, hi >>= 8, vbase = _mm_add_epi16(vbase, v8)) {
                        const unsigned byte = hi & 0xffu;
                        _mm_storeu_si128((__m128i *)out, _mm_add_epi16(_mm_loadu_si128((const __m128i *)napa_edge_pos16_lut[byte]), vbase));
                        out += napa_edge_cnt_lut[byte];
                    }
                }
                count = (int)(out - edges);
            }
        }
        prefix[w] = count;
        uint64_t sum = x + t, v = sum + ct;
        ct = (uint64_t)((sum < x) | (v < sum));
        ft[w] = v & ~x;
        n_top += NAPA_HW_POPCOUNT64(ft[w]);
        sum = x + b, v = sum + cb;
        cb = (uint64_t)((sum < x) | (v < sum));
        fb[w] = v & ~x;
        const uint64_t jw = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
        junction[w] = jw;
        any_junc |= jw;
    }
    mask[words] = 0;
    prefix[words] = count;
    ft[words] = ct, fb[words] = cb;
    junction[words] = 0;
    *top_runs = n_top + (int)ct;
    *has_junc = any_junc != 0;
    return count;
}

NAPA_TARGET("popcnt") static NAPA_NOINLINE int index_pair_x86_both(
    const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
    const uint64_t *top, const uint64_t *bot, int words, int y,
    uint16_t *edges, uint64_t *ft, uint64_t *fb,
    uint64_t *junction, uint64_t *mask, int32_t *prefix, int *top_runs, int *has_junc) {
    return index_pair_both(ctx, lw, lh, factor, up, top, bot, words, y, edges, ft, fb, junction, mask, prefix, top_runs, has_junc);
}

#ifndef NAPA_MSVC
NAPA_TARGET("popcnt,bmi2") static NAPA_NOINLINE int index_pair_x86_both_bmi2(
    const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
    const uint64_t *top, const uint64_t *bot, int words, int y,
    uint16_t *edges, uint64_t *ft, uint64_t *fb,
    uint64_t *junction, uint64_t *mask, int32_t *prefix, int *top_runs, int *has_junc) {
    return index_pair_both(ctx, lw, lh, factor, up, top, bot, words, y, edges, ft, fb, junction, mask, prefix, top_runs, has_junc);
}
#endif

static NAPA_FORCE_INLINE int label_row_pair_x86_impl(
    const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
    const row_link *prank, row_link *rank,
    uint64_t *mask, int32_t *prefix,
    const uint64_t *pmask, const int32_t *pprefix,
    uint64_t *scratch[3], int32_t *tprefix, const int bmi2) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int words = (lw + 63) / 64, stride = words + 1;
    const uint64_t *top = ctx->level_bits + (size_t)y * stride, *bot = top + stride;
    const uint64_t *up = prank ? top - stride : NULL;
    uint64_t *junction = ctx->scratch->row_bits, *ft = scratch[0], *fb = scratch[1];
    uint16_t *edge = ctx->scratch->row_edges;
    int top_runs, has_junc = 0;
    int ne;
    if (has_bottom && up) {
#ifndef NAPA_MSVC
        if (bmi2) ne = index_pair_x86_both_bmi2(ctx, lw, lh, factor, up, top, bot, words, y, edge, ft, fb, junction, mask, prefix, &top_runs, &has_junc);
        else
#else
        (void)bmi2;
#endif
            ne = index_pair_x86_both(ctx, lw, lh, factor, up, top, bot, words, y, edge, ft, fb, junction, mask, prefix, &top_runs, &has_junc);
    } else {
        ne = index_pair(ctx, lw, lh, factor, up, top, bot, has_bottom, words, y, edge, ft, fb, junction, &top_runs, &has_junc, 1);
        if (ne >= 0) index_edges(top, has_bottom ? bot : top, words, mask, prefix, 1);
    }
    if (ne < 0) {
        return label_row_pair_fallback_x86(ctx, lw, lh, factor, y, n, up, top, bot, words,
                                           prank, rank, mask, prefix, scratch[2], tprefix, junction);
    }
    const row_link *above = prank;
    int bottom_slot = n + top_runs;
    if (ne & 1) edge[ne++] = (uint16_t)lw;
    const uint16_t y16 = (uint16_t)y;
    const uint64_t y_high = (uint64_t)y16 << 32;
    const uint64_t y_top_high = y_high | (UINT64_C(1) << 48);
    if (!prank || !has_junc) {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            /* Packed {x0, end} -> {x0, x1 = end - 1} matching napa_run / row_link layout. */
            const uint32_t span = pair_e - 0x00010000u;
            const int end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            const int id = top_bit ? n++ : bottom_slot++;
            const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)(top_bit | (bottom_bit << 1)) << 48);
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
            memcpy(&R[id], &r64, 8);
            P[id] = id;
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    } else {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int x0 = (int)(pair_e & 0xffffu), end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            if (!top_bit) {
                const int id = bottom_slot++;
                const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)bottom_bit << 49);
                const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
                memcpy(&R[id], &r64, 8);
                P[id] = id;
                memcpy(&rank[k >> 1], &lk64, 8);
                continue;
            }
            const int id = n++;
            const uint64_t r64 = (uint64_t)span | y_top_high | ((uint64_t)bottom_bit << 49);
            memcpy(&R[id], &r64, 8);
            int parent = id;
            if (bits_any(junction, x0, end)) {
                const row_link *link = above + (edges_before(pmask, pprefix, x0, 1) >> 1);
                if (link[1].x0 > end) {
                    parent = link->parent;
                } else {
                    const int x1 = end - 1;
                    const row_link *cur = link;
                    for (; cur->x0 <= end; cur++) {
                        if (cur->parent == parent) continue;
                        int lo = cur->x0 > x0 ? cur->x0 : x0;
                        int hi = (cur->x1 < x1 ? cur->x1 : x1) + 1;
                        if (!bits_any(junction, lo, hi)) continue;
                        if (parent == id) parent = cur->parent;
                        else union_roots(P, parent, cur->parent);
                    }
                }
            }
            P[id] = parent;
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)parent << 32);
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    }
    rank[ne >> 1] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    return bottom_slot;
}

NAPA_TARGET("popcnt") static NAPA_NOINLINE int label_row_pair_x86(
    const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
    const row_link *prank, row_link *rank,
    uint64_t *mask, int32_t *prefix,
    const uint64_t *pmask, const int32_t *pprefix,
    uint64_t *scratch[3], int32_t *tprefix) {
    return label_row_pair_x86_impl(ctx, lw, lh, factor, y, has_bottom, n, prank, rank, mask, prefix, pmask, pprefix, scratch, tprefix, 0);
}

#ifndef NAPA_MSVC
NAPA_TARGET("popcnt,bmi2") static NAPA_NOINLINE int label_row_pair_x86_bmi2(
    const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
    const row_link *prank, row_link *rank,
    uint64_t *mask, int32_t *prefix,
    const uint64_t *pmask, const int32_t *pprefix,
    uint64_t *scratch[3], int32_t *tprefix) {
    return label_row_pair_x86_impl(ctx, lw, lh, factor, y, has_bottom, n, prank, rank, mask, prefix, pmask, pprefix, scratch, tprefix, 1);
}
#endif
#endif

static void join_band_pairs(const label_context *ctx, int lw, int lh, int factor, int y, int c, int end) {
    uint64_t mask[INDEX_WORDS];
    int32_t prefix[INDEX_WORDS];
    const napa_run *R = ctx->runs;
    const int words = (lw + 63) / 64, stride = words + 1;
    int above = c;
    while (above > 0 && R[above - 1].y >= y - 2) above--;
    if (above == c || c == end || R[c].y != y || !(R[c].rows & 1)) return;
    const uint64_t *top = ctx->level_bits + (size_t)(y - 2) * stride, *bot = top + stride;
    /* Union runs store even y - 2; y - 1 means the previous pair fell back to single rows. */
    const int single = R[c - 1].y == y - 1;
    row_link *prank = ctx->scratch->pair_rank;
    index_edges(single ? bot : top, bot, words, mask, prefix, 0);
    for (int a = above; a < c; a++) {
        if (single && R[a].y != y - 1) continue;
        const int rank = edges_before(mask, prefix, R[a].x0, 0) >> 1;
        prank[rank] = (row_link){R[a].x0, R[a].x1, ctx->parent[a]};
    }
    prank[(prefix[words] + 1) / 2] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    const row_link *cursor = prank;
    boundary_windows(ctx, lw, lh, factor, bot, bot + stride, words, y, ctx->scratch->row_bits);
    for (; c < end && R[c].y == y && (R[c].rows & 1); c++)
        ctx->parent[c] = join_above(ctx, c, ctx->parent[c], &cursor, ctx->scratch->row_bits);
}

static void join_band_rows(const label_context *ctx, int y, int c, int end) {
    const napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int first = c;
    int above = first;
    while (above > 0 && R[above - 1].y == y - 1) above--;
    if (above == first) return;
    int left = above, right = above;
    for (; c < end && R[c].y == y; c++) {
        while (left < first && R[left].x1 + 1 < R[c].x0) left++;
        if (right < left) right = left;
        while (right < first && R[right].x0 <= R[c].x1 + 1) right++;
        for (int a = left; a < right; a++) union_roots(P, a, c);
    }
}
