/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * candidate outlines: frame halving, small-tag regrowth, rough quads, first fits and contours. */

/* Whether the linearized patch is worth reading: the tag's contrast must survive the table. */
static int linear_contrast_enough(const napa_detector *det, const edge_levels *lv, const napa_params *params) {
    const int black = lv->black < 0 ? 0 : lv->black > 255 ? 255 : (int)(lv->black + 0.5), white = lv->white < 0 ? 0 : lv->white > 255 ? 255 : (int)(lv->white + 0.5);
    return (double)det->linearize[white] - det->linearize[black] >= NAPA_LINEAR_MIN_CONTRAST * params->min_contrast;
}

/* The frame halved down (rows averaged in pairs) or across (columns in pairs) into det->shrunk; an odd last row or
 * column stands alone. Returns 0, or -2 when out of memory. */
static int halve_frame(napa_detector *det, const uint8_t *img, int width, int height, int stride, int across, int *ow,
                       int *oh) {
    const int w = across ? (width + 1) / 2 : width, h = across ? height : (height + 1) / 2;
    if ((size_t)w * h > det->shrunk_capacity) {
        uint8_t *p = (uint8_t *)grown(det->shrunk, &det->shrunk_capacity, (size_t)w * h, 1);
        if (p == NULL) return -2;
        det->shrunk = p;
    }
    for (int r = 0; r < h; r++) {
        uint8_t *dst = det->shrunk + (size_t)r * w;
        if (across) {
            const uint8_t *a = img + (size_t)r * stride;
            const int pairs = width / 2;
            for (int i = 0; i < pairs; i++) dst[i] = (uint8_t)((a[2 * i] + a[2 * i + 1] + 1) >> 1);
            if (width & 1) dst[pairs] = a[width - 1];
        } else {
            const uint8_t *a = img + (size_t)(2 * r) * stride, *b = 2 * r + 1 < height ? a + stride : a;
            for (int x = 0; x < width; x++) dst[x] = (uint8_t)((a[x] + b[x] + 1) >> 1);
        }
    }
    *ow = w, *oh = h;
    return 0;
}

/* A dark straight path to the window edge proves the connected component
 * will be rejected. Check the far endpoint before walking the path. */
static int dark_path_to_edge(const uint8_t *seed, int step, int length, int flip, int threshold) {
    if ((seed[(int64_t)length * step] ^ flip) >= threshold) return 0;
    for (int i = 1; i < length; i++)
        if ((seed[(int64_t)i * step] ^ flip) >= threshold) return 0;
    return 1;
}

/* The largest candidate regrown, in pixels: bigger tags keep their border at the finest level. */
#define NAPA_REGROW_MAX_PX 28.0
#define NAPA_REGROW_WINDOW 128  /* the largest window side */
/* Regrowths a pass may make. A frame needs a few to a few dozen; a 4K frame of tiny unreadable shapes can raise
 * thousands, at a few microseconds each, and the budget keeps that from multiplying its time. */
#define NAPA_REGROW_BUDGET 32

/* A tag only a little bigger than the finest level's sampling can come apart there: its thin black border falls
 * between samples, and the candidate is a fragment of the tag, whose quad fits nothing that reads. Sampling every
 * pixel keeps the border whole. So when a small candidate's code doesn't read, regrow it at full resolution: threshold
 * a window around it at the window's own midpoint, follow the dark pixels connected to the fragment, and take that
 * component's extremes along the 16 directions. Returns 0 when it can't: no contrast, no dark pixel at the fragment,
 * or a component reaching the window's edge (merged with its surroundings, which a tag's quiet zone prevents).
 * Returns -2 on allocation failure. */
static int regrow_small(napa_detector *det, const image_view *view, const vec2 rough[4], double side, int min_contrast,
                        component *c, int *ox, int *oy) {
    if (det->regrow_left <= 0) return 0;
    det->regrow_left--;
    if (det->regrow_stack == NULL) {
        det->regrow_stack = (int32_t *)malloc(sizeof(int32_t) * NAPA_REGROW_WINDOW * NAPA_REGROW_WINDOW);
        det->regrow_mark = (uint16_t *)calloc(NAPA_REGROW_WINDOW * NAPA_REGROW_WINDOW, sizeof(uint16_t));
        if (det->regrow_stack == NULL || det->regrow_mark == NULL) {
            free(det->regrow_stack), free(det->regrow_mark);
            det->regrow_stack = NULL, det->regrow_mark = NULL;
            return -2;
        }
    }
    double cx = 0, cy = 0;
    for (int k = 0; k < 4; k++) cx += 0.25 * rough[k].x, cy += 0.25 * rough[k].y;
    const int r = (int)(1.3 * side + 6.0);
    int x0 = (int)cx - r, y0 = (int)cy - r, x1 = (int)cx + r + 1, y1 = (int)cy + r + 1;
    x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > view->w ? view->w : x1, y1 = y1 > view->h ? view->h : y1;
    const int w = x1 - x0, h = y1 - y0;
    if (w < 8 || h < 8 || w > NAPA_REGROW_WINDOW || h > NAPA_REGROW_WINDOW) return 0;
    const uint8_t *base = view->p + (size_t)y0 * view->stride + x0;
    const int flip = view->invert ? 255 : 0; /* reversed families are read inverted */
    int lo = 255, hi = 0;
    for (int y = 0; y < h; y += 2) { /* every other row and column: a tag's border and quiet zone are wider */
        const uint8_t *row = base + (size_t)y * view->stride;
        for (int x = 0; x < w; x += 2) {
            const int v = row[x] ^ flip;
            lo = v < lo ? v : lo, hi = v > hi ? v : hi;
        }
    }
    if (hi - lo < min_contrast) return 0;
    const int t = (lo + hi + 1) >> 1;
    uint16_t *mark = det->regrow_mark;
    int32_t *stack = det->regrow_stack;
    if (++det->regrow_stamp == 0) { /* the stamp wrapped: clear the old marks */
        memset(mark, 0, sizeof(uint16_t) * NAPA_REGROW_WINDOW * NAPA_REGROW_WINDOW);
        det->regrow_stamp = 1;
    }
    const uint16_t stamp = det->regrow_stamp;
    int seed = -1;
    for (int k = 0; k < 4 && seed < 0; k++) { /* the rough corners are dark samples of the fragment */
        const int sx = (int)floor(rough[k].x + 0.5) - x0, sy = (int)floor(rough[k].y + 0.5) - y0;
        for (int dy = -1; dy <= 1 && seed < 0; dy++)
            for (int dx = -1; dx <= 1 && seed < 0; dx++) {
                const int x = sx + dx, y = sy + dy;
                if (x >= 0 && y >= 0 && x < w && y < h && (base[(size_t)y * view->stride + x] ^ flip) < t) seed = y * w + x;
            }
    }
    if (seed < 0) return 0;
    /* Reserve the flood-fill budget for components that can close inside
     * the window. Bound these cheaper exclusions separately as noisy frames
     * can have thousands of fragments connected to the background. */
    if (det->regrow_screens > 0) {
        int x = seed % w, y = seed / w;
        const uint8_t *p = base + (size_t)y * view->stride + x;
        if (dark_path_to_edge(p, -1, x, flip, t) || dark_path_to_edge(p, 1, w - 1 - x, flip, t) ||
            dark_path_to_edge(p, -view->stride, y, flip, t) ||
            dark_path_to_edge(p, view->stride, h - 1 - y, flip, t)) {
            det->regrow_screens--;
            det->regrow_left++;
            return 0;
        }
    }
    c->boxed_outline = 0;
    c->count = 0;
    c->minx = c->miny = 1 << 30, c->maxx = c->maxy = -1;
    c->has_extrema = 0;
    int top = 0;
    stack[top++] = seed, mark[seed] = stamp;
    while (top) {
        const int i = stack[--top], x = i % w, y = i / w;
        if (x == 0 || y == 0 || x == w - 1 || y == h - 1) return 0;
        c->count++;
        c->minx = x < c->minx ? x : c->minx, c->maxx = x > c->maxx ? x : c->maxx;
        c->miny = y < c->miny ? y : c->miny, c->maxy = y > c->maxy ? y : c->maxy;
        update_extrema(c, y, x, x, y, x, x, 0);
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                const int j = i + dy * w + dx; /* in the window: x and y aren't on its edge */
                if (mark[j] != stamp && (base[(size_t)(y + dy) * view->stride + x + dx] ^ flip) < t) mark[j] = stamp, stack[top++] = j;
            }
    }
    *ox = x0, *oy = y0;
    return 1;
}

#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER)
#define NAPA_ROUGH_SSSE3 1
#endif
#if defined(NAPA_ROUGH_SSSE3) || defined(NAPA_NEON64)
/* Initial maximum-area quad for boxes up to 128 samples on each axis.
 * Coordinate differences fit signed bytes and each cross product difference
 * fits a signed halfword. Keep the first maximum in the scalar search order. */
#ifdef NAPA_ROUGH_SSSE3
__attribute__((target("ssse3")))
#endif
static void small_quad_indices(const component *comp, int idx[4]) {
    /* The 70 ordered choices of four of eight extremes, padded with the last choice. */
    static const uint8_t quads[9][4][8] = {
        {{0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2, 2, 3, 3, 3}, {3, 4, 5, 6, 7, 4, 5, 6}},
        {{0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 2}, {3, 4, 4, 4, 5, 5, 6, 3}, {7, 5, 6, 7, 6, 7, 7, 4}},
        {{0, 0, 0, 0, 0, 0, 0, 0}, {2, 2, 2, 2, 2, 2, 2, 2}, {3, 3, 3, 4, 4, 4, 5, 5}, {5, 6, 7, 5, 6, 7, 6, 7}},
        {{0, 0, 0, 0, 0, 0, 0, 0}, {2, 3, 3, 3, 3, 3, 3, 4}, {6, 4, 4, 4, 5, 5, 6, 5}, {7, 5, 6, 7, 6, 7, 7, 6}},
        {{0, 0, 0, 1, 1, 1, 1, 1}, {4, 4, 5, 2, 2, 2, 2, 2}, {5, 6, 6, 3, 3, 3, 3, 4}, {7, 7, 7, 4, 5, 6, 7, 5}},
        {{1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2, 2, 3, 3, 3}, {4, 4, 5, 5, 6, 4, 4, 4}, {6, 7, 6, 7, 7, 5, 6, 7}},
        {{1, 1, 1, 1, 1, 1, 1, 2}, {3, 3, 3, 4, 4, 4, 5, 3}, {5, 5, 6, 5, 5, 6, 6, 4}, {6, 7, 7, 6, 7, 7, 7, 5}},
        {{2, 2, 2, 2, 2, 2, 2, 2}, {3, 3, 3, 3, 3, 4, 4, 4}, {4, 4, 5, 5, 6, 5, 5, 6}, {6, 7, 6, 7, 7, 6, 7, 7}},
        {{2, 3, 3, 3, 3, 4, 4, 4}, {5, 4, 4, 4, 5, 5, 5, 5}, {6, 5, 5, 6, 6, 6, 6, 6}, {7, 6, 7, 7, 7, 7, 7, 7}},
    };
#ifdef NAPA_ROUGH_SSSE3
    const uint16_t (*e)[2] = comp->ext;
    const __m128i select = _mm_setr_epi8(0, 2, 8, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    __m128i p0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)e), select);
    __m128i p1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(e + 4)), select);
    __m128i p2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(e + 8)), select);
    __m128i p3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(e + 12)), select);
    __m128i xy = _mm_unpacklo_epi64(_mm_unpacklo_epi32(p0, p1), _mm_unpacklo_epi32(p2, p3));
    static const uint8_t shuf[9][4][16] = {
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2}, {4,5,4,5,4,5,4,5,4,5,6,7,6,7,6,7}, {7,6,9,8,11,10,13,12,15,14,9,8,11,10,13,12}},
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {3,2,3,2,3,2,3,2,3,2,3,2,3,2,5,4}, {6,7,8,9,8,9,8,9,10,11,10,11,12,13,6,7}, {15,14,11,10,13,12,15,14,13,12,15,14,15,14,9,8}},
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4}, {6,7,6,7,6,7,8,9,8,9,8,9,10,11,10,11}, {11,10,13,12,15,14,11,10,13,12,15,14,13,12,15,14}},
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {5,4,7,6,7,6,7,6,7,6,7,6,7,6,9,8}, {12,13,8,9,8,9,8,9,10,11,10,11,12,13,10,11}, {15,14,11,10,13,12,15,14,13,12,15,14,15,14,13,12}},
        {{0,1,0,1,0,1,2,3,2,3,2,3,2,3,2,3}, {9,8,9,8,11,10,5,4,5,4,5,4,5,4,5,4}, {10,11,12,13,12,13,6,7,6,7,6,7,6,7,8,9}, {15,14,15,14,15,14,9,8,11,10,13,12,15,14,11,10}},
        {{2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3}, {5,4,5,4,5,4,5,4,5,4,7,6,7,6,7,6}, {8,9,8,9,10,11,10,11,12,13,8,9,8,9,8,9}, {13,12,15,14,13,12,15,14,15,14,11,10,13,12,15,14}},
        {{2,3,2,3,2,3,2,3,2,3,2,3,2,3,4,5}, {7,6,7,6,7,6,9,8,9,8,9,8,11,10,7,6}, {10,11,10,11,12,13,10,11,10,11,12,13,12,13,8,9}, {13,12,15,14,15,14,13,12,15,14,15,14,15,14,11,10}},
        {{4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5}, {7,6,7,6,7,6,7,6,7,6,9,8,9,8,9,8}, {8,9,8,9,10,11,10,11,12,13,10,11,10,11,12,13}, {13,12,15,14,13,12,15,14,15,14,13,12,15,14,15,14}},
        {{4,5,6,7,6,7,6,7,6,7,8,9,8,9,8,9}, {11,10,9,8,9,8,9,8,11,10,11,10,11,10,11,10}, {12,13,10,11,10,11,12,13,12,13,12,13,12,13,12,13}, {15,14,13,12,15,14,15,14,15,14,15,14,15,14,15,14}}
    };
    const __m128i sign = _mm_set1_epi16(-255); /* signed byte multipliers +1, -1 */
    __m128i best = _mm_set1_epi16(-1), at = _mm_setzero_si128();
    __m128i lanes = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    for (int group = 0; group < 9; group++) {
        __m128i v[4];
        for (int j = 0; j < 4; j++)
            v[j] = _mm_shuffle_epi8(xy, _mm_loadu_si128((const __m128i *)shuf[group][j]));
        /* (ac.x, -ac.y) dot (bd.y, bd.x). PMADDUBSW accepts unsigned
         * magnitudes times signed bytes. Twice the box area fits int16_t. */
        __m128i ac = _mm_sign_epi8(_mm_sub_epi8(v[2], v[0]), sign);
        __m128i bd = _mm_sub_epi8(v[3], v[1]);
        __m128i area = _mm_maddubs_epi16(_mm_abs_epi8(ac), _mm_sign_epi8(bd, ac));
        at = sse2_select(_mm_cmpgt_epi16(area, best), lanes, at);
        best = _mm_max_epi16(best, area);
        lanes = _mm_add_epi16(lanes, _mm_set1_epi16(8));
    }
    __m128i peak = _mm_max_epi16(best, _mm_shuffle_epi32(best, _MM_SHUFFLE(1, 0, 3, 2)));
    peak = _mm_max_epi16(peak, _mm_shuffle_epi32(peak, _MM_SHUFFLE(2, 3, 0, 1)));
    peak = _mm_max_epi16(peak, _mm_shufflelo_epi16(peak, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128i tied = _mm_cmpeq_epi16(best, _mm_set1_epi16((short)_mm_extract_epi16(peak, 0)));
    at = sse2_select(tied, at, _mm_set1_epi16(127));
    at = _mm_min_epi16(at, _mm_srli_si128(at, 8));
    at = _mm_min_epi16(at, _mm_srli_si128(at, 4));
    at = _mm_min_epi16(at, _mm_srli_si128(at, 2));
    int first = _mm_extract_epi16(at, 0);
    for (int j = 0; j < 4; j++) idx[j] = 2 * quads[first / 8][j][first % 8];
#else
    uint16x8x4_t even = vld4q_u16(&comp->ext[0][0]);
    uint8x8_t x = vmovn_u16(even.val[0]), y = vmovn_u16(even.val[1]);
    const uint8x16_t xy = vcombine_u8(x, y);
    static const uint8_t lanes[8] = {0,1,2,3,4,5,6,7};
    uint8x8_t index = vld1_u8(lanes), best_index = index;
    int16x8_t best = vdupq_n_s16(-1);
    for (int group = 0; group < 9; group++) {
        uint8x16_t p[4];
        for (int j = 0; j < 4; j++) {
            uint8x8_t t = vld1_u8(quads[group][j]);
            p[j] = vqtbl1q_u8(xy, vcombine_u8(t, vadd_u8(t, vdup_n_u8(8))));
        }
        int8x16_t ac = vreinterpretq_s8_u8(vsubq_u8(p[2], p[0]));
        int8x16_t bd = vreinterpretq_s8_u8(vsubq_u8(p[3], p[1]));
        int16x8_t area = vmlsl_s8(vmull_s8(vget_low_s8(ac), vget_high_s8(bd)), vget_high_s8(ac), vget_low_s8(bd));
        best_index = vbsl_u8(vmovn_u16(vcgtq_s16(area, best)), index, best_index);
        best = vmaxq_s16(area, best);
        index = vadd_u8(index, vdup_n_u8(8));
    }
    uint8x8_t tied = vmovn_u16(vceqq_s16(best, vdupq_n_s16(vmaxvq_s16(best))));
    unsigned at = vminv_u8(vorr_u8(vmvn_u8(tied), best_index));
    for (int j = 0; j < 4; j++) idx[j] = 2 * quads[at / 8][j][at % 8];
#endif
}
#endif

/* The rough quad of a candidate blob, from its extreme points; shared by the candidate loop and its threaded
 * pre-pass, so both compute it the same way. */
static NAPA_NOINLINE void rough_pick(const component *comp, int undersized_whole, int pick[4][2]) {
    /* Rough quad: of the extreme points (in clockwise angular order), the four that span the
     * largest quadrilateral. Start from the best of the eight axis and diagonal extremes, then
     * let each vertex move to any of the 16 extremes between its neighbours while the area
     * grows: axis or diagonal extremes alone slide along a side near 22 and 67 degrees. */
    /* Twice the area (positive, as the extremes run clockwise with y down) is the sum of
     * cross(p[t], p[t + 1]), so moving vertex v to point m changes it by a term linear in m:
     * cross(m, next - prev). Each move is one dot product. */
    const uint16_t (*E)[2] = comp->ext;
    /* These extremes already form the bounding rectangle, the largest
     * possible quad. The first maximum in the ordered search starts 0,2,4;
     * its fourth extreme then has to be the top left corner. */
    const int x0 = comp->minx, x1 = comp->maxx, y0 = comp->miny, y1 = comp->maxy;
    if (x0 < x1 && y0 < y1 &&
        E[0][0] == x1 && E[0][1] == y0 && E[2][0] == x1 && E[2][1] == y1 &&
        E[4][0] == x0 && E[4][1] == y1 && E[8][0] == x0 && E[8][1] == y0) {
        pick[0][0] = x1, pick[0][1] = y0;
        pick[1][0] = x1, pick[1][1] = y1;
        pick[2][0] = x0, pick[2][1] = y1;
        pick[3][0] = x0, pick[3][1] = y0;
        return;
    }
    int idx[4] = {0, 4, 8, 12};
#ifdef NAPA_NEON64
    if (x1 - x0 <= 127 && y1 - y0 <= 127) small_quad_indices(comp, idx);
    else
#elif defined(NAPA_ROUGH_SSSE3)
    if (x1 - x0 <= 127 && y1 - y0 <= 127 && __builtin_cpu_supports("ssse3")) small_quad_indices(comp, idx);
    else
#endif
    {
    int64_t best2 = -1; /* twice the area: (p2 - p0) x (p3 - p1) */
#if defined(__aarch64__) && !defined(NAPA_NO_SIMD)
    /* The same 70 quads in the same order, written out: with constant indices the A76 keeps the extremes in registers
     * instead of reloading them for every quad. */
#define ROUGH_AREA(i, j, k, l)                                                                                         \
    do {                                                                                                               \
        const int64_t a2 = (int64_t)(E[k][0] - E[i][0]) * (E[l][1] - E[j][1]) -                                        \
                           (int64_t)(E[k][1] - E[i][1]) * (E[l][0] - E[j][0]);                                         \
        if (a2 > best2) best2 = a2, idx[0] = i, idx[1] = j, idx[2] = k, idx[3] = l;                                    \
    } while (0)
    ROUGH_AREA(0, 2, 4, 6); ROUGH_AREA(0, 2, 4, 8); ROUGH_AREA(0, 2, 4, 10); ROUGH_AREA(0, 2, 4, 12);
    ROUGH_AREA(0, 2, 4, 14); ROUGH_AREA(0, 2, 6, 8); ROUGH_AREA(0, 2, 6, 10); ROUGH_AREA(0, 2, 6, 12);
    ROUGH_AREA(0, 2, 6, 14); ROUGH_AREA(0, 2, 8, 10); ROUGH_AREA(0, 2, 8, 12); ROUGH_AREA(0, 2, 8, 14);
    ROUGH_AREA(0, 2, 10, 12); ROUGH_AREA(0, 2, 10, 14); ROUGH_AREA(0, 2, 12, 14); ROUGH_AREA(0, 4, 6, 8);
    ROUGH_AREA(0, 4, 6, 10); ROUGH_AREA(0, 4, 6, 12); ROUGH_AREA(0, 4, 6, 14); ROUGH_AREA(0, 4, 8, 10);
    ROUGH_AREA(0, 4, 8, 12); ROUGH_AREA(0, 4, 8, 14); ROUGH_AREA(0, 4, 10, 12); ROUGH_AREA(0, 4, 10, 14);
    ROUGH_AREA(0, 4, 12, 14); ROUGH_AREA(0, 6, 8, 10); ROUGH_AREA(0, 6, 8, 12); ROUGH_AREA(0, 6, 8, 14);
    ROUGH_AREA(0, 6, 10, 12); ROUGH_AREA(0, 6, 10, 14); ROUGH_AREA(0, 6, 12, 14); ROUGH_AREA(0, 8, 10, 12);
    ROUGH_AREA(0, 8, 10, 14); ROUGH_AREA(0, 8, 12, 14); ROUGH_AREA(0, 10, 12, 14); ROUGH_AREA(2, 4, 6, 8);
    ROUGH_AREA(2, 4, 6, 10); ROUGH_AREA(2, 4, 6, 12); ROUGH_AREA(2, 4, 6, 14); ROUGH_AREA(2, 4, 8, 10);
    ROUGH_AREA(2, 4, 8, 12); ROUGH_AREA(2, 4, 8, 14); ROUGH_AREA(2, 4, 10, 12); ROUGH_AREA(2, 4, 10, 14);
    ROUGH_AREA(2, 4, 12, 14); ROUGH_AREA(2, 6, 8, 10); ROUGH_AREA(2, 6, 8, 12); ROUGH_AREA(2, 6, 8, 14);
    ROUGH_AREA(2, 6, 10, 12); ROUGH_AREA(2, 6, 10, 14); ROUGH_AREA(2, 6, 12, 14); ROUGH_AREA(2, 8, 10, 12);
    ROUGH_AREA(2, 8, 10, 14); ROUGH_AREA(2, 8, 12, 14); ROUGH_AREA(2, 10, 12, 14); ROUGH_AREA(4, 6, 8, 10);
    ROUGH_AREA(4, 6, 8, 12); ROUGH_AREA(4, 6, 8, 14); ROUGH_AREA(4, 6, 10, 12); ROUGH_AREA(4, 6, 10, 14);
    ROUGH_AREA(4, 6, 12, 14); ROUGH_AREA(4, 8, 10, 12); ROUGH_AREA(4, 8, 10, 14); ROUGH_AREA(4, 8, 12, 14);
    ROUGH_AREA(4, 10, 12, 14); ROUGH_AREA(6, 8, 10, 12); ROUGH_AREA(6, 8, 10, 14); ROUGH_AREA(6, 8, 12, 14);
    ROUGH_AREA(6, 10, 12, 14); ROUGH_AREA(8, 10, 12, 14);
#undef ROUGH_AREA
#else
    for (int i = 0; i < 10; i += 2) {
        for (int j = i + 2; j < 12; j += 2) {
            for (int k = j + 2; k < 14; k += 2) {
                for (int l = k + 2; l < 16; l += 2) {
                    int64_t a2 = (int64_t)(E[k][0] - E[i][0]) * (E[l][1] - E[j][1]) -
                                 (int64_t)(E[k][1] - E[i][1]) * (E[l][0] - E[j][0]);
                    if (a2 > best2) best2 = a2, idx[0] = i, idx[1] = j, idx[2] = k, idx[3] = l;
                }
            }
        }
    }
#endif
    }
    for (int moved = 1, sweep = 0; moved && sweep < 4; sweep++) {
        moved = 0;
        for (int v = 0; v < 4; v++) {
            int pv = idx[(v + 3) & 3], nv = idx[(v + 1) & 3];
            int ex = E[nv][0] - E[pv][0], ey = E[nv][1] - E[pv][1];
            int64_t cur = (int64_t)E[idx[v]][0] * ey - (int64_t)E[idx[v]][1] * ex;
            for (int m = (pv + 1) & 15; m != nv; m = (m + 1) & 15) {
                int64_t gain = (int64_t)E[m][0] * ey - (int64_t)E[m][1] * ex;
                if (gain > cur) cur = gain, idx[v] = m, moved = 1;
            }
        }
    }
    for (int t = 0; t < 4; t++) pick[t][0] = E[idx[t]][0], pick[t][1] = E[idx[t]][1];
    if (undersized_whole) complete_small_outline(pick, comp->minx, comp->maxx, comp->miny, comp->maxy);
}

/* A rough quad's corners in pixels. */
static NAPA_NOINLINE void rough_corners(int pick[4][2], int s, double sx, double sy, double offx, double offy,
                                        vec2 rough[4]) {
    for (int k = 0; k < 4; k++) {
        rough[k].x = pick[k][0] * (double)s * sx + offx;
        rough[k].y = pick[k][1] * (double)s * sy + offy;
    }
}

/* A maximum-area inscribed quad can slide a corner along a long side, leaving a component extremum beyond
 * the short side's outward fit window. After that fit fails, move the nearest corner to the extremum, if it
 * moves no more than move_limit and the quad stays convex. */
static int restore_rough_corner(const component *comp, int pick[4][2], double step_x, double step_y,
                                double outward, double move_limit) {
    double most = outward;
    int corner = -1, extreme = -1;
    for (int k = 0; k < 4; k++) {
        int next = (k + 1) & 3;
        double ex = (pick[next][0] - pick[k][0]) * step_x;
        double ey = (pick[next][1] - pick[k][1]) * step_y;
        double len = vec_length(ex, ey);
        if (!(len > 0)) return 0;
        for (int j = 0; j < 16; j++) {
            double x = (comp->ext[j][0] - pick[k][0]) * step_x;
            double y = (comp->ext[j][1] - pick[k][1]) * step_y;
            double outside = (x * ey - y * ex) / len;
            if (outside > most) {
                most = outside;
                corner = x * x + y * y < (x - ex) * (x - ex) + (y - ey) * (y - ey) ? k : next;
                extreme = j;
            }
        }
    }
    if (corner < 0) return 0;
    int oldx = pick[corner][0], oldy = pick[corner][1];
    if (fabs((comp->ext[extreme][0] - oldx) * step_x) +
        fabs((comp->ext[extreme][1] - oldy) * step_y) > move_limit) return 0;
    pick[corner][0] = comp->ext[extreme][0], pick[corner][1] = comp->ext[extreme][1];
    if (picks_convex(pick)) return 1;
    pick[corner][0] = oldx, pick[corner][1] = oldy;
    return 0;
}

#define QUIET_SIDE_SHARE 0.25
#define QUIET_STRICT_SUM(shadow) ((shadow) ? 6.0 : 4.8)

/* Sparse paired border samples, before the expensive edge profiles: whether the rough quad (grown by `grow`) has a
 * quiet zone brighter than its border on three sides (each side's contrast sum reaching QUIET_SIDE_SHARE of
 * min_contrast), and when `strict` the four sides' sum reaching QUIET_STRICT_SUM times min_contrast. */
static NAPA_NOINLINE int quiet_zone_passes(const image_view *view, const vec2 rough[4], double grow, double cells,
                                           int min_contrast, int strict, int shadow) {
    vec2 q[4];
    double H[9];
    grow_quad(rough, grow, q);
    square_to_quad(q, H);
    if (cells == 8) {
        /* The same two contrasts per side, projected together to share the
         * homography and to issue independent image loads in one batch. */
        static const double u[16] = {.25,.25,.75,.75, 1.0625,.9375,1.0625,.9375,
                                     .25,.25,.75,.75, -.0625,.0625,-.0625,.0625};
        static const double v[16] = {-.0625,.0625,-.0625,.0625, .25,.25,.75,.75,
                                     1.0625,.9375,1.0625,.9375, .25,.25,.75,.75};
        double values[16], total = 0;
        sample_points(view, H, u, v, 16, values);
        int good = 0;
        for (int k = 0; k < 16; k += 4) {
            double contrast = (values[k] - values[k + 1]) + (values[k + 2] - values[k + 3]);
            good += contrast >= min_contrast * QUIET_SIDE_SHARE;
            total += contrast;
        }
        return good >= 3 && (!strict || total >= QUIET_STRICT_SUM(shadow) * min_contrast);
    }
    int good_sides = 0;
    double all_sides = 0;
    double half_cell = 0.5 / cells;
    for (int side = 0; side < 4; side++) {
        double contrast_sum = 0;
        for (int j = 0; j < 2; j++) {
            double along = 0.25 + 0.5 * j;
            double u = side == 1 ? 1.0 : side == 3 ? 0.0 : along;
            double v = side == 0 ? 0.0 : side == 2 ? 1.0 : along;
            double du = side == 1 ? half_cell : side == 3 ? -half_cell : 0;
            double dv = side == 2 ? half_cell : side == 0 ? -half_cell : 0;
            vec2 white = project(H, u + du, v + dv), black = project(H, u - du, v - dv);
            const double x[2] = {white.x, black.x}, y[2] = {white.y, black.y};
            double value[2];
            sample_at(view, x, y, 2, value);
            contrast_sum += value[0] - value[1];
        }
        good_sides += contrast_sum >= min_contrast * QUIET_SIDE_SHARE;
        all_sides += contrast_sum;
        if (good_sides < side) return 0; /* at most 3 - side more sides */
        if (!strict && good_sides == 3) return 1;
    }
    return !(good_sides < 3 || (strict && all_sides < QUIET_STRICT_SUM(shadow) * min_contrast));
}

static double rough_perimeter(int pick[4][2]) {
    double perimeter = 0;
    for (int k = 0; k < 4; k++) {
        int ex = pick[(k + 1) & 3][0] - pick[k][0], ey = pick[(k + 1) & 3][1] - pick[k][1];
        perimeter += sqrt((double)(ex * ex + ey * ey));
    }
    return perimeter;
}

static int rough_quad_too_full(const family_layout *family, const component *comp, int pick[4][2],
                               double *area, double *perimeter) {
    *area = quad_area_pts(pick);
    /* The half-sample rim only increases the available area. A sparse
     * outline clears the fill test before any of its four square roots. */
    *perimeter = -1;
    if (comp->count <= family->fill_limit * (*area + 1.0)) return 0;
    *perimeter = rough_perimeter(pick);
    if (comp->count <= family->fill_limit * (*area + 0.5 * *perimeter + 1.0)) return 0;
    if (!comp->boxed_outline) return 1;
    /* A sampled noisy corner can put dark pixels outside the four chosen corners.
     * Use the occupied outline's area for fill only; keep the original fit geometry. */
    int64_t twice_area = 0;
    for (int k = 0; k < 16; k++) {
        const uint16_t *p = comp->ext[k], *q = comp->ext[(k + 1) & 15];
        twice_area += (int64_t)p[0] * q[1] - (int64_t)p[1] * q[0];
    }
    return comp->count > family->fill_limit * (0.5 * fabs((double)twice_area) + 0.5 * *perimeter + 1.0);
}

enum { QUIET_ZONE_SKIP, QUIET_ZONE_CHECK, QUIET_ZONE_STRICT };

static int rough_screen_mode(int s, int last, int shadow, int piece, int undersized_whole, int min_border_cells) {
    const int strict = shadow || s <= 2 || (s <= 6 && !undersized_whole);
    if (min_border_cells < NAPA_DEFAULT_MIN_BORDER_CELLS || !(shadow || piece || (strict && !last))) return QUIET_ZONE_SKIP;
    return strict ? QUIET_ZONE_STRICT : QUIET_ZONE_CHECK;
}

/* The second difference of three crossings cancels a straight side's offset and slope. */
static int bowed_crossings(const image_view *view, vec2 a, vec2 b, double nx, double ny, double reach, double mid) {
    double offset[3];
    for (int k = 0; k < 3; k++) {
        double t = 0.25 * (k + 1), x = a.x + t * (b.x - a.x), y = a.y + t * (b.y - a.y);
        double lo = -reach, hi = reach;
        if (sample_bilinear(view, x + lo * nx, y + lo * ny) <= mid ||
            sample_bilinear(view, x + hi * nx, y + hi * ny) >= mid) return 0;
        while (hi - lo > 0.25) {
            double pos = 0.5 * (lo + hi);
            if (sample_bilinear(view, x + pos * nx, y + pos * ny) > mid) lo = pos;
            else hi = pos;
        }
        offset[k] = 0.5 * (lo + hi);
    }
    return fabs(offset[1] - 0.5 * (offset[0] + offset[2])) > 1.0;
}

/* Plateau levels at or past these are clipped by the exposure (grey levels). */
#define NAPA_CLIP_WHITE 250
#define NAPA_CLIP_BLACK 4

/* The proposal vertices come from dark pixels. On a bowed side their chord
 * can run entirely in the quiet zone before reaching the black border. Widen
 * the first profiles only if all four sides bracket the same two plateaus and
 * at least one crossing lies outside the normal stride-sized search window. */
static NAPA_NOINLINE double rough_border_reach(const image_view *view, const vec2 rough[4], double cells,
                                               int min_contrast, double inner, double outer) {
    double bend = 0, lo_black = 255, hi_black = 0, lo_white = 255, hi_white = 0;
    const double sign = signed_area(rough) < 0 ? -1 : 1;
    for (int k = 0; k < 4; k++) {
        vec2 a = rough[k], b = rough[(k + 1) & 3];
        double dx = b.x - a.x, dy = b.y - a.y;
        if (fmax(fabs(dx), fabs(dy)) < NAPA_FINAL_POINTS) return 0;
        double len = vec_length(dx, dy), reach = len / (2 * cells);
        double x = 0.5 * (a.x + b.x), y = 0.5 * (a.y + b.y), nx = -sign * dy / len, ny = sign * dx / len;
        double light = sample_bilinear(view, x - reach * nx, y - reach * ny);
        double dark = sample_bilinear(view, x + reach * nx, y + reach * ny);
        /* Clipped plateaus cannot distinguish coverage from exposure or blur. */
        if (light >= NAPA_CLIP_WHITE || dark <= NAPA_CLIP_BLACK || light - dark < min_contrast) return 0;
        lo_white = fmin(lo_white, light), hi_white = fmax(hi_white, light);
        lo_black = fmin(lo_black, dark), hi_black = fmax(hi_black, dark);
        double mid = (light + dark) * 0.5;
        if (((reach > inner && sample_bilinear(view, x + inner * nx, y + inner * ny) > mid) ||
            (reach > outer && sample_bilinear(view, x - outer * nx, y - outer * ny) < mid)) &&
            bowed_crossings(view, a, b, nx, ny, reach, mid))
            bend = fmax(bend, reach);
    }
    return hi_black - lo_black + hi_white - lo_white <= (lo_white - hi_black) * 0.05 ? bend : 0;
}

/* Test that initial profile windows bracket a dark border along a side. A connected background stroke can pull one extreme well past
 * the printed corner while the other three corners remain well supported. */
static int brackets_rough_side(const image_view *view, vec2 a, vec2 b, double inner, double outer, int contrast, int dense_profiles) {
    double dx = b.x - a.x, dy = b.y - a.y;
    double length = vec_length(dx, dy);
    if (length < (dense_profiles ? 3 * (inner + outer) : NAPA_FINAL_POINTS)) return 0;
    double nx = -dy / length, ny = dx / length;
    const int count = dense_profiles ? INITIAL_SIDE_POINTS : 2;
    const double margin = dense_profiles ? NAPA_SIDE_MARGIN : 0;
    for (int j = 0; j < count; j++) {
        double t = margin + (j + 0.5) * ((1 - 2 * margin) / count);
        double x = a.x + t * dx, y = a.y + t * dy;
        if (sample_bilinear(view, x - outer * nx, y - outer * ny) -
            sample_bilinear(view, x + inner * nx, y + inner * ny) < contrast) return 0;
    }
    return 1;
}

/* A line fit needs three distinct profiles. Check from the visible endpoint
 * towards the proposed crossing, leaving half a profile clear of the corner. */
static int visible_profile_span(const image_view *view, vec2 from, vec2 to, double width) {
    double dx = to.x - from.x, dy = to.y - from.y;
    double length = vec_length(dx, dy);
    double span = 2.5 * width;
    return length >= span && sample_is_observed(view, from.x + span * dx / length, from.y + span * dy / length);
}

static int supported_affine_corner(const image_view *view, const vec2 q[4], double inner, double outer,
                                   int contrast, double cells, int allow_clipped, int slender, vec2 corrected[4]) {
    vec2 residual = {q[0].x + q[2].x - q[1].x - q[3].x, q[0].y + q[2].y - q[1].y - q[3].y};
    /* The initial fitter permits this much corner movement in L1 distance.
     * Keep its original proposal when the predicted corner is within reach. */
    if (fabs(residual.x) + fabs(residual.y) <= 2 * (inner + outer) + 2) return 0;
    if (allow_clipped) {
        int clipped = -1, count = 0;
        for (int k = 0; k < 4; k++) {
            if (q[k].x <= 0 || q[k].x >= view->w - 1 || q[k].y <= 0 || q[k].y >= view->h - 1) {
                clipped = k;
                count++;
            }
        }
        /* The frame gives the normal coordinate only up to truncation. If
         * the tangent estimate also lies outside the fit window, seed the
         * missing corner from its three visible neighbours. */
        if (count == 1) {
            int prev = (clipped + 3) & 3, next = (clipped + 1) & 3, opp = (clipped + 2) & 3;
            vec2 pt = {q[prev].x + q[next].x - q[opp].x, q[prev].y + q[next].y - q[opp].y};
            int vertical = q[clipped].x <= 0 || q[clipped].x >= view->w - 1;
            double tangent = vertical ? fabs(pt.y - q[clipped].y) : fabs(pt.x - q[clipped].x);
            if (tangent > inner && !sample_is_observed(view, pt.x, pt.y) &&
                visible_profile_span(view, q[prev], pt, inner + outer) &&
                visible_profile_span(view, q[next], pt, inner + outer)) {
                memcpy(corrected, q, 4 * sizeof *q);
                corrected[clipped] = pt;
                return 1;
            }
        }
    }
    unsigned supported = 0;
    for (int k = 0; k < 4; k++)
        if (brackets_rough_side(view, q[k], q[(k + 1) & 3], inner, outer, contrast, slender)) supported |= 1u << k;
    if (supported == 15) return 0;
    int found = 0;
    for (int k = 0; k < 4; k++) {
        int prev = (k + 3) & 3, next = (k + 1) & 3, opp = (k + 2) & 3;
        unsigned fixed = (1u << next) | (1u << opp);
        if ((supported & fixed) != fixed) continue;
        vec2 pt = {q[prev].x + q[next].x - q[opp].x, q[prev].y + q[next].y - q[opp].y};
        /* Leave a clipped corner to fit_initial_sides' frame-side fit. */
        if (pt.x < 0 || pt.y < 0 || pt.x > view->w - 1 || pt.y > view->h - 1) continue;
        if (!brackets_rough_side(view, q[prev], pt, inner, outer, contrast, slender) ||
            !brackets_rough_side(view, pt, q[next], inner, outer, contrast, slender)) continue;
        /* A displaced extreme on an isolated border leaves a quiet zone
         * beyond the other three corners. Exclude touching prints: their
         * shared dark corner contacts give ambiguous outline ownership. */
        int quiet = 1;
        vec2 quad[4];
        memcpy(quad, q, sizeof quad);
        quad[k] = pt;
        for (int j = 0; j < 4; j++) {
            if (j == k) continue;
            vec2 c = quad[j], opposite = quad[(j + 2) & 3];
            vec2 inset = {(opposite.x - c.x) / (2 * cells), (opposite.y - c.y) / (2 * cells)};
            if (sample_bilinear(view, c.x - inset.x, c.y - inset.y) -
                sample_bilinear(view, c.x + inset.x, c.y + inset.y) < contrast) quiet = 0;
        }
        if (!quiet) continue;
        if (found) return 0;
        memcpy(corrected, q, 4 * sizeof *q);
        corrected[k] = pt;
        found = 1;
    }
    return found;
}

static int slender_outline(const image_view *view, const vec2 q[4], int *clipped) {
    double left = q[0].x, right = left, top = q[0].y, bottom = top;
    for (int i = 1; i < 4; i++) {
        left = fmin(left, q[i].x); right = fmax(right, q[i].x);
        top = fmin(top, q[i].y); bottom = fmax(bottom, q[i].y);
    }
    *clipped = left <= 0 || top <= 0 || right >= view->w - 1 || bottom >= view->h - 1;
    double width = right - left + 1, height = bottom - top + 1;
    return fmax(width, height) >= NAPA_SLENDER_ASPECT * fmin(width, height);
}

/* The first fit's side-profile reach at level step s and scale px per level pixel: inner (tag side) and outer (quiet
 * zone) half-widths in pixels, and their mean, which the candidate's later fits start from. The pre-pass and the serial
 * loop must compute these the same way. */
static double first_fit_inner(int s, double scale) { return 0.5 * s * scale + 1.0; }
static double first_fit_outer(int s, double scale) { return 1.5 * s * scale + 1.0; }
static double first_fit_reach(int s, double scale) { return 0.5 * (first_fit_outer(s, scale) + first_fit_inner(s, scale)); }
/* Whether the first fit of a whole candidate at level base may start from fit_initial_from_level's coarse pass. */
static int first_fit_coarse(int base, const family_layout *L, int piece, int shadow) {
    return base >= 3 && eight_cell(L) && !piece && !shadow;
}

static int fit_initial_from_level(const image_view *view, const vec2 rough[4], vec2 fine[4], int s, double scale,
                                   int min_contrast, double *width, double cells, int *frame_sides, int allow_clipped, int coarse) {
    double inner = first_fit_inner(s, scale), outer = first_fit_outer(s, scale);
    vec2 corrected[4];
    if (!view->lens) {
        const int long_first = fmax(fabs(rough[2].x - rough[0].x), fabs(rough[2].y - rough[0].y)) >= NAPA_FINAL_POINTS;
        const int long_second = fmax(fabs(rough[3].x - rough[1].x), fabs(rough[3].y - rough[1].y)) >= NAPA_FINAL_POINTS;
        int clipped = 0;
        const int slender = (long_first || long_second) && slender_outline(view, rough, &clipped);
        /* A contour can put the longer diagonal in either pair of slots. Test
         * a narrow outline in both orientations, requiring all of its initial
         * profiles to corroborate the proposed corner. */
        if ((long_first || (slender && long_second)) &&
            supported_affine_corner(view, rough, inner, outer, min_contrast, cells, allow_clipped, slender, corrected))
            rough = corrected;
        if (long_first || (allow_clipped && clipped && slender)) {
            double bend = rough_border_reach(view, rough, cells, min_contrast, inner, outer);
            inner = fmax(inner, bend);
            outer = fmax(outer, bend);
        }
    }
    /* Coarse samples can outline a small print even at a larger configured
     * minimum. Use the same weighted profiles when its cells are compact. */
    const double compact_span = NAPA_SMALL_CELL_PX * cells;
    const int compact_coarse = !coarse && s > 1 && !view->lens && cells == 8 &&
        fabs(signed_area(rough)) < compact_span * compact_span;
    return fit_initial_sides(view, rough, fine, outer, inner,
                             min_contrast, width, cells, frame_sides, coarse || compact_coarse, allow_clipped);
}

static uint64_t first_fit_hash(const first_fit_key *k) {
    uint64_t h = (uint64_t)(uint32_t)k->whole[4] << 32 | (uint32_t)k->whole[7];
    for (int i = 0; i < 10; i++) {
        uint64_t bits;
        memcpy(&bits, &k->value[i], sizeof bits);
        h = (h ^ bits) * UINT64_C(0x9e3779b97f4a7c15);
        h ^= h >> 29;
    }
    return h;
}

static int first_fit_same(const first_fit_key *a, const first_fit_key *b) {
    return a->p == b->p && memcmp(a->whole, b->whole, sizeof a->whole) == 0 &&
           memcmp(a->value, b->value, sizeof a->value) == 0;
}

/* The outputs exactly as the fit left them: it writes no output it later reads, and stops early without some. */
static int first_fit_replay(const first_fit_entry *e, vec2 fine[4], double *width, int *frame_sides) {
    for (int k = 0; k < 4; k++)
        if ((e->written >> k) & 1) memcpy(&fine[k], &e->fine[k], sizeof fine[k]);
    if (e->written & 16) memcpy(width, &e->width, sizeof *width);
    *frame_sides |= e->frame_sides;
    return e->fit;
}

/* The next entry for a fit to record into. Past the cap the split pass fits again. */
static size_t first_fit_claim(first_fit_memo *memo) {
    if (memo->pool == NULL) return memo->n++;
#ifdef NAPA_ATOMIC_POOL
    return __atomic_fetch_add(&memo->n, 1, __ATOMIC_RELAXED);
#else
    napa_mutex_lock(&memo->pool->lock);
    const size_t at = memo->n++;
    napa_mutex_unlock(&memo->pool->lock);
    return at;
#endif
}

/* Index the ordinary pass's fits for the split pass (serially, between the passes). Returns 0 to replay none. */
static int first_fit_index(first_fit_memo *memo) {
    if (memo->n > FIRST_FIT_MEMO_CAP) memo->n = FIRST_FIT_MEMO_CAP;
    if (memo->n == 0) return 0;
    size_t need = 64;
    while (need < 2 * memo->n) need *= 2;
    if (need > memo->slot_capacity) {
        uint32_t *slots = (uint32_t *)grown(memo->slots, &memo->slot_capacity, need, sizeof *slots);
        if (slots == NULL) return 0;
        memo->slots = slots;
    }
    memset(memo->slots, 0, need * sizeof *memo->slots);
    memo->slot_mask = need - 1;
    for (size_t i = 0; i < memo->n; i++) {
        size_t at = first_fit_hash(&memo->entries[i].key) & memo->slot_mask;
        while (memo->slots[at]) at = (at + 1) & memo->slot_mask;
        memo->slots[at] = (uint32_t)(i + 1);
    }
    return 1;
}

/* fit_initial_from_level, recorded by the ordinary pass and replayed by the split pass (first_fit_memo). Outputs the
 * fit leaves untouched are recognised by a quiet NaN payload that arithmetic on finite inputs never produces. */
static int fit_initial_memo(first_fit_memo *memo, const image_view *view, const vec2 rough[4], vec2 fine[4], int s,
                            double scale, int min_contrast, double *width, double cells, int *frame_sides,
                            int allow_clipped, int coarse) {
    if (memo == NULL || view->p != memo->frame || view->lens != NULL)
        return fit_initial_from_level(view, rough, fine, s, scale, min_contrast, width, cells, frame_sides,
                                      allow_clipped, coarse);
    first_fit_entry spare;
    first_fit_entry *e = &spare;
    if (memo->mode == FIRST_FIT_RECORD) {
        const size_t at = first_fit_claim(memo);
        if (at < FIRST_FIT_MEMO_CAP) e = &memo->entries[at];
    }
    e->key.p = view->p;
    e->key.whole[0] = view->w, e->key.whole[1] = view->h, e->key.whole[2] = view->stride, e->key.whole[3] = view->invert;
    e->key.whole[4] = s, e->key.whole[5] = min_contrast, e->key.whole[6] = allow_clipped, e->key.whole[7] = coarse;
    e->key.value[0] = scale, e->key.value[1] = cells;
    for (int k = 0; k < 4; k++) e->key.value[2 + 2 * k] = rough[k].x, e->key.value[3 + 2 * k] = rough[k].y;
    if (memo->mode == FIRST_FIT_REPLAY) {
        for (size_t at = first_fit_hash(&e->key) & memo->slot_mask; memo->slots[at]; at = (at + 1) & memo->slot_mask) {
            const first_fit_entry *r = &memo->entries[memo->slots[at] - 1];
            if (first_fit_same(&r->key, &e->key)) return first_fit_replay(r, fine, width, frame_sides);
        }
        return fit_initial_from_level(view, rough, fine, s, scale, min_contrast, width, cells, frame_sides,
                                      allow_clipped, coarse);
    }
    const uint64_t unset = UINT64_C(0x7ff8a5c0de5eed11);
    for (int k = 0; k < 4; k++) memcpy(&e->fine[k].x, &unset, sizeof unset), memcpy(&e->fine[k].y, &unset, sizeof unset);
    memcpy(&e->width, &unset, sizeof unset);
    e->frame_sides = 0;
    e->fit = fit_initial_from_level(view, rough, e->fine, s, scale, min_contrast, &e->width, cells, &e->frame_sides,
                                    allow_clipped, coarse);
    e->written = memcmp(&e->width, &unset, sizeof unset) ? 16 : 0;
    for (int k = 0; k < 4; k++)
        e->written |= (memcmp(&e->fine[k].x, &unset, sizeof unset) || memcmp(&e->fine[k].y, &unset, sizeof unset)) << k;
    return first_fit_replay(e, fine, width, frame_sides);
}

/* Sample across each side from the centre of the ink rim to the centre of
 * the quiet zone. The least-supported side limits the entire contour. */
static double contour_rim_support(const image_view *im, const double H[9], int min_contrast) {
    double weakest = 8 * 255;
    for (int side = 0; side < 4; side++) {
        double u[16], v[16], samples[16];
        double edge = side & 1 ? 1 : 0;
        double offset = (side & 1 ? 0.5 : -0.5) / 8;
        for (int i = 0; i < 16; i++) {
            double along = ((i / 2) + 0.5) / 8;
            double across = edge + (i & 1 ? -offset : offset);
            u[i] = side < 2 ? along : across;
            v[i] = side < 2 ? across : along;
        }
        sample_points(im, H, u, v, 16, samples);
        double support = 0;
        for (int i = 0; i < 16; i += 2) support += samples[i] - samples[i + 1];
        weakest = fmin(weakest, support);
    }
    return weakest >= 8 * min_contrast ? weakest : 0;
}

static double contour_score(const image_view *im, int picks[4][2], int min_contrast) {
    int clipped = 0;
    vec2 rough[4], fine[4];
    double width;
    rough_corners(picks, 2, 1, 1, 0, 0, rough);
    if (!fit_initial_from_level(im, rough, fine, 2, 1, min_contrast, &width, 8, &clipped, 0, 0) || clipped)
        return 0;
    double H[9];
    square_to_quad(rough, H);
    double original = contour_rim_support(im, H, min_contrast);
    square_to_quad(fine, H);
    return original + contour_rim_support(im, H, min_contrast);
}

/* Sixteen samples share four tile thresholds. Compare a whole row of a small
 * growth window once and remove each connected run from its remaining bits. */
static uint64_t contour_dark_row(const uint8_t *row, const uint8_t *tiles, int samples) {
    uint64_t bits = 0;
    for (int x = 0; x < samples; x += 16) {
        unsigned mask;
#ifdef NAPA_NEON64_LE
        static const uint8_t repeat[16] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
        static const uint8_t weights[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
        uint32_t t;
        memcpy(&t, tiles + x / 4, sizeof t);
        uint8x16_t th = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(t)), vld1q_u8(repeat));
        uint8x16_t dark = vandq_u8(vcltq_u8(vld1q_u8(row + x), th), vld1q_u8(weights));
        uint8x8_t pairs = vpadd_u8(vget_low_u8(dark), vget_high_u8(dark));
        pairs = vpadd_u8(pairs, pairs);
        mask = vget_lane_u16(vreinterpret_u16_u8(vpadd_u8(pairs, pairs)), 0);
#elif defined(NAPA_SSE2)
        uint32_t thresholds;
        memcpy(&thresholds, tiles + x / 4, 4);
        if (!thresholds) continue;
        __m128i t = _mm_cvtsi32_si128((int)thresholds);
        t = _mm_unpacklo_epi8(t, t);
        t = _mm_unpacklo_epi8(t, t);
        __m128i pixels = _mm_loadu_si128((const __m128i *)(row + x));
        mask = (uint16_t)~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(pixels, t), pixels));
#else
        mask = 0;
        for (int i = 0; i < 16; i++) mask |= (unsigned)(row[x + i] < tiles[(x + i) / 4]) << i;
#endif
        bits |= (uint64_t)mask << x;
    }
    return bits;
}

/* A candidate job keeps this level's samples and thresholds while the next
 * level is sampled in a separate buffer. All fields are read-only. */
typedef struct {
    const uint8_t *level, *contour_tiles;
    const uint64_t *level_bits;
    const napa_run *runs;
    const family_layout *family;
    int contour_width, contour_bit_stride;
} contour_level;

static contour_level contour_level_for(const napa_detector *det) {
    return (contour_level){det->level, det->contour_tiles, det->level_bits, det->runs, &det->fam,
                           det->contour_width, det->contour_bit_stride};
}

/* Local expansion is measured against the original four-sample tile threshold.
 * Only a changed sample touching the component can change its contour. Reject
 * identical neighbourhoods in two-by-two blocks, the size of a cap tile. */
static int contour_may_change(const contour_level *det, const component *c, int lw) {
    const int tw = det->contour_width;
    if (det->contour_bit_stride) {
        /* Paired labelling already saved the capped classification. Compare
         * the identical two-by-two neighbourhood against its wide threshold.
         * A zero-threshold row contributes no wide bits, even when the
         * labeler skipped it for lack of contrast. */
        const int x0 = (c->minx - 1) & ~1, end = ((c->maxx + 1) & ~1) + 2;
        const int begin = x0 & ~3;
        const int last = ((c->maxy + 1) & ~1) + 1;
        for (int y = (c->miny - 1) & ~1; y <= last; y++) {
            const uint8_t *wide = det->contour_tiles + (size_t)(y / 4) * tw;
            const uint8_t *row = det->level + (size_t)y * lw;
            const uint64_t *bits = det->level_bits + (size_t)y * det->contour_bit_stride;
            int x = begin;
            for (; x < end && x + 16 <= lw; x += 16) {
                uint64_t ink = contour_dark_row(row + x, wide + x / 4, 16);
                if (!ink) continue;
#ifdef NAPA_SSE2
                uint32_t cap32;
                memcpy(&cap32, (const uint8_t *)bits + (x >> 3), sizeof cap32);
                uint64_t capped = cap32 >> (x & 7);
#else
                uint64_t capped = bits[x / 64] >> (x & 63);
                if ((x & 63) > 48) capped |= bits[x / 64 + 1] << (64 - (x & 63));
#endif
                uint64_t mask = UINT64_C(0xffff);
                if (x < x0) mask <<= x0 - x;
                if (end - x < 16) mask &= (UINT64_C(1) << (end - x)) - 1;
                if (ink & ~capped & mask) return 1;
            }
            for (; x < end; x++)
                if (x >= x0 && row[x] < wide[x / 4] && !((bits[x / 64] >> (x & 63)) & 1)) return 1;
        }
        return 0;
    }
    const uint8_t *caps = (const uint8_t *)det->level_bits;
    const int hx0 = (c->minx - 1) / 2, hx1 = (c->maxx + 1) / 2;
    for (int hy = (c->miny - 1) / 2; hy <= (c->maxy + 1) / 2; hy++) {
        const uint8_t *wide = det->contour_tiles + (size_t)(hy / 2) * tw;
        const uint8_t *cap = caps + (size_t)hy * half_row_bytes((size_t)lw);
        const uint8_t *row = det->level + (size_t)(2 * hy) * lw;
        int hx = hx0;
#ifdef NAPA_NEON64_LE
        /* Eight caps cover sixteen samples on each of two rows. Load from an
         * even half-tile boundary so each tile threshold is duplicated twice. */
        for (int j = hx0 & ~1; j + 8 <= (lw / 2); j += 8) {
            uint32_t tiles;
            memcpy(&tiles, wide + j / 2, sizeof tiles);
            uint8x8_t t = vreinterpret_u8_u32(vdup_n_u32(tiles));
            uint8x8_t upper = vzip1_u8(t, t), lower = vld1_u8(cap + j);
            if (vmaxv_u8(vclt_u8(lower, upper))) {
                uint8x16_t lo = vcombine_u8(vzip1_u8(lower, lower), vzip2_u8(lower, lower));
                uint8x16_t hi = vcombine_u8(vzip1_u8(upper, upper), vzip2_u8(upper, upper));
                uint8x16_t top = vld1q_u8(row + 2 * j), bot = vld1q_u8(row + lw + 2 * j);
                uint8x16_t changed = vorrq_u8(vandq_u8(vcgeq_u8(top, lo), vcltq_u8(top, hi)),
                                              vandq_u8(vcgeq_u8(bot, lo), vcltq_u8(bot, hi)));
                if (vmaxvq_u8(changed)) break; /* scalar check excludes lanes outside the box */
            }
            hx = j + 8;
            if (hx > hx1) break;
        }
#endif
        for (; hx <= hx1; hx++) {
            const int upper = wide[hx / 2];
            if (!upper) continue;
            const int lower = cap[hx];
            if (lower >= upper) continue;
            const int x = 2 * hx;
            if ((unsigned)(row[x] - lower) < (unsigned)(upper - lower) ||
                (unsigned)(row[x + 1] - lower) < (unsigned)(upper - lower) ||
                (unsigned)(row[lw + x] - lower) < (unsigned)(upper - lower) ||
                (unsigned)(row[lw + x + 1] - lower) < (unsigned)(upper - lower)) return 1;
        }
    }
    return 0;
}

typedef struct { uint8_t y, left, right; } contour_span;

/* The carry from a seed in an ink run propagates through the rest of that
 * run. Reverse the bits for the same propagation toward its left endpoint. */
static inline uint64_t reverse_contour_bits(uint64_t x) {
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    uint64_t reversed;
    __asm__("rbit %0, %1" : "=r"(reversed) : "r"(x));
    return reversed;
#elif defined(NAPA_SSE2) && (defined(__GNUC__) || defined(__clang__))
    x = __builtin_bswap64(x);
    x = ((x >> 1) & UINT64_C(0x5555555555555555)) | ((x & UINT64_C(0x5555555555555555)) << 1);
    x = ((x >> 2) & UINT64_C(0x3333333333333333)) | ((x & UINT64_C(0x3333333333333333)) << 2);
    return ((x >> 4) & UINT64_C(0x0f0f0f0f0f0f0f0f)) | ((x & UINT64_C(0x0f0f0f0f0f0f0f0f)) << 4);
#else
    x = ((x >> 1) & UINT64_C(0x5555555555555555)) | ((x & UINT64_C(0x5555555555555555)) << 1);
    x = ((x >> 2) & UINT64_C(0x3333333333333333)) | ((x & UINT64_C(0x3333333333333333)) << 2);
    x = ((x >> 4) & UINT64_C(0x0f0f0f0f0f0f0f0f)) | ((x & UINT64_C(0x0f0f0f0f0f0f0f0f)) << 4);
    x = ((x >> 8) & UINT64_C(0x00ff00ff00ff00ff)) | ((x & UINT64_C(0x00ff00ff00ff00ff)) << 8);
    x = ((x >> 16) & UINT64_C(0x0000ffff0000ffff)) | ((x & UINT64_C(0x0000ffff0000ffff)) << 16);
    return (x >> 32) | (x << 32);
#endif
}

static int grow_contour_rows(const contour_level *det, const component *c, int ox, int oy, int w, int h, int lw,
                             uint8_t *left, uint8_t *right, int samples) {
    uint64_t dark[136], pending[136] = {0};
    uint8_t loaded[136] = {0}, stack[136];
    const int x0 = ox & ~3, offset = ox - x0, seedx = c->ext[0][0] - x0, seedy = c->ext[0][1] - oy;
    const uint64_t window = (UINT64_MAX >> (64 - w)) << offset;
    const uint64_t ends = (UINT64_C(1) << offset) | (UINT64_C(1) << (offset + w - 1));
    int top = 1, count = 0;
    stack[0] = (uint8_t)seedy;
    pending[seedy] = UINT64_C(1) << seedx;
    while (top) {
        int y = stack[--top];
        uint64_t seeds = pending[y];
        pending[y] = 0;
        if (!loaded[y]) {
            const uint8_t *row = det->level + (size_t)(oy + y) * lw + x0;
            const uint8_t *tiles = det->contour_tiles + (size_t)((oy + y) / 4) * det->contour_width + x0 / 4;
            dark[y] = contour_dark_row(row, tiles, samples) & window;
            loaded[y] = 1;
        }
        seeds &= dark[y];
        if (!seeds) continue;
        if (!y || y == h - 1) return 0;
        uint64_t ink = dark[y], reversed = reverse_contour_bits(ink), back_seeds = reverse_contour_bits(seeds);
        uint64_t run = seeds | (ink & ~(ink + seeds)) | reverse_contour_bits(reversed & ~(reversed + back_seeds));
        if (run & ends) return 0;
        dark[y] &= ~run;
        count += napa_popcount64(run);
        if (count > 2 * c->count) return 0;
        int a = napa_ctz64(run) - offset, b = 63 - napa_clz64(run) - offset;
        if (a < left[y]) left[y] = (uint8_t)a;
        if (b > right[y]) right[y] = (uint8_t)b;
        uint64_t reach = run | (run << 1) | (run >> 1);
        for (int n = y - 1; n <= y + 1; n += 2) {
            uint64_t fresh = loaded[n] ? reach & dark[n] : reach;
            if (!fresh) continue;
            if (!pending[n]) stack[top++] = (uint8_t)n;
            pending[n] |= fresh;
        }
    }
    return count;
}

/* Grow complete runs. Marking a run as soon as it is queued bounds both the
 * stack and the total work by the accepted area. Keep its horizontal extrema
 * for the ordinary component geometry, in the original raster tie order. */
static int grow_contour(const contour_level *det, const component *c, component *grown,
                        int ox, int oy, int w, int h, int lw) {
    uint8_t seen[4096], left[136], right[136] = {0};
    contour_span stack[1024];
    memset(left, w, (size_t)h);
    const int seedx = c->ext[0][0] - ox, seedy = c->ext[0][1] - oy;
    int count;
    int samples = (w + (ox & 3) + 15) & ~15;
    if (samples <= 64 && (ox & ~3) + samples <= lw) {
        count = grow_contour_rows(det, c, ox, oy, w, h, lw, left, right, samples);
    } else {
        int top = 1;
        count = 0;
        memset(seen, 0, (size_t)w * h);
        stack[0] = (contour_span){(uint8_t)(seedy - 1), (uint8_t)seedx, (uint8_t)seedx};
        int seed = 1;
        while (top) {
            const contour_span span = stack[--top];
            for (int dy = seed ? 1 : -1; dy <= 1; dy += 2) {
                const int y = span.y + dy;
                const uint8_t *row = det->level + (size_t)(oy + y) * lw + ox;
                const uint8_t *th = det->contour_tiles + (size_t)((oy + y) / 4) * det->contour_width;
                uint8_t *mark = seen + y * w;
                int lo = span.left - !seed, hi = span.right + !seed;
                for (int x = lo; x <= hi; x++) {
                    if (mark[x] || row[x] >= th[(ox + x) / 4]) continue;
                    if (y == 0 || y == h - 1) return 0;
                    int a = x, b = x;
                    while (a > 0 && row[a - 1] < th[(ox + a - 1) / 4]) a--;
                    while (b + 1 < w && row[b + 1] < th[(ox + b + 1) / 4]) b++;
                    if (!a || b == w - 1) return 0;
                    count += b - a + 1;
                    if (count > 2 * c->count) return 0;
                    memset(mark + a, 1, (size_t)(b - a + 1));
                    if (a < left[y]) left[y] = (uint8_t)a;
                    if (b > right[y]) right[y] = (uint8_t)b;
                    stack[top++] = (contour_span){(uint8_t)y, (uint8_t)a, (uint8_t)b};
                    x = b;
                }
            }
            seed = 0;
        }
    }
    if (count <= c->count) return 0;
    *grown = *c;
    grown->count = count;
    grown->work.rows.aspect = 0;
    grown->has_extrema = 0;
    for (int y = 0; y < h; y++) {
        if (left[y] == w) continue;
        int a = ox + left[y], b = ox + right[y];
        grown->work.rows.x0 = a, grown->work.rows.x1 = b, grown->work.rows.y = oy + y;
        comp_flush_row(grown);
        if (a < grown->minx) grown->minx = a;
        if (b > grown->maxx) grown->maxx = b;
        if (oy + y < grown->miny) grown->miny = oy + y;
        if (oy + y > grown->maxy) grown->maxy = oy + y;
    }
    return 1;
}
static void finish_candidate_extrema(component *, const napa_run *, const int32_t *, int, const uint64_t *, int);
static void choose_contour(const contour_level *det, const image_view *view, component *c, int contrast,
                           const int32_t *next_run, int head, int stride) {
    const int bw = c->maxx - c->minx + 1, bh = c->maxy - c->miny + 1;
    /* At more than two samples per cell in both axes the capped outline
     * already resolves the single-cell rim at this level. */
    if ((!next_run && !c->count) || c->count > 512 || bw > 64 || bh > 64 || (bw > 16 && bh > 16)) return;
    const int lw = (view->w + 1) / 2, lh = (view->h + 1) / 2;
    const int padx = bw / 2 + 3, pady = bh / 2 + 3;
    if ((bw + 2 * padx) * (bh + 2 * pady) > 4096) return;
    /* Keep the full two-by-two cap neighbourhood. The growth window may
     * stop at the frame edge: a contour reaching that boundary is rejected. */
    if (c->minx < 1 || c->miny < 1 || ((c->maxx + 1) | 1) >= lw || ((c->maxy + 1) | 1) >= lh) return;
    const int ox = c->minx > padx ? c->minx - padx : 0, oy = c->miny > pady ? c->miny - pady : 0;
    const int endx = c->maxx + 1 + padx, endy = c->maxy + 1 + pady;
    const int w = (endx < lw ? endx : lw) - ox, h = (endy < lh ? endy : lh) - oy;
    if (!contour_may_change(det, c, lw)) return;
    if (next_run) {
        finish_candidate_extrema(c, det->runs, next_run, head, det->level_bits, stride);
        if (c->count > 512) return;
    }
    component grown;
    if (!grow_contour(det, c, &grown, ox, oy, w, h, lw)) return;
    int a[4][2], b[4][2];
    if (memcmp(c->ext, grown.ext, sizeof grown.ext) == 0) return;
    rough_pick(c, 0, a);
    rough_pick(&grown, 0, b);
    if (memcmp(a, b, sizeof a) == 0) return;
    double area, perimeter;
    if (rough_quad_too_full(det->family, &grown, b, &area, &perimeter)) return;
    vec2 rough[4];
    rough_corners(b, 2, 1, 1, 0, 0, rough);
    if (!quiet_zone_passes(view, rough, 1, 8, contrast, 0, 0)) return;
    double wide = contour_score(view, b, contrast);
    if (wide <= 0) return;
    double narrow = contour_score(view, a, contrast);
    if (wide > narrow) *c = grown;
}

typedef struct {
    napa_detector *det;
    const image_view *view;
    int count, contrast, stride, deferred;
    contour_level level;
} contour_job;

static void choose_contours(void *arg, int block, int worker) {
    (void)worker;
    contour_job *job = arg;
    napa_detector *det = job->det;
    int end = (block + 1) * 8;
    if (end > job->count) end = job->count;
    for (int i = block * 8; i < end; i++) {
        component *c = &det->cands[i];
        choose_contour(&job->level, job->view, c, job->contrast, job->deferred ? det->cand_runs : NULL,
                       job->deferred ? c->work.rows.x0 : 0, job->stride);
        if (!job->deferred || c->count) {
            c->work.candidate.fate = CANDIDATE_UNTRIED;
            c->work.candidate.piece_count = 0;
        }
    }
}
