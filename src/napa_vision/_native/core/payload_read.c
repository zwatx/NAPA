/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* A quick read of the payload at a rough quad, before any side is fitted. A codeword close to it says that the candidate is
 * a tag. No codeword close to it says nothing: many small tags read badly here, so this must never reject a candidate. */

enum { READ_BITS = 5 };

/* tag36h11 codewords have 10 to 25 light cells. */
enum { READ_LIGHT_MIN = 10 - READ_BITS, READ_LIGHT_MAX = 25 + READ_BITS };

/* Light cells of a first read that is worth repeating half a cell away: all 29 logged tags that needed it have 7 to 28. */
enum { READ_SHIFT_MIN = 7, READ_SHIFT_MAX = 28 };

/* Pixel numbers in the image for n places. h maps the unit square to pixels. Returns 0 when a place, or one moved by up to
 * reach pixels, is outside the image: then the border of the tag is too. */
static int find_pixels(const image_view *im, const float h[9], const float *u, const float *v, int n, int reach, ptrdiff_t *at) {
    const float right = (float)im->w, bottom = (float)im->h;
    int32_t column[READ_CELLS], row[READ_CELLS];
    int left = INT32_MAX, last_column = 0, top = INT32_MAX, last_row = 0;
    for (int k = 0; k < n; k++) {
        const float iz = 1.0f / (h[6] * u[k] + h[7] * v[k] + h[8]);
        float x = (h[0] * u[k] + h[1] * v[k] + h[2]) * iz + 0.5f, y = (h[3] * u[k] + h[4] * v[k] + h[5]) * iz + 0.5f;
        x = x > -1 ? x : -1, y = y > -1 ? y : -1;
        x = x < right ? x : right, y = y < bottom ? y : bottom;
        column[k] = (int32_t)x, row[k] = (int32_t)y;
    }
    for (int k = 0; k < n; k++) {
        left = column[k] < left ? column[k] : left, last_column = column[k] > last_column ? column[k] : last_column;
        top = row[k] < top ? row[k] : top, last_row = row[k] > last_row ? row[k] : last_row;
    }
    if (left < reach || top < reach || last_column + reach >= im->w || last_row + reach >= im->h) return 0;
    for (int k = 0; k < n; k++) at[k] = (ptrdiff_t)row[k] * im->stride + column[k];
    return 1;
}

/* Bit k is set where the pixel at[k] + shift is over level, for 36 pixels. The bytes are gathered in registers: storing them one by one
 * and loading them as a vector would wait for the stores. */
static uint64_t bits_above(const uint8_t *p, const ptrdiff_t at[READ_CELLS], ptrdiff_t shift, int level) {
    uint64_t word[5];
    for (int w = 0; w < 4; w++) {
        const ptrdiff_t *a = at + 8 * w;
        word[w] = (uint64_t)p[a[0] + shift] | (uint64_t)p[a[1] + shift] << 8 | (uint64_t)p[a[2] + shift] << 16 | (uint64_t)p[a[3] + shift] << 24 |
            (uint64_t)p[a[4] + shift] << 32 | (uint64_t)p[a[5] + shift] << 40 | (uint64_t)p[a[6] + shift] << 48 | (uint64_t)p[a[7] + shift] << 56;
    }
    word[4] = (uint64_t)p[at[32] + shift] | (uint64_t)p[at[33] + shift] << 8 | (uint64_t)p[at[34] + shift] << 16 | (uint64_t)p[at[35] + shift] << 24;
#if defined(NAPA_NEON64_LE)
    static const uint8_t weight[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t w = vld1q_u8(weight), t = vdupq_n_u8((uint8_t)level);
    const uint8x16_t a = vandq_u8(vcgtq_u8(vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(word[0]), vcreate_u64(word[1]))), t), w);
    const uint8x16_t b = vandq_u8(vcgtq_u8(vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(word[2]), vcreate_u64(word[3]))), t), w);
    const uint8x16_t c = vandq_u8(vcgtq_u8(vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(word[4]), vcreate_u64(0))), t), w);
    const uint8x16_t s = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, c));
    return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(s, s)), 0) & (((uint64_t)1 << READ_CELLS) - 1);
#else
    /* The high bit of each byte of over is set where the byte is over level: 0 <= level < 255. */
    const uint64_t low = 0x7f7f7f7f7f7f7f7fu, high = ~low, add = 0x0101010101010101u * (uint64_t)(127 - (level & 127));
    uint64_t out = 0;
    for (int w = 4; w >= 0; w--) {
        const uint64_t carry = (word[w] & low) + add;
        const uint64_t over = (level < 128 ? carry | word[w] : carry & word[w]) & high;
        out = out << 8 | ((over >> 7) * 0x0102040810204080u) >> 56;
    }
    return out;
#endif
}

#if defined(NAPA_NEON64)
/* An empty place has bits 28 to 31 set, which no code has: that adds 15. */
static NAPA_FORCE_INLINE uint32x4_t bits_apart(const uint32_t *group, uint32x4_t rest) {
    const uint32x4_t diff = veorq_u32(vld1q_u32(group), rest);
    return vsraq_n_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u32(diff)))), diff, 28);
}
#endif

/* Whether a codeword within READ_BITS of code shares one of its four 9-bit blocks. That is every codeword within 3 bits and
 * most of those within 5. */
static NAPA_FORCE_INLINE int codeword_near_impl(const codeword_groups *ix, uint64_t code, int hw_popcnt) {
#if defined(NAPA_NEON64)
    uint32x4_t least = vdupq_n_u32(64);
    for (int b = 0; b < 4; b++) {
        const int value = (int)(code >> 9 * b & 511);
        const uint16_t *more = ix->start + 513 * b + value;
        const uint32_t *first = ix->rest + 4096 * b + 8 * value;
        const uint32x4_t rest = vdupq_n_u32(without_block(code, b));
        least = vminq_u32(least, bits_apart(first, rest));
        least = vminq_u32(least, bits_apart(first + 4, rest));
        for (int g = more[0]; g < more[1]; g++) least = vminq_u32(least, bits_apart(ix->rest + 4 * g, rest));
    }
    (void)hw_popcnt;
    return vminvq_u32(least) <= READ_BITS;
#else
    int least = 64;
    for (int b = 0; b < 4; b++) {
        const int value = (int)(code >> 9 * b & 511), first = 4096 * b + 8 * value;
        const uint16_t *more = ix->start + 513 * b + value;
        const uint32_t rest = without_block(code, b);
        for (int k = 0, n = 8 + 4 * (more[1] - more[0]); k < n; k++) {
            const int e = k < 8 ? first + k : 4 * more[0] + k - 8;
            const uint32_t word = ix->rest[e];
            const uint64_t diff = (uint64_t)(word >> 31) << 32 | (word ^ rest); /* 6 bits or more for an empty place */
#if defined(NAPA_SSSE3_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
            const int d = hw_popcnt ? NAPA_HW_POPCOUNT64(diff) : napa_popcount64(diff);
#else
            const int d = napa_popcount64(diff);
#endif
            least = d < least ? d : least;
        }
    }
    (void)hw_popcnt;
    return least <= READ_BITS;
#endif
}

#if defined(NAPA_SSSE3_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
NAPA_TARGET("popcnt")
static NAPA_NOINLINE int codeword_near_popcnt(const codeword_groups *ix, uint64_t code) { return codeword_near_impl(ix, code, 1); }
#endif

static int codeword_near(const napa_detector *det, uint64_t code) {
#if defined(NAPA_SSSE3_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    if (det->popcnt) return codeword_near_popcnt(&det->fam.groups, code);
#endif
    return codeword_near_impl(&det->fam.groups, code, 0);
}

static uint64_t read_payload(const image_view *im, const ptrdiff_t *at, ptrdiff_t shift, int middle) {
    return bits_above(im->p, at, shift, middle < 254 ? middle : 254);
}

static int payload_near(const napa_detector *det, const image_view *im, const ptrdiff_t *at, ptrdiff_t shift, int middle) {
    const uint64_t code = read_payload(im, at, shift, middle);
    const int light = napa_popcount64(code);
    return light >= READ_LIGHT_MIN && light <= READ_LIGHT_MAX && codeword_near(det, code);
}

/* The rough quad can be off by half a cell, so a payload with a likely number of light cells is read at five places. It can
 * also follow the edge of the light margin around a dim tag. Then middle, the grey between the two sides of the quad, is over
 * nearly every cell, and the payload is read at a quad one cell smaller on each side, with its own grey. */
static int reads_like_tag(const napa_detector *det, const image_view *im, const vec2 q[4], int middle) {
    const read_places *place = &det->fam.places;
    double H[9];
    float h[9];
    ptrdiff_t at[READ_CELLS];
    square_to_quad(q, H);
    for (int k = 0; k < 9; k++) h[k] = (float)H[k];
    /* Half a cell along the sides, in whole pixels. A degenerate quad can have sides that are no number: read nothing then. */
    const double half[4] = {0.03125 * ((q[1].x - q[0].x) + (q[2].x - q[3].x)), 0.03125 * ((q[1].y - q[0].y) + (q[2].y - q[3].y)),
                            0.03125 * ((q[3].x - q[0].x) + (q[2].x - q[1].x)), 0.03125 * ((q[3].y - q[0].y) + (q[2].y - q[1].y))};
    int shift[4], reach = 0;
    for (int k = 0; k < 4; k++) {
        if (!(fabs(half[k]) < NAPA_MAX_SIDE)) return 0;
        shift[k] = (int)floor(half[k] + 0.5);
        reach = abs(shift[k]) > reach ? abs(shift[k]) : reach;
    }
    if (!find_pixels(im, h, place->u, place->v, READ_CELLS, reach, at)) return 0;
    const ptrdiff_t a = (ptrdiff_t)shift[1] * im->stride + shift[0], b = (ptrdiff_t)shift[3] * im->stride + shift[2];
    const uint64_t code = read_payload(im, at, 0, middle);
    const int light = napa_popcount64(code);
    if (light > READ_SHIFT_MAX) return 0;
    if (light >= READ_SHIFT_MIN) return codeword_near(det, code) ||
        (a && (payload_near(det, im, at, a, middle) || payload_near(det, im, at, -a, middle))) ||
        (b && (payload_near(det, im, at, b, middle) || payload_near(det, im, at, -b, middle)));
    int sum = 0;
    if (!find_pixels(im, h, place->u + READ_CELLS, place->v + READ_CELLS, READ_BORDER, 0, at)) return 0;
    for (int k = 0; k < READ_BORDER; k++) sum += im->p[at[k]];
    for (int k = 0; k < 9; k += 3) h[k + 2] += 0.1f * (h[k] + h[k + 1]), h[k] *= 0.8f, h[k + 1] *= 0.8f;
    return find_pixels(im, h, place->u, place->v, READ_CELLS, 0, at) && payload_near(det, im, at, 0, sum / READ_BORDER);
}
