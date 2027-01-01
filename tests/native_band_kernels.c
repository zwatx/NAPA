/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Exact independent oracles for the band and threshold kernels, in this build's baseline SIMD path (SSE2, NEON or
 * scalar) and, where the CPU has it, AVX2. */
#ifdef NDEBUG
#error "The band kernel oracle requires assertions"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

static uint32_t state = 49281;
static uint8_t next_byte(void) {
    state = state * 1664525u + 1013904223u;
    return (uint8_t)(state >> 24);
}

static unsigned long check_dark_bits(int avx2) {
    uint8_t row[256] = {0}, thr[256] = {0}, saved_row[256], saved_thr[256];
    unsigned long cases = 0;
    for (int width = 1; width <= 256; width++) {
        int rounded = (width + 63) / 64 * 64;
        for (int mode = 0; mode < 80; mode++) {
            for (int x = 0; x < rounded; x++) {
                row[x] = next_byte();
                thr[x] = x >= width ? 0 : mode == 0 ? 0 : mode == 1 ? 255 :
                    mode == 2 ? row[x] : mode < 67 ? (x % 64 == mode - 3 ? 255 : 0) : next_byte();
            }
            memcpy(saved_row, row, sizeof row);
            memcpy(saved_thr, thr, sizeof thr);
            uint64_t words[6];
            for (int j = 0; j < 6; j++) words[j] = UINT64_C(0xa57ca57ca57ca57c);
            dark_bits(row, thr, width, words + 1, avx2);
            assert(words[0] == UINT64_C(0xa57ca57ca57ca57c));
            assert(words[rounded / 64 + 1] == UINT64_C(0xa57ca57ca57ca57c));
            for (int x = 0; x < rounded; x++)
                assert(((words[1 + x / 64] >> (x % 64)) & 1) == (unsigned)(row[x] < thr[x]));
#if defined(NAPA_NEON64_LE) || defined(NAPA_SSE2)
            uint8_t other[256];
            for (int x = 0; x < rounded; x++) other[x] = mode & 1 ? next_byte() : (uint8_t)(row[x] ^ 1);
            uint64_t first[6], second[6];
            for (int j = 0; j < 6; j++) first[j] = second[j] = UINT64_C(0xa57ca57ca57ca57c);
#if defined(NAPA_NEON64_LE)
            dark_bits_pair(row, other, thr, width, first + 1, second + 1);
#else
            dark_bits_pair_x86(row, other, thr, width, first + 1, second + 1, avx2);
#endif
            assert(first[0] == UINT64_C(0xa57ca57ca57ca57c) && second[0] == UINT64_C(0xa57ca57ca57ca57c));
            assert(first[rounded / 64 + 1] == UINT64_C(0xa57ca57ca57ca57c));
            assert(second[rounded / 64 + 1] == UINT64_C(0xa57ca57ca57ca57c));
            for (int x = 0; x < rounded; x++) {
                assert(((first[1 + x / 64] >> (x % 64)) & 1) == (unsigned)(row[x] < thr[x]));
                assert(((second[1 + x / 64] >> (x % 64)) & 1) == (unsigned)(other[x] < thr[x]));
            }
#if defined(NAPA_NEON64_LE)
            if ((width & 3) == 0) {
                const uint32_t saved_state = state;
                uint8_t tile_thr[80] = {0}, tile_exp[256] = {0};
                const int tw = width / TILE;
                for (int tx = 0; tx < tw; tx++) tile_thr[tx] = mode == 0 ? 0 : mode == 1 ? 255 : next_byte();
                for (int x = 0; x < rounded; x++) tile_exp[x] = x < width ? tile_thr[x / TILE] : 0;
                uint64_t tfirst[6], tsecond[6];
                for (int j = 0; j < 6; j++) tfirst[j] = tsecond[j] = UINT64_C(0xa57ca57ca57ca57c);
                dark_bits_pair_tiles(row, other, tile_thr, width, tfirst + 1, tsecond + 1);
                dark_bits_pair(row, other, tile_exp, width, first + 1, second + 1);
                assert(tfirst[0] == UINT64_C(0xa57ca57ca57ca57c) && tsecond[0] == UINT64_C(0xa57ca57ca57ca57c));
                assert(tfirst[rounded / 64 + 1] == UINT64_C(0xa57ca57ca57ca57c));
                assert(tsecond[rounded / 64 + 1] == UINT64_C(0xa57ca57ca57ca57c));
                for (int x = 0; x < rounded; x++) {
                    const unsigned e0 = (unsigned)(x < width && row[x] < tile_exp[x]);
                    const unsigned e1 = (unsigned)(x < width && other[x] < tile_exp[x]);
                    assert(((tfirst[1 + x / 64] >> (x % 64)) & 1) == e0);
                    assert(((tsecond[1 + x / 64] >> (x % 64)) & 1) == e1);
                    assert(tfirst[1 + x / 64] == first[1 + x / 64]);
                    assert(tsecond[1 + x / 64] == second[1 + x / 64]);
                }
                state = saved_state;
            }
#endif
#endif
            assert(memcmp(row, saved_row, sizeof row) == 0);
            assert(memcmp(thr, saved_thr, sizeof thr) == 0);
            cases++;
        }
    }
    return cases;
}

static unsigned long check_gather(int ssse3, int avx2) {
    enum { MAXN = 300 };
    static uint8_t src[3 * MAXN + 64], dst[MAXN + 64];
    unsigned long cases = 0;
    for (size_t i = 0; i < sizeof src; i++) src[i] = next_byte();
    for (int s = 2; s <= 3; s++)
        for (int n = 1; n <= MAXN; n++)
            for (int whole = 0; whole <= 1; whole++) {
                memset(dst, 0xa5, sizeof dst);
                const int width = whole ? s * n : s * (n - 1) + 1;
                gather_image_row(dst, src, n, s, width, ssse3, avx2);
                for (int x = 0; x < n; x++) assert(dst[x] == src[s * x]);
                for (int x = n; x < MAXN + 64; x++) assert(dst[x] == 0xa5);
                cases++;
            }
    return cases;
}

/* Tile extrema over rows [4ty, min(4ty+4, lh)) and columns [4tx, min(4tx+4, lw)). */
static unsigned long check_tile_extrema(int avx2) {
    enum { MAXW = 300, MAXH = 11, PAD = 64 };
    static uint8_t image[MAXH * (MAXW + PAD)];
    static uint8_t vmin[MAXW + PAD], vmax[MAXW + PAD];
    unsigned long cases = 0;
    for (int lw = 1; lw <= MAXW; lw += (lw < 140 ? 1 : 7)) {
        for (int lh = 1; lh <= MAXH; lh++) {
            for (int mode = 0; mode < 4; mode++) {
                const size_t stride = (size_t)lw + (mode & 1) * 13;
                for (size_t i = 0; i < sizeof image; i++)
                    image[i] = mode == 2 ? (uint8_t)(i % 3 ? 255 : 0) : mode == 3 ? (uint8_t)(128 + (next_byte() & 1)) : next_byte();
                const int tw = (lw + TILE - 1) / TILE, th = (lh + TILE - 1) / TILE;
                for (int ty = 0; ty < th; ty++) {
                    uint8_t tmin[MAXW / TILE + 20], tmax[MAXW / TILE + 20];
                    memset(tmin, 0xa5, sizeof tmin);
                    memset(tmax, 0xa5, sizeof tmax);
                    tile_row_minmax(image, stride, lw, lh, ty, tw, vmin, vmax, tmin, tmax, avx2);
                    for (int tx = 0; tx < tw; tx++) {
                        uint8_t lo = 255, hi = 0;
                        for (int y = ty * TILE; y < ty * TILE + TILE && y < lh; y++)
                            for (int x = tx * TILE; x < tx * TILE + TILE && x < lw; x++) {
                                uint8_t v = image[(size_t)y * stride + (size_t)x];
                                lo = v < lo ? v : lo;
                                hi = v > hi ? v : hi;
                            }
                        assert(tmin[tx] == lo && tmax[tx] == hi);
                    }
                    for (int tx = tw; tx < (int)sizeof tmin; tx++) assert(tmin[tx] == 0xa5 && tmax[tx] == 0xa5);
                    cases++;
                }
            }
        }
    }
    return cases;
}

/* Half-tile extrema (pair_extrema over two level rows) against the samples, and the tile rows paired from them
 * against tile_row_minmax. */
static unsigned long check_half_extrema(int avx2) {
    enum { MAXW = 200, MAXH = 9, PAD = 64 };
    static uint8_t image[MAXH * MAXW];
    static uint8_t hmin[(MAXH + 1) / 2][MAXW / 2 + PAD], hmax[(MAXH + 1) / 2][MAXW / 2 + PAD];
    static uint8_t vmin[MAXW + PAD], vmax[MAXW + PAD];
    unsigned long cases = 0;
    for (int lw = 1; lw <= MAXW; lw += (lw < 100 ? 1 : 5)) {
        for (int lh = 1; lh <= MAXH; lh++) {
            for (int mode = 0; mode < 3; mode++) {
                for (size_t i = 0; i < sizeof image; i++)
                    image[i] = mode == 1 ? (uint8_t)(i % 3 ? 255 : 0) : mode == 2 ? (uint8_t)(128 + (next_byte() & 1)) : next_byte();
                const int hw = (lw + 1) / 2, hh = (lh + 1) / 2, tw = (lw + TILE - 1) / TILE, th = (lh + TILE - 1) / TILE;
                memset(hmin, 0xa5, sizeof hmin);
                memset(hmax, 0xa5, sizeof hmax);
                for (int r = 0; r < hh; r++) {
                    half_row_minmax(image, lw, lh, r, hmin[r], hmax[r], avx2);
                    for (int tx = 0; tx < hw; tx++) {
                        uint8_t lo = 255, hi = 0;
                        for (int y = 2 * r; y < 2 * r + 2 && y < lh; y++)
                            for (int x = 2 * tx; x < 2 * tx + 2 && x < lw; x++) {
                                uint8_t v = image[(size_t)y * lw + x];
                                lo = v < lo ? v : lo;
                                hi = v > hi ? v : hi;
                            }
                        assert(hmin[r][tx] == lo && hmax[r][tx] == hi);
                    }
                    for (int tx = hw; tx < MAXW / 2 + PAD; tx++) assert(hmin[r][tx] == 0xa5 && hmax[r][tx] == 0xa5);
                }
                for (int ty = 0; ty < th; ty++) {
                    uint8_t tmin[MAXW / TILE + 20], tmax[MAXW / TILE + 20], pmin[MAXW / TILE + 20], pmax[MAXW / TILE + 20];
                    memset(pmin, 0xa5, sizeof pmin);
                    memset(pmax, 0xa5, sizeof pmax);
                    const int a = 2 * ty, b = 2 * ty + 1 < hh ? 2 * ty + 1 : a;
                    tile_row_minmax(image, (size_t)lw, lw, lh, ty, tw, vmin, vmax, tmin, tmax, avx2);
                    pair_extrema(hmin[a], hmin[b], hmax[a], hmax[b], hw, pmin, pmax, avx2);
                    assert(memcmp(tmin, pmin, (size_t)tw) == 0 && memcmp(tmax, pmax, (size_t)tw) == 0);
                    for (int tx = tw; tx < (int)sizeof pmin; tx++) assert(pmin[tx] == 0xa5 && pmax[tx] == 0xa5);
                    cases++;
                }
            }
        }
    }
    return cases;
}

/* A level of half tiles (level_half) against the definition, sample by sample: dark where the sample is under its
 * tile's threshold and, when its half tile's 3x3 neighbourhood has that contrast too, under that neighbourhood's cap. */
static unsigned long check_half_level(int avx2) {
    static const int sizes[][2] = {{16, 16}, {33, 18}, {70, 21}, {131, 40}, {256, 19}, {67, 130}, {300, 77}};
    unsigned long cases = 0, capped = 0, preserved = 0;
    for (int s = 0; s < (int)(sizeof sizes / sizeof sizes[0]); s++) {
        const int w = sizes[s][0], h = sizes[s][1], tw = (w + 3) / 4, th = (h + 3) / 4, hw = (w + 1) / 2, hh = (h + 1) / 2;
        const size_t pixels = (size_t)w * h;
        for (int mode = 0; mode < 12; mode++) {
            const int limit_cap = mode >= 6, image_mode = mode % 6;
            napa_detector *det = napa_create();
            assert(det != NULL && ensure_buffers(det, pixels, (size_t)tw * th, (size_t)w, pixels / 2 + (size_t)h + 1) == 0);
            uint8_t *L = det->level;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int v = next_byte();
                    if (image_mode == 1) v = ((x / 9 + y / 7) & 1) ? 30 + (v & 15) : 130 + (v & 63);
                    else if (image_mode == 2) v = (x / 6 + y / 6) % 3 == 0 ? 20 : (x / 6 + y / 6) % 3 == 1 ? 110 + (v & 7) : 235;
                    else if (image_mode == 3) v = 128 + (v & 3);
                    else if (image_mode == 4) v = x < w / 2 ? (v & 1 ? 0 : 255) : 90;
                    L[(size_t)y * w + x] = (uint8_t)v;
                }
            const int regional = image_mode & 1, cols = regional ? (w + 63) / 64 : 1, rows = regional ? (h + 63) / 64 : 1;
            det->floors = (uint8_t *)malloc((size_t)cols * rows);
            assert(det->floors != NULL);
            for (int i = 0; i < cols * rows; i++) det->floors[i] = (uint8_t)(regional ? 4 + next_byte() % 40 : 8);
            det->floor_cols = cols, det->floor_rows = rows, det->floor_uniform = !regional;
            det->level_contrast_min = (uint8_t)(image_mode == 5 ? 60 : 0);
            det->level_half = 1, det->limit_half_cap = limit_cap, det->avx2 = avx2;
            const int n = threshold_rows(det, w, h, 1, 0, 0);
            assert(n >= 0);
            uint8_t *got = (uint8_t *)calloc(pixels, 1);
            assert(got != NULL);
            const int stride = (w + 63) / 64 + 1;
            for (int i = 0; i < n; i++)
                for (int row = 0; row < 2; row++) {
                    const napa_run *r = &det->runs[i];
                    if (!((r->rows >> row) & 1)) continue;
                    const uint64_t *b = det->level_bits + (size_t)(r->y + row) * stride;
                    for (int x = r->x0; x <= r->x1; x++) got[(size_t)(r->y + row) * w + x] = (uint8_t)((b[x >> 6] >> (x & 63)) & 1);
                }
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    int lo = 255, hi = 0, hlo = 255, hhi = 0;
                    for (int ty = y / 4 - 1; ty <= y / 4 + 1; ty++)
                        for (int tx = x / 4 - 1; tx <= x / 4 + 1; tx++) {
                            const int cy = ty < 0 ? 0 : ty >= th ? th - 1 : ty, cx = tx < 0 ? 0 : tx >= tw ? tw - 1 : tx;
                            for (int v = 4 * cy; v < 4 * cy + 4 && v < h; v++)
                                for (int u = 4 * cx; u < 4 * cx + 4 && u < w; u++) {
                                    const int p = L[(size_t)v * w + u];
                                    lo = p < lo ? p : lo, hi = p > hi ? p : hi;
                                }
                        }
                    for (int ty = y / 2 - 1; ty <= y / 2 + 1; ty++)
                        for (int tx = x / 2 - 1; tx <= x / 2 + 1; tx++) {
                            const int cy = ty < 0 ? 0 : ty >= hh ? hh - 1 : ty, cx = tx < 0 ? 0 : tx >= hw ? hw - 1 : tx;
                            for (int v = 2 * cy; v < 2 * cy + 2 && v < h; v++)
                                for (int u = 2 * cx; u < 2 * cx + 2 && u < w; u++) {
                                    const int p = L[(size_t)v * w + u];
                                    hlo = p < hlo ? p : hlo, hhi = p > hhi ? p : hhi;
                                }
                        }
                    int ry = (y / 4) * 4 / NAPA_REGION, rx = (x / 4) * 4 / NAPA_REGION;
                    ry = ry < rows ? ry : rows - 1, rx = rx < cols ? rx : cols - 1;
                    const int floor = det->floors[(size_t)ry * cols + rx], least = det->level_contrast_min;
                    int thr = hi - lo >= floor && hi - lo >= least ? (lo + hi + 1) >> 1 : 0;
                    if (hhi - hlo >= floor && hhi - hlo >= least) {
                        const int cap = hhi - (((hhi - hlo) * NAPA_HALF_CAP) >> 4);
                        if (cap < thr) {
                            if (limit_cap && (7 * hhi + hlo + 7) / 8 > thr) {
                                const int value = L[(size_t)y * w + x];
                                preserved += value >= cap && value < thr;
                            } else thr = cap, capped++;
                        }
                    }
                    if (got[(size_t)y * w + x] != (L[(size_t)y * w + x] < thr)) {
                        fprintf(stderr, "%dx%d mode %d: sample (%d, %d) differs\n", w, h, mode, x, y);
                        exit(1);
                    }
                }
            free(got);
            napa_destroy(det);
            cases++;
        }
    }
    assert(capped > 1000 && preserved > 0);
    return cases;
}

static unsigned long check_hinted_gather(int avx2) {
    uint8_t src[2 * 300], ahead[2 * 300], got[300 + 1];
    unsigned long cases = 0;
    for (int n = 0; n <= 300; n++) {
        for (int i = 0; i < 2 * n; i++) src[i] = next_byte(), ahead[i] = 0;
        got[n] = 0xa5;
        gather2_pf(got, src, ahead, n, avx2);
        for (int x = 0; x < n; x++) assert(got[x] == src[2 * x]);
        assert(got[n] == 0xa5);
        cases++;
    }
    return cases;
}
/* An odd-width row has an unpaired byte. Straddle the lower median rank with both even and odd numbers of pairs,
 * including a partial SIMD lane. */
static void check_minimum_frame_floor(void) {
    /* At 6 sigma, pair diff 3 rounds to 19 (clamped to 20) and diff 4 rounds to 25. */
    enum { w = 67, h = 17 };
    uint8_t image[w * h];
    for (int height = 9; height <= h; height += 8) {
        const int rows = (height + 7) / 8, pairs = (w / 2) * rows;
        const int rank = (pairs + 1) / 2;
        for (int count = rank - 1; count <= rank + 1; count++) {
            memset(image, 255, sizeof image);
            for (int y = 0; y < height; y += 8) {
                for (int x = 0; x < w / 2; x++) {
                    int diff = (y / 8) * (w / 2) + x < count ? 3 : 4;
                    image[y * w + 2 * x] = 100;
                    image[y * w + 2 * x + 1] = (uint8_t)(x & 1 ? 100 - diff : 100 + diff);
                }
            }
            napa_detector *det = napa_create();
            assert(det);
            int frame = contrast_floors(det, image, w, height, 20, 6, 64);
            assert(frame == (count < rank ? 25 : 20));
            assert(!minimum_frame_floor(image, (size_t)w, w, height, 18, 6, 64));
            assert(minimum_frame_floor(image, (size_t)w, w, height, 20, 6, 20));
            napa_destroy(det);
        }
    }
    /* small_pairs against its definition, past the NEON byte accumulators' 255-step widening. */
    enum { long_pairs = 16 * 255 * 2 + 21 };
    static uint8_t row[2 * long_pairs + 1];
    for (int t = 0; t < 600; t++) {
        const int pairs = t < 8 ? long_pairs - t : (int)(next_byte() * 17u + next_byte()) % long_pairs;
        const int limit = t < 8 ? 63 * (t & 1) : next_byte() % 64;
        for (int i = 0; i < 2 * pairs + 1; i++) row[i] = t < 4 ? 100 : (uint8_t)(t & 1 ? next_byte() : 120 + next_byte() % 9);
        int want = 0;
        for (int k = 0; k < pairs; k++) want += abs(row[2 * k] - row[2 * k + 1]) <= limit;
        assert(small_pairs(row, pairs, limit) == want);
    }
    /* A sampled row without small pairs no longer ends the search: rows 32-56 hold only big pairs, and the
     * frame is uniform iff half of all pairs are small. */
    enum { fw = 64, fh = 64 };
    static uint8_t frame[fw * fh];
    const int pairs = fw / 2 * (fh / 8);
    for (int count = pairs / 2 - 1; count <= pairs / 2; count++) {
        memset(frame, 100, sizeof frame);
        /* 4 rounds to 25. */
        for (int i = count; i < pairs; i++) frame[(i / 32) * 8 * fw + 2 * (i % 32) + 1] = 104;
        assert(minimum_frame_floor(frame, (size_t)fw, fw, fh, 20, 6, 64) == (count >= (pairs + 1) / 2));
        napa_detector *det = napa_create();
        assert(det);
        assert(contrast_floors(det, frame, fw, fh, 20, 6, 64) == (count >= (pairs + 1) / 2 ? 20 : 25));
        napa_destroy(det);
    }
}

static void check_streamed_band_joins(int avx2) {
    enum { w = 131, h = 139, src_stride = 2 * w + 1 };
    uint8_t src[2 * h * src_stride];
    for (size_t i = 0; i < sizeof src; i++) src[i] = next_byte();
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (x < 24 || x >= 64) src[2 * y * src_stride + 2 * x] = x < 9 ? 40 : 200;
        }
    }
    napa_detector *det = napa_create();
    assert(det && ensure_buffers(det, w * h, ((w + 3) / 4) * ((h + 3) / 4), w, w * h / 2 + h + 1) == 0);
    det->avx2 = avx2;
    const size_t bit_bytes = h * ((w + 63) / 64 + 1) * sizeof(uint64_t);
    for (int invert = 0; invert <= 1; invert++) {
        gather_job rake = {det, src, 2 * w - 1, src_stride, w, h, 2, invert};
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                det->level[y * w + x] = (uint8_t)(src[2 * y * src_stride + 2 * x] ^ (invert ? 255 : 0));
        assert(contrast_floors(det, det->level, w, h, 20, 6, 64) >= 20);
        det->level_half = 1, det->level_contrast_min = 48;
        memset(det->level_bits, 0, bit_bytes);
        int count = threshold_rows(det, w, h, 1, 0, 0);
        assert(count > 0);
        napa_run *runs = malloc((size_t)count * sizeof(*runs));
        int32_t *roots = malloc((size_t)count * sizeof(*roots));
        uint64_t *bits = malloc(bit_bytes);
        assert(runs && roots && bits);
        memcpy(runs, det->runs, (size_t)count * sizeof(*runs));
        memcpy(bits, det->level_bits, bit_bytes);
        for (int i = 0; i < count; i++) roots[i] = find_root(det->parent, i);
        memset(det->level_bits, 0, bit_bytes);
        memset(det->level, 0, w * h);
        for (int y = 0; y < h; y += 8)
            gather_image_row(det->level + y * w, src + 2 * y * src_stride, w, 2, 2 * w - 1, det->ssse3, det->avx2);
        det->diag_n = det->neck_n = 1;
        assert(threshold_streamed(&rake) == count);
        assert(!det->diag_n && !det->neck_n);
        assert(!memcmp(runs, det->runs, (size_t)count * sizeof(*runs)));
        assert(!memcmp(bits, det->level_bits, bit_bytes));
        for (int i = 0; i < count; i++) assert(roots[i] == find_root(det->parent, i));
        free(runs), free(roots), free(bits);
    }
    napa_destroy(det);
}

/* Fused stride-2 gather + threshold + labelling must produce the exact runs, component roots (including
 * diagonal filled-corner separations), and pre-gathered next level as gathering first and thresholding unfused. */
static unsigned long check_fused_threshold(int avx2) {
    static const int dims[][2] = {{63, 97}, {127, 131}, {131, 139}, {191, 195}, {256, 192}, {640, 480}};
    unsigned long cases = 0, corner_splits = 0;
    for (size_t di = 0; di < sizeof dims / sizeof dims[0]; di++) {
        const int sw = dims[di][0], sh = dims[di][1];
        const int lw = (sw + 1) / 2, lh = (sh + 1) / 2;
        const int next_lw = (lw + 1) / 2, next_lh = (lh + 1) / 2;
        for (int pad = 0; pad <= 1; pad++) {
            const size_t pitch = (size_t)sw + (size_t)(pad * 7);
            const size_t src_bytes = (size_t)(sh - 1) * pitch + (size_t)sw;
            uint8_t *src = (uint8_t *)malloc(src_bytes);
            assert(src);
            /* Fill odd-indexed pixels with inverted noise so any step-1 or wrong-row read in
             * filled_corner_contact(..., step=2) immediately sees contradictory values. */
            for (int y = 0; y < sh; y++)
                for (int x = 0; x < sw; x++)
                    src[(size_t)y * pitch + (size_t)x] = ((x & 1) || (y & 1)) ? (uint8_t)(240 - (next_byte() & 15)) : 220;
            /* Plant 2x2 diagonal dark blocks touching at a single corner in level coordinates (both orientations)
             * with white opposite corners, plus contrasting odd-column/row neighbours. */
            for (int by = 6; by + 6 < lh; by += 10) {
                for (int bx = 6; bx + 6 < lw; bx += 10) {
                    const int ul = ((bx + by) / 10) & 1;
                    const int x0 = ul ? bx : bx + 2, x1 = ul ? bx + 2 : bx;
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++) {
                            src[(size_t)(2 * (by + dy)) * pitch + (size_t)(2 * (x0 + dx))] = 20;
                            src[(size_t)(2 * (by + 2 + dy)) * pitch + (size_t)(2 * (x1 + dx))] = 20;
                            /* Put bright pixels at the odd-step neighbors right beside the contact so step=1 fails. */
                            if (2 * (x0 + dx) + 1 < sw) src[(size_t)(2 * (by + dy)) * pitch + (size_t)(2 * (x0 + dx) + 1)] = 245;
                            if (2 * (by + dy) + 1 < sh) src[(size_t)(2 * (by + dy) + 1) * pitch + (size_t)(2 * (x0 + dx))] = 245;
                        }
                }
            }
            /* Also add speckled texture near the bottom-right so random runs and tails are covered. */
            for (int y = lh / 2; y < lh; y++)
                for (int x = lw / 2; x < lw; x++)
                    if ((next_byte() & 3) == 0) src[(size_t)(2 * y) * pitch + (size_t)(2 * x)] = (uint8_t)(next_byte() % 60);

            napa_detector *det = napa_create();
            const size_t pixels = (size_t)lw * (size_t)lh;
            const size_t tiles = (size_t)((lw + TILE - 1) / TILE) * (size_t)((lh + TILE - 1) / TILE);
            assert(det && ensure_buffers(det, pixels, tiles, (size_t)lw, pixels / 2 + (size_t)lh + 1) == 0);
            det->avx2 = avx2;
            uint8_t *ref_level = (uint8_t *)malloc(pixels);
            uint8_t *ref_next = (uint8_t *)malloc((size_t)next_lw * (size_t)next_lh);
            uint8_t *got_next = (uint8_t *)malloc((size_t)next_lw * (size_t)next_lh + 64);
            assert(ref_level && ref_next && got_next);
            for (int y = 0; y < lh; y++)
                for (int x = 0; x < lw; x++)
                    ref_level[(size_t)y * (size_t)lw + (size_t)x] = src[(size_t)(2 * y) * pitch + (size_t)(2 * x)];
            for (int y = 0; y < next_lh; y++)
                for (int x = 0; x < next_lw; x++)
                    ref_next[(size_t)y * (size_t)next_lw + (size_t)x] = ref_level[(size_t)(2 * y) * (size_t)lw + (size_t)(2 * x)];

            for (int regional = 0; regional <= 1; regional++) {
                const int cols = regional ? (lw * 2 + NAPA_REGION - 1) / NAPA_REGION : 1;
                const int rows = regional ? (lh * 2 + NAPA_REGION - 1) / NAPA_REGION : 1;
                free(det->floors);
                det->floors = (uint8_t *)malloc((size_t)cols * (size_t)rows);
                assert(det->floors);
                for (int i = 0; i < cols * rows; i++) det->floors[i] = (uint8_t)(regional ? 15 + (i * 11) % 35 : 20);
                det->floor_cols = cols, det->floor_rows = rows, det->floor_uniform = !regional;
                det->level_contrast_min = 20, det->rescue_floor = 0, det->level_half = 0;

                /* Unfused reference */
                memcpy(det->level, ref_level, pixels);
                det->level_view = NULL, det->gather_src = NULL, det->gather_next = NULL;
                const int ref_n = threshold_rows(det, lw, lh, 2, 0, 0);
                assert(ref_n > 0);
                napa_run *ref_runs = (napa_run *)malloc((size_t)ref_n * sizeof(*ref_runs));
                int32_t *ref_roots = (int32_t *)malloc((size_t)ref_n * sizeof(*ref_roots));
                assert(ref_runs && ref_roots);
                memcpy(ref_runs, det->runs, (size_t)ref_n * sizeof(*ref_runs));
                for (int i = 0; i < ref_n; i++) ref_roots[i] = find_root(det->parent, i);

                /* Verify both orientations (ul=1 at bx=6,by=6 and ul=0 at bx=16,by=6) stayed separated in the reference. */
                if (!regional && lw >= 32 && lh >= 32) {
                    int top_ul1 = -1, bot_ul1 = -1, top_ul0 = -1, bot_ul0 = -1;
                    for (int i = 0; i < ref_n; i++) {
                        if (ref_runs[i].y <= 7 && ref_runs[i].y + ref_runs[i].rows > 7) {
                            if (ref_runs[i].x0 <= 6 && ref_runs[i].x1 >= 7) top_ul1 = i;
                            if (ref_runs[i].x0 <= 18 && ref_runs[i].x1 >= 19) top_ul0 = i;
                        }
                        if (ref_runs[i].y == 8) {
                            if (ref_runs[i].x0 <= 8 && ref_runs[i].x1 >= 9) bot_ul1 = i;
                            if (ref_runs[i].x0 <= 16 && ref_runs[i].x1 >= 17) bot_ul0 = i;
                        }
                    }
                    assert(top_ul1 >= 0 && bot_ul1 >= 0 && ref_roots[top_ul1] != ref_roots[bot_ul1]);
                    assert(top_ul0 >= 0 && bot_ul0 >= 0 && ref_roots[top_ul0] != ref_roots[bot_ul0]);
                    corner_splits += 2;
                }

                for (int with_next = 0; with_next <= 1; with_next++) {
                    const int max_t = pixels >= NAPA_THREAD_MIN_SAMPLES ? 4 : 1;
                    for (int threads = 1; threads <= max_t; threads = threads == 1 ? 2 : 4) {
                        assert(napa_set_threads(det, threads) == 0);
                        /* Poison det->level so any accidental read from det->level instead of gather_src fails. */
                        memset(det->level, 0xa5, pixels);
                        memset(got_next, 0x5a, (size_t)next_lw * (size_t)next_lh + 64);
                        det->level_view = NULL;
                        det->gather_src = src;
                        det->gather_pitch = pitch;
                        det->gather_sw = sw;
                        det->gather_next = with_next ? got_next : NULL;
                        const int got_n = threads == 1 ? threshold_rows(det, lw, lh, 2, 0, 0)
                                                       : threshold_level(det, lw, lh, 2, 0, 0);
                        det->gather_src = NULL, det->gather_next = NULL;
                        assert(got_n == ref_n);
                        for (int i = 0; i < ref_n; i++) {
                            assert(det->runs[i].x0 == ref_runs[i].x0 && det->runs[i].x1 == ref_runs[i].x1 &&
                                   det->runs[i].y == ref_runs[i].y && det->runs[i].rows == ref_runs[i].rows);
                            assert(find_root(det->parent, i) == ref_roots[i]);
                        }
                        if (with_next) {
                            const size_t nb = (size_t)next_lw * (size_t)next_lh;
                            assert(memcmp(got_next, ref_next, nb) == 0);
                            for (size_t k = 0; k < 64; k++) assert(got_next[nb + k] == 0x5a);
                        }
                        cases++;
                    }
                }
                free(ref_runs), free(ref_roots);
            }
            free(ref_level), free(ref_next), free(got_next), free(src);
            napa_destroy(det);
        }
    }
    assert(corner_splits > 0);
    return cases;
}

static void check_tone_estimate_gamma(void) {
    /* Synthetic quadratic coefficients representing (b, mid, w) in [0, 255]. */
    tone_measure m;
    memset(&m, 0, sizeof m);
    m.sides_visible = 1;
    m.raw_mean = 0.0;
    m.raw_sigma = 255.0;

    /* Helper: set exact quadratic tone[0..2] passing through (0, b), (0.5, mid), (1, w). */
    const double gammas[] = {1.8, 2.2, 2.4};
    for (int i = 0; i < 3; i++) {
        const double g = gammas[i];
        const double b = pow(0.08, 1.0 / g), w = pow(0.80, 1.0 / g), mid = pow(0.44, 1.0 / g);
        m.tone[0] = b;
        m.tone[2] = 2.0 * (b + w - 2.0 * mid);
        m.tone[1] = (w - b) - m.tone[2];
        const double est = tone_estimate_gamma(&m);
        assert(fabs(est - g) < 0.05);
    }
    /* Linear light (gamma = 1.0) must return 0. */
    {
        const double b = 0.08, w = 0.80, mid = 0.44;
        m.tone[0] = b;
        m.tone[2] = 2.0 * (b + w - 2.0 * mid);
        m.tone[1] = (w - b) - m.tone[2];
        assert(tone_estimate_gamma(&m) == 0.0);
    }
    /* Near-linear curves are left alone. */
    for (int near_linear = 0; near_linear <= 1; near_linear++) {
        const double g = near_linear ? 1.28 : 1.35;
        const double b = pow(0.005, 1.0 / g), w = pow(0.90, 1.0 / g), mid = pow(0.4525, 1.0 / g);
        m.tone[0] = b;
        m.tone[2] = 2.0 * (b + w - 2.0 * mid);
        m.tone[1] = (w - b) - m.tone[2];
        assert((tone_estimate_gamma(&m) > 0) == !near_linear);
    }
    /* Unbracketed upper bound (no root in [1, 3]) must reject rather than clamp to 2.8. */
    {
        const double b = 0.10, w = 0.90, mid = 0.85;
        m.tone[0] = b;
        m.tone[2] = 2.0 * (b + w - 2.0 * mid);
        m.tone[1] = (w - b) - m.tone[2];
        assert(tone_estimate_gamma(&m) == 0.0);
    }
    /* Root above NAPA_TONE_GAMMA_MAX (2.8) must reject rather than clamp. */
    {
        const double g = 2.95;
        const double b = pow(0.08, 1.0 / g), w = pow(0.80, 1.0 / g), mid = pow(0.44, 1.0 / g);
        m.tone[0] = b;
        m.tone[2] = 2.0 * (b + w - 2.0 * mid);
        m.tone[1] = (w - b) - m.tone[2];
        assert(tone_estimate_gamma(&m) == 0.0);
    }
}

/* The tone kernels' definitions: cells row-major, every blur weight, one fit at a time, the incumbent skipped. */
static void ref_tone_across(const float cells[10][10], const float blur[30][10], int step, float across[10][32]) {
    memset(across, 0, 10 * 32 * sizeof **across);
    for (int col = 0; col < 30; col += step)
        for (int r = 0; r < 10; r++) {
            float value = 0;
            for (int k = 0; k < 10; k++) value += cells[r][k] * blur[col][k];
            across[r][col / step] = value;
        }
}

static double ref_tone_fit(const float y[NAPA_SOFT_AREA], const float across[10][32], const tone_kernel *kernel, int step, double c[3]) {
    double m[5] = {0, 0, 0, 0, 0}, v[2] = {0, 0}, a[3][4];
    int count = 0;
    for (int r = 0; r < 30; r += step)
        for (int col = 0; col < 30; col += step) {
            float value = 0;
            for (int k = kernel->first[r]; k < kernel->end[r]; k++) value += kernel->weights[r][k] * across[k][col / step];
            const double t = 0.5 * value + 0.5, t2 = t * t;
            m[1] += t, m[2] += t2, m[3] += t2 * t, m[4] += t2 * t2;
            v[0] += y[r * 30 + col] * t, v[1] += y[r * 30 + col] * t2;
            count++;
        }
    m[0] = count;
    for (int r = 0; r < 3; r++) for (int q = 0; q < 3; q++) a[r][q] = m[r + q];
    a[0][3] = 0, a[1][3] = v[0], a[2][3] = v[1];
    if (!solve_linear((double *)a, 3, c)) return HUGE_VAL;
    return count - (c[1] * v[0] + c[2] * v[1]);
}

static void ref_tone_sweep(const napa_detector *det, const float cells[10][10], const float y[NAPA_SOFT_AREA], int vary_v, int *u, int *v,
                           double *best, double tone[3]) {
    float across[10][32];
    const int was_u = *u, was_v = *v;
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        const int su = vary_v ? was_u : b, sv = vary_v ? b : was_v;
        if (*best != HUGE_VAL && su == *u && sv == *v) continue;
        double c[3];
        ref_tone_across(cells, (const float (*)[10])det->tone_blur[su].weights, 2, across);
        const double sse = ref_tone_fit(y, (const float (*)[32])across, &det->tone_blur[sv], 2, c);
        if (sse < *best) *best = sse, *u = su, *v = sv, memcpy(tone, c, 3 * sizeof *tone);
    }
}

static unsigned long check_tone_fits(void) {
    napa_detector *det = napa_create_family("tag36h11");
    assert(det && tone_prepare(det));
    tone_kernel flat;
    memset(&flat, 0, sizeof flat);
    unsigned long cases = 0;
    for (int tag = 0; tag < 24; tag++) {
        float cells[10][10], by_column[10][10], y[NAPA_SOFT_AREA];
        double raw[NAPA_SOFT_AREA];
        for (int r = 0; r < 10; r++)
            for (int k = 0; k < 10; k++) by_column[k][r] = cells[r][k] = r % 9 == 0 || k % 9 == 0 || next_byte() & 1 ? 1.0f : -1.0f;
        /* Piecewise-constant cells through a power curve, plus noise. */
        const double power = 0.6 + 0.1 * (tag % 12);
        for (int i = 0; i < NAPA_SOFT_AREA; i++) raw[i] = 255 * pow((cells[i / 90][i % 30 / 3] > 0 ? 0.8 : 0.15) + 0.002 * next_byte(), power);
        for (int step = 1; step <= 3; step++) {
            tone_standardize(raw, step, y, NULL, NULL);
            for (int u = 0; u < NAPA_TONE_SIGMAS; u++) {
                float across[10][32], want[10][32];
                /* Poisoned beforehand, so the zero padding up to a multiple of four columns is checked too. */
                memset(across, 0xa5, sizeof across);
                tone_across((const float (*)[10])by_column, &det->tone_blur[u], step, across);
                ref_tone_across((const float (*)[10])cells, (const float (*)[10])det->tone_blur[u].weights, step, want);
                const int padded = ((30 + step - 1) / step + 3) / 4 * 4;
                for (int r = 0; r < 10; r++) assert(memcmp(across[r], want[r], (size_t)padded * sizeof **across) == 0);
                for (int v = 0; v < NAPA_TONE_SIGMAS; v++) {
                    const int other = (v + 1 + tag) % NAPA_TONE_SIGMAS;
                    float other_across[10][32];
                    tone_across((const float (*)[10])by_column, &det->tone_blur[other], step, other_across);
                    const float (*lanes[2])[32] = {(const float (*)[32])across, (const float (*)[32])other_across};
                    const tone_kernel *kernels[2] = {&det->tone_blur[v], &det->tone_blur[u]};
                    double c_want[2][3] = {{7, 7, 7}, {7, 7, 7}}, sse[2], c[2][3] = {{7, 7, 7}, {7, 7, 7}}, one[2] = {5, 9};
                    double c_one[2][3] = {{5, 5, 5}, {9, 9, 9}};
                    const double untouched[3] = {9, 9, 9};
                    const double sse_want[2] = {ref_tone_fit(y, (const float (*)[32])across, kernels[0], step, c_want[0]),
                                                ref_tone_fit(y, (const float (*)[32])other_across, kernels[1], step, c_want[1])};
                    tone_fit(y, step, 2, lanes, kernels, sse, c);
                    tone_fit(y, step, 1, lanes, kernels, one, c_one);
                    assert(memcmp(sse, sse_want, sizeof sse) == 0 && memcmp(c, c_want, sizeof c) == 0);
                    /* A single fit writes only its own sse and coefficients. */
                    assert(memcmp(one, sse_want, sizeof *one) == 0 && memcmp(c_one[0], c_want[0], sizeof c_one[0]) == 0);
                    assert(one[1] == 9 && memcmp(c_one[1], untouched, sizeof untouched) == 0);
                    cases += 3;
                }
                /* A kernel with no weights gives a flat picture: that lane's solve fails and leaves its c alone, in
                 * either lane or both. */
                for (int failing = 1; failing <= 3; failing++) {
                    const float (*lanes[2])[32] = {(const float (*)[32])across, (const float (*)[32])across};
                    const tone_kernel *kernels[2] = {failing & 1 ? &flat : &det->tone_blur[u], failing & 2 ? &flat : &det->tone_blur[u]};
                    double sse[2], c[2][3] = {{7, 7, 7}, {7, 7, 7}}, c_want[3];
                    const double sse_want = ref_tone_fit(y, (const float (*)[32])across, &det->tone_blur[u], step, c_want);
                    tone_fit(y, step, 2, lanes, kernels, sse, c);
                    for (int j = 0; j < 2; j++) {
                        if (failing >> j & 1) assert(sse[j] == HUGE_VAL && c[j][0] == 7 && c[j][1] == 7 && c[j][2] == 7);
                        else assert(memcmp(&sse[j], &sse_want, sizeof sse_want) == 0 && memcmp(c[j], c_want, sizeof c_want) == 0);
                    }
                    cases++;
                }
            }
        }
        /* The coarse screen's three fits at step 3, one blur across and three along, as a running minimum. */
        {
            const int us[3] = {NAPA_TONE_START, NAPA_TONE_START, NAPA_TONE_START}, vs[3] = {2, 4, 6};
            int u = -1, v = -1, ru = -1, rv = -1;
            double best = HUGE_VAL, rbest = HUGE_VAL, tone[3] = {1, 2, 3}, rtone[3] = {1, 2, 3};
            float across[10][32];
            tone_standardize(raw, 3, y, NULL, NULL);
            tone_fit_pairs(det, (const float (*)[10])by_column, y, 3, 3, us, vs, &best, &u, &v, tone);
            ref_tone_across((const float (*)[10])cells, (const float (*)[10])det->tone_blur[NAPA_TONE_START].weights, 3, across);
            for (int i = 0; i < 3; i++) {
                double c[3];
                const double sse = ref_tone_fit(y, (const float (*)[32])across, &det->tone_blur[vs[i]], 3, c);
                if (sse < rbest) rbest = sse, ru = us[i], rv = vs[i], memcpy(rtone, c, sizeof rtone);
            }
            assert(u == ru && v == rv && memcmp(&best, &rbest, sizeof best) == 0 && memcmp(tone, rtone, sizeof tone) == 0);
            cases++;
        }
        /* Three sweep rounds, as tone_measure_tag runs them, from every start; a flat picture also makes every fit
         * tie, so only the first of equal sse values may win. */
        for (int flat_y = 0; flat_y <= 1; flat_y++)
        for (int start = 0; start < NAPA_TONE_SIGMAS; start++) {
            tone_standardize(raw, 2, y, NULL, NULL);
            if (flat_y) memset(y, 0, sizeof y);
            int u = start, v = start, ru = start, rv = start;
            double best = HUGE_VAL, rbest = HUGE_VAL, tone[3] = {1, 2, 3}, rtone[3] = {1, 2, 3};
            for (int round = 0; round < 3; round++) {
                tone_sweep(det, (const float (*)[10])by_column, y, 2, !(round & 1), &u, &v, &best, tone);
                ref_tone_sweep(det, (const float (*)[10])cells, y, !(round & 1), &ru, &rv, &rbest, rtone);
                assert(u == ru && v == rv && memcmp(&best, &rbest, sizeof best) == 0 && memcmp(tone, rtone, sizeof tone) == 0);
                cases++;
            }
        }
    }
    napa_destroy(det);
    return cases;
}

/* align_corners' ring error is measured against the tone the measurement returns, not an earlier pass's. */
static void check_ring_error(void) {
    enum { CELL = 8, SIZE = 14 * CELL };
    napa_detector *det = napa_create_family("tag36h11");
    assert(det);
    uint8_t sharp[SIZE][SIZE], image[SIZE][SIZE];
    const family_layout *L = &det->fam;
    const uint64_t code = L->f->codes[42];
    memset(sharp, 230, sizeof sharp);
    for (int y = 0; y < 8 * CELL; y++) memset(&sharp[3 * CELL + y][3 * CELL], 20, 8 * CELL);
    for (int k = 0; k < 36; k++)
        if (code >> (35 - k) & 1)
            for (int y = 0; y < CELL; y++)
                memset(&sharp[(3 + L->cell[k] / L->grid) * CELL + y][(3 + L->cell[k] % L->grid) * CELL], 230, CELL);
    /* A blur of 7 px across and a tone curve. */
    for (int y = 0; y < SIZE; y++)
        for (int x = 0; x < SIZE; x++) {
            double sum = 0;
            for (int j = -3; j <= 3; j++) sum += sharp[y][x + j < 0 ? 0 : x + j >= SIZE ? SIZE - 1 : x + j];
            image[y][x] = (uint8_t)(255 * pow(sum / 7 / 255, 0.6) + 0.5);
        }
    const image_view view = {&image[0][0], SIZE, SIZE, SIZE, 0, NULL, det->ssse3, det->sse41, det->avx2};
    const double lo = 3 * CELL - 0.5, hi = 11 * CELL - 0.5;
    const napa_detection d = {.id = 42, .corners = {lo, lo, hi, lo, hi, hi, lo, hi}};
    tone_measure m;
    assert(tone_measure_tag(det, &view, &d, CELL, NAPA_TONE_MIN_EDGE_CELLS, NAPA_TONE_STRAIGHT_EDGE_CELLS, 1, &m) == 1);
    double ring = 0;
    int n = 0;
    for (int r = 0; r < 30; r++)
        for (int c = 0; c < 30; c++)
            if (r < 3 || r > 26 || c < 3 || c > 26) {
                const double p = m.picture[r * 30 + c], e = m.seen[r * 30 + c] - (m.tone[0] + m.tone[1] * p + m.tone[2] * p * p);
                ring += e * e, n++;
            }
    assert(fabs(m.ring_error - sqrt(ring / n)) < 1e-9);
    napa_destroy(det);
}

/* rough_pick on outlines of every size: the largest quad of even points (first wins a tie), then each vertex moved to
 * the farthest point between its neighbours until none moves. */
static unsigned long check_rough_pick(int ssse3) {
    unsigned long cases = 0;
    for (int k = 0; k < 40000; k++) {
        const int big = k % 3, side = big == 2 ? NAPA_MAX_SIDE - 1 : big ? 120 + (next_byte() & 15) : 8 + (next_byte() & 63);
        component comp;
        memset(&comp, 0, sizeof comp);
        comp.minx = comp.miny = 65535;
        /* Clockwise from the top right, as outlines are; coarse radii make ties. */
        for (int j = 0; j < 16; j++) {
            const double angle = (j - 2 + next_byte() / 256.0) * 3.14159265358979 / 8, radius = (1 + (next_byte() & 3)) / 8.0 * side;
            const int x = (int)(side / 2.0 + radius * cos(angle)), y = (int)(side / 2.0 + radius * sin(angle));
            comp.ext[j][0] = (uint16_t)x, comp.ext[j][1] = (uint16_t)y;
            comp.minx = x < comp.minx ? x : comp.minx, comp.maxx = x > comp.maxx ? x : comp.maxx;
            comp.miny = y < comp.miny ? y : comp.miny, comp.maxy = y > comp.maxy ? y : comp.maxy;
        }
        const uint16_t (*E)[2] = (const uint16_t (*)[2])comp.ext;
        int idx[4] = {0, 4, 8, 12}, pick[4][2];
        int64_t best = -1;
        for (int a = 0; a < 16; a += 2)
            for (int b = a + 2; b < 16; b += 2)
                for (int c = b + 2; c < 16; c += 2)
                    for (int d = c + 2; d < 16; d += 2) {
                        const int64_t area = (int64_t)(E[c][0] - E[a][0]) * (E[d][1] - E[b][1]) - (int64_t)(E[c][1] - E[a][1]) * (E[d][0] - E[b][0]);
                        if (area > best) best = area, idx[0] = a, idx[1] = b, idx[2] = c, idx[3] = d;
                    }
        if (best <= 0) continue;
        for (int moved = 1, sweep = 0; moved && sweep < 4; sweep++) {
            moved = 0;
            for (int v = 0; v < 4; v++) {
                const int from = idx[(v + 3) & 3], to = idx[(v + 1) & 3];
                const int64_t ex = E[to][0] - E[from][0], ey = E[to][1] - E[from][1];
                int64_t far = E[idx[v]][0] * ey - E[idx[v]][1] * ex;
                for (int j = (from + 1) & 15; j != to; j = (j + 1) & 15)
                    if (E[j][0] * ey - E[j][1] * ex > far) far = E[j][0] * ey - E[j][1] * ex, idx[v] = j, moved = 1;
            }
        }
        rough_pick(&comp, 0, ssse3, pick);
        for (int v = 0; v < 4; v++) assert(pick[v][0] == E[idx[v]][0] && pick[v][1] == E[idx[v]][1]);
        cases++;
    }
    return cases;
}

/* A little-endian ARM64 build with the Linux flag must take the cursor and vector paths, or this file would only
   compare the scalar forms with themselves. */
#if defined(NAPA_LINUX_AARCH64) && defined(__AARCH64EL__) && !defined(NAPA_NO_SIMD)
typedef char napa_linux_aarch64_paths_built[LINK_CURSOR == 1 ? 1 : -1];
#endif

/* box_add_run against the box definition: minx, maxx and maxy widen; count and miny stay. */
static unsigned long check_box_add_run(void) {
    unsigned long cases = 0;
    for (int k = 0; k < 20000; k++) {
        uint16_t v[7];
        for (int j = 0; j < 7; j++) {
            const uint16_t wide = (uint16_t)(next_byte() << 8 | next_byte());
            v[j] = k % 4 == 0 ? wide : k % 4 == 1 ? (uint16_t)(next_byte() & 7) : k % 4 == 2 ? (uint16_t)(wide | 0xfff8) : wide & 0x7ff;
        }
        blob_box b = {(int32_t)(k * 7919 - 1000), v[0], v[1], v[2], v[3]};
        const blob_box was = b;
        const napa_run r = {v[4], v[5], (uint16_t)k, (uint16_t)(k & 3)};
        box_add_run(&b, &r, v[6]);
        assert(b.count == was.count && b.miny == was.miny);
        assert(b.minx == (r.x0 < was.minx ? r.x0 : was.minx) && b.maxx == (r.x1 > was.maxx ? r.x1 : was.maxx));
        assert(b.maxy == (v[6] > was.maxy ? v[6] : was.maxy));
        cases++;
    }
    return cases;
}

/* The box screen against each box's sides, packed as assemble_level_candidates packs them: groups it passes over hold no
 * box of a wanted size, and the group it stops at holds one. Sides reach the largest frame, NAPA_MAX_SIDE. */
static unsigned long check_box_screen(void) {
    unsigned long groups = 0;
#if defined(NAPA_NEON64) || defined(NAPA_SSE2)
    enum { N = 6 * BOX_LANES + 3 };
    static const int limits[10] = {1, 2, 8, 23, 24, 300, 29999, 32766, 32767, 32768};
    for (int k = 0; k < 20000; k++) {
        pair_box boxes[N];
        int side[N][2];
        const int min_m1 = k % 11 == 0 ? 0 : limits[next_byte() % 7] - 1, check_max = next_byte() & 1;
        const int max_m1 = check_max ? (k & 1 ? limits[next_byte() % 10] : (next_byte() << 8 | next_byte())) : 65535;
        for (int i = 0; i < N; i++) {
            int lo[2], hi[2];
            for (int a = 0; a < 2; a++) {
                /* Mostly unwanted, near a limit, or anything. */
                const int kind = next_byte() % 16, off = next_byte() % 3 - 1;
                int m1 = kind < 13 ? min_m1 - 1 - next_byte() % 4 : kind == 13 ? min_m1 + off : kind == 14 ? max_m1 + off
                                                                                : (next_byte() << 8 | next_byte());
                m1 = m1 < 0 ? 0 : m1 > NAPA_MAX_SIDE - 1 ? NAPA_MAX_SIDE - 1 : m1;
                const int room = NAPA_MAX_SIDE - m1;
                side[i][a] = m1, lo[a] = (next_byte() << 8 | next_byte()) % room, hi[a] = lo[a] + m1;
            }
#ifdef NAPA_SSE2
            boxes[i] = (pair_box){(uint16_t)(lo[0] ^ 0x7fff), (uint16_t)(hi[0] ^ 0x8000), (uint16_t)(lo[1] ^ 0x8000),
                                  (uint16_t)(hi[1] ^ 0x8000)};
#else
            boxes[i] = (pair_box){(uint16_t)(lo[0] ^ 0xffff), (uint16_t)hi[0], (uint16_t)lo[1], (uint16_t)hi[1]};
#endif
        }
        int expected = 0;
        unsigned expected_mask = 0;
        const int eff_check_max =
#ifdef NAPA_SSE2
            check_max && max_m1 <= 32766;
#else
            check_max;
#endif
        for (; N - expected >= BOX_LANES; expected += BOX_LANES, groups++) {
            unsigned wanted = 0;
            for (int i = 0; i < BOX_LANES; i++)
                if (side[expected + i][0] >= min_m1 && side[expected + i][1] >= min_m1 &&
                    (!eff_check_max || (side[expected + i][0] <= max_m1 && side[expected + i][1] <= max_m1)))
                    wanted |= 1u << i;
            if (wanted) {
                expected_mask = wanted;
                break;
            }
        }
        unsigned mask = 0xdeadbeefu;
        assert(skip_unsized_boxes(boxes, 0, N, min_m1, check_max, (uint16_t)max_m1, &mask) == expected);
#if defined(NAPA_NEON64) && !defined(NAPA_NEON64_LE)
        assert(mask == (expected_mask ? 0xffu : 0u));
#else
        assert(mask == expected_mask);
#endif
    }
#endif
    return groups;
}

/* Two runs of one row pair, of any length and position, against their pixels counted one at a time. */
static unsigned long check_pair_runs(int avx2) {
    enum { WORDS = 4, STRIDE = WORDS + 1 };
    unsigned long cases = 0;
    for (int k = 0; k < 20000; k++) {
        uint64_t bits[2 * STRIDE] = {0};
        for (int w = 0; w < 2 * STRIDE; w++)
            if (w % STRIDE < WORDS)
                for (int j = 0; j < 8; j++)
                    bits[w] = bits[w] << 8 | (k % 3 == 0 ? 0xff : k % 3 == 1 ? next_byte() : next_byte() & next_byte());
        napa_run r[2];
        int count = 0, lo[2] = {999, 999}, hi[2] = {-1, -1};
        for (int j = 0; j < 2; j++) {
            const int x0 = 128 * j + next_byte() % 64, x1 = x0 + next_byte() % (k & 1 ? 64 : 8);
            r[j] = (napa_run){(uint16_t)x0, (uint16_t)x1, 0, 3};
            /* A run spans the pixels of both rows, so each of its columns is dark in at least one of them. */
            for (int x = x0; x <= x1; x++)
                if (!((bits[x / 64] | bits[STRIDE + x / 64]) >> (x % 64) & 1)) bits[x / 64] |= (uint64_t)1 << (x % 64);
            bits[x0 / 64] |= (uint64_t)1 << (x0 % 64), bits[STRIDE + x1 / 64] |= (uint64_t)1 << (x1 % 64);
            for (int x = x0; x <= x1; x++)
                for (int y = 0; y < 2; y++)
                    if (bits[y * STRIDE + x / 64] >> (x % 64) & 1)
                        count++, lo[y] = x < lo[y] ? x : lo[y], hi[y] = x;
        }
        component c = {0}, expected = {0};
        c.miny = -2, c.work.rows.pair_y = c.work.rows.y = -1;
        update_extrema(&expected, 0, lo[0], hi[0], 1, lo[1], hi[1], 0);
#ifdef NAPA_AVX2_DISPATCH
        const int32_t list[4] = {0, 0, 1, 0};
        if (avx2) comp_add_pair_runs_avx2(&c, 1, r, list, 2, bits, STRIDE);
        else
#endif
        {
            for (int j = 0; j < 2; j++) comp_add_pair_run(&c, &r[j], bits, STRIDE);
            comp_flush_pair(&c, bits, STRIDE);
        }
        assert(c.count == count && c.has_extrema && memcmp(c.ext, expected.ext, sizeof c.ext) == 0);
        cases++;
    }
    (void)avx2;
    return cases;
}

/* Multi-row candidate extrema via finish_candidate_extrema (linked) and finish_candidate_extrema_slice (contiguous)
 * must match comp_add_pair_run + comp_flush_pair across short/long runs, solid rectangles, gaps, and aspect/span fallbacks. */
static unsigned long check_finish_candidate_extrema(void) {
    enum { WORDS = 4, STRIDE = WORDS + 1, MAX_PAIRS = 12, MAX_RUNS = 48 };
    unsigned long cases = 0;
    for (int k = 0; k < 4000; k++) {
        uint64_t bits[2 * MAX_PAIRS * STRIDE] = {0};
        for (int y = 0; y < 2 * MAX_PAIRS; y++)
            for (int w = 0; w < WORDS; w++) {
                uint64_t v = 0;
                for (int j = 0; j < 8; j++)
                    v = v << 8 | (k % 5 == 0 ? 0xff : k % 5 == 1 ? next_byte() : next_byte() & next_byte());
                bits[y * STRIDE + w] = v;
            }
        napa_run runs[MAX_RUNS];
        int32_t next_run[MAX_RUNS];
        int nr = 0;
        const int solid_rows = (k % 4 == 0) ? (1 + next_byte() % 4) : 0;
        const int rect_x0 = 16 + next_byte() % 40;
        const int rect_x1 = rect_x0 + 10 + next_byte() % 80;
        int minx = 65535, maxx = 0, miny = 65535, maxy = 0;
        for (int p = 0; p < MAX_PAIRS && nr < MAX_RUNS; p++) {
            const int y = 2 * p;
            if (p < solid_rows) {
                for (int x = rect_x0; x <= rect_x1; x++) {
                    bits[y * STRIDE + x / 64] |= (uint64_t)1 << (x % 64);
                    bits[(y + 1) * STRIDE + x / 64] |= (uint64_t)1 << (x % 64);
                }
                runs[nr++] = (napa_run){(uint16_t)rect_x0, (uint16_t)rect_x1, (uint16_t)y, 3};
                if (rect_x0 < minx) minx = rect_x0;
                if (rect_x1 > maxx) maxx = rect_x1;
                if (y < miny) miny = y;
                if (y + 1 > maxy) maxy = y + 1;
                if (k % 8 == 0 && p + 1 == solid_rows) break;
                continue;
            }
            if ((next_byte() & 3) == 0) continue;
            const int n_in_pair = 1 + (next_byte() % 3);
            int cur_x = 4 + (next_byte() % 20);
            for (int m = 0; m < n_in_pair && nr < MAX_RUNS && cur_x < WORDS * 64 - 8; m++) {
                const int span = (k % 3 == 0) ? (56 + next_byte() % 64) : (next_byte() % 40);
                int x0 = cur_x, x1 = x0 + span;
                if (x1 >= WORDS * 64) x1 = WORDS * 64 - 1;
                const uint16_t rows = (uint16_t)(1 + next_byte() % 3);
                if (rows == 3) {
                    for (int x = x0; x <= x1; x++)
                        if (!((bits[y * STRIDE + x / 64] | bits[(y + 1) * STRIDE + x / 64]) >> (x % 64) & 1))
                            bits[y * STRIDE + x / 64] |= (uint64_t)1 << (x % 64);
                    bits[y * STRIDE + x0 / 64] |= (uint64_t)1 << (x0 % 64);
                    bits[(y + 1) * STRIDE + x1 / 64] |= (uint64_t)1 << (x1 % 64);
                }
                runs[nr++] = (napa_run){(uint16_t)x0, (uint16_t)x1, (uint16_t)y, rows};
                if (x0 < minx) minx = x0;
                if (x1 > maxx) maxx = x1;
                const int ry0 = y + (rows == 2), ry1 = y + (rows != 1);
                if (ry0 < miny) miny = ry0;
                if (ry1 > maxy) maxy = ry1;
                cur_x = x1 + 2 + (next_byte() % 12);
            }
        }
        if (nr == 0) continue;
        for (int i = 0; i < nr; i++) next_run[i] = i + 1 < nr ? i + 1 : i;

        component ref = {0}, linked = {0};
        ref.minx = minx, ref.maxx = maxx, ref.miny = miny, ref.maxy = maxy;
        ref.work.rows.y = ref.work.rows.pair_y = -1;
        if (k % 17 == 0) ref.work.rows.aspect = (k & 1) ? 3 : -3;
        else if (k % 23 == 0) ref.maxx = minx + 8192;
        linked = ref;

        for (int i = 0; i < nr; i++) comp_add_pair_run(&ref, &runs[i], bits, STRIDE);
        comp_flush_pair(&ref, bits, STRIDE);

        finish_candidate_extrema(&linked, runs, next_run, 0, bits, STRIDE);
        assert(linked.count == ref.count && linked.has_extrema == ref.has_extrema &&
               memcmp(linked.ext, ref.ext, sizeof ref.ext) == 0);
#ifdef NAPA_NEON64
        component sliced = {0};
        sliced.minx = ref.minx, sliced.maxx = ref.maxx, sliced.miny = ref.miny, sliced.maxy = ref.maxy;
        sliced.work.rows.aspect = ref.work.rows.aspect;
        sliced.work.rows.y = sliced.work.rows.pair_y = -1;
        finish_candidate_extrema_slice(&sliced, runs, nr, bits, STRIDE);
        assert(sliced.count == ref.count && sliced.has_extrema == ref.has_extrema &&
               memcmp(sliced.ext, ref.ext, sizeof ref.ext) == 0);
#endif
        cases++;
    }
    return cases;
}

/* Each output read takes the better corners noted for its ID and bitwise corners, the first one noted, once (not
 * again where a replacement's corners are another read's); two reads of one ID take their own. */
static void check_placed_reads(void) {
    napa_detector *det = napa_create();
    placed_read table[6];
    napa_detection out[4], a = {3, 0, 50, {1, 2, 3, 4, 5, 6, 7, 8}}, b = a, c = a;
    b.id = 4, c.corners[7] = 9;
    table[0] = (placed_read){a, a}, table[1] = (placed_read){a, a}, table[2] = (placed_read){b, b};
    table[0].to.corners[0] = 1.5, table[1].to.corners[0] = 1.25, table[2].to.corners[0] = 1.75;
    table[3] = (placed_read){table[0].to, table[0].to}, table[3].to.corners[0] = 1.125;
    table[4] = (placed_read){c, c}, table[4].to.corners[0] = 1.0625;
    det->placed = table, det->placed_n = 5;
    out[0] = b, out[1] = a, out[2] = c, out[3] = a;
    out[3].corners[7] = 10;
    substitute_placed(det, out, 4);
    assert(out[0].id == 4 && out[0].corners[0] == 1.75 && out[1].id == 3 && out[1].corners[0] == 1.5);
    assert(out[2].id == 3 && out[2].corners[0] == 1.0625 && out[3].corners[0] == 1 && out[3].corners[7] == 10);
    /* A rejected read of one wrong bit, noted first, shares an exact output's corners. */
    napa_detection wrong = a;
    wrong.hamming = 1;
    table[0] = (placed_read){wrong, wrong}, table[0].to.corners[0] = 1.875;
    out[0] = a;
    substitute_placed(det, out, 1);
    assert(out[0].hamming == 0 && out[0].corners[0] == 1.25);
    det->placed = NULL, det->placed_n = 0;
    napa_destroy(det);
}

/* A trial read captures no soft-pass candidate and shares no lens memo; the scope restores both captures. */
static void check_trial_scope(void) {
    napa_detector *det = napa_create();
    soft_candidate *const probe = (soft_candidate *)(void *)det;
    lens_memo *const memo = (lens_memo *)(void *)det;
    napa_lens lens;
    memset(&lens, 0, sizeof lens);
    lens.memo = memo;
    image_view view;
    memset(&view, 0, sizeof view);
    view.lens = &lens;
    det->soft_capturing = 1, det->grid_probe = probe;
    trial_scope trial;
    begin_trial(det, &view, &trial);
    assert(det->soft_capturing == 0 && det->grid_probe == NULL && trial.view.lens->memo == NULL && lens.memo == memo);
    end_trial(det, &trial);
    assert(det->soft_capturing == 1 && det->grid_probe == probe);
    det->soft_capturing = 0, det->grid_probe = NULL;
    napa_destroy(det);
}

/* contour_dark_row and contour_may_change (bit-stride path) against a pixel-by-pixel oracle across all bit alignments,
 * word boundaries, partial 16-sample tails, zero tile words, and fully-capped spans. */
static unsigned long check_contour_may_change(void) {
    unsigned long cases = 0;
    for (int s = 16; s <= 64; s += 16) {
        for (int k = 0; k < 512; k++) {
            uint8_t row[64], tiles[16];
            for (int i = 0; i < 64; i++) row[i] = next_byte();
            for (int i = 0; i < 16; i++)
                tiles[i] = (k % 8 == 0) ? 0 : (k % 8 == 1 && (i / 4) == (k / 8) % 4) ? 0 : next_byte();
            uint64_t expected = 0;
            for (int i = 0; i < s; i++) expected |= (uint64_t)(row[i] < tiles[i / 4]) << i;
            assert(contour_dark_row(row, tiles, s) == expected);
            cases++;
        }
    }
    enum { MAXW = 200, MAXH = 24, MAX_TW = (MAXW + 3) / 4, MAX_STRIDE = (MAXW + 63) / 64 + 1 };
    static uint8_t level[MAXH * MAXW], tiles[(MAXH / 4 + 2) * MAX_TW];
    static uint64_t bits[MAXH * MAX_STRIDE];
    for (int k = 0; k < 4000; k++) {
        const int lw = 24 + (next_byte() % (MAXW - 24));
        const int lh = 10 + (next_byte() % (MAXH - 10));
        const int tw = (lw + 3) / 4;
        const int bstride = (lw + 63) / 64 + 1;
        for (int y = 0; y < lh; y++)
            for (int x = 0; x < lw; x++)
                level[(size_t)y * lw + x] = next_byte();
        for (int i = 0; i < (lh / 4 + 1) * tw; i++)
            tiles[i] = (k % 5 == 0) ? 0 : next_byte();
        memset(bits, 0, (size_t)lh * bstride * sizeof *bits);
        for (int y = 0; y < lh; y++) {
            uint64_t *brow = bits + (size_t)y * bstride;
            for (int x = 0; x < lw; x++) {
                const int dark = level[(size_t)y * lw + x] < tiles[(size_t)(y / 4) * tw + x / 4];
                if (k % 3 == 0 ? 1 : (k % 3 == 1 ? dark : (next_byte() & 1)))
                    brow[x / 64] |= UINT64_C(1) << (x & 63);
            }
        }
        /* Occasionally punch a single uncapped dark pixel to test exact boundary masking. */
        if (k % 4 == 0) {
            const int py = 1 + next_byte() % (lh - 2), px = 1 + next_byte() % (lw - 2);
            tiles[(size_t)(py / 4) * tw + px / 4] = 200;
            level[(size_t)py * lw + px] = 10;
            bits[(size_t)py * bstride + px / 64] &= ~(UINT64_C(1) << (px & 63));
        }
        component c;
        memset(&c, 0, sizeof c);
        const int minx = 2 + (k % 64) % (lw - 5);
        const int spanx = next_byte() % (lw - 3 - minx + 1);
        const int miny = 2 + next_byte() % (lh - 5);
        const int spany = next_byte() % (lh - 3 - miny + 1);
        c.minx = minx, c.maxx = minx + spanx, c.miny = miny, c.maxy = miny + spany;
        contour_level cl = {level, tiles, bits, NULL, NULL, tw, bstride};
        int expected = 0;
        const int x0 = (c.minx - 1) & ~1, end = ((c.maxx + 1) & ~1) + 2;
        const int last = ((c.maxy + 1) & ~1) + 1;
        for (int y = (c.miny - 1) & ~1; y <= last && !expected; y++)
            for (int x = x0; x < end && !expected; x++)
                if (level[(size_t)y * lw + x] < tiles[(size_t)(y / 4) * tw + x / 4] &&
                    !((bits[(size_t)y * bstride + x / 64] >> (x & 63)) & 1))
                    expected = 1;
        assert(contour_may_change(&cl, &c, lw) == expected);
        cases++;
    }
    return cases;
}

/* Exhaustive 16-bit Q15 NEON/SSSE3 BGR & BGRA colour conversion check against the scalar Q15 formula,
 * including all 256^2 (g, r) pairs across edge/sweep b values, odd widths, and strided views. */
static unsigned long check_gray_colour(void) {
    static const uint8_t b_vals[] = {0, 1, 2, 3, 127, 128, 129, 253, 254, 255};
    const int w = 256 + 17; /* exercises multiple 16-pixel NEON chunks plus scalar tail */
    uint8_t src3[273 * 3 + 11], src4[273 * 4 + 13], dst[273 + 7];
    unsigned long pixels = 0;
    for (int bi = 0; bi < (int)(sizeof b_vals / sizeof b_vals[0]); bi++) {
        const uint8_t b0 = b_vals[bi];
        for (int r = 0; r < 256; r += 3) {
            for (int x = 0; x < w; x++) {
                const uint8_t b = x < 256 ? b0 : (uint8_t)((x * 37 + r) & 255);
                const uint8_t g = (uint8_t)(x & 255);
                const uint8_t rv = (uint8_t)((r + (x >= 256 ? x : 0)) & 255);
                src3[3 * x] = b, src3[3 * x + 1] = g, src3[3 * x + 2] = rv;
                src4[4 * x] = b, src4[4 * x + 1] = g, src4[4 * x + 2] = rv, src4[4 * x + 3] = (uint8_t)(b ^ rv);
            }
            for (int bpp = 3; bpp <= 4; bpp++) {
                const uint8_t *src = bpp == 3 ? src3 : src4;
                assert(napa_gray_from_pixels(NULL, src, w, 1, w * bpp, bpp, 1, dst, w) == 0);
                for (int x = 0; x < w; x++) {
                    const uint8_t *p = src + (size_t)x * bpp;
                    const uint8_t want = (uint8_t)((p[0] * NAPA_GRAY_B + p[1] * NAPA_GRAY_G + p[2] * NAPA_GRAY_R + 16384u) >> 15);
                    assert(dst[x] == want);
                }
                pixels += (unsigned long)w;
            }
        }
    }
    /* Also verify strided multi-row conversion with tight final pixel (validating vector_end = w - 1). */
    const int sw = 33, sh = 5, stride3 = sw * 3, stride4 = (sw - 1) * 4 + 3;
    uint8_t *buf3 = (uint8_t *)malloc((size_t)sh * stride3);
    uint8_t *buf4 = (uint8_t *)malloc((size_t)sh * stride4);
    uint8_t *out = (uint8_t *)malloc((size_t)sh * (sw + 3));
    assert(buf3 && buf4 && out);
    uint32_t rng = 123456789u;
    for (int i = 0; i < sh * stride3; i++) { rng = rng * 1664525u + 1013904223u; buf3[i] = (uint8_t)(rng >> 24); }
    for (int i = 0; i < sh * stride4; i++) { rng = rng * 1664525u + 1013904223u; buf4[i] = (uint8_t)(rng >> 24); }
    assert(napa_gray_from_pixels(NULL, buf3, sw, sh, stride3, 3, 1, out, sw + 3) == 0);
    for (int y = 0; y < sh; y++)
        for (int x = 0; x < sw; x++) {
            const uint8_t *p = buf3 + (size_t)y * stride3 + (size_t)x * 3;
            assert(out[(size_t)y * (sw + 3) + x] ==
                   (uint8_t)((p[0] * NAPA_GRAY_B + p[1] * NAPA_GRAY_G + p[2] * NAPA_GRAY_R + 16384u) >> 15));
            pixels++;
        }
    assert(napa_gray_from_pixels(NULL, buf4, sw, sh, stride4, 4, 1, out, sw + 3) == 0);
    for (int y = 0; y < sh; y++)
        for (int x = 0; x < sw; x++) {
            const uint8_t *p = buf4 + (size_t)y * stride4 + (size_t)x * 4;
            assert(out[(size_t)y * (sw + 3) + x] ==
                   (uint8_t)((p[0] * NAPA_GRAY_B + p[1] * NAPA_GRAY_G + p[2] * NAPA_GRAY_R + 16384u) >> 15));
            pixels++;
        }
    free(buf3), free(buf4), free(out);
    return pixels;
}

int main(void) {
    napa_detector *probe = napa_create();
    assert(probe);
    const int cpu_avx2 = probe->avx2, probe_ssse3 = probe->ssse3, cpu_bmi2 = (probe->popcnt & 2) != 0;
    napa_destroy(probe);
    check_tone_estimate_gamma();
    check_placed_reads();
    check_trial_scope();
    printf("%lu tone fits, blurs and sweeps match the one-fit definition\n", check_tone_fits());
    check_ring_error();
    for (int ssse3 = 0; ssse3 <= probe_ssse3; ssse3++)
        printf("%lu outline quads match the definition\n", check_rough_pick(ssse3));
    printf("%lu contour dark-row and change checks match the definition\n", check_contour_may_change());
    check_minimum_frame_floor();
    printf("%lu box widenings match the definition\n", check_box_add_run());
    printf("%lu groups of boxes screened as their sides say\n", check_box_screen());
    printf("%lu candidate extrema match the pair-run definition\n", check_finish_candidate_extrema());
    for (int avx2 = 0; avx2 <= cpu_avx2; avx2++) {
        state = 49281;
        printf("%lu row-pair runs match their pixels\n", check_pair_runs(avx2 && cpu_bmi2));
        state = 49281;
        check_streamed_band_joins(avx2);
        check_gather(probe_ssse3, avx2);
        unsigned long bits = check_dark_bits(avx2), tiles = check_tile_extrema(avx2);
        printf("%lu exact dark-bit cases, %lu exact tile-extrema rows passed\n", bits, tiles);
        unsigned long halves = check_half_extrema(avx2), levels = check_half_level(avx2);
        printf("%lu tile rows paired from exact half-tile extrema, %lu half-tile levels match the definition\n", halves, levels);
        printf("%lu hinted stride-2 gathers match the definition\n", check_hinted_gather(avx2));
        printf("%lu fused threshold levels match unfused runs, roots and next level\n", check_fused_threshold(avx2));
    }
    printf("%lu colour-to-gray pixels match exact Q15\n", check_gray_colour());
    if (cpu_avx2) printf("AVX2 kernels checked\n");
    return 0;
}
