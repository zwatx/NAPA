/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* The fine search packs windows of the frame into an atlas and thresholds that as one stride-1 level. Checked here
 * against the definition: connected groups of marked tiles become windows that never touch in the atlas, every marked
 * tile lands in exactly one, tiles inside a tag already read are dropped, and every marked tile's dark samples are
 * exactly those the whole frame gives under the same thresholds, frame edges included. The lifted round must darken
 * exactly the pixels below 11/16 of the way from the darkest to the brightest pixel of each tile's 3x3 where that
 * range is wide enough to threshold at all. Includes the core for its private layout and labelling. Run through test_native_speed_kernels.py. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include "native_row_pairs.h"
#include <assert.h>
#include <stdio.h>

static uint32_t next_value(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state >> 8;
}

/* Soft blobs and stripes on a gradient, with a little noise: tiles with and without contrast, runs of every length. */
static void scene(uint8_t *image, int w, int h, uint32_t seed) {
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) image[y * w + x] = (uint8_t)(150 + 60 * x / w - 40 * y / h);
    for (int k = 0; k < w * h / 900 + 4; k++) {
        const int cx = (int)(next_value(&seed) % (uint32_t)w), cy = (int)(next_value(&seed) % (uint32_t)h);
        const int rx = 1 + (int)(next_value(&seed) % 14), ry = 1 + (int)(next_value(&seed) % 14);
        const int dark = 10 + (int)(next_value(&seed) % 90);
        for (int y = cy - ry; y <= cy + ry; y++) for (int x = cx - rx; x <= cx + rx; x++)
            if (x >= 0 && y >= 0 && x < w && y < h && ((x ^ y) & 3 || k & 1)) image[y * w + x] = (uint8_t)dark;
    }
    for (int i = 0; i < w * h; i++) {
        const int v = image[i] + (int)(next_value(&seed) % 7) - 3;
        image[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
}

static void uniform_level(napa_detector *det, int contrast) {
    det->floors[0] = (uint8_t)contrast;
    det->floor_cols = det->floor_rows = det->floor_uniform = 1;
    det->level_contrast_min = (uint8_t)(contrast * NAPA_FINEST_CONTRAST_NUM / NAPA_FINEST_CONTRAST_DEN);
    det->rescue_floor = 0, det->rescue_delta = 4, det->level_half = 0, det->contour_width = 0;
    det->level_extrema_in = NULL, det->level_extrema_out = NULL, det->boxed_source = NULL;
}

/* The dark samples of a level just thresholded, from its bit rows (cleared beforehand, so unthresholded rows read 0). */
static void dark_mask(const napa_detector *det, int w, int h, uint8_t *mask) {
    const int stride = bit_row_words(w);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++)
        mask[y * w + x] = (uint8_t)(det->level_bits[(size_t)y * stride + x / 64] >> (x & 63) & 1);
}

static int check_case(int w, int h, int stride, uint32_t seed, int reads, long *tiles_checked, long *windows) {
    const int tw = (w + TILE - 1) / TILE, th = (h + TILE - 1) / TILE;
    uint8_t *image = (uint8_t *)malloc((size_t)stride * h), *whole = (uint8_t *)malloc((size_t)w * h);
    uint8_t *packed = (uint8_t *)malloc((size_t)w * h);
    assert(image && whole && packed);
    memset(image, 0x5a, (size_t)stride * h);
    scene(packed, w, h, seed);
    for (int y = 0; y < h; y++) memcpy(image + (size_t)y * stride, packed + (size_t)y * w, (size_t)w);

    napa_detector *det = napa_create();
    assert(det != NULL);
    const napa_params params = {22, 2, 20, 22, 25, 0};
    const size_t pixels = (size_t)w * h;
    /* The whole frame at stride 1 under the atlas's thresholds. */
    assert(ensure_buffers(det, pixels, (size_t)tw * th, (size_t)w, pixels / 2 + (size_t)h + 1) == 0);
    det->floors = (uint8_t *)malloc(1), det->floor_alloc = 1;
    assert(det->floors != NULL);
    uniform_level(det, params.min_contrast);
    for (int y = 0; y < h; y++) memcpy(det->level + (size_t)y * w, image + (size_t)y * stride, (size_t)w);
    memset(det->level_bits, 0, det->level_bits_capacity * sizeof(uint64_t));
    assert(threshold_rows(det, w, h, 1, 0, 0) >= 0);
    dark_mask(det, w, h, whole);

    /* Marks: random stride-2 blobs, some of them at the frame's edges; every sixth case has too many to look at. */
    assert(fine_begin(det, w, h) == 0);
    const int most = w / 16 < 24 ? w / 16 : 24;
    const int notes = (1 + (int)(next_value(&seed) % (uint32_t)(tw * th / 400 + 2))) * (seed % 6 ? 1 : 12);
    for (int k = 0; k < notes; k++) {
        int bw = 1 + (int)(next_value(&seed) % (uint32_t)most), bh = 1 + (int)(next_value(&seed) % (uint32_t)most);
        int x0 = (int)(next_value(&seed) % (uint32_t)(w / 2)), y0 = (int)(next_value(&seed) % (uint32_t)(h / 2));
        if (k % 5 == 0) x0 = k % 10 ? 0 : (w - 1) / 2;
        if (k % 7 == 0) y0 = k % 14 ? 0 : (h - 1) / 2;
        const int x1 = x0 + bw - 1 < (w - 1) / 2 ? x0 + bw - 1 : (w - 1) / 2;
        const int y1 = y0 + bh - 1 < (h - 1) / 2 ? y0 + bh - 1 : (h - 1) / 2;
        fine_note(det, w, h, x0, x1, y0, y1);
    }
    uint8_t *marked = (uint8_t *)malloc((size_t)tw * th);
    assert(marked != NULL);
    memcpy(marked, det->fine.tiles, (size_t)tw * th);
    /* Tags already read: quads at random places, one of them partly outside the frame. */
    napa_detection read[3];
    for (int k = 0; k < reads; k++) {
        const double cx = k == 2 ? 2.0 : (double)(next_value(&seed) % (uint32_t)w);
        const double cy = (double)(next_value(&seed) % (uint32_t)h), r = 6.0 + next_value(&seed) % 30;
        const double c[8] = {cx - r, cy - 0.4 * r, cx + 0.3 * r, cy - r, cx + r, cy + 0.5 * r, cx - 0.2 * r, cy + r};
        memcpy(read[k].corners, c, sizeof c);
        /* The definition: a tile is dropped when its centre is strictly inside the quad. */
        for (int ty = 0; ty < th; ty++) for (int tx = 0; tx < tw; tx++) {
            const double px = tx * TILE + 1.5, py = ty * TILE + 1.5;
            int inside = 1;
            for (int j = 0; j < 4; j++) {
                const double ax = c[2 * j], ay = c[2 * j + 1], bx = c[2 * ((j + 1) & 3)], by = c[2 * ((j + 1) & 3) + 1];
                const double side = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                /* Tiles within a hair of an edge may go either way: leave them out of the comparison. */
                if (side > -1e-6 && side < 1e-6) inside = -1;
                else if (inside > 0 && side < 0) inside = 0;
                if (inside < 0) break;
            }
            if (inside > 0) marked[ty * tw + tx] = 0;
            else if (inside < 0) marked[ty * tw + tx] = 2;
        }
    }
    assert(fine_layout(det, read, reads) == 0);
    const fine_search *f = &det->fine;
    long want = 0;
    for (int i = 0; i < tw * th; i++) {
        if (marked[i] == 2) marked[i] = det->fine.tiles[i] ? 1 : 0;
        else assert((marked[i] != 0) == (det->fine.tiles[i] != 0));
        want += marked[i] != 0;
    }
    if (!f->slot_n) {
        /* Nothing left to look at, or over the budget: marked tiles with a one-tile apron cover at least
         * (sqrt(n) + 2)^2 tiles however they group. */
        const double side = sqrt((double)want) + 2.0;
        assert(!want || side * side * NAPA_FINE_BUDGET > (double)tw * th / 2);
        free(image), free(whole), free(packed), free(marked);
        napa_destroy(det);
        return want ? 2 : 0;
    }
    /* Every marked tile is in exactly one window, with all eight neighbours inside that window's rectangle. */
    int *seen = (int *)calloc((size_t)tw * th, sizeof(int));
    assert(seen != NULL);
    long got = 0;
    for (int ay = 0; ay < f->ah; ay++) for (int ax = 0; ax < f->aw; ax++) {
        if (!f->mask[(size_t)ay * f->aw + ax]) continue;
        const int k = f->owner[(size_t)ay * f->aw + ax];
        const fine_slot *s = &f->placed[k];
        assert((size_t)k < f->slot_n && ax > s->ax && ay > s->ay);
        assert(ax < s->ax + s->tx1 - s->tx0 + 2 && ay < s->ay + s->ty1 - s->ty0 + 2);
        int dx, dy;
        fine_shift(f, ax * TILE, ay * TILE, &dx, &dy);
        const int tx = ax + dx / TILE, ty = ay + dy / TILE;
        assert(tx >= s->tx0 && tx <= s->tx1 && ty >= s->ty0 && ty <= s->ty1 && marked[ty * tw + tx]);
        assert(seen[ty * tw + tx] == 0);
        seen[ty * tw + tx] = k + 1, got++;
        for (int j = 0; j < 9; j++) assert(f->owner[(size_t)(ay + j / 3 - 1) * f->aw + ax + j % 3 - 1] == k);
    }
    assert(got == want);
    /* Windows are the connected groups: marked tiles that touch share one, and no two windows' rectangles overlap. */
    for (int ty = 0; ty < th; ty++) for (int tx = 0; tx < tw; tx++) {
        if (!marked[ty * tw + tx]) continue;
        for (int j = 0; j < 9; j++) {
            const int nx = tx + j % 3 - 1, ny = ty + j / 3 - 1;
            if (nx >= 0 && ny >= 0 && nx < tw && ny < th && marked[ny * tw + nx]) assert(seen[ny * tw + nx] == seen[ty * tw + tx]);
        }
    }
    for (size_t a = 0; a < f->slot_n; a++) for (size_t b = a + 1; b < f->slot_n; b++) {
        const fine_slot *p = &f->placed[a], *q = &f->placed[b];
        const int pw = p->tx1 - p->tx0 + 3, ph = p->ty1 - p->ty0 + 3, qw = q->tx1 - q->tx0 + 3, qh = q->ty1 - q->ty0 + 3;
        assert(p->ax + pw <= q->ax || q->ax + qw <= p->ax || p->ay + ph <= q->ay || q->ay + qh <= p->ay);
        assert(p->ax + pw <= f->aw && p->ay + ph <= f->ah && q->ax + qw <= f->aw && q->ay + qh <= f->ah);
    }
    /* The atlas level: its pixels are the frame's, and its dark samples the whole frame's inside marked tiles. */
    const int lw = f->aw * TILE, lh = f->ah * TILE;
    const image_view view = {image, w, h, stride, 0, NULL};
    const pass_config config = {.view = view, .params = &params, .pimg = image, .pw = w, .ph = h, .pstride = stride, .base = 1};
    candidate_level level = {0};
    level.s = 1, level.lw = lw, level.lh = lh;
    const size_t atlas = (size_t)lw * lh;
    assert(ensure_buffers(det, atlas, (size_t)f->aw * f->ah, (size_t)lw, atlas / 2 + (size_t)lh + 1) == 0);
    memset(det->level_bits, 0, det->level_bits_capacity * sizeof(uint64_t));
    assert(fine_level(det, &config, &level) == 0);
    uint8_t *mask = (uint8_t *)malloc(atlas);
    assert(mask != NULL);
    dark_mask(det, lw, lh, mask);
    for (int ay = 0; ay < f->ah; ay++) for (int ax = 0; ax < f->aw; ax++) {
        const int keep = f->mask[(size_t)ay * f->aw + ax] != 0;
        int dx = 0, dy = 0;
        if (keep) fine_shift(f, ax * TILE, ay * TILE, &dx, &dy);
        for (int y = ay * TILE; y < (ay + 1) * TILE; y++) for (int x = ax * TILE; x < (ax + 1) * TILE; x++) {
            if (!keep) {
                assert(!mask[(size_t)y * lw + x]);
                continue;
            }
            const int fx = x + dx < w ? x + dx : w - 1, fy = y + dy < h ? y + dy : h - 1;
            assert(det->level[(size_t)y * lw + x] == image[(size_t)fy * stride + fx]);
            assert(mask[(size_t)y * lw + x] == whole[(size_t)fy * w + fx]);
        }
        *tiles_checked += keep;
    }
    napa_run *rows = (napa_run *)malloc((atlas + 1) * sizeof(napa_run));
    int32_t *roots = (int32_t *)malloc((atlas + 1) * sizeof(int32_t));
    assert(rows && roots && expand_row_pairs(det, mask, lw, lh, level.nruns, rows, roots, "atlas") >= 0);
    memset(det->level_bits, 0, det->level_bits_capacity * sizeof(uint64_t));
    det->fine.pass = 2;
    candidate_level lifted = level;
    assert(fine_level(det, &config, &lifted) == 0);
    det->fine.pass = 0;
    uint8_t *higher = (uint8_t *)malloc(atlas);
    assert(higher != NULL);
    dark_mask(det, lw, lh, higher);
    for (int ay = 0; ay < f->ah; ay++) for (int ax = 0; ax < f->aw; ax++) {
        int lo = 255, hi = 0;
        for (int y = (ay ? ay - 1 : 0) * TILE; y < (ay + 2 < f->ah ? ay + 2 : f->ah) * TILE; y++)
            for (int x = (ax ? ax - 1 : 0) * TILE; x < (ax + 2 < f->aw ? ax + 2 : f->aw) * TILE; x++) {
                const int v = det->level[(size_t)y * lw + x];
                lo = v < lo ? v : lo, hi = v > hi ? v : hi;
            }
        const int on = f->mask[(size_t)ay * f->aw + ax] && hi - lo >= det->level_contrast_min;
        const int t = on ? lo + ((hi - lo) * 11 + 8) / 16 : 0;
        for (int y = ay * TILE; y < (ay + 1) * TILE; y++) for (int x = ax * TILE; x < (ax + 1) * TILE; x++)
            assert(higher[(size_t)y * lw + x] == (det->level[(size_t)y * lw + x] < t));
    }
    free(higher);
    *windows += (long)f->slot_n;
    free(rows), free(roots), free(mask), free(seen), free(image), free(whole), free(packed), free(marked);
    napa_destroy(det);
    return 1;
}

int main(void) {
    static const int sizes[][2] = {{64, 48}, {97, 61}, {160, 120}, {213, 150}, {320, 240}, {641, 479}};
    long tiles = 0, windows = 0;
    int laid = 0, over = 0, cases = 0;
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++)
        for (uint32_t seed = 1; seed <= 40; seed++) {
            const int w = sizes[s][0], h = sizes[s][1];
            const int result = check_case(w, h, seed % 3 ? w : w + 13, seed * 2654435761u + (uint32_t)s, (int)(seed % 4), &tiles, &windows);
            laid += result == 1, over += result == 2, cases++;
        }
    assert(laid >= 120 && over >= 20 && tiles > 20000);
    printf("%d fine-search atlases: %d laid out (%ld windows, %ld tiles match the whole frame), %d over budget\n",
           cases, laid, windows, tiles, over);
    return 0;
}
