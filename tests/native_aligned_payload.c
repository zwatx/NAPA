/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Check which payload reader the ordinary preliminary decode actually used.
 * An ambiguous integer grid must reach the mixed-pixel gate even when its
 * payload does not match a dictionary entry. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

static int reader(napa_detector *det, const image_view *im, int minimum) {
    napa_params params = {minimum, 3, 20, 22, 25, 2};
    vec2 quad[4] = {{7.5, 7.5}, {17.5, 7.5}, {17.5, 17.5}, {7.5, 17.5}};
    napa_detection out;
    edge_levels levels = {0};
    decode_sampled_quad(det, im, quad, &params, 1, &out, NULL, &levels, NULL, NULL, NULL, SAMPLE_NORMAL, SAMPLE_CALLER_LIMIT,
                        0, NULL);
    return levels.compact_grid;
}

int main(void) {
    uint8_t tile[26][26];
    memset(tile, 255, sizeof tile);
    for (int y = 8; y < 18; y++)
        for (int x = 8; x < 18; x++)
            tile[y][x] = x > 8 && x < 17 && y > 8 && y < 17 && ((x + y) % 2) ? 255 : 0;
    image_view im = {.p = &tile[0][0], .w = 26, .h = 26, .stride = 26};
    napa_detector *det = napa_create();
    assert(det != NULL);
    assert(reader(det, &im, 8) == 0);
    tile[12][12] = 1;
    assert(reader(det, &im, 8) == 0);
    tile[12][12] = 96;
    assert(reader(det, &im, 8) == COMPACT_GRID_SHARED);
    assert(reader(det, &im, 22) == 0);
    tile[12][12] = 254;
    assert(reader(det, &im, 8) == 0);
    napa_destroy(det);
    puts("aligned payload envelope passed");
    return 0;
}
