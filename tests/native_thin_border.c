/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* border_bias's thinnest border against shapes whose border thickness is known in closed form.
 * A side's length says nothing about it once the sides aren't square to each other. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

enum { W = 1000, H = 800 };
static uint8_t blank[H][W];

static double thinnest(napa_detector *det, const image_view *im, vec2 q[4]) {
    double delta = 0, disagreement = 0, thin_cell = 0, least_side = 0;
    wind_positive(q);
    /* A blank frame has no border to measure: only the geometry is under test. */
    assert(border_bias(&det->fam, im, q, 0, 255, &delta, &disagreement, &thin_cell, &least_side) == 0);
    return thin_cell;
}

/* An equidistant fisheye, 300 px focal length, centred at (500, 400): the point (x, y, 1) lands here. */
static vec2 fisheye(double x, double y) {
    const double r = hypot(x, y), scale = 300 * atan(r) / r;
    return (vec2){500 + scale * x, 400 + scale * y};
}

int main(void) {
    memset(blank, 255, sizeof blank);
    image_view im = {.p = &blank[0][0], .w = W, .h = H, .stride = W};
    napa_detector *det = napa_create();
    assert(det != NULL);
    const int cells = det->fam.width;
    /* 37 x 9 px: the long sides' borders are 9 / cells thick. */
    vec2 rectangle[4] = {{20, 20}, {57, 20}, {57, 29}, {20, 29}};
    assert(fabs(thinnest(det, &im, rectangle) - 9.0 / cells) < 1e-9);
    /* The same tag sheared by 15 px: its short sides are now 17.5 px long, and the long sides' borders no thicker. */
    vec2 sheared[4] = {{20, 20}, {57, 20}, {72, 29}, {35, 29}};
    assert(fabs(thinnest(det, &im, sheared) - 9.0 / cells) < 1e-9);
    /* A 16 px far side, a 32 px near side, 12 px apart: row v lies at y = 12 * v / (2 - v), so the far border
     * ends at 12 / (2 * cells - 1), under half of any side's length per cell. */
    vec2 receding[4] = {{28, 20}, {44, 20}, {52, 32}, {20, 32}};
    assert(fabs(thinnest(det, &im, receding) - 12.0 / (2 * cells - 1)) < 1e-9);
    /* A 4 px far side, an 8 px near side, 40 px apart: the slanted sides' borders are the thin ones, and thinnest at
     * their far ends. Row v is 4 + 4 * v / (2 - v) px wide, and the last measured cell's centre is at v = 1.5 / cells. */
    vec2 corridor[4] = {{48, 10}, {52, 10}, {54, 50}, {46, 50}};
    const double far_row = 4 + 4 * (1.5 / cells) / (2 - 1.5 / cells);
    assert(fabs(thinnest(det, &im, corridor) - far_row / cells * 40 / sqrt(40 * 40 + 2 * 2)) < 1e-9);
    /* The same corridor upside down, so its thinnest cells are the other end cells of their sides. */
    vec2 upside_down[4] = {{46, 10}, {54, 10}, {52, 50}, {48, 50}};
    assert(fabs(thinnest(det, &im, upside_down) - far_row / cells * 40 / sqrt(40 * 40 + 2 * 2)) < 1e-9);
    /* Through a fisheye the side facing the frame's centre is squeezed most at its middle, where it lies along the
     * radius: 1.54 px there against 1.82 px in its end cells. */
    const double intrinsics[5] = {300, 300, 500, 400, 0}, no_distortion[4] = {0, 0, 0, 0};
    assert(napa_set_lens(det, NAPA_LENS_FISHEYE, intrinsics, no_distortion, 4) == 0);
    im.lens = &det->lens;
    const double x0 = -1.5, x1 = 1.5, y0 = -3.0, y1 = -2.6;
    vec2 curved[4] = {fisheye(x0, y0), fisheye(x1, y0), fisheye(x1, y1), fisheye(x0, y1)};
    double middle = HUGE_VAL, ends = HUGE_VAL;
    for (int c = 1; c < cells - 1; c++) {
        const double x = x0 + (x1 - x0) * (c + 0.5) / cells;
        const double depth = fisheye(x, y0 + (y1 - y0) / cells).y - fisheye(x, y0).y; /* this side's chord is level */
        if (c == 1 || c == cells - 2) ends = fmin(ends, depth);
        else middle = fmin(middle, depth);
    }
    assert(middle < ends - 0.2);
    assert(fabs(thinnest(det, &im, curved) - middle) < 1e-6);
    napa_destroy(det);
    puts("thinnest border matches 6 closed-form shapes");
    return 0;
}
