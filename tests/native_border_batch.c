/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Independent scalar oracle for paired samples and their unclamped coordinates. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <float.h>
#include <stdio.h>

static uint32_t seed = 83;
static uint32_t rnd(void) { return seed = seed * 1664525u + 1013904223u; }
static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, sizeof b); return b; }
static void same(double a, double b) {
    if (isnan(a)) assert(isnan(b));
    else if (isinf(a)) assert(isinf(b) && !!signbit(a) == !!signbit(b));
    else assert(bits(a) == bits(b)); /* includes the sign of zero */
}
/* Keep this scalar operation order independent of the implementation under test. */
static vec2 project_reference(const double H[9], double u, double v) {
    double iz = 1.0 / (H[6] * u + H[7] * v + H[8]);
    vec2 p = {(H[0] * u + H[1] * v + H[2]) * iz, (H[3] * u + H[4] * v + H[5]) * iz};
    return p;
}
static double sample_reference(const image_view *im, double x, double y) {
    if (!(x >= 0)) x = 0;
    if (!(y >= 0)) y = 0;
    if (!(x <= im->w - 1.001)) x = im->w - 1.001;
    if (!(y <= im->h - 1.001)) y = im->h - 1.001;
    int ix = (int)x, iy = (int)y;
    double fx = x - ix, fy = y - iy;
    const uint8_t *p = im->p + (size_t)iy * im->stride + ix;
    double a = p[0] + (p[1] - p[0]) * fx;
    double b = p[im->stride] + (p[im->stride + 1] - p[im->stride]) * fx;
    double value = a + (b - a) * fy;
    return im->invert ? 255.0 - value : value;
}
static void canaries(const void *base, size_t item, int n) {
    const uint8_t *p = base;
    for (size_t i = 0; i < item; i++) assert(p[i] == 0xa5);
    for (size_t i = (size_t)(n + 1) * item; i < 70 * item; i++) assert(p[i] == 0xa5);
}
static void unit(double cells, int side, int c, double t, double *u, double *v) {
    double a = c + 0.5, t_ = t / cells, a_ = a / cells;
    *u = side == 0 ? a_ : side == 1 ? 1 - t_ : side == 2 ? a_ : t_;
    *v = side == 0 ? t_ : side == 1 ? a_ : side == 2 ? 1 - t_ : a_;
}
static void invalid_border_measurements(void) {
    napa_detector *det = napa_create();
    assert(det != NULL);
    const napa_params params = {22, 3, 20, 22, 25, 0};
    double q[8] = {0, 0, 1, 0, 1, 1, 0, 1}, bias = 17, edge = 19;
    uint8_t one_pixel = 255;
    const int sizes[][3] = {{1,1,1}, {1,16,1}, {16,1,16}, {0,16,16}, {-1,16,16},
                            {16,0,16}, {16,-1,16}, {16,16,15}, {16,16,-1}, {30001,16,30001}, {16,30001,16}};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        assert(napa_border_bias_cells(det, &one_pixel, sizes[i][0], sizes[i][1], sizes[i][2],
                                      &params, q, &bias, &edge) == -1);
        assert(bias == 17 && edge == 19);
    }
    uint8_t blank[16 * 16];
    memset(blank, 255, sizeof blank);
    for (int k = 0; k < 8; k++) {
        double saved = q[k];
        q[k] = k & 1 ? INFINITY : NAN;
        assert(napa_border_bias_cells(det, blank, 16, 16, 16, &params, q, &bias, &edge) == -1);
        q[k] = saved;
    }
    const napa_params invalid[] = {{7,3,20,22,25,0}, {30001,3,20,22,25,0}, {22,-1,20,22,25,0},
        {22,4,20,22,25,0}, {22,3,0,22,25,0}, {22,3,256,22,25,0}, {22,3,20,-1,25,0},
        {22,3,20,29,25,0}, {22,3,20,22,-1,0}, {22,3,20,22,101,0}, {22,3,20,22,25,-1}, {22,3,20,22,25,3}};
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; i++)
        assert(napa_border_bias_cells(det, blank, 16, 16, 16, &invalid[i], q, &bias, &edge) == -1);
    assert(napa_border_bias_cells(NULL, blank, 16, 16, 16, &params, q, &bias, &edge) == -1);
    assert(napa_border_bias_cells(det, NULL, 16, 16, 16, &params, q, &bias, &edge) == -1);
    assert(napa_border_bias_cells(det, blank, 16, 16, 16, NULL, q, &bias, &edge) == -1);
    assert(napa_border_bias_cells(det, blank, 16, 16, 16, &params, NULL, &bias, &edge) == -1);
    assert(napa_border_bias_cells(det, blank, 16, 16, 16, &params, q, NULL, &edge) == -1);
    assert(napa_border_bias_cells(det, blank, 16, 16, 16, &params, q, &bias, NULL) == 1);
    assert(bias == 17 && edge == 19);
    napa_destroy(det);
}

/* border_bias reads a cell's profile only when its payload probe is at least midway between black and white. A
 * tag whose payload sits one level below, at and one level above the midpoint pins that cutoff from the caller. */
static int probe_cutoff(void) {
    enum { S = 160, CELL = 10, LO = 40 };
    family_layout layout;
    int8_t perm[64];
    assert(init_layout(&layout, &napa_families[0], perm) == 0 && layout.is_tag36h11);
    const int hi = LO + layout.width * CELL;
    static uint8_t pixels[S * S];
    const image_view im = {pixels, S, S, S, 0, NULL, 0, 0, 0};
    vec2 q[4] = {{LO - 0.5, LO - 0.5}, {hi - 0.5, LO - 0.5}, {hi - 0.5, hi - 0.5}, {LO - 0.5, hi - 0.5}};
    wind_positive(q);
    const double black = 0, white = 254, mid = 0.5 * (black + white); /* 254 puts the midpoint on a whole level */
    int kept[3];
    double delta[3];
    for (int k = 0; k < 3; k++) {
        const uint8_t payload = (uint8_t)(mid - 1 + k);
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            const int in_tag = x >= LO && x < hi && y >= LO && y < hi;
            const int in_payload = x >= LO + CELL && x < hi - CELL && y >= LO + CELL && y < hi - CELL;
            pixels[y * S + x] = in_payload ? payload : in_tag ? 0 : 255;
        }
        double disagreement = 0, thin_cell;
        delta[k] = NAN;
        kept[k] = border_bias(&layout, &im, q, black, white, &delta[k], &disagreement, &thin_cell);
    }
    assert(kept[0] == 0 && isnan(delta[0]));
    assert(kept[1] == 4 * (layout.width - 2) && kept[2] == kept[1]);
    /* The border is drawn exactly on the outline, so the kept cells measure no bias. */
    assert(fabs(delta[1]) < 1e-9 && fabs(delta[2]) < 1e-9);
    return kept[1];
}

static void singular_payload_bias_returns_zero(void) {
    uint8_t img[100 * 100];
    for (int y = 0; y < 100; y++)
        for (int x = 0; x < 100; x++)
            img[y * 100 + x] = (uint8_t)(((x < 50) == (y < 50)) ? 20 : 230);
    const image_view im = {img, 100, 100, 100, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const vec2 q[4] = {{10, 10}, {90, 10}, {90, 90}, {10, 90}};
    napa_detector *det = napa_create_family("tag36h11");
    assert(det != NULL);
    double delta = 42.0;
    const int n = payload_bias(&det->fam, &im, q, 20.0, 230.0, &delta);
    assert(n == 0 && delta == 42.0);
    napa_destroy(det);
}

/* Synthetic checkerboard payloads with known cell-boundary shifts across even and odd scan lengths (6..9 cells). */
static void payload_bias_crossings(void) {
    static const char *const families[] = {"tag16h5", "tag25h9", "tag36h11", "tagStandard41h12"};
    enum { S = 200, CELL = 16, LO = 24 };
    static uint8_t img[S * S];
    for (size_t f = 0; f < sizeof families / sizeof families[0]; f++) {
        napa_detector *det = napa_create_family(families[f]);
        assert(det != NULL);
        const int cells = det->fam.cells;
        const int hi = LO + cells * CELL;
        for (int shift = -1; shift <= 1; shift++) {
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++) {
                    const int cx = (x - LO) / CELL, cy = (y - LO) / CELL;
                    const int in_tag = x >= LO && x < hi && y >= LO && y < hi;
                    const int in_pay = cx >= 1 && cx < cells - 1 && cy >= 1 && cy < cells - 1;
                    if (!in_tag) { img[y * S + x] = 240; continue; }
                    if (!in_pay) { img[y * S + x] = 15; continue; }
                    const int lx = (x - LO) - cx * CELL, ly = (y - LO) - cy * CELL;
                    const int white = ((cx + cy) & 1) != 0;
                    /* Dilate/erode white cells by shift pixels along both axes to create a measurable bias. */
                    int w = white;
                    if (shift > 0 && !white && (lx < shift || lx >= CELL - shift || ly < shift || ly >= CELL - shift))
                        w = 1;
                    else if (shift < 0 && white && (lx < -shift || lx >= CELL + shift || ly < -shift || ly >= CELL + shift))
                        w = 0;
                    img[y * S + x] = (uint8_t)(w ? 240 : 15);
                }
            const image_view im = {img, S, S, S, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
            vec2 q[4] = {{LO - 0.5, LO - 0.5}, {hi - 0.5, LO - 0.5}, {hi - 0.5, hi - 0.5}, {LO - 0.5, hi - 0.5}};
            wind_positive(q);
            double delta = NAN;
            const int n = payload_bias(&det->fam, &im, q, 15.0, 240.0, &delta);
            assert(n > 0 && fabs(delta - (double)shift) < 1e-9);
        }
        napa_destroy(det);
    }
}

int main(void) {
    invalid_border_measurements();
    singular_payload_bias_returns_zero();
    payload_bias_crossings();
    const int cutoff_cells = probe_cutoff();
    const int lengths[] = {0,1,2,3,7,16,31,32,33,68};
    const double special[] = {0.0,-0.0,-1000,1000,DBL_MIN,-DBL_MIN,DBL_MAX,-DBL_MAX,
                              INFINITY,-INFINITY,NAN,0x1p-1074,15.999,11.999};
    int cases = 0, points = 0, profiles = 0, profile_points = 0;
    napa_detector *probe = napa_create();
    assert(probe != NULL);
    const int has_avx2 = probe->avx2;
    napa_destroy(probe);
    for (int padded = 0; padded < 2; padded++) for (int invert = 0; invert < 2; invert++) {
        uint8_t pixels[24 * 13], saved_pixels[24 * 13];
        for (size_t i = 0; i < sizeof pixels; i++) pixels[i] = (uint8_t)(rnd() >> 24);
        memcpy(saved_pixels,pixels,sizeof pixels);
        image_view im = {pixels,17,13,padded ? 24 : 17,invert,NULL,0,0,0};
        for (int t = 0; t < 64; t++) for (unsigned k = 0; k < sizeof lengths / sizeof lengths[0]; k++) {
            int n = lengths[k];
            double H[9] = {1,0,0,0,1,0,0,0,1}, saved_H[9];
            if (t == 1) for (int j = 0; j < 6; j++) H[j] = -0.0;
            if (t == 2) H[8] = 0;
            if (t == 3) H[0] = DBL_MAX, H[4] = -DBL_MAX, H[8] = DBL_MIN;
            if (t == 4) H[2] = NAN, H[5] = INFINITY;
            if (t == 5) H[6] = INFINITY, H[7] = -INFINITY;
            if (t >= 6) for (int j = 0; j < 9; j++) H[j] = ((int32_t)rnd()) / 1048576.0;
            memcpy(saved_H,H,sizeof H);
            double ub[70], vb[70], out[70], wrapped[70], saved_u[70], saved_v[70];
            vec2 raw[70];
            for (int avx2 = 0; avx2 <= has_avx2; avx2++) {
                im.avx2 = avx2;
                memset(ub,0xa5,sizeof ub); memset(vb,0xa5,sizeof vb);
                memset(out,0xa5,sizeof out); memset(wrapped,0xa5,sizeof wrapped); memset(raw,0xa5,sizeof raw);
                for (int j = 0; j < n; j++) {
                    ub[j+1] = j < 14 ? special[j] : ((int32_t)rnd()) / 1048576.0;
                    vb[j+1] = j < 14 ? special[(j+7)%14] : ((int32_t)rnd()) / 1048576.0;
                }
                /* Both coordinates +0 ensure the all-negative-zero homography returns raw -0. */
                if (n && t == 1) ub[1] = vb[1] = 0.0;
                memcpy(saved_u,ub,sizeof ub); memcpy(saved_v,vb,sizeof vb);
                sample_points_impl(&im,H,ub+1,vb+1,n,out+1,raw+1);
                sample_points(&im,H,ub+1,vb+1,n,wrapped+1);
                for (int j = 1; j <= n; j++) {
                    vec2 p = project_reference(H,ub[j],vb[j]);
                    double value = sample_reference(&im,p.x,p.y);
                    same(raw[j].x,p.x); same(raw[j].y,p.y);
                    same(out[j],value); same(wrapped[j],value);
                    if (avx2 == 0) points++;
                }
                assert(!memcmp(ub,saved_u,sizeof ub) && !memcmp(vb,saved_v,sizeof vb));
                assert(!memcmp(H,saved_H,sizeof H) && !memcmp(pixels,saved_pixels,sizeof pixels));
                canaries(out,sizeof *out,n); canaries(wrapped,sizeof *wrapped,n); canaries(raw,sizeof *raw,n);
            }
            cases++;
        }
    }
    uint8_t pixels[71 * 48];
    for (size_t i = 0; i < sizeof pixels; i++) pixels[i] = (uint8_t)(rnd() >> 24);
    image_view im = {pixels,64,48,71,0,NULL,0,0,0};
    quad_map M = {0};
    const double H[9] = {40,7,10,-3,30,8,0.2,-0.1,1};
    memcpy(M.H,H,sizeof H);
    assert(BORDER_PROFILE_SAMPLES == 33);
    for (int f = 0; f < NAPA_FAMILY_COUNT; f++) {
        family_layout layout;
        int8_t perm[64];
        assert(init_layout(&layout, &napa_families[f], perm) == 0);
        for (int side = 0; side < 4; side++) for (int c = 1; c < layout.width - 1; c++) {
            double prof[33], cells = napa_families[f].width;
            vec2 pts[33];
            const vec2 pc = border_probe_point(&M,&layout,side,c);
            for (int avx2 = 0; avx2 <= has_avx2; avx2++) {
                im.avx2 = avx2;
                border_profile(&im,&M,&layout,side,c,pc,sample_bilinear(&im,pc.x,pc.y),prof,pts);
                for (int j = 0; j < 33; j++) {
                    double u,v;
                    unit(cells,side,c,-0.5+j/16.0,&u,&v);
                    vec2 p = project_reference(H,u,v);
                    same(pts[j].x,p.x); same(pts[j].y,p.y);
                    same(prof[j],sample_reference(&im,p.x,p.y));
                    if (avx2 == 0) profile_points++;
                }
            }
            profiles++;
        }
    }
    printf("%d sampler cases, %d scalar-oracle points, %d family profiles, %d profile points passed\n",
           cases,points,profiles,profile_points);
    printf("%d border cells kept at the payload midpoint cutoff\n", cutoff_cells);
    return 0;
}
