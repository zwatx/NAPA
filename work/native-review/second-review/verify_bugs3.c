#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../src/napa_vision/_native/napa_core.c"

static void test_public_border_bias_ub(void) {
    printf("=== Repro A: public napa_border_bias_cells -> fit_sides_impl:3444 UBSan ===\n");
    napa_detector *det = napa_create();
    /* Create a 160x160 image where border_bias succeeds AND side is huge (~1e8),
     * by putting 3 corners on a normal tag edge and 1 corner far away? No:
     * border_bias samples along the quad edges using homography H!
     * With q = {(0,0), (1e8, 0), (1e8, 1e8), (0, 1e8)}, any point with u,v > 0 clamps to (w-1,h-1).
     * Instead, make q a huge trapezoid where side 0 is (20,20)->(140,20) (inside image!) and
     * side 2 is at y = 1e8! Let's check:
     * With q = {(20, 20), (140, 20), (1e8, 1e8), (-1e8, 1e8)}:
     * No, H maps v=0 to y=20, v=1/8 to y ~ huge!
     * Wait: to make read_border get black < white AND border_bias get at least 1 valid cell_d (finite!),
     * we only need ONE side's border_profile (depth -0.5..1.5) to have a falling and rising edge!
     * Because q is a projective quad, put a perspective quad where side 0 is 80px wide at y=40,
     * and corners 2,3 are at y=1e8, x=±1e8? Wait: with projective H, if g,hh are huge,
     * u=c/8, v=0..1.5/8 stays near y=40!
     * Let's compute! With q = {(40, 40), (120, 40), (1e8, 1e8), (-1e8, 1e8)}:
     * dx1 = 120 - 1e8, dx2 = -2e8, dy1 = 40 - 1e8, dy2 = 0 -> den = -dx2 * dy1 = -2e8 * 1e8.
     * Even simpler: make a huge vertical strip with a 1-cell border near the top of the image:
     * Wait: in border_bias, side=0 samples depth t = (-0.5..1.5)/8 along v, while u = (c+0.5)/8.
     * For an affine rectangle q = {(20, 20), (140, 20), (140, 1e8), (20, 1e8)}, side 1 and 3 are 1e8 long!
     * For side 1 (u = 1 - t/8, v = (c+0.5)/8): x = 20 + 120*(1 - t/8) = 140 - 15*t, which sweeps x from 147.5 to 117.5
     * (COMPLETELY INSIDE THE 160x160 IMAGE!) while y clamps to h-1 = 159!
     * So we just paint a vertical dark stripe at x=125..140 on the bottom row y=158..159! */
    int w = 160, h = 160;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 235, (size_t)w * h);
    /* Paint dark border at x in [20..35] and [125..140] across the whole height, and top row y in [20..35]! */
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if ((x >= 20 && x < 35) || (x >= 125 && x < 140)) img[y * w + x] = 20;
        }
    }
    double corners[8] = {20.0, 20.0, 140.0, 20.0, 140.0, 1e8, 20.0, 1e8};
    napa_params p = {22, 3, 20, 22, 25, 0};
    double bias = 0, edge = 0;
    int st = napa_border_bias_cells(det, img, w, h, w, &p, corners, &bias, &edge);
    printf("  napa_border_bias_cells status=%d bias=%g edge=%g\n", st, bias, edge);
    free(img);
    napa_destroy(det);
}

static void test_public_grow_quad_divzero(void) {
    printf("=== Repro B: public napa_detect on hollow right triangle -> grow_quad 0/0 ===\n");
    napa_detector *det = napa_create();
    int w = 200, h = 200;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 235, (size_t)w * h);
    /* Hollow right triangle with vertices (40,40), (120,40), (40,120), 4px thick border */
    for (int y = 40; y <= 120; y++) {
        for (int x = 40; x <= 120; x++) {
            if (x + y <= 160) {
                int on_edge = (x < 44) || (y < 44) || (x + y >= 154);
                if (on_edge) img[y * w + x] = 20;
            }
        }
    }
    napa_params p = {22, 3, 20, 22, 25, 0};
    napa_detection out[8];
    int n = napa_detect(det, img, w, h, w, &p, out, 8);
    printf("  napa_detect(hollow triangle) returned %d\n", n);
    free(img);
    napa_destroy(det);
}

static void test_shadow_soft_hamming_bug(void) {
    printf("=== Repro C: napa_detect_shadows on tag36h10 runs soft_hamming during shadow pass ===\n");
    napa_detector *det = napa_create_family("tag36h10");
    napa_family_layout L;
    napa_family_info("tag36h10", &L);
    uint64_t code = 0;
    napa_family_code("tag36h10", 0, &code);
    /* Verify directly: decode_quad_impl with recovery params (max_hamming=0) and exact=0
     * still returns hamming=1 on tag36h10! */
    int w = 200, h = 200, cell = 10;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 235, (size_t)w * h);
    /* Draw tag36h10 id 0 with 1 bit slightly corrupted */
    const int total = L.total_width, pad = (total - L.width) / 2;
    for (int cy = 0; cy < total; cy++)
        for (int cx = 0; cx < total; cx++) {
            int sx = cx - pad, sy = cy - pad;
            int white = sx < 0 || sy < 0 || sx >= L.width || sy >= L.width;
            if (!white) {
                int border = sx == 0 || sy == 0 || sx == L.width - 1 || sy == L.width - 1;
                white = 0;
                if (!border)
                    for (int k = 0; k < L.nbits; k++)
                        if (L.x[k] == sx && L.y[k] == sy) white = (int)((code >> (L.nbits - 1 - k)) & 1);
            }
            for (int py = 0; py < cell; py++)
                for (int px = 0; px < cell; px++)
                    img[(size_t)(40 + cy * cell + py) * w + (40 + cx * cell + px)] = white ? 235 : 20;
        }
    int bx = L.x[0] + pad, by = L.y[0] + pad;
    int orig_white = (int)((code >> (L.nbits - 1)) & 1);
    uint8_t slightly_wrong = orig_white ? 120 : 135;
    for (int py = 0; py < cell; py++)
        for (int px = 0; px < cell; px++)
            img[(size_t)(40 + by * cell + py) * w + (40 + bx * cell + px)] = slightly_wrong;

    napa_params recovery = {22, 0, 20, 22, 0, 0};
    image_view view = {img, w, h, w, 0, NULL};
    vec2 q[4] = {{50, 50}, {130, 50}, {130, 130}, {50, 130}};
    napa_detection d;
    int ok = decode_quad_impl(det, &view, q, &recovery, 0, &d, NULL, NULL, 0, NULL);
    printf("  tag36h10 decode_quad_impl(max_hamming=0, exact=0): ok=%d id=%d hamming=%d\n", ok, ok ? d.id : -1, ok ? d.hamming : -1);
    free(img);
    napa_destroy(det);
}

int main(void) {
    test_public_border_bias_ub();
    test_public_grow_quad_divzero();
    test_shadow_soft_hamming_bug();
    return 0;
}
