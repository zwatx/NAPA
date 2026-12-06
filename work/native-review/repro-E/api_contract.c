/* Part E review repro: public API contract checks. Build with ASan/UBSan against napa_core.c. */
#include "napa_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void draw_tag(uint8_t *img, int w, int h, int stride, const napa_family_layout *L, uint64_t code, int x0, int y0,
                     int cell, uint8_t dark, uint8_t light) {
    const int total = L->total_width, pad = (total - L->width) / 2;
    for (int cy = 0; cy < total; cy++)
        for (int cx = 0; cx < total; cx++) {
            int sx = cx - pad, sy = cy - pad;
            int white = sx < 0 || sy < 0 || sx >= L->width || sy >= L->width;
            if (!white) {
                int border = sx == 0 || sy == 0 || sx == L->width - 1 || sy == L->width - 1;
                if (!border)
                    for (int k = 0; k < L->nbits; k++)
                        if (L->x[k] == sx && L->y[k] == sy) white = (int)((code >> (L->nbits - 1 - k)) & 1);
            }
            for (int py = 0; py < cell; py++)
                for (int px = 0; px < cell; px++) {
                    int y = y0 + cy * cell + py, x = x0 + cx * cell + px;
                    if (x >= 0 && y >= 0 && x < w && y < h) img[(size_t)y * stride + x] = white ? light : dark;
                }
        }
}

static napa_params P = {16, 2, 20, 22, 25, 0};

static void print(const char *label, int n, const napa_detection *o) {
    printf("%s n=%d:", label, n);
    for (int i = 0; i < n && i < 16; i++) printf(" [id %d h%d m%.0f @%.0f,%.0f]", o[i].id, o[i].hamming, o[i].decision_margin, o[i].corners[0], o[i].corners[1]);
    printf("\n");
}

int main(void) {
    napa_family_layout L;
    napa_family_info("tag36h11", &L);
    const int W = 400, H = 300;
    uint8_t *img = malloc((size_t)W * H);
    memset(img, 200, (size_t)W * H);
    int ids[4] = {5, 17, 300, 586};
    for (int t = 0; t < 4; t++) {
        uint64_t code;
        napa_family_code("tag36h11", ids[t], &code);
        draw_tag(img, W, H, W, &L, code, 20 + 95 * t, 40 + 50 * t, 8, 20, 235);
    }
    napa_detector *det = napa_create();
    napa_detection out[16];

    /* 1. invalid dimensions */
    printf("w=0: %d\n", napa_detect(det, img, 0, H, W, &P, out, 16));
    printf("h=0: %d\n", napa_detect(det, img, W, 0, W, &P, out, 16));
    printf("w=-5 stride=-5: %d\n", napa_detect(det, img, -5, H, -5, &P, out, 16));
    printf("h=-1: %d\n", napa_detect(det, img, W, -1, W, &P, out, 16));
    printf("w=8 h=8: %d\n", napa_detect(det, img, 8, 8, W, &P, out, 16));
    printf("w=30001: %d\n", napa_detect(det, img, 30001, 1, 30001, &P, out, 16));
    printf("max_out=-1: %d\n", napa_detect(det, img, W, H, W, &P, out, -1));
    printf("shadows w=-5: %d\n", napa_detect_shadows(det, img, -5, H, -5, &P, out, 16));
    printf("soft w=-5: %d\n", napa_detect_soft(det, img, -5, H, -5, &P, out, 16, 0, 0));

    /* 2. zero capacity with NULL out, every entry point */
    printf("cap0 detect %d shadows %d configured %d soft %d options %d\n", napa_detect(det, img, W, H, W, &P, NULL, 0),
           napa_detect_shadows(det, img, W, H, W, &P, NULL, 0), napa_detect_shadows_configured(det, img, W, H, W, &P, NULL, 0, 32),
           napa_detect_soft(det, img, W, H, W, &P, NULL, 0, 1, 0), napa_detect_options(det, img, W, H, W, &P, NULL, 0, 1, 0, 3));

    /* 3. ordering and truncation */
    int n = napa_detect(det, img, W, H, W, &P, out, 16);
    print("full", n, out);
    napa_detection two[2];
    int n2 = napa_detect(det, img, W, H, W, &P, two, 2);
    print("max_out=2", n2, two);
    printf("prefix equal: %d\n", n2 == 2 && two[0].id == out[0].id && two[1].id == out[1].id && !memcmp(two[0].corners, out[0].corners, 64) && !memcmp(two[1].corners, out[1].corners, 64));

    /* 4. lens extremes */
    double k[4] = {0, 0, 0, 0};
    double tiny[5] = {1e-300, 1e-300, 200, 150, 0}, huge[5] = {1e300, 1e300, 200, 150, 0}, offc[5] = {300, 300, 1e300, -1e300, 0};
    printf("lens tiny f: %d\n", napa_set_lens(det, NAPA_LENS_BROWN_CONRADY, tiny, k, 4));
    print("detect tiny f", napa_detect(det, img, W, H, W, &P, out, 16), out);
    printf("lens huge f: %d\n", napa_set_lens(det, NAPA_LENS_FISHEYE, huge, k, 4));
    print("detect huge f", napa_detect(det, img, W, H, W, &P, out, 16), out);
    printf("lens huge centre: %d\n", napa_set_lens(det, NAPA_LENS_BROWN_CONRADY, offc, k, 4));
    print("detect huge centre", napa_detect(det, img, W, H, W, &P, out, 16), out);
    double k6[4] = {1e6, -1e6, 0, 0}, mid[5] = {300, 300, 200, 150, 0};
    printf("lens k=1e6: %d\n", napa_set_lens(det, NAPA_LENS_FISHEYE, mid, k6, 4));
    print("detect k=1e6 fisheye", napa_detect(det, img, W, H, W, &P, out, 16), out);
    printf("lens k=1e6 bc: %d\n", napa_set_lens(det, NAPA_LENS_BROWN_CONRADY, mid, k6, 4));
    print("detect k=1e6 bc", napa_detect(det, img, W, H, W, &P, out, 16), out);
    napa_set_lens(det, NAPA_LENS_NONE, NULL, NULL, 0);

    /* 5. border bias extremes */
    double bias = -7, edge = -7;
    double big[8] = {1e300, 1e300, -1e300, 1e300, -1e300, -1e300, 1e300, -1e300};
    double same[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    double line[8] = {10, 10, 100, 10, 200, 10, 300, 10};
    { int st = napa_border_bias_cells(det, img, W, H, W, &P, big, &bias, &edge); printf("bias huge: %d %g %g\n", st, bias, edge); }
    bias = edge = -7;
    { int st = napa_border_bias_cells(det, img, W, H, W, &P, same, &bias, &edge); printf("bias same: %d %g %g\n", st, bias, edge); }
    bias = edge = -7;
    { int st = napa_border_bias_cells(det, img, W, H, W, &P, line, &bias, &edge); printf("bias line: %d %g %g\n", st, bias, edge); }
    bias = edge = -7;
    double c0[8];
    for (int i = 0; i < 8; i++) c0[i] = out[0].corners[i];
    n = napa_detect(det, img, W, H, W, &P, out, 16);
    for (int i = 0; i < 8; i++) c0[i] = out[0].corners[i];
    { int st = napa_border_bias_cells(det, img, W, H, W, &P, c0, &bias, &edge); printf("bias tag: %d %g %g\n", st, bias, edge); }

    /* 6. threads */
    printf("threads 0:%d 17:%d 4:%d 4again:%d 1:%d\n", napa_set_threads(det, 0), napa_set_threads(det, 17), napa_set_threads(det, 4),
           napa_set_threads(det, 4), napa_set_threads(det, 1));

    /* 7. gray conversion arguments */
    uint8_t dst[64];
    printf("gray colour=7 pb=3: %d\n", napa_gray_from_pixels(NULL, img, 4, 4, 12, 3, 7, dst, 4));
    printf("gray stride short: %d\n", napa_gray_from_pixels(NULL, img, 4, 4, 11, 3, 1, dst, 4));
    printf("gray stride exact last pixel: %d\n", napa_gray_from_pixels(NULL, img, 4, 4, 10, 3, 0, dst, 4));

    /* 8. narrow, tall extremes */
    uint8_t *wide = calloc((size_t)30000 * 16, 1);
    print("30000x16", napa_detect(det, wide, 30000, 16, 30000, &P, out, 16), out);
    print("16x30000", napa_detect(det, wide, 16, 30000, 16, &P, out, 16), out);
    napa_params big_tag = P;
    big_tag.min_tag_px = 30000;
    print("min_tag 30000 on 30000x16", napa_detect_shadows(det, wide, 30000, 16, 30000, &big_tag, out, 16), out);
    print("16x16", napa_detect_options(det, wide, 16, 16, 16, &P, out, 16, 1, 0, 3), out);
    free(wide);

    napa_destroy(det);
    free(img);
    return 0;
}
