#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../src/napa_vision/_native/napa_core.c"

static void draw_tag_rot(uint8_t *img, int w, int h, int stride, const napa_family_layout *L, uint64_t code,
                         int x0, int y0, int cell, int rot, uint8_t dark, uint8_t light) {
    const int total = L->total_width, pad = (total - L->width) / 2;
    for (int cy = 0; cy < total; cy++) {
        for (int cx = 0; cx < total; cx++) {
            int sx = cx - pad, sy = cy - pad;
            int white = sx < 0 || sy < 0 || sx >= L->width || sy >= L->width;
            if (!white) {
                int border = sx == 0 || sy == 0 || sx == L->width - 1 || sy == L->width - 1;
                white = 0;
                if (!border) {
                    for (int k = 0; k < L->nbits; k++) {
                        if (L->x[k] == sx && L->y[k] == sy)
                            white = (int)((code >> (L->nbits - 1 - k)) & 1);
                    }
                }
            }
            if (L->reversed) white = !white;
            int rx = cx, ry = cy;
            for (int r = 0; r < rot; r++) {
                int nx = total - 1 - ry;
                int ny = rx;
                rx = nx;
                ry = ny;
            }
            for (int py = 0; py < cell; py++) {
                for (int px = 0; px < cell; px++) {
                    int y = y0 + ry * cell + py;
                    int x = x0 + rx * cell + px;
                    if (x >= 0 && y >= 0 && x < w && y < h)
                        img[(size_t)y * stride + x] = white ? light : dark;
                }
            }
        }
    }
}

static void inspect_thread_diff(void) {
    printf("=== Inspect Test 6: 1 vs 4 threads ===\n");
    int w = 800, h = 600;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 230, (size_t)w * h);
    napa_family_layout L;
    napa_family_info("tag36h11", &L);
    for (int i = 0; i < 6; i++) {
        uint64_t code = 0;
        napa_family_code("tag36h11", i * 10, &code);
        draw_tag_rot(img, w, h, w, &L, code, 40 + (i % 3) * 240, 40 + (i / 3) * 260, 12, i & 3, 25, 230);
    }
    napa_params p = {22, 3, 20, 22, 25, 2};
    napa_detection ref[16], cur[16];
    memset(ref, 0xAA, sizeof ref);
    memset(cur, 0x55, sizeof cur);

    napa_detector *d1 = napa_create();
    int nref = napa_detect(d1, img, w, h, w, &p, ref, 16);
    napa_detector *d4 = napa_create();
    napa_set_threads(d4, 4);
    int n4 = napa_detect(d4, img, w, h, w, &p, cur, 16);
    printf("nref=%d n4=%d memcmp=%d\n", nref, n4, memcmp(ref, cur, (size_t)nref * sizeof(napa_detection)));
    int field_diffs = 0;
    for (int i = 0; i < nref; i++) {
        if (ref[i].id != cur[i].id || ref[i].hamming != cur[i].hamming ||
            memcmp(&ref[i].decision_margin, &cur[i].decision_margin, sizeof(float)) != 0 ||
            memcmp(ref[i].corners, cur[i].corners, sizeof(ref[i].corners)) != 0) {
            field_diffs++;
            printf("  FIELD DIFF at i=%d: ref(id=%d,h=%d,m=%f) cur(id=%d,h=%d,m=%f)\n",
                   i, ref[i].id, ref[i].hamming, ref[i].decision_margin,
                   cur[i].id, cur[i].hamming, cur[i].decision_margin);
        }
        unsigned char *a = (unsigned char *)&ref[i], *b = (unsigned char *)&cur[i];
        for (size_t off = 0; off < sizeof(napa_detection); off++) {
            if (a[off] != b[off]) {
                printf("  byte diff at i=%d offset=%zu: ref=0x%02x cur=0x%02x\n", i, off, a[off], b[off]);
            }
        }
    }
    printf("total field_diffs=%d (padding bytes offset 12..15 in napa_detection are uninitialized!)\n", field_diffs);
    napa_destroy(d1);
    napa_destroy(d4);
    free(img);
}

static void test_polish_corner_out(void) {
    printf("=== Test 3b: polish_decoded_corners corner_out rotation mismatch ===\n");
    napa_detector *det = napa_create();
    napa_family_layout L;
    napa_family_info("tag36h11", &L);
    uint64_t code = 0;
    napa_family_code("tag36h11", 0, &code);

    int w = 200, h = 200, cell = 10;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 235, (size_t)w * h);
    /* Draw rotated tag so top-left border corner is at (0, 20), quiet zone clipped at left edge */
    draw_tag_rot(img, w, h, w, &L, code, -10, 20, cell, 1, 20, 235);
    image_view view = {img, w, h, w, 0, NULL};
    napa_params p = {22, 3, 20, 22, 25, 0};

    /* Observed corners in image: q[0]=(-0.5, 29.5) -> x < 1.0 (OUT of inside_frame!)
     * q[1]=(79.5, 29.5) -> IN, q[2]=(79.5, 109.5) -> IN, q[3]=(-0.5, 109.5) -> OUT!
     * Better: tilt slightly so ONLY q[0] has x=0.5 (< 1.0) and q[3] has x=2.0 (>= 1.0)! */
    vec2 q_obs[4] = {{0.5, 29.5}, {79.5, 29.5}, {79.5, 109.5}, {2.0, 109.5}};
    napa_detection d;
    vec2 probe[4];
    memcpy(probe, q_obs, sizeof probe);
    int ok = decode_quad_impl(det, &view, probe, &p, 0, &d, NULL, NULL, 0, NULL);
    printf("  decoded=%d id=%d\n", ok, ok ? d.id : -1);
    if (ok) {
        for (int k = 0; k < 4; k++) {
            int c_out = !inside_frame(&view, probe[k]);
            vec2 dk = {d.corners[2 * k], d.corners[2 * k + 1]};
            int actual_out = !inside_frame(&view, dk);
            printf("  k=%d: finer=(%.1f,%.1f) corner_out[k]=%d | d.corners[k]=(%.1f,%.1f) actual_out=%d %s\n",
                   k, probe[k].x, probe[k].y, c_out, dk.x, dk.y, actual_out,
                   c_out != actual_out ? "<-- MISMATCH!" : "");
        }
    }
    free(img);
    napa_destroy(det);
}

static void test_all_families_max_hamming_zero(void) {
    printf("=== Test 2b: all 9 families with params.max_hamming=0 ===\n");
    for (int fi = 0; fi < napa_family_count(); fi++) {
        const char *name = napa_family_name(fi);
        napa_detector *det = napa_create_family(name);
        napa_family_layout L;
        napa_family_info(name, &L);
        uint64_t code = 0;
        napa_family_code(name, 0, &code);

        int w = 220, h = 220, cell = 10;
        uint8_t *img = (uint8_t *)malloc((size_t)w * h);
        memset(img, L.reversed ? 20 : 235, (size_t)w * h);
        draw_tag_rot(img, w, h, w, &L, code, 40, 40, cell, 0, 20, 235);

        int pad = (L.total_width - L.width) / 2;
        int bx = L.x[0] + pad, by = L.y[0] + pad;
        int orig_white = (int)((code >> (L.nbits - 1)) & 1);
        if (L.reversed) orig_white = !orig_white;
        uint8_t slightly_wrong = orig_white ? 120 : 135;
        for (int py = 0; py < cell; py++)
            for (int px = 0; px < cell; px++)
                img[(size_t)(40 + by * cell + py) * w + (40 + bx * cell + px)] = slightly_wrong;

        napa_params p = {22, 0, 20, 22, 0, 0};
        napa_detection out[8];
        int n = napa_detect(det, img, w, h, w, &p, out, 8);
        printf("  %-18s rec=%d soft=%d -> n=%d", name, L.recommended_hamming, det->fam.soft_hamming, n);
        if (n > 0) printf(" hamming=%d (BYPASSED max_hamming=0!)", out[0].hamming);
        printf("\n");
        free(img);
        napa_destroy(det);
    }
}

static void test_ub_border_bias_huge(void) {
    printf("=== Test 4b: napa_border_bias_cells huge corners -> fit_sides float->int32 UB ===\n");
    napa_detector *det = napa_create();
    int w = 64, h = 64;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            img[y * w + x] = (x + y) & 1 ? 235 : 20;
    image_view view = {img, w, h, w, 0, NULL};
    /* Pass reach = 1e8 directly to fit_sides (same as napa_border_bias_cells with 1e9 corners!) */
    vec2 in[4] = {{10, 10}, {50, 10}, {50, 50}, {10, 50}};
    vec2 outq[4];
    double ew = 0;
    int ok = fit_sides(&view, in, outq, 1e8, 1e8, 20, 0, 8, &ew, NULL, 8.0, NULL);
    printf("  fit_sides(reach=1e8): ok=%d\n", ok);
    free(img);
    napa_destroy(det);
}

int main(void) {
    inspect_thread_diff();
    test_polish_corner_out();
    test_all_families_max_hamming_zero();
    test_ub_border_bias_huge();
    return 0;
}
