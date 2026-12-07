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
            /* rotate (cx, cy) by rot * 90 deg CW around total x total square */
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

static napa_params default_params(void) {
    napa_params p = {22, 3, 20, 22, 25, 0};
    return p;
}

static void test_negative_dims(void) {
    printf("=== Test 1: negative width/height/stride ===\n");
    napa_detector *det = napa_create();
    uint8_t dummy[64] = {0};
    napa_params p = default_params();
    napa_detection out[4];

    int r1 = napa_detect(det, dummy, -10, -10, -10, &p, out, 4);
    int r2 = napa_detect(det, dummy, 100, -5, 100, &p, out, 4);
    int r3 = napa_detect(det, dummy, -5, 100, 0, &p, out, 4);
    int r4 = napa_detect_shadows(det, dummy, -10, -10, -10, &p, out, 4);
    int r5 = napa_detect_shadows_configured(det, dummy, -10, -10, -10, &p, out, 4, 0);
    int r6 = napa_detect_options(det, dummy, -10, -10, -10, &p, out, 4, 0, 0, NAPA_OPTION_SOFT_DECODE);
    printf("neg (-10,-10,-10)=%d, (100,-5,100)=%d, (-5,100,0)=%d, shadows=%d, shadows_cfg=%d, options=%d\n",
           r1, r2, r3, r4, r5, r6);
    napa_destroy(det);
}

static void test_max_hamming_zero_bypass(void) {
    printf("=== Test 2: max_hamming=0 bypassed by soft_hamming on non-tag36h11 ===\n");
    const char *fams[] = {"tag16h5", "tag25h9", "tag36h10", "tagStandard41h12"};
    for (int fi = 0; fi < 4; fi++) {
        napa_detector *det = napa_create_family(fams[fi]);
        napa_family_layout L;
        napa_family_info(fams[fi], &L);
        uint64_t code = 0;
        napa_family_code(fams[fi], 0, &code);

        int w = 200, h = 200, cell = 10;
        uint8_t *img = (uint8_t *)malloc((size_t)w * h);
        memset(img, L.reversed ? 20 : 235, (size_t)w * h);
        draw_tag_rot(img, w, h, w, &L, code, 40, 40, cell, 0, 20, 235);

        /* Corrupt 1 payload bit (bit 0) to sit just on the wrong side of midpoint (127.5):
         * makes it the single least-certain bit, so soft_hamming accepts it! */
        int pad = (L.total_width - L.width) / 2;
        int bx = L.x[0] + pad, by = L.y[0] + pad;
        int orig_white = (int)((code >> (L.nbits - 1)) & 1);
        if (L.reversed) orig_white = !orig_white;
        uint8_t slightly_wrong = orig_white ? 120 : 135;
        for (int py = 0; py < cell; py++)
            for (int px = 0; px < cell; px++)
                img[(size_t)(40 + by * cell + py) * w + (40 + bx * cell + px)] = slightly_wrong;

        napa_params p = {22, 0 /* max_hamming = 0! */, 20, 22, 0 /* no sharpening */, 0};
        napa_detection out[8];
        int n = napa_detect(det, img, w, h, w, &p, out, 8);
        printf("  %s (recommended_hamming=%d, soft_hamming=%d) with params.max_hamming=0: n=%d",
               fams[fi], L.recommended_hamming, det->fam.soft_hamming, n);
        if (n > 0) printf(" -> out[0].id=%d, out[0].hamming=%d (EXCEEDS max_hamming=0!)", out[0].id, out[0].hamming);
        printf("\n");
        free(img);
        napa_destroy(det);
    }
}

static void test_polish_corner_out_rotation_mismatch(void) {
    printf("=== Test 3: polish_decoded_corners corner_out index mismatch on rotated tag ===\n");
    /* Show directly: q->finer[0] is out of frame (x=0.5), q->finer[1..3] are inside frame.
     * After decoding with rot=1, q->d.corners[0] = q->finer[3] (IN FRAME),
     * while q->d.corners[1] = q->finer[0] (OUT OF FRAME)! */
    napa_detector *det = napa_create();
    napa_family_layout L;
    napa_family_info("tag36h11", &L);
    uint64_t code = 0;
    napa_family_code("tag36h11", 0, &code);

    int w = 200, h = 200, cell = 10;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 235, (size_t)w * h);
    /* Draw tag rotated by rot=1 near top-left so one corner sits near x=0.5 */
    draw_tag_rot(img, w, h, w, &L, code, 0, 20, cell, 1, 20, 235);
    image_view view = {img, w, h, w, 0, NULL};
    napa_params p = default_params();

    /* Observed corners in image: q_obs[0] is top-left (x=0.5, y=30), out of inside_frame (x < 1.0) */
    vec2 q_obs[4] = {{0.5, 30.0}, {80.5, 30.0}, {80.5, 110.0}, {0.5, 110.0}};
    napa_detection d;
    vec2 probe[4];
    memcpy(probe, q_obs, sizeof probe);
    int ok = decode_quad_impl(det, &view, probe, &p, 0, &d, NULL, NULL, 0, NULL);
    printf("  decoded=%d id=%d\n", ok, ok ? d.id : -1);
    if (ok) {
        int corner_out[4];
        for (int k = 0; k < 4; k++) {
            corner_out[k] = !inside_frame(&view, probe[k]);
            vec2 dk = {d.corners[2 * k], d.corners[2 * k + 1]};
            printf("  k=%d: probe=(%.1f,%.1f) corner_out[k]=%d | d.corners[k]=(%.1f,%.1f) actually_out=%d\n",
                   k, probe[k].x, probe[k].y, corner_out[k], dk.x, dk.y, !inside_frame(&view, dk));
        }
    }
    free(img);
    napa_destroy(det);
}

static void test_border_bias_huge_and_degenerate_corners(void) {
    printf("=== Test 4: napa_border_bias_cells degenerate & huge corners ===\n");
    napa_detector *det = napa_create();
    napa_family_layout L;
    napa_family_info("tag36h11", &L);
    uint64_t code = 0;
    napa_family_code("tag36h11", 0, &code);
    int w = 160, h = 160, cell = 10;
    uint8_t *img = (uint8_t *)malloc((size_t)w * h);
    memset(img, 235, (size_t)w * h);
    draw_tag_rot(img, w, h, w, &L, code, 30, 30, cell, 0, 20, 235);
    napa_params p = default_params();

    /* 4a: degenerate zero-length side q[0] == q[1] */
    double deg_corners[8] = {40, 40, 40, 40, 120, 120, 40, 120};
    double bias = 999.0, edge = 999.0;
    int st = napa_border_bias_cells(det, img, w, h, w, &p, deg_corners, &bias, &edge);
    printf("  degenerate zero-side: status=%d bias=%f edge=%f\n", st, bias, edge);

    /* 4b: huge finite corners (tests fit_sides_impl:3444 float->int32 overflow!) */
    /* Place huge corners whose border/quiet zone still sample contrasting image edges via clamping?
     * Actually check if read_border gets white-black >= min_contrast:
     * With corners spanning (-10, 40) to (1e8, 40) etc., u/v=0.5/8 lands inside or outside.
     * Better: put white on right half, black on left half so clamped samples have contrast! */
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            img[y * w + x] = x < w / 2 ? 20 : 235;
    /* Corners where some border cells clamp to x=0 (dark=20) and ring clamps to x=w-1 (light=235):
     * Actually easier: border cells are inside [0,1]^2, ring is outside [-0.5/8, 1+0.5/8]^2.
     * Put q[0]=(20,20), q[1]=(60,20), q[2]=(60,60), q[3]=(20,60) vs huge:
     * If q = {(-10, -10), (1e8, -10), (1e8, 1e8), (-10, 1e8)}:
     * border cells (r=0,c=0 -> u=0.0625,v=0.0625 -> x=6e6) clamp to (w-1,h-1) -> make (w-1,h-1) dark (20)
     * and (0,0)/(0,h-1)/(w-1,0) light (235)! */
    memset(img, 235, (size_t)w * h);
    img[(h - 1) * w + (w - 1)] = 20;
    img[(h - 1) * w + (w - 2)] = 20;
    img[(h - 2) * w + (w - 1)] = 20;
    img[(h - 2) * w + (w - 2)] = 20;
    /* Make ring at (-0.5/8, -0.5/8) -> negative coords -> clamps to (0,0) = 235 (white),
     * and border at (c+0.5)/8 -> huge positive coords -> clamps to (w-1,h-1) = 20 (black)! */
    double huge_corners[8] = {0, 0, 1e8, 0, 1e8, 1e8, 0, 1e8};
    bias = 999.0; edge = 999.0;
    int st_huge = napa_border_bias_cells(det, img, w, h, w, &p, huge_corners, &bias, &edge);
    printf("  huge finite corners (1e8): status=%d bias=%f edge=%f\n", st_huge, bias, edge);
    /* Wait: border_bias needs a rising/falling edge inside prof, so let's also test with a real 1e8-tall
     * trapezoid or direct fit_sides call! */
    {
        image_view view = {img, w, h, w, 0, NULL};
        vec2 in[4] = {{0, 0}, {1e8, 0}, {1e8, 1e8}, {0, 1e8}};
        vec2 outq[4];
        double ew = 0;
        double reach = 0.75 * (1e8 / 8.0) + 1.0;
        int ok = fit_sides(&view, in, outq, reach, reach, 20, 0, 8, &ew, NULL, 8.0, NULL);
        printf("  direct fit_sides with reach=%.1f: ok=%d\n", reach, ok);
    }

    free(img);
    napa_destroy(det);
}

static void test_grow_quad_divzero(void) {
    printf("=== Test 5: grow_quad division by zero on degenerate rough quad ===\n");
    /* A hollow right-triangle dark blob produces duplicate vertices in rough_pick -> len == 0 in grow_quad */
    vec2 tri[4] = {{20, 20}, {60, 20}, {20, 60}, {20, 20}};
    vec2 out[4];
    grow_quad(tri, 2.0, out);
    printf("  grow_quad(duplicate vertex): out[0]=(%f, %f) isfinite=%d\n", out[0].x, out[0].y, isfinite(out[0].x));

    /* Collinear adjacent sides -> cross == 0 in grow_quad */
    vec2 col[4] = {{20, 20}, {40, 20}, {60, 20}, {20, 60}};
    grow_quad(col, 2.0, out);
    printf("  grow_quad(collinear sides): out[1]=(%f, %f) isfinite=%d\n", out[1].x, out[1].y, isfinite(out[1].x));
}

static void test_threads_and_max_out(void) {
    printf("=== Test 6: thread determinism (1,2,4,8 threads) & max_out < tag_count ===\n");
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
    napa_detector *d1 = napa_create();
    int nref = napa_detect(d1, img, w, h, w, &p, ref, 16);
    printf("  1 thread: n=%d\n", nref);
    int threads_list[] = {2, 4, 8};
    for (int ti = 0; ti < 3; ti++) {
        napa_detector *dt = napa_create();
        napa_set_threads(dt, threads_list[ti]);
        int nt = napa_detect(dt, img, w, h, w, &p, cur, 16);
        int match = (nt == nref) && memcmp(ref, cur, (size_t)nref * sizeof(napa_detection)) == 0;
        printf("  %d threads: n=%d exact_match=%d\n", threads_list[ti], nt, match);
        napa_destroy(dt);
    }
    /* Test max_out = 0, 1, 3 (< 6) */
    for (int mo = 0; mo <= 3; mo++) {
        napa_detection small[4];
        int nm = napa_detect(d1, img, w, h, w, &p, mo == 0 ? NULL : small, mo);
        int prefix_ok = (nm == mo);
        for (int i = 0; i < nm && prefix_ok; i++)
            prefix_ok = memcmp(&ref[i], &small[i], sizeof(napa_detection)) == 0;
        printf("  max_out=%d: returned=%d prefix_exact=%d\n", mo, nm, prefix_ok);
    }
    napa_destroy(d1);
    free(img);
}

static void test_lens_roundtrip(void) {
    printf("=== Test 7: lens_project / lens_ray round-trip ===\n");
    napa_detector *det = napa_create();
    double K[5] = {600.0, 605.0, 320.0, 240.0, 12.5};
    double bc12[12] = {-0.25, 0.08, 0.001, -0.002, -0.01, 0.05, 0.01, -0.005, 0.001, -0.0005, -0.001, 0.0005};
    int st1 = napa_set_lens(det, NAPA_LENS_BROWN_CONRADY, K, bc12, 12);
    vec2 p = {150.25, 380.75}, p2 = {0, 0};
    double r[3] = {0};
    int ok1 = lens_ray(&det->lens, p, r) && lens_project(&det->lens, r, &p2);
    printf("  BC-12: set=%d ok=%d err=(%.2e, %.2e) skew_ignored=%d\n",
           st1, ok1, fabs(p.x - p2.x), fabs(p.y - p2.y), det->lens.skew == 0.0);

    double fe4[4] = {-0.05, 0.01, -0.002, 0.0003};
    int st2 = napa_set_lens(det, NAPA_LENS_FISHEYE, K, fe4, 4);
    int ok2 = lens_ray(&det->lens, p, r) && lens_project(&det->lens, r, &p2);
    printf("  Fisheye-4 (with skew=12.5): set=%d ok=%d err=(%.2e, %.2e) skew=%.1f\n",
           st2, ok2, fabs(p.x - p2.x), fabs(p.y - p2.y), det->lens.skew);
    napa_destroy(det);
}

int main(void) {
    test_negative_dims();
    test_max_hamming_zero_bypass();
    test_polish_corner_out_rotation_mismatch();
    test_border_bias_huge_and_degenerate_corners();
    test_grow_quad_divzero();
    test_threads_and_max_out();
    test_lens_roundtrip();
    return 0;
}
