/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Standalone exact-oracle tests for private speed kernels. The legacy threshold/median
 * below deliberately retain the pre-optimization algorithms as independent oracles.
 * Run through test_native_speed_kernels.py; no packaged library is modified. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include "native_row_pairs.h"
#include <stdio.h>
#include <assert.h>
/* 1 when the fused profile and gradient kernel agrees with its definition: samples p as profile_fixed gives them, or
 * inverted, g[i] = p[i - 1] - p[i + 1] where positive, and the largest g returned, or 0 when that is below min_g. */
#ifdef NAPA_AVX2_DISPATCH
#define FUSED_PROFILE profile_fixed_and_grad_avx2
#define FUSED_USABLE(det) ((det)->avx2)
#else
#define FUSED_USABLE(det) 0
#endif
static int fused_profile_agrees(const uint8_t *img, int stride, int32_t x, int32_t y, int32_t dx, int32_t dy, int points,
                                int invert, const uint32_t *plain) {
#ifdef FUSED_PROFILE
    uint32_t p[16], want = 0;
    for (int i = 0; i < points; i++) p[i] = invert ? (255u << 24) - plain[i] : plain[i];
    for (int i = 1; i < points - 1; i++)
        if (p[i - 1] > p[i + 1] && p[i - 1] - p[i + 1] > want) want = p[i - 1] - p[i + 1];
    const uint32_t floors[4] = {0, want / 2, want, want + 1};
    for (int f = 0; f < 4; f++) {
        uint32_t prof[16], g[16];
        const uint32_t best = FUSED_PROFILE(img, stride, x, y, dx, dy, invert, points, floors[f], prof, g);
        if (best != (want >= floors[f] ? want : 0)) return 0;
        if (best == 0) continue;
        for (int i = 0; i < points; i++) if (prof[i] != p[i]) return 0;
        for (int i = 1; i < points - 1; i++) if (g[i] != (p[i - 1] > p[i + 1] ? p[i - 1] - p[i + 1] : 0)) return 0;
    }
#else
    (void)img, (void)stride, (void)x, (void)y, (void)dx, (void)dy, (void)points, (void)invert, (void)plain;
#endif
    return 1;
}
#ifdef NAPA_NEON64_LE
static uint32_t scalar_refine15_oracle(const uint32_t *plain, int invert, uint32_t min_g_ceil,
                                       uint32_t *p_out, int *jl_out, int *jr_out, double *cj_out) {
    uint32_t g[15] = {0}, best = 0;
    for (int i = 0; i < 15; i++) p_out[i] = invert ? (255u << 24) - plain[i] : plain[i];
    for (int i = 1; i < 14; i++) {
        g[i] = p_out[i - 1] > p_out[i + 1] ? p_out[i - 1] - p_out[i + 1] : 0;
        if (g[i] > best) best = g[i];
    }
    if (best < min_g_ceil) return 0;
    int peak = 1;
    while (peak < 13 && g[peak] != best) peak++;
    const uint32_t floor_w = best / 20u;
    int jl = peak, jr = peak;
    while (jl > 1 && g[jl - 1] > floor_w) jl--;
    while (jr < 13 && g[jr + 1] > floor_w) jr++;
    uint64_t sum = 0, moment = 0;
    for (int j = jl; j <= jr; j++) sum += g[j], moment += (uint64_t)g[j] * (uint64_t)j;
    *jl_out = jl, *jr_out = jr, *cj_out = (double)(int64_t)moment / (double)(int64_t)sum;
    return best;
}

static uint32_t scalar_init11_oracle(const uint32_t *plain, int invert, double min_g, uint32_t min_g_ceil,
                                     uint32_t *p_out, int *jl_out, int *jr_out, double *cj_out) {
    uint32_t g[11] = {0}, best = 0;
    int64_t total = 0;
    for (int i = 0; i < 11; i++) p_out[i] = invert ? (255u << 24) - plain[i] : plain[i], total += p_out[i];
    for (int i = 1; i < 10; i++) {
        g[i] = p_out[i - 1] > p_out[i + 1] ? p_out[i - 1] - p_out[i + 1] : 0;
        if (g[i] > best) best = g[i];
    }
    if (best < min_g_ceil) return 0;
    double best_score = 0;
    int split = -1;
    int64_t left = 0;
    for (int j = 1; j < 11; j++) {
        left += p_out[j - 1];
        const double prod = (double)(j * (11 - j));
        const double drop = (double)(left * 11 - total * j);
        if (drop <= 0 || drop < min_g * prod) continue;
        const double score = drop * drop / prod;
        if (score > best_score) best_score = score, split = j;
    }
    if (split < 0) return 0;
    int peak = split - 1;
    if (peak < 1) peak = 1;
    if (split > 1 && peak < 9 &&
        (int64_t)p_out[peak] - (int64_t)p_out[peak + 2] > (int64_t)p_out[peak - 1] - (int64_t)p_out[peak + 1])
        peak++;
    const uint32_t pk_g = g[peak];
    if (pk_g < min_g_ceil) return 0;
    const uint32_t floor_w = pk_g / 20u;
    int jl = peak, jr = peak;
    while (jl > 1 && g[jl - 1] > floor_w) jl--;
    while (jr < 9 && g[jr + 1] > floor_w) jr++;
    uint64_t sum = 0, moment = 0;
    for (int j = jl; j <= jr; j++) sum += g[j], moment += (uint64_t)g[j] * (uint64_t)j;
    *jl_out = jl, *jr_out = jr, *cj_out = (double)(int64_t)moment / (double)(int64_t)sum;
    return pk_g;
}

static int neon64_profile_agrees(const uint8_t *img, int stride, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                                 int32_t dx, int32_t dy, int points, int invert,
                                 const uint32_t *plain0, const uint32_t *plain1) {
    uint32_t p0[16], p1[16], w0 = 0, w1 = 0;
    for (int i = 0; i < points; i++) {
        p0[i] = invert ? (255u << 24) - plain0[i] : plain0[i];
        p1[i] = invert ? (255u << 24) - plain1[i] : plain1[i];
    }
    for (int i = 1; i < points - 1; i++) {
        uint32_t g0 = p0[i - 1] > p0[i + 1] ? p0[i - 1] - p0[i + 1] : 0;
        uint32_t g1 = p1[i - 1] > p1[i + 1] ? p1[i - 1] - p1[i + 1] : 0;
        if (g0 > w0) w0 = g0;
        if (g1 > w1) w1 = g1;
    }
    const uint32_t floors[6] = {1u, w0 > 1u ? w0 / 2u : 1u, w0 ? w0 : 1u, w0 + 1u, w1 ? w1 : 1u, w1 + 1u};
    for (int f = 0; f < 6; f++) {
        const uint32_t mc = floors[f];
        const double mg = (double)mc;
        int wjl0 = 0, wjr0 = 0, wjl1 = 0, wjr1 = 0;
        double wcj0 = 0, wcj1 = 0;
        uint32_t wp0[16], wp1[16], got_p[16] = {0};
        if (points == 15) {
            const uint32_t wb0 = scalar_refine15_oracle(plain0, invert, mc, wp0, &wjl0, &wjr0, &wcj0);
            const uint32_t wb1 = scalar_refine15_oracle(plain1, invert, mc, wp1, &wjl1, &wjr1, &wcj1);
            int gjl0 = -1, gjr0 = -1, gjl1 = -1, gjr1 = -1;
            double gcj0 = 0, gcj1 = 0;
            const uint32_t gb0 = profile_fixed_refine_neon64(img, stride, x0, y0, dx, dy, invert, mc, 1, 1.0, 99.0,
                                                             got_p, &gjl0, &gjr0, &gcj0);
            if (gb0 != wb0) return 0;
            if (wb0 && (gjl0 != wjl0 || gjr0 != wjr0 || gcj0 != wcj0 || memcmp(got_p, wp0, 15 * sizeof(uint32_t)) != 0))
                return 0;
            uint32_t p2b0 = 0, p2b1 = 0;
            gjl0 = gjr0 = gjl1 = gjr1 = -1, gcj0 = gcj1 = 0;
            profile_fixed_refine2_neon64(img, stride, x0, y0, x1, y1, dx, dy, invert, mc,
                                         &p2b0, &gjl0, &gjr0, &gcj0, &p2b1, &gjl1, &gjr1, &gcj1);
            if (p2b0 != wb0 || p2b1 != wb1) return 0;
            if (wb0 && (gjl0 != wjl0 || gjr0 != wjr0 || gcj0 != wcj0)) return 0;
            if (wb1 && (gjl1 != wjl1 || gjr1 != wjr1 || gcj1 != wcj1)) return 0;
            profile_fixed_store15_neon64(img, stride, x1, y1, dx, dy, invert, got_p);
            if (memcmp(got_p, wp1, 15 * sizeof(uint32_t)) != 0) return 0;
        } else {
            const uint32_t wb0 = scalar_init11_oracle(plain0, invert, mg, mc, wp0, &wjl0, &wjr0, &wcj0);
            const uint32_t wb1 = scalar_init11_oracle(plain1, invert, mg, mc, wp1, &wjl1, &wjr1, &wcj1);
            int gjl0 = -1, gjr0 = -1, gjl1 = -1, gjr1 = -1;
            double gcj0 = 0, gcj1 = 0;
            const uint32_t gb0 = profile_fixed_init_neon64(img, stride, x0, y0, dx, dy, invert, mg, mc, 1, 1.0, 99.0,
                                                           got_p, &gjl0, &gjr0, &gcj0);
            if (gb0 != wb0) return 0;
            if (wb0 && (gjl0 != wjl0 || gjr0 != wjr0 || gcj0 != wcj0 || memcmp(got_p, wp0, 11 * sizeof(uint32_t)) != 0))
                return 0;
            uint32_t p2b0 = 0, p2b1 = 0;
            gjl0 = gjr0 = gjl1 = gjr1 = -1, gcj0 = gcj1 = 0;
            profile_fixed_init2_neon64(img, stride, x0, y0, x1, y1, dx, dy, invert, mg, mc,
                                       &p2b0, &gjl0, &gjr0, &gcj0, &p2b1, &gjl1, &gjr1, &gcj1);
            if (p2b0 != wb0 || p2b1 != wb1) return 0;
            if (wb0 && (gjl0 != wjl0 || gjr0 != wjr0 || gcj0 != wcj0)) return 0;
            if (wb1 && (gjl1 != wjl1 || gjr1 != wjr1 || gcj1 != wcj1)) return 0;
        }
    }
    return 1;
}

static void neon64_profile_edge_cases(void) {
    uint8_t tied[32 * 32];
    memset(tied, 0, sizeof tied);
    const uint8_t pat15[15] = {200, 200, 100, 100, 100, 200, 200, 100, 100, 200, 200, 100, 100, 100, 100};
    for (int r = 0; r < 32; r++) memcpy(tied + r * 32 + 4, pat15, 15);
    uint32_t p0[16], p1[16];
    const int32_t x0 = 4 << 16, y0 = 4 << 16, x1 = 6 << 16, y1 = 8 << 16, dx = 1 << 16, dy = 0;
    profile_fixed(tied, 32, x0, y0, dx, dy, 15, p0);
    profile_fixed(tied, 32, x1, y1, dx, dy, 15, p1);
    assert(neon64_profile_agrees(tied, 32, x0, y0, x1, y1, dx, dy, 15, 0, p0, p1));
    assert(neon64_profile_agrees(tied, 32, x0, y0, x1, y1, dx, dy, 15, 1, p0, p1));
    profile_fixed(tied, 32, x0, y0, dx, dy, 11, p0);
    profile_fixed(tied, 32, x1, y1, dx, dy, 11, p1);
    assert(neon64_profile_agrees(tied, 32, x0, y0, x1, y1, dx, dy, 11, 0, p0, p1));
    assert(neon64_profile_agrees(tied, 32, x0, y0, x1, y1, dx, dy, 11, 1, p0, p1));
}
#endif
#ifdef NAPA_NEON64
static void neon64_quad_sampling_oracle(void) {
    uint32_t s = 0x73c91a45u;
    for (int t = 0; t < 2000; t++) {
        double bp[BORDER_PROFILE_SAMPLES];
        for (int j = 0; j < BORDER_PROFILE_SAMPLES; j++) {
            s = s * 1664525u + 1013904223u;
            if (t == 0) bp[j] = 100.0;
            else if (t == 1) bp[j] = j < 16 ? 200.0 - 10.0 * (j / 3) : 50.0 + 10.0 * ((j - 16) / 3);
            else if (t == 2) bp[j] = j < 16 ? (double)j : (double)(32 - j);
            else bp[j] = (double)(s >> 24);
        }
        const double jo_w = lobe_centroid(bp, 1, BORDER_PROFILE_SAMPLES / 2 - 1, 1);
        const double ji_w = lobe_centroid(bp, BORDER_PROFILE_SAMPLES / 2 + 1, BORDER_PROFILE_SAMPLES - 2, 0);
        const int ok_w = jo_w >= 0.0 && ji_w >= 0.0;
        double jo_n = 0, ji_n = 0;
        const int ok_n = lobe_centroid_pair_neon64(bp, &jo_n, &ji_n);
        assert(ok_n == ok_w);
        if (ok_w) assert(memcmp(&jo_n, &jo_w, sizeof jo_n) == 0 && memcmp(&ji_n, &ji_w, sizeof ji_n) == 0);
    }
    uint8_t img[64 * 71];
    for (size_t i = 0; i < sizeof img; i++) {
        s = s * 1664525u + 1013904223u;
        img[i] = (uint8_t)(s >> 24);
    }
    const double H[9] = {38.0, 5.5, 11.25, -2.5, 31.0, 9.75, 0.08, -0.05, 1.0};
    float64x2_t vh[9];
    for (int i = 0; i < 9; i++) vh[i] = vdupq_n_f64(H[i]);
    const float64x2_t vone = vdupq_n_f64(1.0);
    const int lengths[] = {1, 2, 3, 7, 15, 32, 33, 41};
    for (int inv = 0; inv < 2; inv++) {
        const image_view im = {img, 64, 64, 71, inv, NULL, 0, 0, 0, 0, 0, 0, 0};
        for (int cu = 0; cu < 2; cu++) for (int pf = 0; pf < 2; pf++)
            for (unsigned li = 0; li < sizeof lengths / sizeof lengths[0]; li++) {
                const int n = lengths[li];
                double fixed_arr[41], var_arr[41], ref_out[41], neon_out[41];
                const double fixed = 0.25 + 0.1 * (double)li;
                for (int i = 0; i < n; i++) {
                    fixed_arr[i] = fixed;
                    var_arr[i] = -0.3 + 1.6 * (double)i / (double)(n > 1 ? n - 1 : 1);
                }
                sample_points(&im, H, cu ? fixed_arr : var_arr, cu ? var_arr : fixed_arr, n, ref_out);
                sample_const_axis_line_neon64(&im, vh, vone, cu, fixed, var_arr, n, neon_out, pf);
                for (int i = 0; i < n; i++) assert(memcmp(&neon_out[i], &ref_out[i], sizeof ref_out[i]) == 0);
            }
    }
}
#endif
static int light_plane_reference(double points[][3], int n, int white, double out[3]) {
    out[0] = out[1] = out[2] = 0;
    for (int pass = 0; pass < 4; pass++) {
        double a[3][4] = {{0}};
        for (int i = 0; i < n; i++) {
            double x[3] = {1.0, points[i][0], points[i][1]}, value = points[i][2], w = 1.0;
            if (pass > 0) {
                double residual = value - (out[0] + out[1] * x[1] + out[2] * x[2]);
                w = (white ? residual < 0 : residual > 0) ? 0.1 : 0.9;
            }
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) a[r][c] += w * x[r] * x[c];
                a[r][3] += w * x[r] * value;
            }
        }
        for (int c = 0; c < 3; c++) {
            int pivot = c;
            for (int r = c + 1; r < 3; r++) if (fabs(a[r][c]) > fabs(a[pivot][c])) pivot = r;
            if (!(fabs(a[pivot][c]) >= 1e-9)) return 0;
            for (int k = c; k < 4; k++) { double t = a[c][k]; a[c][k] = a[pivot][k]; a[pivot][k] = t; }
            double scale = a[c][c];
            for (int k = c; k < 4; k++) a[c][k] /= scale;
            for (int r = 0; r < 3; r++) if (r != c) {
                double factor = a[r][c];
                for (int k = c; k < 4; k++) a[r][k] -= factor * a[c][k];
            }
        }
        for (int k = 0; k < 3; k++) out[k] = a[k][3];
    }
    return 1;
}

static void light_plane_offdiag_parity(void) {
    const family_layout *L = NULL;
    napa_detector *det = napa_create_family("tag36h11");
    assert(det != NULL);
    L = &det->fam;
    const vec2 q[4] = {{32.0, 32.0}, {96.0, 32.0}, {96.0, 112.0}, {32.0, 112.0}};
    double H[9], ring[68], border[64];
    square_to_quad(q, H);
    for (int i = 0; i < 68; i++) ring[i] = 200.0;
    int bi = 0;
    for (int r = 0; r < L->width; r++)
        for (int c = 0; c < L->width; c += (r == 0 || r == L->width - 1) ? 1 : L->width - 1)
            border[bi++] = 5.0 * (c + r + 1);
    edge_levels levels = {0};
    edge_light_model(L, H, q, ring, border, &levels, NULL);
    assert(levels.has_model == 0);
    uint32_t s = 0x51a7c3d1u;
    for (int t = 0; t < 1000; t++) {
        double pts[36][3], got[3] = {0}, want[3] = {0};
        const int n = 8 + (t % 29);
        for (int i = 0; i < n; i++) {
            s = s * 1664525u + 1013904223u; pts[i][0] = ((int32_t)s) * 1e-9;
            s = s * 1664525u + 1013904223u; pts[i][1] = ((int32_t)s) * 1e-9;
            s = s * 1664525u + 1013904223u; pts[i][2] = (double)(s >> 24);
        }
        const int ok_got = light_plane(pts, n, t & 1, got);
        const int ok_want = light_plane_reference(pts, n, t & 1, want);
        assert(ok_got == ok_want);
        if (ok_got) assert(memcmp(got, want, sizeof got) == 0);
    }
    napa_destroy(det);
}
static int threshold_legacy(napa_detector *det, int lw, int lh, int factor, const int split, int shadow) {
    label_context ctx = label_context_for(det);
    label_contacts contacts = label_contacts_for(det);
    const uint8_t *L = det->level;
    napa_run *R = det->runs;
    int32_t *P = det->parent;
    int n = 0, prev_y = -2, prev_start = 0, prev_end = 0;
    det->diag_n = det->neck_n = 0;
    int tw = (lw + TILE - 1) / TILE;
    int th = (lh + TILE - 1) / TILE;
    /* The literal reference materializes the whole level before computing its thresholds. */
    if (scratch_reserve(&det->scratch, (size_t)lw, (size_t)tw * th)) return -1;
    uint8_t *vmin = det->scratch.row_min, *vmax = det->scratch.row_max, *trow = det->scratch.row_thr;

    /* Tile min/max: a vertical pass over each band of TILE rows (contiguous, so it vectorises),
     * then a short horizontal pass over the band's TILE-wide groups. */
    for (int ty = 0; ty < th; ty++) {
        int y0 = ty * TILE;
        int y1 = y0 + TILE < lh ? y0 + TILE : lh;
        memcpy(vmin, L + (size_t)y0 * lw, (size_t)lw);
        memcpy(vmax, L + (size_t)y0 * lw, (size_t)lw);
        for (int y = y0 + 1; y < y1; y++) {
            const uint8_t *row = L + (size_t)y * lw;
            for (int x = 0; x < lw; x++) {
                uint8_t v = row[x];
                vmin[x] = v < vmin[x] ? v : vmin[x];
                vmax[x] = v > vmax[x] ? v : vmax[x];
            }
        }
        uint8_t *tmin = det->scratch.tile_min + (size_t)ty * tw;
        uint8_t *tmax = det->scratch.tile_max + (size_t)ty * tw;
        /* Rows are padded past lw by repeating the last sample, so every tile reads four. */
        for (int x = lw; x < 4 * tw; x++) vmin[x] = vmin[lw - 1], vmax[x] = vmax[lw - 1];
        for (int tx = 0; tx < tw; tx++) {
            const uint8_t *a = vmin + 4 * tx, *b = vmax + 4 * tx;
            uint8_t l01 = a[0] < a[1] ? a[0] : a[1], l23 = a[2] < a[3] ? a[2] : a[3];
            uint8_t h01 = b[0] > b[1] ? b[0] : b[1], h23 = b[2] > b[3] ? b[2] : b[3];
            tmin[tx] = l01 < l23 ? l01 : l23;
            tmax[tx] = h01 > h23 ? h01 : h23;
        }
    }
    /* 3x3 tile neighbourhood, separably and without branches so the loops vectorise: vertically
     * into a row padded by one tile at each end (repeating the edge tile), then horizontally. */
    uint8_t *nlo = det->scratch.nb_lo, *nhi = det->scratch.nb_hi, *tt = det->scratch.nb_t, *fl = det->scratch.nb_f;
    /* A tile spans 4 * factor samples of the grid where the floors were measured. */
    int rows = det->floor_rows, cols = det->floor_cols;
    if (det->floor_uniform) memset(fl, det->floors[0], (size_t)tw);
    for (int ty = 0; ty < th; ty++) {
        int ry = ty * TILE * factor / NAPA_REGION;
        const uint8_t *frow = det->floors + (size_t)(ry < rows ? ry : rows - 1) * cols;
        for (int tx = 0; tx < tw && !det->floor_uniform; tx++) {
            int rx = tx * TILE * factor / NAPA_REGION;
            fl[tx] = frow[rx < cols ? rx : cols - 1];
        }
        const uint8_t *lo_up = det->scratch.tile_min + (size_t)(ty > 0 ? ty - 1 : ty) * tw;
        const uint8_t *lo_mid = det->scratch.tile_min + (size_t)ty * tw;
        const uint8_t *lo_dn = det->scratch.tile_min + (size_t)(ty + 1 < th ? ty + 1 : ty) * tw;
        const uint8_t *hi_up = det->scratch.tile_max + (size_t)(ty > 0 ? ty - 1 : ty) * tw;
        const uint8_t *hi_mid = det->scratch.tile_max + (size_t)ty * tw;
        const uint8_t *hi_dn = det->scratch.tile_max + (size_t)(ty + 1 < th ? ty + 1 : ty) * tw;
        for (int tx = 0; tx < tw; tx++) {
            uint8_t l = lo_mid[tx], h = hi_mid[tx];
            l = lo_up[tx] < l ? lo_up[tx] : l;
            l = lo_dn[tx] < l ? lo_dn[tx] : l;
            h = hi_up[tx] > h ? hi_up[tx] : h;
            h = hi_dn[tx] > h ? hi_dn[tx] : h;
            nlo[tx + 1] = l;
            nhi[tx + 1] = h;
        }
        nlo[0] = nlo[1], nhi[0] = nhi[1], nlo[tw + 1] = nlo[tw], nhi[tw + 1] = nhi[tw];
        uint8_t any = 0;
        for (int tx = 0; tx < tw; tx++) {
            uint8_t l = nlo[tx + 1], h = nhi[tx + 1];
            l = nlo[tx] < l ? nlo[tx] : l;
            l = nlo[tx + 2] < l ? nlo[tx + 2] : l;
            h = nhi[tx] > h ? nhi[tx] : h;
            h = nhi[tx + 2] > h ? nhi[tx + 2] : h;
            /* A flat neighbourhood cannot hold a tag edge, so its threshold is 0 and no sample can fall below it. */
            uint8_t t = (uint8_t)(h - l) >= fl[tx] ? (uint8_t)(shadow ? l + ((h - l + 2) >> 2) : (l + h + 1) >> 1) : 0;
            tt[tx] = t;
            any |= t;
        }
        int y0 = ty * TILE;
        int y1 = y0 + TILE < lh ? y0 + TILE : lh;
        if (!any) continue; /* no contrast anywhere in this band: no dark samples, no runs */
        expand4(trow, tt, tw);
        memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw)); /* nothing past the row is dark */
        uint64_t *bits = det->scratch.row_bits;
        for (int y = y0; y < y1; y++) {
            dark_bits(L + (size_t)y * lw, trow, lw, bits, 0);
            int start = n;
            n = extract_runs(bits, lw, y, R, n);
            for (int i = start; i < n; i++) P[i] = i;
            if (prev_y == y - 1) {
                /* Two adjacent rows touch at most once per run of either. */
                size_t most = 2 * ((size_t)(prev_end - prev_start) + (size_t)(n - start));
                if (split && det->diag_n + most > det->diag_capacity) {
                    size_t cap = det->diag_capacity ? 2 * det->diag_capacity : 4096;
                    while (cap < det->diag_n + most) cap *= 2;
                    int32_t *p = (int32_t *)realloc(det->diag, cap * sizeof(int32_t));
                    if (p == NULL) return -1;
                    det->diag = p;
                    det->diag_capacity = cap;
                }
                if (split == 2 && det->neck_n + most > det->neck_capacity) {
                    size_t cap = det->neck_capacity ? 2 * det->neck_capacity : 4096;
                    while (cap < det->neck_n + most) cap *= 2;
                    int32_t *p = (int32_t *)realloc(det->neck, cap * sizeof(int32_t));
                    if (p == NULL) return -1;
                    det->neck = p;
                    if ((p = (int32_t *)realloc(det->neck_root, cap * sizeof(int32_t))) == NULL) return -1;
                    det->neck_root = p;
                    det->neck_capacity = cap;
                }
                if (split == 2) join_rows(&ctx, &contacts, prev_start, prev_end, start, n, 2, lw, lh, factor, shadow);
                else if (split) join_rows(&ctx, &contacts, prev_start, prev_end, start, n, 1, lw, lh, factor, shadow);
                else join_rows(&ctx, &contacts, prev_start, prev_end, start, n, 0, lw, lh, factor, shadow);
            }
            prev_y = y, prev_start = start, prev_end = n;
        }
    }
    return n;
}
static double median_legacy(double *v, int n) {
    int k = n / 2 - 1, lo = 0, hi = n - 1;
    while (lo < hi) {
        double pivot = v[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] < pivot) i++;
            while (v[j] > pivot) j--;
            if (i <= j) {
                double t = v[i];
                v[i++] = v[j];
                v[j--] = t;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    double upper = v[k + 1];
    for (int m = k + 2; m < n; m++) upper = v[m] < upper ? v[m] : upper;
    return 0.5 * (v[k] + upper);
}

/* These oracles retain literal byte arithmetic and sorted samples, independent of
 * production interpolation tables, pair_diffs and histogram accumulation. */
static double sample_literal(const image_view *im, double x, double y) {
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
static void sample_equal(double actual, double expected) {
    assert(memcmp(&actual, &expected, sizeof actual) == 0);
}
static void independent_samples(int has_avx2) {
    uint8_t bytes[10], before[10];
    memset(bytes, 0xa7, sizeof bytes);
    image_view im = {bytes + 1, 2, 2, 3, 0, NULL, 0, 0, 0};
    const double phases[] = {-0.0, 0.0, .125, .5, .875, .999};
    unsigned count = 0, points = 0;
    for (int a = 0; a < 256; a++) for (int b = 0; b < 256; b++) {
        bytes[1] = (uint8_t)a; bytes[2] = (uint8_t)b;
        bytes[4] = (uint8_t)(255 - a); bytes[5] = (uint8_t)(255 - b);
        memcpy(before, bytes, sizeof bytes);
        for (im.invert = 0; im.invert < 2; im.invert++) for (int k = 0; k < 6; k++) {
            double x = phases[k], y = phases[(k + 2) % 6];
            sample_equal(sample_bilinear(&im, x, y), sample_literal(&im, x, y)); count++;
        }
        assert(memcmp(bytes, before, sizeof bytes) == 0);
    }
    bytes[1] = 0; bytes[2] = 255; bytes[4] = 255; bytes[5] = 0;
    memcpy(before, bytes, sizeof bytes);
    double u[] = {-0.0, 0, -1, .999, 1, 2, NAN, INFINITY, -INFINITY};
    double v[] = {0, -0.0, 2, 1, .999, -1, INFINITY, -INFINITY, NAN};
    double H[9] = {1.1, .3, -.1, .7, 1.2, .6, .001, .002, 1}, out[9];
    for (im.invert = 0; im.invert < 2; im.invert++) for (int n = 0; n <= 9; n++) {
        for (int avx2 = 0; avx2 <= has_avx2; avx2++) {
            im.avx2 = avx2;
            sample_points(&im, H, u, v, n, out);
            for (int i = 0; i < n; i++) {
                vec2 p = project(H, u[i], v[i]);
                sample_equal(out[i], sample_literal(&im, p.x, p.y));
                if (avx2 == 0) points++;
            }
        }
        for (int i = 0; i < 9; i++) {
            sample_equal(sample_bilinear(&im, u[i], v[i]), sample_literal(&im, u[i], v[i])); count++;
        }
    }
    assert(memcmp(bytes, before, sizeof bytes) == 0);
    printf("%u independent scalar samples, %u independent projected samples passed\n", count, points);
}
static int compare_byte(const void *a, const void *b) {
    return (int)*(const uint8_t *)a - (int)*(const uint8_t *)b;
}
static int sorted_floor(uint8_t *values, size_t n, int minimum, double sigmas, int cap) {
    assert(n);
    qsort(values, n, 1, compare_byte);
    int floor = (int)(sigmas * values[(n - 1) / 2] / .954 + .5);
    if (floor > cap) floor = cap;
    return floor > minimum ? floor : minimum;
}
static void independent_floors(void) {
    const int heights[] = {1, 9, 57, 63, 64, 65, 129};
    const int extra_widths[] = {127, 128, 129, 193};
    const struct { int minimum; double sigmas; int cap; } settings[] = {
        {0, 6, 64}, {1, 7, 255}, {16, 0, 64}, {100, 6, 64}, {1, 1, 4}, {255, 7, 255}
    };
    unsigned calls = 0, regions = 0, unmeasured = 0, clipped = 0, nonuniform = 0, empty = 0;
    for (int wi = 1; wi <= 70; wi++) for (int hi = 0; hi < 7; hi++) for (int pattern = 0; pattern < 5; pattern++) {
        int w = wi <= 66 ? wi : extra_widths[wi - 67], h = heights[hi];
        size_t pixels = (size_t)w * h;
        uint8_t *owner = malloc(pixels + 38), *copy = malloc(pixels + 38);
        assert(owner && copy);
        uint8_t *image = owner + 19;
        memset(owner, 0xa7, pixels + 38);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            unsigned value = pattern == 0 ? 0 : pattern == 1 ? ((x & 1) ? 255 : 0) :
                pattern == 2 ? (unsigned)(x * 13 + y * 31) : pattern == 3 ?
                (unsigned)((x & 1) ? ((x / 64 + y / 64) % 3 ? 40 : 1) : 0) :
                (unsigned)((x & 1) ? (x / 2 * 17 + y * 7) % 96 : 0);
            image[(size_t)y * w + x] = (uint8_t)value;
        }
        memcpy(copy, owner, pixels + 38);
        int cols = (w + 63) / 64, rows = (h + 63) / 64, total = cols * rows;
        uint8_t guarded[50], want[12], values[256], all[2048];
        assert((size_t)total <= sizeof want && (size_t)total + 38 <= sizeof guarded);
        napa_detector det = {0}; det.floors = guarded + 19; det.floor_alloc = (size_t)total;
        for (int s = 0; s < 6; s++) {
            memset(guarded, 0xa7, sizeof guarded);
            size_t all_n = 0;
            for (int ry = 0; ry < rows; ry++) for (int rx = 0; rx < cols; rx++) {
                size_t n = 0;
                for (int y = ry * 64; y < h && y < (ry + 1) * 64; y += 8)
                    for (int x = rx * 64; x + 1 < w && x + 1 < (rx + 1) * 64; x += 2) {
                        int d = abs((int)image[(size_t)y * w + x + 1] - image[(size_t)y * w + x]);
                        values[n++] = (uint8_t)(d > 63 ? 63 : d);
                    }
                assert(all_n + n <= sizeof all); memcpy(all + all_n, values, n); all_n += n;
                want[ry * cols + rx] = (uint8_t)(n < 16 ? 0 :
                    sorted_floor(values, n, settings[s].minimum, settings[s].sigmas, settings[s].cap));
                unmeasured += n < 16;
            }
            int frame = all_n ? sorted_floor(all, all_n, settings[s].minimum, settings[s].sigmas, settings[s].cap) : settings[s].minimum;
            empty += all_n == 0;
            int uniform = 1;
            for (int i = 0; i < total; i++) {
                clipped += want[i] > frame;
                if (!want[i] || want[i] > frame) want[i] = (uint8_t)frame;
                uniform &= want[i] == want[0];
            }
            assert(contrast_floors(&det, image, w, h, settings[s].minimum, settings[s].sigmas, settings[s].cap) == frame);
            assert(det.floor_cols == cols && det.floor_rows == rows && det.floor_uniform == uniform);
            assert(memcmp(det.floors, want, (size_t)total) == 0);
            free(det.floor_hist); /* contrast_floors' per-row histograms */
            det.floor_hist = NULL, det.floor_hist_rows = 0;
            for (int i = 0; i < (int)sizeof guarded; i++) if (i < 19 || i >= 19 + total) assert(guarded[i] == 0xa7);
            assert(memcmp(owner, copy, pixels + 38) == 0);
            calls++; regions += (unsigned)total; nonuniform += !uniform;
        }
        free(copy); free(owner);
    }
    assert(unmeasured && clipped && nonuniform && empty);
    printf("%u independent floor cases, %u regional values; unmeasurable=%u clipped=%u nonuniform=%u empty=%u passed\n",
           calls, regions, unmeasured, clipped, nonuniform, empty);
}

static uint32_t seed = 83;
static uint32_t rnd(void) { return seed = seed * 1664525u + 1013904223u; }
/* map_row's table lookups against one per pixel, for every row length to 100 at every offset in a word, with random
 * tables; the bytes after the row stay as they were. */
static int map_row_oracle(void) {
    uint8_t lut[256], src[128], row[128];
    for (int n = 0; n <= 100; n++)
        for (int at = 0; at < 8; at++) {
            for (int k = 0; k < 256; k++) lut[k] = (uint8_t)rnd();
            for (int k = 0; k < 128; k++) src[k] = (uint8_t)(rnd() >> 8), row[k] = 7;
            map_row(src + at, lut, row, n);
            for (int k = 0; k < 128; k++)
                if (row[k] != (k < n ? lut[src[at + k]] : 7)) return 0;
        }
    return 1;
}
int main(void) {
    int widths[] = {1,2,3,4,15,16,17,63,64,65,127,128,129,29999,30000};
    for (int caseid=0; caseid<600; caseid++) {
        int w=widths[caseid%15], h=1+(int)(rnd()%17), nmax=((w+1)/2)*h+1;
        napa_detector *d=napa_create();
        int tw=(w+3)/4, th=(h+3)/4;
        if(!d || ensure_buffers(d,(size_t)w*h,(size_t)tw*th,(size_t)w,(size_t)nmax)) return 9;
        memset(d->level,0,(size_t)w*h+64);
        d->floors=malloc(1); d->floors[0]=caseid%32; d->floor_cols=d->floor_rows=d->floor_uniform=1;
        for (int i=0;i<w*h;i++) d->level[i]=(caseid%3==0)?(rnd()>>24):((rnd()>>(caseid%17))&1)*255;
        int n=threshold_legacy(d,w,h,1,0,caseid&1);
        if(n<0) return 10;
        napa_run *runs=malloc((n+1)*sizeof(napa_run)); int32_t *roots=malloc((n+1)*sizeof(int32_t));
        memcpy(runs,d->runs,n*sizeof(napa_run));
        for (int i=0;i<n;i++) roots[i]=find_root(d->parent,i);
        /* Ordinary labelling stores row-pair runs: expand them against the legacy runs' samples. */
        uint8_t *mask=calloc((size_t)w*h,1); napa_run *pr=malloc((size_t)(w*h+1)*sizeof(napa_run));
        int32_t *proots=malloc((size_t)(w*h+1)*sizeof(int32_t));
        for (int i=0;i<n;i++) memset(mask+(size_t)runs[i].y*w+runs[i].x0,1,(size_t)(runs[i].x1-runs[i].x0+1));
        for (int path=0;path<2;path++) {
            int nn;
            label_context ctx = label_context_for(d);
            label_contacts contacts = label_contacts_for(d);
#ifdef NAPA_SSSE3_DISPATCH
            if(path && __builtin_cpu_supports("popcnt")) nn=threshold_index_popcnt(&ctx,&contacts,w,h,1,0,caseid&1,0,(h+3)/4,0);
            else
#endif
            nn=threshold_index_generic(&ctx,&contacts,w,h,1,0,caseid&1,0,(h+3)/4,0);
            const napa_run *got=d->runs;
            if(!(caseid&1)) {
                if((nn=expand_row_pairs(d,mask,w,h,nn,pr,proots,"speed labels"))<0) return 13;
                got=pr;
            }
            if(nn!=n) return 10;
            for (int i=0;i<n;i++) {
                int root = caseid&1 ? find_root(d->parent,i) : proots[i];
                /* Thresholds and raster runs stay exact. Ordinary supported-corner cuts may
                 * partition an old component; shadow retains the original eight-connected graph.
                 * native_contact_kernels.c independently checks the new graph with pixel BFS. */
                if(runs[i].x0!=got[i].x0 || runs[i].x1!=got[i].x1 || runs[i].y!=got[i].y ||
                   root < 0 || root > i || roots[root] != roots[i] || ((caseid&1) && roots[i]!=root)) {
                    printf("label failure %d %d\n",caseid,i);return 11;
                }
            }
        }
        free(runs);free(roots);free(mask);free(pr);free(proots);napa_destroy(d);
    }
    napa_detector *probe=napa_create();
    if(probe==NULL) return 1;
    const int fused=FUSED_USABLE(probe);
    const int has_avx2=probe->avx2;
    napa_destroy(probe);
    uint8_t im[71*64]; for(int i=0;i<71*64;i++) im[i]=rnd()>>24;
    for(int t=0;t<10000;t++) {
        int k=t&1?11:15;
        int32_t x=(20<<16)+(rnd()&65535), y=(20<<16)+(rnd()&65535);
        int32_t dx=(int32_t)(rnd()%131071)-65535, dy=(int32_t)(rnd()%131071)-65535;
        uint32_t p[16]; profile_fixed(im,71,x,y,dx,dy,k,p);
        const int32_t x0=x,y0=y;
        for(int j=0;j<k;j++,x+=dx,y+=dy) {
            const uint8_t *q=im+(y>>16)*71+(x>>16);
            int fx=(x>>4)&4095,fy=(y>>4)&4095;
            int32_t a=(q[0]<<12)+(q[1]-q[0])*fx,b=(q[71]<<12)+(q[72]-q[71])*fx;
            if(p[j]!=((int64_t)a<<12)+(int64_t)(b-a)*fy) return 12;
        }
        if(fused&&(!fused_profile_agrees(im,71,x0,y0,dx,dy,k,0,p)||!fused_profile_agrees(im,71,x0,y0,dx,dy,k,1,p))) return 18;
#ifdef NAPA_NEON64_LE
        {
            const int32_t x1=(20<<16)+(rnd()&65535), y1=(20<<16)+(rnd()&65535);
            uint32_t p1[16]; profile_fixed(im,71,x1,y1,dx,dy,k,p1);
            if(!neon64_profile_agrees(im,71,x0,y0,x1,y1,dx,dy,k,0,p,p1)||
               !neon64_profile_agrees(im,71,x0,y0,x1,y1,dx,dy,k,1,p,p1)) return 19;
        }
#endif
        int n=2+2*(rnd()%34); double a[68],b[68];
        for(int i=0;i<n;i++) a[i]=b[i]=(rnd()%1024)*.25;
        if(median_even(a,n)!=median_legacy(b,n)) return 13;
        image_view view={im,64,64,71,t&1,NULL,0,0,0};
        double H[9]={1.1,.3,-10.0,.7,1.2,6.0,.001,.002,1},u[68],v[68],out[68];
        for(int i=0;i<n;i++) u[i]=(int)(rnd()%200)-100,v[i]=(int)(rnd()%200)-100;
        if (t % 5 == 0) u[0] = NAN;
        if (t % 7 == 0) v[1] = INFINITY;
        for (int avx2 = 0; avx2 <= has_avx2; avx2++) {
            view.avx2 = avx2;
            sample_points(&view,H,u,v,n,out);
            for(int i=0;i<n;i++) {vec2 p=project(H,u[i],v[i]);if(out[i]!=sample_bilinear(&view,p.x,p.y)) return 14;}
        }
    }
    /* The 28- and 36-value networks: few distinct levels force ties at the middle ranks, wide ones force order. */
    for (int t = 0; t < 40000; t++) {
        int n = t & 1 ? 36 : 28, levels = 2 + (t >> 1) % 600; double a[68], b[68];
        for (int i = 0; i < n; i++) a[i] = b[i] = (rnd() % levels) * .125;
        if (t % 97 == 0) for (int i = 0; i < n; i++) a[i] = b[i] = t % 2 ? i : n - i;
        if (median_even(a, n) != median_legacy(b, n)) return 15;
    }
    /* tag36h11's expanded rough index against a full scan: up to 5 errors, the closest code, lowest index on ties. */
    napa_detector *nd = napa_create_family("tag36h11");
    if (nd == NULL || !nd->fam.index5.expanded) return 16;
    for (int t = 0; t < 60000; t++) {
        const family_layout *L = &nd->fam;
        uint64_t c = L->codes[rnd() % (uint32_t)L->nrot];
        for (int f = (int)(rnd() % 8); f > 0; f--) c ^= (uint64_t)1 << (rnd() % 36);
        const int max_bits = (int)(rnd() % 6);
        int want = -1, want_d = max_bits + 1, d = -1;
        for (int i = 0; i < L->nrot; i++) {
            const int e = napa_popcount64(c ^ L->codes[i]);
            if (e < want_d) want = i, want_d = e;
        }
        if (nearest_code(nd, c, max_bits, &d) != want || (want >= 0 && d != want_d)) return 17;
    }
    napa_destroy(nd);
    if (!map_row_oracle()) return 18;
    independent_samples(has_avx2);
    independent_floors();
    light_plane_offdiag_parity();
#ifdef NAPA_NEON64_LE
    neon64_profile_edge_cases();
#endif
#ifdef NAPA_NEON64
    neon64_quad_sampling_oracle();
#endif
    puts("40000 median network cases match the quickselect; 60000 expanded-index reads match a full scan");
    puts("808 mapped rows match their table");
    puts("600 connectivity cases, generic/hardware paths; 10000 profile/median/paired sampling cases passed");
    return 0;
}
