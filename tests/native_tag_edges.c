/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Oracles for the NAPA_OPTION_FIT_TAG_EDGES kernels: the template against the public code tables, the Jacobian against
 * central differences, the per-line moment form of the normal equations against the explicit sum of J^T J, the misfit
 * test against its piece bounds, the support test against the outer sides' corner standard errors, the interior lines'
 * corners against a known homography and their standard errors against an explicit inverse, the clearance trace and
 * the three-ray room against brute-force tag-space sampling, open run sides against walked rays, the plan's axis
 * coverage, the screening fit, the lens frame's rays against central differences of the lens, the area estimator on
 * box-integrated blurred steps, each station and width-probe guard alone, a lens that leaves the tag straight, the
 * whole fit on exactly rendered tags (a warped plate among them), and the guards and constants a mutation run found
 * untested: profile bounds and cap, phase cancelling, twin width, crossing direction, width floor, weight cap, step
 * ridge, prior rows, segment end margin, mirrored frames, a solve heading behind the camera, a folding lens, the
 * agreement gate, substitution, including reads that share an ID, and a replacement table that
 * starts empty each frame; and that most of every outer side and of each axis' interior stations must be kept, that
 * segments too short for a station divide by nothing, and that rays starting in a cell of the other colour find no
 * room. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#ifdef __clang__ /* else clang may divide ahead of a guard, which sets the flags the assertions read */
#pragma STDC FENV_ACCESS ON
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <fenv.h>
#include <stdio.h>

static uint64_t state = 0x9e3779b97f4a7c15ull;
static double uniform(double lo, double hi) {
    state ^= state << 13, state ^= state >> 7, state ^= state << 17;
    return lo + (hi - lo) * (double)(state >> 11) / 9007199254740992.0;
}

static int check_templates(const family_layout *L) {
    napa_family_layout info;
    assert(napa_family_info("tag36h11", &info) == 0);
    for (int id = 0; id < info.ncodes; id++) {
        uint64_t code;
        signed char colour[10][10];
        edge_segment seg[EDGE_MAX_SEGMENTS];
        assert(napa_family_code("tag36h11", id, &code) == 0);
        tag_edge_template(L, id, colour);
        for (int v = -1; v <= 8; v++)
            for (int u = -1; u <= 8; u++) {
                int want = u < 0 || v < 0 || u > 7 || v > 7;
                for (int k = 0; k < info.nbits; k++)
                    if (info.x[k] == u && info.y[k] == v) want = (int)((code >> (info.nbits - 1 - k)) & 1);
                assert(colour[v + 1][u + 1] == want);
            }
        /* Every unit edge between unlike cells lies in exactly one segment, with the dark side's polarity. */
        const int n = tag_edge_segments(colour, seg);
        assert(n <= EDGE_MAX_SEGMENTS);
        int covered[EDGE_LINES][8] = {{0}};
        for (int g = 0; g < n; g++) {
            assert(seg[g].a0 < seg[g].a1 && (g == 0 || seg[g - 1].line <= seg[g].line));
            if (g && seg[g - 1].line == seg[g].line && seg[g - 1].a1 == seg[g].a0) assert(seg[g - 1].sigma != seg[g].sigma);
            for (int r = seg[g].a0; r < seg[g].a1; r++) covered[seg[g].line][r] = seg[g].sigma;
        }
        for (int line = 0; line < EDGE_LINES; line++)
            for (int r = 0; r < 8; r++) {
                const int c = line % 9;
                const int lo = line < 9 ? colour[r + 1][c] : colour[c][r + 1];
                const int hi = line < 9 ? colour[r + 1][c + 1] : colour[c + 1][r + 1];
                assert(covered[line][r] == (lo == hi ? 0 : hi == 0 ? 1 : -1));
            }
    }
    return info.ncodes;
}

static void random_frame(edge_frame *f, double skew) {
    double q[8];
    vec2 norm[4];
    for (;;) {
        const double cx = uniform(100, 300), cy = uniform(100, 300), side = uniform(40, 200), turn = uniform(-3.2, 3.2);
        const double c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-skew, skew)), y = 0.5 * side * (uy[k] + uniform(-skew, skew));
            q[2 * k] = cx + c * x - s * y, q[2 * k + 1] = cy + s * x + c * y;
        }
        if (tag_edge_frame(q, f, norm)) break;
    }
    f->lens = NULL;
}

static edge_row random_row(const edge_frame *f, int line, int sigma) {
    return (edge_row){uniform(-1.5, 1.5), uniform(-1.5, 1.5), sqrt(uniform(0.2, 3)), f->s * uniform(0.7, 1.4),
                      uniform(-1, 1), line, sigma};
}

/* Pixel residual of row r and its non-zero derivatives J at parameters at, from the moment form's terms and
 * pattern. */
static double tag_edge_residual(const edge_lines *ls, const double inset[2], const edge_row *r, double J[6],
                                int at[6]) {
    double u[4], coeff[6];
    const double res = tag_edge_terms(ls, inset, r, u);
    tag_edge_pattern(r->line, coeff, at);
    for (int k = 0; k < 6; k++) J[k] = coeff[k] * u[edge_pick[k]];
    return res;
}

static int check_jacobian(void) {
    int cases = 0;
    for (int trial = 0; trial < 400; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        const edge_row r = random_row(&f, (int)uniform(0, EDGE_LINES), trial & 1 ? 1 : -1);
        const double inset[2] = {uniform(-1, 1), uniform(-1, 1)};
        edge_lines ls;
        double J[6], Jd[EDGE_PARAMS] = {0};
        int at[6];
        tag_edge_lines(f.G, &ls);
        tag_edge_residual(&ls, inset, &r, J, at);
        for (int p = 0; p < 6; p++) Jd[at[p]] += J[p];
        for (int p = 0; p < EDGE_PARAMS; p++) {
            const double h = 1e-6 * (p < 8 ? 1 + fabs(f.G[p]) : 1);
            double value[2];
            for (int side = 0; side < 2; side++) {
                double G[9], shifted[2] = {inset[0], inset[1]};
                memcpy(G, f.G, sizeof G);
                if (p < 8) G[p] += side ? h : -h;
                else shifted[p - 8] += side ? h : -h;
                tag_edge_lines(G, &ls);
                value[side] = tag_edge_residual(&ls, shifted, &r, J, at);
            }
            const double numeric = (value[1] - value[0]) / (2 * h);
            assert(fabs(numeric - Jd[p]) <= 1e-6 * (1 + fabs(Jd[p])));
            cases++;
        }
    }
    return cases;
}

/* The moment form against sum_i w_i J_i^T J_i and -sum_i w_i J_i r_i, with Huber and Tukey weights and prior rows, of
 * every line or the interior ones alone. */
static int check_normal(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        edge_row rows[60];
        const int n = 52;
        for (int i = 0; i < 60; i++) rows[i] = random_row(&f, (int)uniform(0, EDGE_LINES), i >= n ? 0 : i & 1 ? 1 : -1);
        const double inset[2] = {uniform(-0.5, 0.5), uniform(-0.5, 0.5)}, sigma = uniform(0.03, 0.3);
        const int tukey = trial & 1, outer = trial & 2;
        const edge_cuts cuts = tag_edge_cuts(sigma);
        edge_lines ls;
        double A[EDGE_PARAMS][EDGE_PARAMS + 1], B[EDGE_PARAMS][EDGE_PARAMS + 1] = {{0}}, w[60];
        tag_edge_lines(f.G, &ls);
        tag_edge_normal(&ls, inset, rows, n, 60, sigma, tukey, outer, w, A);
        for (int i = 0; i < 60; i++) {
            if (!outer && rows[i].line % 9 % 8 == 0) continue;
            double J[6], Jd[EDGE_PARAMS] = {0};
            int at[6];
            const double r = tag_edge_residual(&ls, inset, &rows[i], J, at), omega = rows[i].root * rows[i].root;
            const double wi = i < n ? omega * tag_edge_robust(fabs(r) * rows[i].root, &cuts, tukey) : omega;
            if (i < n) assert(w[i] == wi);
            for (int p = 0; p < 6; p++) Jd[at[p]] += J[p];
            for (int p = 0; p < EDGE_PARAMS; p++) {
                for (int q = 0; q < EDGE_PARAMS; q++) B[p][q] += wi * Jd[p] * Jd[q];
                B[p][EDGE_PARAMS] -= wi * Jd[p] * r;
            }
        }
        double scale = 0;
        for (int p = 0; p < EDGE_PARAMS; p++) scale = fmax(scale, fabs(B[p][p]));
        for (int p = 0; p < EDGE_PARAMS; p++)
            for (int q = 0; q <= EDGE_PARAMS; q++) {
                assert(fabs(A[p][q] - B[p][q]) <= 1e-12 * scale);
                cases++;
            }
    }
    return cases;
}

/* A line of 32 stations (an outer side when outer, else an interior line of alternating 4-station segments of each
 * polarity) with residuals scattered at most `spread` about 0, weighted residuals in z. */
static int misfit_line(const edge_frame *f, edge_row *rows, double *z, int line, double spread) {
    const int outer = line % 9 == 0 || line % 9 == 8;
    for (int j = 0; j < 32; j++) {
        rows[j] = random_row(f, line, outer ? (line % 9 ? -1 : 1) : (j / 4) & 1 ? 1 : -1);
        rows[j].along = -0.99 + 1.98 * (j + 0.5) / 32;
        z[j] = uniform(-spread, spread) * rows[j].root;
    }
    return 32;
}

/* Each piece's median against its bound, 0.04 px (outer) or 0.1 px (interior) + 3 * 1.2533 sigma / sqrt(count): an outer
 * quarter (8 stations) or an interior polarity (16) moved just past it is unexplained, just short of it explained;
 * moving under half of a piece's stations (outliers the robust weights drop) or a piece of fewer than EDGE_MIN_PIECE
 * stations is not judged a misfit. */
static int check_explained(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[68];
        double z[68];
        random_frame(&f, 0.3);
        const int outer = trial & 1, line = outer ? (trial & 2 ? 8 : 9) : 1 + (int)uniform(0, 7) + 9 * (trial >> 1 & 1);
        const double sigma = uniform(0.03, 0.3), spread = 0.002;
        int n = misfit_line(&f, rows, z, line, spread);
        n += misfit_line(&f, rows + n, z + n, outer ? 4 : 0, spread);
        assert(tag_edge_explained(rows, n, z, sigma, EDGE_MIN_PIECE));
        const int piece = (int)uniform(0, outer ? 4 : 2), count = outer ? 8 : 16;
        const double bound = (outer ? 0.04 : 0.1) + 3 * 1.2533 * sigma / sqrt(count);
        for (int k = 0; k < 4; k++) {
            const double shift = (k & 1 ? 1 : -1) * bound * (k < 2 ? 1.01 + 2 * spread : 0.99 - 2 * spread);
            double moved[68];
            memcpy(moved, z, sizeof moved);
            int hit = 0;
            for (int j = 0; j < 32; j++)
                if (outer ? j / 8 == piece : (rows[j].sigma > 0) == piece) moved[j] += shift * rows[j].root, hit++;
            assert(hit == count);
            assert(tag_edge_explained(rows, n, moved, sigma, EDGE_MIN_PIECE) == (k >= 2));
            /* Fewer than half of the piece: the median stays put. */
            memcpy(moved, z, sizeof moved);
            for (int j = 0, m = 0; j < 32 && m < count / 2 - 1; j++)
                if (outer ? j / 8 == piece : (rows[j].sigma > 0) == piece) moved[j] += 10 * shift * rows[j].root, m++;
            assert(tag_edge_explained(rows, n, moved, sigma, EDGE_MIN_PIECE));
            cases += 2;
        }
        /* Three stations of their own polarity on another line: too few to judge, however far off, unless the floor is
         * the screening fit's. */
        for (int j = 0; j < 3; j++) {
            rows[n + j] = random_row(&f, 13, 1), rows[n + j].along = uniform(-0.9, 0.9);
            z[n + j] = 5 * rows[n + j].root;
        }
        assert(tag_edge_explained(rows, n + 3, z, sigma, EDGE_MIN_PIECE));
        assert(!tag_edge_explained(rows, n + 3, z, sigma, EDGE_PRE_PIECE));
        rows[n + 3] = random_row(&f, 13, 1), z[n + 3] = 5 * rows[n + 3].root;
        assert(!tag_edge_explained(rows, n + 4, z, sigma, EDGE_MIN_PIECE));
        /* Two of them, which the screening fit judges: one off, or both to opposite sides, is an occluded station;
         * both to one side a misfit. */
        for (int k = 0; k < 4; k++) {
            z[n] = (k & 1 ? 5 : 0.01) * rows[n].root, z[n + 1] = (k & 2 ? 5 : 0.01) * rows[n + 1].root;
            assert(tag_edge_explained(rows, n + 2, z, sigma, EDGE_PRE_PIECE) == (k < 3));
        }
        z[n] = -8 * rows[n].root;
        assert(tag_edge_explained(rows, n + 2, z, sigma, EDGE_PRE_PIECE));
        cases += 8;
    }
    return cases;
}

/* The support test against its bound: 32 stations along each outer side and an interior line, residuals within 2e-4
 * px of a straight run from e0 at one fitted corner to e1 at the other, so each side's own scale is the floor and the
 * corner's standard error is that floor times sqrt of its entry of (X^T W X)^-1, X = (1 - s, s) and W the stations'
 * root^2. A run reaching 2% past 4 of them (NAPA_EDGE_SUPPORT_SE, pinned) at a corner is unsupported, 2% short of
 * it supported, and on an interior line not judged. */
static int check_support(void) {
    static const int lines[5] = {0, 4, 8, 9, 17}, ends[5][2] = {{0, 3}, {0, 1}, {1, 2}, {0, 1}, {3, 2}};
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[5 * 32];
        double z[5 * 32], moved[5 * 32], s[5 * 32], m[3] = {0};
        vec2 corner[4];
        random_frame(&f, 0.3);
        assert(tag_edge_corners(f.G, f.H, corner));
        const int pick = (int)uniform(0, 5), outer = pick != 1, end = trial & 1;
        const double sigma = 1e3;
        for (int g = 0, i = 0; g < 5; g++)
            for (int j = 0; j < 32; j++, i++) {
                const double a = 0.3 + 7.4 * (j + uniform(0.2, 0.8)) / 32;
                const vec2 c0 = corner[ends[g][0]], c1 = corner[ends[g][1]];
                tag_edge_on_line(f.H, lines[g], a, &rows[i].x, &rows[i].y);
                rows[i].root = sqrt(uniform(0.2, 3)), rows[i].k = f.s, rows[i].along = (a - 4) * 0.25;
                rows[i].line = lines[g], rows[i].sigma = lines[g] % 9 ? -1 : 1;
                z[i] = uniform(-2e-4, 2e-4) * rows[i].root;
                s[i] = ((rows[i].x - c0.x) * (c1.x - c0.x) + (rows[i].y - c0.y) * (c1.y - c0.y)) /
                       ((c1.x - c0.x) * (c1.x - c0.x) + (c1.y - c0.y) * (c1.y - c0.y));
                if (g == pick) {
                    const double t = end ? s[i] : 1 - s[i], w = rows[i].root * rows[i].root;
                    m[0] += w * t * t, m[1] += w * t * (1 - t), m[2] += w * (1 - t) * (1 - t);
                }
            }
        /* The variance factor of the run's value at that corner, (X^T W X)^-1 there. */
        const double se = NAPA_EDGE_SIGMA_FLOOR * sqrt(m[2] / (m[0] * m[2] - m[1] * m[1]));
        for (int k = 0; k < 2; k++) {
            const double e = (k ? 0.98 : 1.02) * 4 * se * (trial & 2 ? 1 : -1);
            memcpy(moved, z, sizeof z);
            for (int i = 32 * pick; i < 32 * pick + 32; i++) moved[i] += e * (end ? s[i] : 1 - s[i]) * rows[i].root;
            assert(tag_edge_supported(rows, 5 * 32, moved, sigma, corner) == (k || !outer));
            cases++;
        }
        /* A quarter of the side 1 px off: outliers at scale 0.05, which leave it supported, a misfit at 1e3 (outer
         * sides only). The side cut to EDGE_MIN_PIECE stations 8 apart, all 0.3 px off, is unsupported; to one fewer,
         * not judged. */
        memcpy(moved, z, sizeof z);
        for (int i = 32 * pick; i < 32 * pick + 8; i++) moved[i] = rows[i].root;
        assert(tag_edge_supported(rows, 5 * 32, moved, 0.05, corner));
        assert(tag_edge_supported(rows, 5 * 32, moved, sigma, corner) == !outer);
        for (int cut = EDGE_MIN_PIECE; cut >= EDGE_MIN_PIECE - 1; cut--) {
            edge_row kept[5 * 32];
            int nk = 0;
            for (int i = 0; i < 5 * 32; i++)
                if (i / 32 != pick || (i % 8 == 0 && i % 32 / 8 < cut))
                    kept[nk] = rows[i], moved[nk++] = z[i] + (i / 32 == pick ? 0.3 * rows[i].root : 0);
            assert(tag_edge_supported(kept, nk, moved, sigma, corner) == (cut < EDGE_MIN_PIECE || !outer));
        }
        /* 20 of the side's stations 20 px off at scale 1, past the Tukey bound: dropped, they neither count nor widen
         * the side's own scale, so a run 2% past the bound on the other 12 is unsupported. */
        double km[3] = {0};
        for (int i = 32 * pick; i < 32 * pick + 32; i++)
            if (i % 8 < 3) {
                const double t = end ? s[i] : 1 - s[i], w = rows[i].root * rows[i].root;
                km[0] += w * t * t, km[1] += w * t * (1 - t), km[2] += w * (1 - t) * (1 - t);
            }
        const double run = 1.02 * 4 * NAPA_EDGE_SIGMA_FLOOR * sqrt(km[2] / (km[0] * km[2] - km[1] * km[1]));
        memcpy(moved, z, sizeof z);
        for (int i = 32 * pick; i < 32 * pick + 32; i++)
            moved[i] = i % 8 < 3 ? z[i] + run * (end ? s[i] : 1 - s[i]) * rows[i].root : 20 * rows[i].root;
        assert(tag_edge_supported(rows, 5 * 32, moved, 1, corner) == !outer);
        cases += 5;
    }
    return cases;
}

/* The interior lines' corners: stations exactly on the interior lines of a homography near the frame's (the outer ones
 * anywhere) put the corners where that homography does, to first order, and stations on the frame's own interior
 * lines leave them. */
static int check_disagreement(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[EDGE_LINES * 12];
        double G[9], H[9], Ai[EDGE_PARAMS][EDGE_PARAMS + 1], w[EDGE_LINES * 12], expected = 0;
        const double inset[2] = {0, 0}, eps = trial & 1 ? 0 : 0.002;
        vec2 corner[4], moved[4], fitted[4];
        edge_lines ls;
        int n = 0;
        random_frame(&f, 0.3);
        memcpy(G, f.G, sizeof G);
        for (int p = 0; p < 8; p++) G[p] += uniform(-eps, eps);
        assert(tag_edge_inverse(G, H) && tag_edge_corners(f.G, f.H, corner) && tag_edge_corners(G, H, moved));
        for (int k = 0; k < 4; k++) {
            fitted[k] = (vec2){f.c0x + f.s * corner[k].x, f.c0y + f.s * corner[k].y};
            expected = fmax(expected, f.s * vec_length(moved[k].x - corner[k].x, moved[k].y - corner[k].y));
        }
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 12; j++) {
                const double a = 0.2 + 7.6 * (j + 0.5) / 12;
                const int outer = line % 9 % 8 == 0;
                double x, y;
                tag_edge_on_line(outer ? f.H : H, line, a, &x, &y);
                if (outer) x += uniform(-0.05, 0.05), y += uniform(-0.05, 0.05);
                rows[n++] = (edge_row){x, y, 1, f.s, (a - 4) * 0.25, line, j & 1 ? 1 : -1};
            }
        tag_edge_lines(f.G, &ls);
        tag_edge_normal(&ls, inset, rows, n, n, 1e3, 0, 0, w, Ai);
        const double d = tag_edge_disagreement(&f, Ai, fitted);
        assert(fabs(d - expected) <= 0.03 * expected + 1e-9);
        cases++;
    }
    return cases;
}

/* Pixel corners of map G under frame f; 0 when there are none. */
static int pixel_corners(const edge_frame *f, const double G[9], vec2 out[4]) {
    double H[9];
    vec2 corner[4];
    if (!tag_edge_inverse(G, H) || !tag_edge_corners(G, H, corner)) return 0;
    for (int k = 0; k < 4; k++)
        if (!tag_edge_pixel(f, corner[k].x, corner[k].y, &out[k], NULL)) return 0;
    return 1;
}

/* The interior lines' corner standard errors, against an explicit inverse of the normal equations and central
 * differences of the mapped pixel corners, skewed tags and lenses included: located just under the robust scale where
 * the worst one is 0.5 px, not just above it. Without perspective, stations of one polarity across an axis
 * leave its shift free: they do not locate the corners, though the step they allow agrees with the fit. */
static int check_located(void) {
    const uint64_t saved = state;
    const napa_lens lens = {NAPA_LENS_BROWN_CONRADY, 420, 410, 200, 200, 0, {-0.3, 0.1}, 0, 0, NULL, NULL};
    int cases = 0, bent = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[EDGE_LINES * 6];
        double A[EDGE_PARAMS][EDGE_PARAMS + 1], inv[EDGE_PARAMS][EDGE_PARAMS], w[EDGE_LINES * 6], worst = 0;
        double g[4][2][EDGE_PARAMS] = {{{0}}};
        const double inset[2] = {0, 0}, eps = 1e-6;
        const int single = trial % 4 == 0;
        vec2 corner[4], fitted[4];
        edge_lines ls;
        lens_frame lf;
        int n = 0;
        random_frame(&f, single ? 0 : 0.6);
        if (trial % 4 == 1) {
            vec2 in[4], plane[4], norm[4];
            double q[8];
            assert(tag_edge_corners(f.G, f.H, corner));
            for (int k = 0; k < 4; k++) in[k] = (vec2){f.c0x + f.s * corner[k].x, f.c0y + f.s * corner[k].y};
            if (!lens_frame_build(&lens, in, &lf, plane)) continue;
            for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
            if (!tag_edge_frame(q, &f, norm)) continue;
            f.lens = &lf;
        }
        if (!tag_edge_corners(f.G, f.H, corner) || !pixel_corners(&f, f.G, fitted)) continue;
        bent += f.lens != NULL;
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 6 && line % 9 % 8 != 0; j++) {
                const double a = uniform(0.2, 7.8);
                const int sigma = (single && line >= 9) || j & 1 ? 1 : -1;
                double x, y;
                tag_edge_on_line(f.H, line, a, &x, &y);
                rows[n++] = (edge_row){x, y, uniform(0.5, 1.7), f.s, (a - 4) * 0.25, line, sigma};
            }
        tag_edge_lines(f.G, &ls);
        tag_edge_normal(&ls, inset, rows, n, n, 1e3, 0, 0, w, A);
        if (single) {
            assert(!tag_edge_located(&f, &ls, A, corner, NAPA_EDGE_SIGMA_FLOOR));
            assert(tag_edge_disagreement(&f, A, fitted) < 1e-3);
            cases++;
            continue;
        }
        for (int c = 0; c < EDGE_PARAMS; c++) {
            double B[EDGE_PARAMS][EDGE_PARAMS + 1], x[EDGE_PARAMS];
            memcpy(B, A, sizeof B);
            for (int p = 0; p < EDGE_PARAMS; p++) B[p][EDGE_PARAMS] = p == c;
            assert(solve_linear(&B[0][0], EDGE_PARAMS, x));
            for (int p = 0; p < EDGE_PARAMS; p++) inv[p][c] = x[p];
        }
        for (int p = 0; p < 8; p++)
            for (int sign = -1; sign <= 1; sign += 2) {
                double G[9];
                vec2 moved[4];
                memcpy(G, f.G, sizeof G);
                G[p] += sign * eps;
                assert(pixel_corners(&f, G, moved));
                for (int k = 0; k < 4; k++)
                    g[k][0][p] += sign * moved[k].x / (2 * eps), g[k][1][p] += sign * moved[k].y / (2 * eps);
            }
        for (int k = 0; k < 4; k++) {
            double var = 0;
            for (int c = 0; c < 2; c++)
                for (int p = 0; p < EDGE_PARAMS; p++)
                    for (int q = 0; q < EDGE_PARAMS; q++) var += g[k][c][p] * inv[p][q] * g[k][c][q];
            worst = fmax(worst, sqrt(var));
        }
        assert(tag_edge_located(&f, &ls, A, corner, 0.999 * 0.5 / worst));
        assert(!tag_edge_located(&f, &ls, A, corner, 1.001 * 0.5 / worst));
        cases++;
    }
    assert(bent > 40);
    state = saved;
    return cases;
}

/* Brute-force room along the frame ray from (x, y) stepping (ex, ey) per pixel: the first sample after `from`, `step`
 * px apart, in a cell other than `colour`, unknown or behind the camera. */
static double brute_clearance(const edge_frame *f, double x, double y, double ex, double ey, int colour, double from,
                              double step, double cap) {
    for (double t = from + step; t < cap; t += step) {
        double T[3];
        const double px = x + t * ex, py = y + t * ey;
        for (int r = 0; r < 3; r++) T[r] = f->G[3 * r] * px + f->G[3 * r + 1] * py + f->G[3 * r + 2];
        if (!(T[2] > 0)) return t;
        const double u = 4 + 4 * T[0] / T[2], v = 4 + 4 * T[1] / T[2];
        if (!(u >= -1 && u < 9 && v >= -1 && v < 9)) return t;
        if (f->colour[(int)floor(v) + 1][(int)floor(u) + 1] != colour) return t;
    }
    return cap;
}

/* Stations on random segments of sheared tags, half of them within 0.2 px of a cell boundary inside the segment (some
 * exactly on it), where a crossing of the other axis comes at once: the single-ray trace and tag_edge_room's three rays
 * against brute force on both sides. Like tag_edge_plan, stations keep reach + 0.5 px from the segment's ends, so
 * every ray starts between cells of the segment's two colours. */
static int check_clearance(const family_layout *L) {
    int cases = 0;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    for (int trial = 0; trial < 4000; trial++) {
        edge_frame f;
        random_frame(&f, 0.45);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int n = tag_edge_segments(f.colour, seg), g = (int)uniform(0, n);
        const int line = seg[g].line, c = line % 9;
        double l[3], x, y;
        tag_edge_line(f.G, line, l);
        double a = uniform(seg[g].a0, seg[g].a1);
        if (trial & 2 && seg[g].a1 - seg[g].a0 > 1) {
            /* A cell boundary inside the segment, then up to 0.2 px along the line either way. */
            const int at = seg[g].a0 + 1 + (int)uniform(0, seg[g].a1 - seg[g].a0 - 1);
            double xa, ya;
            tag_edge_on_line(f.H, line, at, &x, &y), tag_edge_on_line(f.H, line, at + 0.01, &xa, &ya);
            a = trial & 4 ? at : at + uniform(-0.2, 0.2) * 0.01 / (f.s * vec_length(xa - x, ya - y));
        }
        tag_edge_on_line(f.H, line, a, &x, &y);
        const double N = vec_length(l[0], l[1]);
        edge_ray r;
        assert(tag_edge_ray(&f, x, y, seg[g].sigma * l[0] / N, seg[g].sigma * l[1] / N, &r));
        const double reach = uniform(0.75, 3), hmax = uniform(3, 6), cap = 40;
        double x0, y0, x1, y1;
        tag_edge_on_line(f.H, line, seg[g].a0, &x0, &y0), tag_edge_on_line(f.H, line, seg[g].a1, &x1, &y1);
        if (f.s * fmin(vec_length(x - x0, y - y0), vec_length(x - x1, y - y1)) < reach + 0.5) continue;
        const int along = (int)floor(a);
        const int dark = seg[g].sigma > 0 ? c : c - 1, light = seg[g].sigma > 0 ? c - 1 : c;
        const edge_run run = {0, 0, 2 * reach - 1, reach, hmax, line, seg[g].sigma, 0, {dark, light}, {0, 0}, 1};
        const edge_row p = {x, y, 0, 0, (a - 4) * 0.25, line, seg[g].sigma};
        double room[2];
        for (int side = 0; side < 2; side++) {
            const double ex = side ? -r.ex : r.ex, ey = side ? -r.ey : r.ey;
            const int across = run.across[side];
            double T0[3], T1[3];
            for (int k = 0; k < 3; k++) {
                T0[k] = f.G[3 * k] * x + f.G[3 * k + 1] * y + f.G[3 * k + 2];
                T1[k] = f.G[3 * k] * ex + f.G[3 * k + 1] * ey;
            }
            const double traced = tag_edge_clearance(&f, T0, T1, line < 9 ? across : along, line < 9 ? along : across,
                                                     side, cap);
            const double brute = brute_clearance(&f, x, y, ex, ey, side, 0, 0.01, cap);
            /* Earlier only where the ray clips a cell corner between two samples: 1e-5 px samples find it. */
            assert(traced <= brute + 1e-9);
            assert(traced > brute - 0.01 - 1e-9 ||
                   brute_clearance(&f, x, y, ex, ey, side, traced, 1e-5, cap) < traced + 0.01);
            cases++;
        }
        tag_edge_room(&f, &run, &p, &r, room);
        for (int side = 0; side < 2; side++) {
            const double ex = side ? -r.ex : r.ex, ey = side ? -r.ey : r.ey;
            const double aside = fmax(reach, tag_edge_twin(run.w, r.nx, r.ny)); /* both twins' profiles too */
            double least = hmax + reach;
            for (int ray = -1; ray <= 1; ray++)
                least = fmin(least, brute_clearance(&f, x + ray * aside * r.tx, y + ray * aside * r.ty, ex, ey, side, 0,
                                                    0.01, hmax + reach));
            assert(room[side] <= least - reach + 1e-9 && room[side] > least - reach - 0.01 - 1e-9);
        }
    }
    return cases;
}

/* An open run side is exact: every clearance ray of every planned station on it (the three per side that
 * tag_edge_room casts) walks to cap. Edge widths 0.7-4 px on frames of 40-200 px tags; both answers occur. */
static int check_open(const family_layout *L, int counts[2]) {
    int cases = 0;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    static edge_row plan[EDGE_MAX_STATIONS];
    counts[0] = counts[1] = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        int interior[2];
        random_frame(&f, 0.45);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const double wx = uniform(0.7, 4), wy = uniform(0.7, 4), cov[3] = {wx * wx, 0, wy * wy};
        const int nseg = tag_edge_segments(f.colour, seg);
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        for (int g = 0, idx = 0; g < nseg; g++)
            for (int j = 0; j < run[g].count; j++, idx++) {
                const edge_run *r = &run[g];
                const edge_row *p = &plan[idx];
                edge_ray e;
                assert(tag_edge_ray(&f, p->x, p->y, r->mx, r->my, &e));
                for (int side = 0; side < 2; side++) {
                    counts[r->open[side]]++;
                    if (!r->open[side]) continue;
                    double T1[3];
                    for (int k = 0; k < 3; k++)
                        T1[k] = (side ? -1 : 1) * (f.G[3 * k] * e.ex + f.G[3 * k + 1] * e.ey);
                    const double cap = r->hmax + r->reach;
                    for (int ray = -1; ray <= 1; ray++) {
                        const double aside = tag_edge_aside(r->w, e.nx, e.ny);
                        const double sx = p->x + ray * aside * e.tx, sy = p->y + ray * aside * e.ty;
                        double T[3];
                        for (int k = 0; k < 3; k++) T[k] = f.G[3 * k] * sx + f.G[3 * k + 1] * sy + f.G[3 * k + 2];
                        assert(T[2] > 0);
                        const int along = ray ? (int)floor(4 + 4 * T[p->line < 9 ? 1 : 0] / T[2]) : (int)floor(4 + 4 * p->along);
                        const int across = r->across[side];
                        assert(tag_edge_clearance(&f, T, T1, p->line < 9 ? across : along, p->line < 9 ? along : across,
                                                  side, cap) == cap);
                        cases++;
                    }
                }
            }
    }
    assert(counts[0] > 0 && counts[1] > 0);
    /* Rays reaching cells outside -1..8 (unknown) are never open: a run stretched past the template's ends. */
    for (int trial = 0; trial < 50; trial++) {
        edge_frame f;
        random_frame(&f, 0.2);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg), g = (int)uniform(0, nseg);
        const double cov[3] = {1, 0, 1};
        int interior[2];
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        double s0[2], s1[2];
        tag_edge_on_line(f.H, seg[g].line, -2.5, &s0[0], &s0[1]);
        tag_edge_on_line(f.H, seg[g].line, 10.5, &s1[0], &s1[1]);
        run[g].across[0] = run[g].across[1] = seg[g].line % 9 - (seg[g].line % 9 > 0);
        assert(!tag_edge_open(&f, &run[g], s0, s1, 0, 3) && !tag_edge_open(&f, &run[g], s0, s1, 1, 3));
        cases++;
    }
    return cases;
}

/* Interior stations per tag axis: an edge wider than NAPA_EDGE_INTERIOR_WIDTH cells across one family of lines leaves
 * that axis none (its shift would be held by perspective alone), and the fit keeps the given corners. */
static int check_axis_coverage(const family_layout *L) {
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    static edge_row plan[EDGE_MAX_STATIONS];
    int cases = 0;
    for (int trial = 0; trial < 100; trial++) {
        edge_frame f;
        int interior[2];
        random_frame(&f, 0.1);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg), wide = trial & 1;
        /* Width 0.75 cell across the lines of axis `wide`, 0.5 px across the others: cov = sum of w^2 n n^T. */
        double cov[3] = {0, 0, 0};
        for (int k = 0; k < 2; k++) {
            double l[3];
            tag_edge_line(f.G, 4 + 9 * k, l);
            const double N = vec_length(l[0], l[1]), nx = l[0] / N, ny = l[1] / N, w = k == wide ? 0.1875 * f.s : 0.5;
            cov[0] += w * w * nx * nx, cov[1] += w * w * nx * ny, cov[2] += w * w * ny * ny;
        }
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        int n = 0;
        for (int g = 0; g < nseg; g++) n += run[g].count;
        assert(n > 0 && interior[wide] == 0 && interior[!wide] > 0);
        cases++;
    }
    return cases;
}

/* Through a Brown-Conrady and a fisheye lens, at random frame points of random tags: n is normal to the image of the
 * line with frame normal m, a frame step along m moves the pixel 1 / k across it, and e and t step the frame one pixel
 * along n and along the tangent. Central differences of lens_from_plane. */
static int check_lens_rays(void) {
    int cases = 0;
    for (int model = NAPA_LENS_BROWN_CONRADY; model <= NAPA_LENS_FISHEYE; model++) {
        napa_lens L = {model, 420, 410, 320, 240, 0, {0}, 0, 0, NULL, NULL};
        L.k[0] = model == NAPA_LENS_FISHEYE ? 0.05 : -0.3, L.k[1] = model == NAPA_LENS_FISHEYE ? -0.01 : 0.1;
        for (int trial = 0; trial < 100; trial++) {
            const double cx = uniform(150, 490), cy = uniform(100, 380), side = uniform(40, 140);
            const double turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
            static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
            vec2 in[4], plane[4];
            double q[8];
            for (int k = 0; k < 4; k++) {
                const double x = 0.5 * side * (ux[k] + uniform(-0.2, 0.2));
                const double y = 0.5 * side * (uy[k] + uniform(-0.2, 0.2));
                in[k] = (vec2){cx + c * x - s * y, cy + s * x + c * y};
            }
            lens_frame lf;
            edge_frame f;
            vec2 norm[4];
            assert(lens_frame_build(&L, in, &lf, plane));
            for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
            if (!tag_edge_frame(q, &f, norm)) continue;
            f.lens = &lf;
            const double x = uniform(-1, 1), y = uniform(-1, 1), normal = uniform(-3.2, 3.2), h = 1e-6;
            const double mx = cos(normal), my = sin(normal);
            edge_ray r;
            vec2 a, b;
            assert(tag_edge_ray(&f, x, y, mx, my, &r));
            /* Along the line (frame direction (-my, mx)) the pixel moves along the tangent, normal to n. */
            assert(tag_edge_pixel(&f, x - h * my, y + h * mx, &a, NULL));
            assert(tag_edge_pixel(&f, x + h * my, y - h * mx, &b, NULL));
            assert(fabs((b.x - a.x) * r.nx + (b.y - a.y) * r.ny) <= 1e-6 * vec_length(b.x - a.x, b.y - a.y));
            assert(tag_edge_pixel(&f, x - h * mx, y - h * my, &a, NULL));
            assert(tag_edge_pixel(&f, x + h * mx, y + h * my, &b, NULL));
            assert(fabs(((b.x - a.x) * r.nx + (b.y - a.y) * r.ny) / (2 * h) - r.k) <= 1e-6 * r.k);
            const double step[2][2] = {{r.ex, r.ey}, {r.tx, r.ty}}, want[2][2] = {{r.nx, r.ny}, {-r.ny, r.nx}};
            for (int d = 0; d < 2; d++) {
                const double g = 1e-3;
                assert(tag_edge_pixel(&f, x - g * step[d][0], y - g * step[d][1], &a, NULL) &&
                       tag_edge_pixel(&f, x + g * step[d][0], y + g * step[d][1], &b, NULL));
                assert(fabs((b.x - a.x) / (2 * g) - want[d][0]) <= 1e-6);
                assert(fabs((b.y - a.y) / (2 * g) - want[d][1]) <= 1e-6);
            }
            cases++;
        }
    }
    return cases;
}

/* A straight step through (ex, ey) with unit normal (nx, ny) toward dark, box-integrated over each pixel after a
 * Gaussian blur of sd sigma (0: sharp). */
static void render_step(uint8_t *img, int w, int h, double ex, double ey, double nx, double ny, double sigma) {
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double cover = 0;
            for (int j = 0; j < 16; j++)
                for (int i = 0; i < 16; i++) {
                    const double d = (x - 0.5 + (i + 0.5) / 16 - ex) * nx + (y - 0.5 + (j + 0.5) / 16 - ey) * ny;
                    cover += sigma > 0 ? 0.5 * (1 + erf(d / (sigma * sqrt(2.0)))) : d > 0;
                }
            img[y * w + x] = (uint8_t)floor(235 - 210 * cover / 256 + 0.5);
        }
}

/* The area estimate is exact for a step under any symmetric blur only when its window holds the whole blur. The
 * window of half the measured width plus 0.5 px, snapped outward to samples, clips Gaussian tails: on continuous
 * profiles that alone leaves 0.016 px at sd 1 and 0.07 px at sd 3, depending on sample phase, and bilinear sampling
 * of sharp box-integrated pixels adds its own phase error. The bounds pin those measured errors. */
static int check_estimator(double worst[2], double mean[2]) {
    enum { W = 48 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    int count[2] = {0, 0};
    worst[0] = worst[1] = mean[0] = mean[1] = 0;
    for (int trial = 0; trial < 240; trial++) {
        const int blurred = trial >= 40;
        const double sigma = blurred ? uniform(0.5, 3) : 0, turn = uniform(-3.2, 3.2);
        const double nx = cos(turn), ny = sin(turn), ex = W / 2 + uniform(-0.5, 0.5), ey = W / 2 + uniform(-0.5, 0.5);
        render_step(img, W, W, ex, ey, nx, ny, sigma);
        const double shift = uniform(-0.4, 0.4), w = sqrt(1 + 6.28 * sigma * sigma);
        const double hmax = 1.5 * w + 1.5 > 3 ? 1.5 * w + 1.5 : 3;
        const int half = (int)floor(hmax / NAPA_EDGE_STEP);
        double e, weight;
        assert(tag_edge_measure(&im, ex - shift * nx, ey - shift * ny, nx, ny, half, half, w, 10, &e, &weight));
        assert(weight > 0);
        const double err = fabs(e - shift);
        if (err > worst[blurred]) worst[blurred] = err;
        mean[blurred] += err, count[blurred]++;
    }
    mean[0] /= count[0], mean[1] /= count[1];
    /* Sharp steps: 0.025 worst and 0.010 mean with twin profiles, 0.065 and 0.019 with one (pixel phase). */
    assert(worst[0] < 0.034 && mean[0] < 0.011 && worst[1] < 0.09 && mean[1] < 0.025);
    return count[0] + count[1];
}

/* Cells the payload's print moves along (1, 1) / sqrt(2) at the tag centre, by sin(pi u / 8) sin(pi v / 8) over it: a
 * warped plate seen obliquely, its border flat and exact. */
static double plate_bump;

/* Tag `id` with cell coordinates (u, v) at image point H (u, v), area-sampled 8x8 per pixel, then blurred with a
 * Gaussian of sd sx along x and sy along y, scaled by gain and clipped; the payload moved by plate_bump. */
static void render_tag(const family_layout *L, int id, const double H[9], uint8_t *img, int w, int h, double sx,
                       double sy, double gain) {
    static double light[256 * 256], tmp[256 * 256];
    signed char colour[10][10];
    double G[9];
    tag_edge_template(L, id, colour);
    adjugate3(H, G);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double sum = 0;
            for (int j = 0; j < 8; j++)
                for (int i = 0; i < 8; i++) {
                    const double px = x - 0.5 + (i + 0.5) / 8, py = y - 0.5 + (j + 0.5) / 8;
                    const double tw = G[6] * px + G[7] * py + G[8];
                    const double u0 = (G[0] * px + G[1] * py + G[2]) / tw, v0 = (G[3] * px + G[4] * py + G[5]) / tw;
                    const double bump = u0 > 0 && u0 < 8 && v0 > 0 && v0 < 8
                                            ? plate_bump * sin(0.39269908169872414 * u0) * sin(0.39269908169872414 * v0)
                                            : 0;
                    const double u = u0 - 0.7071067811865476 * bump, v = v0 - 0.7071067811865476 * bump;
                    const int cu = (int)floor(u), cv = (int)floor(v);
                    sum += cu < -1 || cu > 8 || cv < -1 || cv > 8 || colour[cv + 1][cu + 1];
                }
            light[y * w + x] = 30 + 200 * sum / 64;
        }
    for (int pass = 0; pass < 2; pass++) {
        const double sigma = pass ? sy : sx;
        double k[25], ks = 0;
        if (!(sigma > 0)) continue;
        for (int i = -12; i <= 12; i++) ks += k[i + 12] = exp(-0.5 * i * i / (sigma * sigma));
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                double sum = 0;
                for (int i = -12; i <= 12; i++) {
                    const int xx = pass ? x : (x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i);
                    const int yy = pass ? (y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i) : y;
                    sum += k[i + 12] * light[yy * w + xx];
                }
                tmp[y * w + x] = sum / ks;
            }
        memcpy(light, tmp, sizeof(double) * (size_t)(w * h));
    }
    for (int i = 0; i < w * h; i++) {
        const double v = gain * light[i];
        img[i] = (uint8_t)(v >= 255 ? 255 : floor(v + 0.5));
    }
}

/* Worst corner error of the fits that pass, over 6 random tags: NAPA corners each 0.15 px off at random, then all moved
 * by shift px along x; pixels get uniform noise of +-noise grey levels. cover 1 paints the payload grey, cover 2 all of
 * it but the cell row 6 <= v < 7, which leaves few interior edges, often of one polarity only. */
static double fit_error(const family_layout *L, double sigma, double gain, int cover, double shift, double noise,
                        int *fitted_count) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    double worst = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        double q[8], H[9];
        vec2 sq[4];
        const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.15, 0.15)), y = 0.5 * side * (uy[k] + uniform(-0.15, 0.15));
            sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        /* Cells: square_to_quad maps [0, 1]^2, so scale it to [0, 8]^2. */
        square_to_quad(sq, H);
        for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
        render_tag(L, id, H, img, W, W, sigma, sigma, gain);
        if (cover) {
            double G[9];
            adjugate3(H, G);
            for (int y = 0; y < W; y++)
                for (int x = 0; x < W; x++) {
                    const double tw = G[6] * x + G[7] * y + G[8], u = (G[0] * x + G[1] * y + G[2]) / tw,
                                 v = (G[3] * x + G[4] * y + G[5]) / tw;
                    const int kept = cover == 2 && v > 5.6 && v < 7.4;
                    if (u > 0.6 && u < 7.4 && v > 0.6 && v < 7.4 && !kept) img[y * W + x] = 128;
                }
        }
        for (int i = 0; noise > 0 && i < W * W; i++) {
            const double v = img[i] + uniform(-noise, noise);
            img[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : floor(v + 0.5));
        }
        napa_detection d = {id, 0, 0, {0}};
        for (int k = 0; k < 8; k++) d.corners[k] = q[k] + uniform(-0.15, 0.15) + (k & 1 ? 0 : shift);
        vec2 out[4];
        const double black = gain * 30, white = gain * 230 < 255 ? gain * 230 : 255;
        if (!fit_tag_edges(L, &im, &d, black, white, 20, out)) continue;
        (*fitted_count)++;
        for (int k = 0; k < 4; k++) {
            const double e = vec_length(out[k].x - q[2 * k], out[k].y - q[2 * k + 1]);
            if (e > worst) worst = e;
        }
    }
    return worst;
}

/* Whether the screening fit accepts a rendered tag (blur 1 px, side 90-150 px) whose given corners are all moved by shift
 * px along x (plus 0.15 px at random), from the stations the fit would screen, whose raw weights it leaves as it found
 * them. The first `off` of the two stations on the first quarter of side u = 0 read 0.5 px off it. */
static int screened(const family_layout *L, double shift, int off) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    const int id = (int)uniform(0, L->ncodes);
    double H[9], cov[3];
    vec2 sq[4], norm[4], corner[4];
    const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    for (int k = 0; k < 4; k++) {
        const double x = 0.5 * side * ux[k], y = 0.5 * side * uy[k];
        sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
    }
    square_to_quad(sq, H);
    for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
    render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
    napa_detection d = {id, 0, 0, {0}};
    for (int k = 0; k < 4; k++) {
        d.corners[2 * k] = sq[k].x + uniform(-0.15, 0.15) + shift;
        d.corners[2 * k + 1] = sq[k].y + uniform(-0.15, 0.15);
    }
    static edge_row rows[EDGE_MAX_STATIONS + EDGE_PRIORS], pre[EDGE_PRE_ROWS + EDGE_PRIORS];
    static double z[EDGE_MAX_STATIONS], w[EDGE_MAX_STATIONS], raw[EDGE_PRE_ROWS];
    edge_frame f;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    int interior[2], m = 0;
    assert(tag_edge_frame(d.corners, &f, norm));
    f.lens = NULL;
    tag_edge_template(L, id, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    assert(tag_edge_width_model(&f, &im, 30, 230, cov));
    tag_edge_plan(&f, seg, nseg, cov, run, rows, interior);
    for (int g = 0, idx = 0; g < nseg; g++)
        for (int j = 0; j < run[g].count; j++, idx++)
            if (idx % NAPA_EDGE_PRE_EVERY == 0 && tag_edge_station(&f, &im, &run[g], &rows[idx], 10, &pre[m]))
                raw[m] = pre[m].root, m++;
    assert(m >= EDGE_PRE_MIN && tag_edge_corners(f.G, f.H, corner));
    edge_lines ls;
    int quarter = 0;
    tag_edge_lines(f.G, &ls);
    for (int i = 0; i < m; i++)
        if (pre[i].line == 0 && pre[i].along < -0.5 && quarter++ < off)
            pre[i].x += 0.5 / f.s * ls.n[0][0], pre[i].y += 0.5 / f.s * ls.n[0][1];
    assert(quarter == 2);
    const int accepted = tag_edge_screened(&f, pre, m, raw, norm, &d, z, w);
    for (int i = 0; i < m; i++) assert(pre[i].root == raw[i]);
    return accepted;
}

/* Corners 0.15 px off pass and 1.6 px off fail, by their move. A quarter side whose two stations both read off it
 * fails, unexplained; one of them, an occluder the full fit sees as a few stations of many, does not. */
static int check_screen(const family_layout *L) {
    int cases = 0;
    for (int trial = 0; trial < 6; trial++) {
        assert(screened(L, 0, 0) && !screened(L, 1.6, 0));
        assert(screened(L, 0, 1) && !screened(L, 0, 2));
        cases += 4;
    }
    return cases;
}

/* Stations scattered over several half sides, at most one per piece so that no misfit is judged: where the solve
 * fails (a step behind the camera, which can leave the corners as given and so unmoved), the screen does too. */
static int check_screen_solve(void) {
    int cases = 0, unmoved = 0;
    for (int trial = 0; trial < 400; trial++) {
        edge_frame f, g;
        edge_row pre[EDGE_LINES * 4 + 8], rows[EDGE_LINES * 4 + 8];
        double raw[EDGE_LINES * 4], z[EDGE_LINES * 4], w[EDGE_LINES * 4], inset[2] = {0, 0};
        vec2 norm[4], corner[4];
        int m = 0;
        random_frame(&f, 0.2);
        assert(tag_edge_corners(f.G, f.H, norm));
        for (int line = 0; line < EDGE_LINES; line++)
            for (int p = 0; p < (line % 9 % 8 ? 2 : 4); p++, m++) {
                const double a = line % 9 % 8 ? uniform(0.3, 7.7) : 2 * p + uniform(0.2, 1.8);
                double x, y;
                tag_edge_on_line(f.H, line, a, &x, &y);
                raw[m] = uniform(1, 3);
                pre[m] = (edge_row){x + uniform(-5, 5), y + uniform(-5, 5), raw[m], f.s, (a - 4) * 0.25, line,
                                    p & 1 ? 1 : -1};
            }
        memcpy(rows, pre, sizeof rows), memcpy(corner, norm, sizeof corner);
        g = f;
        tag_edge_weigh(rows, m, norm, f.s, z);
        if (tag_edge_solve(&g, rows, m, inset, corner, z, w)) continue;
        napa_detection d = {0, 0, 0, {0}};
        for (int k = 0; k < 4; k++)
            d.corners[2 * k] = f.c0x + f.s * norm[k].x, d.corners[2 * k + 1] = f.c0y + f.s * norm[k].y;
        assert(!tag_edge_screened(&f, pre, m, raw, norm, &d, z, w));
        unmoved += !memcmp(corner, norm, sizeof corner);
        cases++;
    }
    assert(unmoved > 0);
    return cases;
}

/* A clean step is measured; a thin dark line in its light plateau, a second edge in reach, makes the profile cross its
 * mid level three times and the station is dropped. */
static int check_second_edge(void) {
    enum { W = 48 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    int cases = 0;
    for (int trial = 0; trial < 40; trial++) {
        const double ex = W / 2 + uniform(-0.5, 0.5), gap = uniform(1.5, 2.5);
        double e, weight;
        render_step(img, W, W, ex, W / 2, 1, 0, 0.7);
        assert(tag_edge_measure(&im, ex, W / 2, 1, 0, 8, 8, 2, 10, &e, &weight));
        for (int y = 0; y < W; y++) img[y * W + (int)floor(ex - gap)] = 40;
        assert(!tag_edge_measure(&im, ex, W / 2, 1, 0, 8, 8, 2, 10, &e, &weight));
        cases++;
    }
    return cases;
}

/* The station guards, each alone on a sharp step 0.6 px into the dark side of the station (or 0.3 px before it): a
 * light side of one plateau sample (two measure), a window reaching before the profile (room for it measures), a
 * contrast under min_delta, an edge 2 px from its station (past NAPA_EDGE_MAX_OFFSET_PX plus half its width; 1.2 px
 * measures), and a fitted slope that does not fall (a light bump before the step), which would place the window
 * outside the profile (the sanitizers catch the read). Last, an edge with a shoulder and a dark halo whose only
 * samples between 15% and 85% of the step, 175 and 150, both lie before the crossing: the line through them gives a
 * window of 10 samples, where the steeper pair about the crossing would give 6. */
static int check_station_guards(void) {
    enum { W = 48 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    const double x = W / 2, y = W / 2;
    double e, weight;
    render_step(img, W, W, x + 0.6, y, 1, 0, 0);
    assert(!tag_edge_measure(&im, x, y, 1, 0, 2, 8, 1, 10, &e, &weight));
    assert(tag_edge_measure(&im, x, y, 1, 0, 3, 8, 1, 10, &e, &weight) && fabs(e - 0.6) < 0.05);
    assert(!tag_edge_measure(&im, x, y, 1, 0, 3, 8, 1, 211, &e, &weight));
    render_step(img, W, W, x - 0.3, y, 1, 0, 0);
    assert(!tag_edge_measure(&im, x, y, 1, 0, 3, 8, 1, 10, &e, &weight));
    assert(tag_edge_measure(&im, x, y, 1, 0, 6, 8, 1, 10, &e, &weight) && fabs(e + 0.3) < 0.05);
    render_step(img, W, W, x + 2, y, 1, 0, 0);
    assert(!tag_edge_measure(&im, x, y, 1, 0, 8, 8, 1, 10, &e, &weight));
    render_step(img, W, W, x + 1.2, y, 1, 0, 0);
    assert(tag_edge_measure(&im, x, y, 1, 0, 8, 8, 1, 10, &e, &weight) && fabs(e - 1.2) < 0.05);
    static const uint8_t bump[24] = {220, 220, 220, 220, 220, 220, 220, 220, 220, 220, 177, 203,
                                     196, 20,  20,  20,  20,  20,  20,  20,  20,  20,  20,  20};
    const image_view row = {img, 24, 3, 24, 0, NULL, 0, 0, 0};
    for (int r = 0; r < 3; r++) memcpy(img + 24 * r, bump, sizeof bump);
    assert(!tag_edge_measure(&row, 10, 1, 1, 0, 8, 8, 1, 10, &e, &weight));
    static const uint8_t shoulder[24] = {220, 220, 220, 220, 220, 220, 220, 220, 220, 200, 150, 0,
                                         40,  60,  60,  60,  60,  60,  60,  60,  60,  60,  60,  60};
    for (int r = 0; r < 3; r++) memcpy(img + 24 * r, shoulder, sizeof shoulder);
    assert(tag_edge_measure(&row, 10.5, 1, 1, 0, 8, 8, 1.5, 10, &e, &weight));
    assert(fabs(e + 1) < 1e-9 && fabs(weight - 162.5 * 162.5 / (0.25 * 10)) < 1e-6);
    return 9;
}

/* Profiles stay inside [0, w - 1) x [0, h - 1): one starting before the image or ending on its last column is refused.
 * Twin profiles (edges narrower than NAPA_EDGE_TWIN_WIDTH_PX, 30 degrees off a pixel axis here) lie 0.5 px either side
 * along the edge, so 2.1 px below the top row an edge predicted 2.4 px wide is refused, its profile from 0.1 px under
 * the top row measured alone when predicted 2.6 px wide, and both measure lower down. */
static int check_profile_bounds(void) {
    enum { W = 48 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    const double nx = sqrt(0.75), ny = 0.5;
    uint32_t v[EDGE_MAX_SAMPLES];
    double e, weight;
    memset(img, 128, sizeof img);
    assert(tag_edge_samples(&im, 2, 2, 1, 0, 2 * (W - 3), v) && v[2 * (W - 3) - 1] == 128u << 24);
    assert(!tag_edge_samples(&im, 2, 2, 1, 0, 2 * (W - 3) + 1, v));
    assert(!tag_edge_samples(&im, -0.25, 2, 1, 0, 9, v) && !tag_edge_samples(&im, 2, -0.25, 0, 1, 9, v));
    for (int k = 0; k < 2; k++) {
        const double y = k ? 12 : 2.1;
        render_step(img, W, W, W / 2, y, nx, ny, 1.0);
        assert(tag_edge_measure(&im, W / 2, y, nx, ny, 8, 8, 2.6, 10, &e, &weight) && fabs(e) < 0.05);
        assert(tag_edge_measure(&im, W / 2, y, nx, ny, 8, 8, 2.4, 10, &e, &weight) == k);
    }
    return 8;
}

/* Pixel phase cancels. Along a sharp edge 16 to 30 degrees off a pixel axis whose light side clips at 57% of its step,
 * twins leave station errors under 0.035 px sd (0.05 with twins a fixed 0.25 px either side, 0.08 with one profile). On
 * affine tags, stations of runs without twins (nearer a pixel axis, or on wide edges) lie in pairs an odd number of
 * half phase cycles apart when a cycle has under four of them; all others are evenly spaced. Either way a run has one a
 * pixel, up to 64 on an outer side and 3 a cell inside. */
static int check_phase(const family_layout *L) {
    enum { W = 64, ALONG = 100 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    int cases = 0;
    for (int deg = 16; deg <= 30; deg += 2, cases++) {
        const double turn = deg * 0.017453292519943295, nx = cos(turn), ny = sin(turn);
        double sum = 0, sq = 0;
        render_step(img, W, W, 31.6, 31.9, nx, ny, 0);
        for (int i = 0; i < W * W; i++) img[i] = img[i] < 145 ? img[i] : 145;
        for (int j = 0; j < ALONG; j++) {
            const double t = 0.4 * (j - ALONG / 2);
            double e, weight;
            assert(tag_edge_measure(&im, 31.6 - t * ny, 31.9 + t * nx, nx, ny, 6, 6, 1.3, 10, &e, &weight));
            sum += e, sq += e * e;
        }
        assert(sqrt(sq / ALONG - sum * sum / ALONG / ALONG) < 0.035);
    }
    int paired = 0, even = 0, last = 0;
    for (int trial = 0; trial < 60; trial++) {
        edge_segment seg[EDGE_MAX_SEGMENTS];
        edge_run run[EDGE_MAX_SEGMENTS];
        static edge_row plan[EDGE_MAX_STATIONS];
        edge_frame f;
        int interior[2];
        double q[8];
        vec2 norm[4];
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        const double half = uniform(26, 200), turn = uniform(0.03, 0.75), c = cos(turn), s = sin(turn);
        for (int k = 0; k < 4; k++)
            q[2 * k] = 300 + half * (c * ux[k] - s * uy[k]), q[2 * k + 1] = 300 + half * (s * ux[k] + c * uy[k]);
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double var = trial % 2 ? 9 : 1.7, cov[3] = {var, 0, var};
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        for (int g = 0, idx = 0; g < nseg; idx += run[g].count, g++) {
            const int cells = seg[g].a1 - seg[g].a0;
            const double end = fmax(0.0625 * half, 0.5 * run[g].w + NAPA_EDGE_END_PX);
            const double usable = 0.25 * half * cells - 2 * end, spacing = usable / run[g].count;
            assert(run[g].count == (int)fmin(floor(usable) + 1, run[g].outer ? 64 : 3 * cells));
            for (int j = 0; j + 1 < run[g].count; j++) {
                const edge_row *a = &plan[idx + j];
                const double gap = f.s * vec_length(a[1].x - a[0].x, a[1].y - a[0].y);
                if ((trial % 2 || turn < 0.26) && spacing * s >= 0.25) {
                    /* Pairs an odd number of half cycles apart; a run of odd count ends on a centred station. */
                    const double pair = (floor(spacing * s) + 0.5) / s;
                    const double next = j + 2 < run[g].count ? 2 * spacing - pair : 1.5 * spacing - 0.5 * pair;
                    assert(fabs(gap - (j & 1 ? next : pair)) < 1e-6);
                    last += j & 1 && j + 2 == run[g].count;
                    paired++;
                } else if (fabs(turn - 0.2618) > 0.002 && fabs(spacing * s - 0.25) > 1e-6) {
                    assert(fabs(gap - spacing) < 1e-6);
                    even++;
                }
            }
        }
    }
    assert(paired > 1000 && even > 1000 && last > 10);
    return cases + 60;
}

/* Station weights are normalised by their median, capped at NAPA_EDGE_WEIGHT_CAP medians and square-rooted; the 8
 * prior rows after them are the two outer lines through each given corner, at NAPA_EDGE_PRIOR_ROOT, without a shift. */
static int check_weigh(void) {
    static const double raw[5] = {0.5, 16, 2, 1, 8}, want[5] = {0.25, 3, 1, 0.5, 3};
    static const int lines[8] = {0, 9, 8, 9, 8, 17, 0, 17};
    const vec2 norm[4] = {{-1, -1}, {1, -1.1}, {1.1, 1}, {-1, 1}};
    edge_row rows[5 + 8];
    double z[5];
    for (int i = 0; i < 5; i++) rows[i] = (edge_row){0, 0, raw[i], 1, 0, 4, 1};
    tag_edge_weigh(rows, 5, norm, 70, z);
    for (int i = 0; i < 5; i++) assert(rows[i].root == sqrt(want[i]));
    for (int k = 0; k < 8; k++) {
        const edge_row *p = &rows[5 + k];
        assert(p->x == norm[k / 2].x && p->y == norm[k / 2].y && p->root == NAPA_EDGE_PRIOR_ROOT && p->k == 70);
        assert(p->line == lines[k] && p->sigma == 0);
    }
    return 13;
}

/* A Gauss-Newton step solves well conditioned normal equations to 1e-7 of the step (its ridge is 1e-9 of their mean
 * diagonal), and still takes one, 0 in that parameter, when no row constrains a parameter. */
static int check_step(void) {
    int cases = 0;
    for (int trial = 0; trial < 100; trial++) {
        double R[EDGE_PARAMS][EDGE_PARAMS], A[EDGE_PARAMS][EDGE_PARAMS + 1], B[EDGE_PARAMS * (EDGE_PARAMS + 1)];
        double step[EDGE_PARAMS], x[EDGE_PARAMS], size = 0;
        const int free = trial & 1 ? (int)uniform(0, EDGE_PARAMS) : -1;
        for (int p = 0; p < EDGE_PARAMS; p++)
            for (int q = 0; q < EDGE_PARAMS; q++) R[p][q] = (p == q) + uniform(-0.1, 0.1);
        for (int p = 0; p < EDGE_PARAMS; p++) {
            for (int q = 0; q < EDGE_PARAMS; q++) {
                A[p][q] = 0;
                for (int k = 0; k < EDGE_PARAMS; k++) A[p][q] += R[k][p] * R[k][q];
            }
            A[p][EDGE_PARAMS] = uniform(-1, 1);
        }
        for (int k = 0; free >= 0 && k <= EDGE_PARAMS; k++) A[free][k] = k < EDGE_PARAMS ? (A[k][free] = 0) : 0;
        /* The reference: the same equations without the parameter no row constrains. */
        int map[EDGE_PARAMS], m = 0;
        for (int p = 0; p < EDGE_PARAMS; p++)
            if (p != free) map[m++] = p;
        for (int p = 0; p < m; p++) {
            for (int q = 0; q < m; q++) B[p * (m + 1) + q] = A[map[p]][map[q]];
            B[p * (m + 1) + m] = A[map[p]][EDGE_PARAMS];
        }
        assert(solve_linear(B, m, x) && tag_edge_step(A, step));
        for (int p = 0; p < m; p++) size = fmax(size, fabs(x[p]));
        for (int p = 0; p < m; p++) assert(fabs(step[map[p]] - x[p]) <= 1e-7 * size);
        if (free >= 0) assert(step[free] == 0);
        cases++;
    }
    return cases;
}

/* The solve keeps the 8 prior rows: a fit to 108 stations of unit weight exactly on the lines of a homography whose
 * corners lie 0.1-0.5 px from the given ones ends up to a share of that gap back toward the given corners, measured
 * 0.07-0.42 at NAPA_EDGE_PRIOR_ROOT 0.5 (0.02-0.11 at 0.25), and none without the prior rows' weight. */
static int check_prior(void) {
    int cases = 0;
    for (int trial = 0; trial < 40; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        double G[9], H[9];
        vec2 given[4], truth[4], norm[4];
        memcpy(G, f.G, sizeof G);
        for (int p = 0; p < 8; p++) G[p] += uniform(-1, 1) * 0.05 / f.s;
        if (!tag_edge_inverse(G, H) || !tag_edge_corners(G, H, truth)) continue;
        assert(tag_edge_corners(f.G, f.H, given));
        for (int k = 0; k < 4; k++) norm[k] = given[k];
        double far = 0;
        for (int k = 0; k < 4; k++) far = fmax(far, f.s * vec_length(truth[k].x - given[k].x, truth[k].y - given[k].y));
        if (far < 0.1 || far > 0.5) continue;
        static edge_row rows[EDGE_LINES * 6 + 8];
        double z[EDGE_LINES * 6], w[EDGE_LINES * 6], pull[2];
        int n = 0;
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 6; j++) {
                const double a = 0.5 + 7 * (j + 0.5) / 6;
                double x, y;
                tag_edge_on_line(H, line, a, &x, &y);
                rows[n++] = (edge_row){x, y, 1, f.s, (a - 4) * 0.25, line, j & 1 ? 1 : -1};
            }
        for (int weighted = 0; weighted < 2; weighted++) {
            edge_frame g = f;
            double inset[2] = {0, 0};
            vec2 corner[4];
            for (int i = 0; i < n; i++) rows[i].root = 1;
            tag_edge_weigh(rows, n, norm, f.s, z);
            for (int i = n; !weighted && i < n + 8; i++) rows[i].root = 0;
            assert(tag_edge_solve(&g, rows, n, inset, corner, z, w));
            pull[weighted] = 0;
            for (int k = 0; k < 4; k++) {
                const double moved = vec_length(corner[k].x - truth[k].x, corner[k].y - truth[k].y);
                const double gap = vec_length(given[k].x - truth[k].x, given[k].y - truth[k].y);
                pull[weighted] = fmax(pull[weighted], moved / gap);
            }
        }
        assert(pull[0] < 0.001 && pull[1] > 0.05 && pull[1] < 0.5);
        cases++;
    }
    assert(cases >= 10);
    return cases;
}

/* Stations on an occluder's edge drop out: with 5 of the 16 on one outer side 0.4 px off its line and every other one
 * exact, the Tukey phase leaves the corners within 0.001 px of the truth; Huber weights alone leave them 0.014-0.030 px
 * off. */
static int check_occluded_side(void) {
    const uint64_t saved = state;
    for (int trial = 0; trial < 20; trial++) {
        static edge_row rows[EDGE_LINES * 16 + 8];
        double z[EDGE_LINES * 16], w[EDGE_LINES * 16], inset[2] = {0, 0};
        edge_frame f;
        edge_lines ls;
        vec2 truth[4], corner[4];
        int n = 0;
        random_frame(&f, 0.2);
        assert(tag_edge_corners(f.G, f.H, truth));
        tag_edge_lines(f.G, &ls);
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 16; j++, n++) {
                const double a = 0.5 + 7 * (j + 0.5) / 16, off = line == 0 && j < 5 ? 0.4 / f.s : 0;
                double x, y;
                tag_edge_on_line(f.H, line, a, &x, &y);
                rows[n] = (edge_row){x + off * ls.n[line][0], y + off * ls.n[line][1], 1, f.s, (a - 4) * 0.25, line,
                                     j & 1 ? 1 : -1};
            }
        tag_edge_weigh(rows, n, truth, f.s, z);
        assert(tag_edge_solve(&f, rows, n, inset, corner, z, w));
        double worst = 0;
        for (int k = 0; k < 4; k++)
            worst = fmax(worst, f.s * vec_length(corner[k].x - truth[k].x, corner[k].y - truth[k].y));
        assert(worst < 0.001);
    }
    state = saved;
    return 20;
}

/* Stations keep half the edge width plus NAPA_EDGE_END_PX from a segment's ends (junction blur), and at least
 * NAPA_EDGE_END_CELLS of a cell: on 40-60 px tags with 3 px edges the first applies. */
static int check_plan_ends(const family_layout *L) {
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    static edge_row plan[EDGE_MAX_STATIONS];
    int cases = 0, floored = 0;
    for (int trial = 0; trial < 50; trial++) {
        edge_frame f;
        int interior[2];
        double q[8];
        vec2 norm[4];
        const double side = uniform(40, 60), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.1, 0.1)), y = 0.5 * side * (uy[k] + uniform(-0.1, 0.1));
            q[2 * k] = 100 + c * x - s * y, q[2 * k + 1] = 100 + s * x + c * y;
        }
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double cov[3] = {9, 0, 9};
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        for (int g = 0, idx = 0; g < nseg; idx += run[g].count, g++) {
            if (!run[g].count) continue;
            double x0, y0, x1, y1;
            tag_edge_on_line(f.H, seg[g].line, seg[g].a0, &x0, &y0);
            tag_edge_on_line(f.H, seg[g].line, seg[g].a1, &x1, &y1);
            const double cells = seg[g].a1 - seg[g].a0, seg_px = f.s * vec_length(x1 - x0, y1 - y0);
            const double end = fmax(NAPA_EDGE_END_CELLS * seg_px / cells, 0.5 * run[g].w + NAPA_EDGE_END_PX);
            floored += end > NAPA_EDGE_END_CELLS * seg_px / cells;
            /* Tag coordinates along the segment, which the plan spaces evenly. */
            assert((4 + 4 * plan[idx].along - seg[g].a0) / cells * seg_px >= end - 1e-9);
            assert((seg[g].a1 - 4 - 4 * plan[idx + run[g].count - 1].along) / cells * seg_px >= end - 1e-9);
            cases++;
        }
    }
    assert(floored > cases / 2);
    return cases;
}

/* A dark ring in the quiet zone within reach of a width probe makes it cross the tag's mid level twice, so it does not
 * count. Open beside one side and a corner of the next (8 and 2 probes clean) or two opposite ones (16 and 0) there is
 * no width model, beside two adjacent ones there is. A near-flat patch over one probe, which puts its width at 200 px,
 * barely widens the model (up to 1.7 times the width^2 uncapped). */
static int check_width_probes(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    int cases = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        double H[9], G[9], q[8], cov[3];
        vec2 sq[4], norm[4];
        for (int k = 0; k < 4; k++) {
            sq[k] = (vec2){W / 2 + 0.5 * side * (c * ux[k] - s * uy[k]), W / 2 + 0.5 * side * (s * ux[k] + c * uy[k])};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        square_to_quad(sq, H);
        for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
        render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
        edge_frame f;
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        assert(tag_edge_width_model(&f, &im, 30, 230, cov));
        const double widest = fmax(cov[0], cov[2]);
        adjugate3(H, G);
        for (int part = 0; part < 5; part++) {
            render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
            for (int yy = 0; yy < W; yy++)
                for (int xx = 0; xx < W; xx++) {
                    const double tw = G[6] * xx + G[7] * yy + G[8], u = (G[0] * xx + G[1] * yy + G[2]) / tw - 4,
                                 v = (G[3] * xx + G[4] * yy + G[5]) / tw - 4;
                    const double r = fmax(fabs(u), fabs(v));
                    const int next = u < -4.3 && (part > 1 || v > 1.9);
                    const int open = part == 4 ? fabs(v) > 4.3 && fabs(u) < 4.3 : part > 0 && (v < -4.3 || next);
                    if (part != 3 && !open && r > 4.35 && r < 4.6) img[yy * W + xx] = 30;
                    if (part == 3 && fabs(u - 0.5) < 0.5 && fabs(v + 4) < 0.95) img[yy * W + xx] = v < -4 ? 131 : 129;
                }
            const int modelled = tag_edge_width_model(&f, &im, 30, 230, cov);
            assert(modelled == (part == 2 || part == 3));
            assert(part != 3 || fmax(cov[0], cov[2]) < 1.15 * widest);
            cases++;
        }
    }
    return cases;
}

/* On an upright tag blurred along one axis only, the 16 probes of the sharp axis agree exactly, and contrast that fades
 * along a blurred side makes those of the other axis differ: with one blurred side occluded the sharp probes are the
 * majority, and still the blurred axis keeps the width of its Gaussian, 2.5 sd. */
static int check_width_scale(const family_layout *L) {
    enum { W = 256 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    const double H[9] = {27, 0, 20.5, 0, 27, 20.5, 0, 0, 1};
    const double q[8] = {20.5, 20.5, 236.5, 20.5, 236.5, 236.5, 20.5, 236.5};
    for (int axis = 0; axis < 2; axis++) {
        double cov[3];
        edge_frame f;
        vec2 norm[4];
        render_tag(L, 5, H, img, W, W, axis ? 0 : 3, axis ? 3 : 0, 1);
        for (int along = 0; along < W; along++)
            for (int across = 0; across < W; across++) {
                uint8_t *p = axis ? &img[across * W + along] : &img[along * W + across];
                if (across >= 6 && across < 13) *p = 30;
                if (across > 224) *p = (uint8_t)(30 + (0.8 + 0.2 * along / W) * (*p - 30));
            }
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        assert(tag_edge_width_model(&f, &im, 30, 230, cov));
        const double blurred = sqrt(cov[axis ? 2 : 0]), sharp = sqrt(cov[axis ? 0 : 2]);
        assert(blurred > 7 && blurred < 9.5 && sharp < 1.2);
    }
    return 2;
}

/* A camera whose lens moves the tag by under NAPA_EDGE_LENS_STRAIGHT_PX leaves the fit in pixels: bit-identical to the
 * fit without one; a lens that bends the tag gives a different fit. */
static int check_lens_straight(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    int cases = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        double H[9];
        vec2 sq[4];
        for (int k = 0; k < 4; k++)
            sq[k] = (vec2){W / 2 + 0.5 * side * (c * ux[k] - s * uy[k]), W / 2 + 0.5 * side * (s * ux[k] + c * uy[k])};
        square_to_quad(sq, H);
        for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
        render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
        napa_detection d = {id, 0, 0, {0}};
        for (int k = 0; k < 4; k++)
            d.corners[2 * k] = sq[k].x + uniform(-0.15, 0.15), d.corners[2 * k + 1] = sq[k].y + uniform(-0.15, 0.15);
        napa_lens straight = {NAPA_LENS_BROWN_CONRADY, 400, 400, W / 2, W / 2, 0, {0}, 0, 0, NULL, NULL};
        napa_lens bent = straight;
        straight.k[0] = 1e-9, bent.k[0] = -0.05;
        const image_view plain = {img, W, W, W, 0, NULL, 0, 0, 0}, near = {img, W, W, W, 0, &straight, 0, 0, 0},
                         far = {img, W, W, W, 0, &bent, 0, 0, 0};
        vec2 a[4], b[4], e[4];
        assert(fit_tag_edges(L, &plain, &d, 30, 230, 20, a) && fit_tag_edges(L, &near, &d, 30, 230, 20, b));
        assert(!memcmp(a, b, sizeof a));
        assert(fit_tag_edges(L, &far, &d, 30, 230, 20, e) && memcmp(a, e, sizeof a));
        cases++;
    }
    return cases;
}

/* Fits one overexposed tag of the recovery tags' kind, its blur and gain drawn from seed; worst corner errors of the
 * given corners and, when the fit is kept, of the fitted ones. */
static int fit_overexposed(const family_layout *L, uint64_t seed, double *given, double *fitted) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    const uint64_t saved = state;
    state = seed;
    const int id = (int)uniform(0, L->ncodes);
    const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
    const double sigma = uniform(0.6, 1.4), gain = uniform(1.3, 2.4);
    double q[8], H[9];
    vec2 sq[4], out[4];
    for (int k = 0; k < 4; k++) {
        const double x = 0.5 * side * (ux[k] + uniform(-0.15, 0.15)), y = 0.5 * side * (uy[k] + uniform(-0.15, 0.15));
        sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
        q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
    }
    square_to_quad(sq, H);
    for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
    render_tag(L, id, H, img, W, W, sigma, sigma, gain);
    napa_detection d = {id, 0, 0, {0}};
    for (int k = 0; k < 8; k++) d.corners[k] = q[k] + uniform(-0.15, 0.15);
    const int kept = fit_tag_edges(L, &im, &d, gain * 30, 255, 20, out);
    *given = *fitted = 0;
    for (int k = 0; k < 4; k++) {
        *given = fmax(*given, vec_length(d.corners[2 * k] - q[2 * k], d.corners[2 * k + 1] - q[2 * k + 1]));
        if (kept) *fitted = fmax(*fitted, vec_length(out[k].x - q[2 * k], out[k].y - q[2 * k + 1]));
    }
    state = saved;
    return kept;
}

/* Where the white cells bleed into the border and the interior cells clip unevenly, the interior lines alone put the
 * corners elsewhere. At 0.127 px from the fitted ones the fit is kept, and is 8 times nearer the true corners than the
 * given ones. At 0.188 px it is refused, by that limit alone: its corners would be 0.217 px off, the given ones are
 * 0.165. Both seeds were found by sweeping blur and gain. */
static int check_agreement_limit(const family_layout *L) {
    double given, fitted;
    assert(fit_overexposed(L, 11732437197104843341ull, &given, &fitted));
    assert(given > 0.16 && fitted < 0.04); /* measured 0.179 and 0.020 px */
    assert(!fit_overexposed(L, 7200155247235356189ull, &given, &fitted));
    return 2;
}

/* Frames and maps that are not a tag seen from the front: a mirrored quad (its centre is behind G), and a G of
 * negative determinant whose H = adj(G) / its centre weight puts the corners in front of H but behind G. */
static int check_mirrors(void) {
    static const double mirrored[8] = {100, 100, 100, 220, 220, 220, 220, 100};
    static const double square[8] = {100, 100, 220, 100, 220, 220, 100, 220};
    const double G[9] = {1, 0, 3, 0, 1, 0, 0.5, 0, 1}; /* det -0.5, centre weight 1, corner weights 0.5..1.5 */
    edge_frame f;
    vec2 norm[4], corner[4];
    double H[9];
    assert(tag_edge_frame(square, &f, norm) && tag_edge_corners(f.G, f.H, corner));
    assert(!tag_edge_frame(mirrored, &f, norm));
    assert(tag_edge_inverse(G, H) && !tag_edge_corners(G, H, corner));
    return 3;
}

/* A probe that crosses the tag's mid level once but dark to light is not an edge of the tag; light to dark it is. A
 * sample at the level is on its light side, one just under it is not. */
static int check_crossing_direction(void) {
    const int64_t fall[6] = {200, 200, 150, 60, 40, 40}, rise[6] = {40, 40, 60, 150, 200, 200};
    assert(tag_edge_one_crossing(fall, 6, 120) == 2 && tag_edge_one_crossing(rise, 6, 120) < 0);
    assert(tag_edge_one_crossing(fall, 6, 150) == 2 && tag_edge_one_crossing(fall, 6, 150.5) == 1);
    return 4;
}

/* Predicted widths are floored at NAPA_EDGE_MIN_WIDTH: a sharp edge still has a reach and a plateau. */
static int check_width_floor(void) {
    const double sharp[3] = {0.04, 0, 0.09}, wide[3] = {4, 0, 9};
    assert(tag_edge_width(sharp, 1, 0) == NAPA_EDGE_MIN_WIDTH && tag_edge_width(sharp, 0, 1) == NAPA_EDGE_MIN_WIDTH);
    assert(tag_edge_width(wide, 1, 0) == 2 && tag_edge_width(wide, 0, 1) == 3);
    return 4;
}

/* Profiles longer than EDGE_MAX_SAMPLES (room for one past 63.5 px either side: an edge blurred over 40 px on a tag
 * with 100 px cells) are refused, not overrun. */
static int check_profile_cap(void) {
    enum { W = 320 };
    static uint8_t img[W * 3];
    const image_view im = {img, W, 3, W, 0, NULL, 0, 0, 0};
    double e, weight;
    for (int x = 0; x < W; x++) img[x] = img[W + x] = img[2 * W + x] = (uint8_t)(x < W / 2 ? 220 : 20);
    assert(tag_edge_measure(&im, W / 2 - 0.5, 1, 1, 0, 127, 128, 1, 10, &e, &weight) && fabs(e) < 0.05);
    assert(!tag_edge_measure(&im, W / 2 - 0.5, 1, 1, 0, 128, 128, 1, 10, &e, &weight));
    return 2;
}

/* A solve whose stations lie on the lines of a homography with a tag corner behind the camera fails: its steps head
 * there. */
static int check_solve_behind(void) {
    int cases = 0;
    for (int trial = 0; trial < 20; trial++) {
        edge_frame f, g;
        random_frame(&f, 0.1);
        g = f;
        double H[9], inset[2] = {0, 0}, z[EDGE_LINES * 6], w[EDGE_LINES * 6];
        static edge_row rows[EDGE_LINES * 6 + 8];
        vec2 norm[4], corner[4];
        memcpy(H, f.H, sizeof H);
        H[6] = H[7] = -0.6; /* tag corner (8, 8) has weight -0.2 */
        int n = 0;
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 6; j++) {
                const double a = 0.5 + 7 * (j + 0.5) / 6, c = line % 9;
                const double tu = ((line < 9 ? c : a) - 4) * 0.25, tv = ((line < 9 ? a : c) - 4) * 0.25;
                if (!(1 - 0.6 * (tu + tv) > 0.2)) continue;
                double x, y;
                tag_edge_on_line(H, line, a, &x, &y);
                rows[n++] = (edge_row){x, y, 1, f.s, (a - 4) * 0.25, line, j & 1 ? 1 : -1};
            }
        assert(tag_edge_corners(f.G, f.H, norm));
        tag_edge_weigh(rows, n, norm, f.s, z);
        assert(!tag_edge_solve(&g, rows, n, inset, corner, z, w));
        cases++;
    }
    return cases;
}

/* A lens that folds (its Jacobian's determinant falls through 0 past radius 0.27 of the focal length) has no edge ray
 * past the fold. */
static int check_lens_fold(void) {
    napa_lens L = {NAPA_LENS_BROWN_CONRADY, 300, 300, 160, 160, 0, {-5, 0, 0, 0, 0}, 0, 0, NULL, NULL};
    const vec2 in[4] = {{150, 150}, {170, 150}, {170, 170}, {150, 170}};
    lens_frame lf;
    edge_frame f;
    vec2 plane[4], norm[4];
    double q[8];
    edge_ray r;
    assert(lens_frame_build(&L, in, &lf, plane));
    for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
    assert(tag_edge_frame(q, &f, norm));
    f.lens = &lf;
    assert(tag_edge_ray(&f, 0, 0, 1, 0, &r) && !tag_edge_ray(&f, 9, 0, 1, 0, &r));
    return 2;
}

/* Stations need half the detector's min_contrast between their light and dark levels: a tag of 200 grey levels is
 * fitted at 20 and not at 420, and one of 18 at 30. However low min_contrast is, they need 10: 18 levels do, 9 do
 * not. */
static int check_min_contrast(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0};
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_detection d = {3, 0, 0, {70.1, 70, 170.1, 70, 170.1, 170, 70.1, 170}};
    vec2 out[4];
    render_tag(L, d.id, H, img, W, W, 1.0, 1.0, 1);
    assert(fit_tag_edges(L, &im, &d, 30, 230, 20, out) && !fit_tag_edges(L, &im, &d, 30, 230, 420, out));
    for (int levels = 9; levels <= 18; levels += 9) {
        render_tag(L, d.id, H, img, W, W, 1.0, 1.0, 1);
        for (int i = 0; i < W * W; i++) img[i] = (uint8_t)(100 + (levels * (img[i] - 30) + 100) / 200);
        assert(fit_tag_edges(L, &im, &d, 100, 100 + levels, 4, out) == (levels == 18));
    }
    assert(fit_tag_edges(L, &im, &d, 100, 118, 30, out)); /* half of 30 */
    return 5;
}

/* What a lens cannot map has no plane or pixel position. Corners past the largest radius a folding lens reaches (0.172
 * of the focal length) keep the given corners, where the same tag is fitted without a lens; a plane point more than 90
 * degrees off the optical axis, beyond a tag seen at 84, has no pixel. */
static int check_lens_unmapped(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    napa_lens fold = {NAPA_LENS_BROWN_CONRADY, 300, 300, W / 2, W / 2, 0, {-5, 0, 0, 0, 0}, 0, 0, NULL, NULL};
    napa_lens wide = {NAPA_LENS_BROWN_CONRADY, 10, 10, W / 2, W / 2, 0, {0}, 0, 0, NULL, NULL};
    const vec2 sq[4] = {{70, 70}, {170, 70}, {170, 170}, {70, 170}};
    const vec2 edge[4] = {{210, 115}, {220, 115}, {220, 125}, {210, 125}};
    const image_view plain = {img, W, W, W, 0, NULL, 0, 0, 0}, folded = {img, W, W, W, 0, &fold, 0, 0, 0};
    double H[9], q[8];
    napa_detection d = {3, 0, 0, {0}};
    lens_frame lf;
    edge_frame f;
    vec2 plane[4], norm[4], out[4], p;
    square_to_quad(sq, H);
    for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
    render_tag(L, d.id, H, img, W, W, 1.0, 1.0, 1);
    for (int k = 0; k < 4; k++) d.corners[2 * k] = sq[k].x + 0.1, d.corners[2 * k + 1] = sq[k].y;
    assert(fit_tag_edges(L, &plain, &d, 30, 230, 20, out));
    assert(!lens_frame_build(&fold, sq, &lf, plane) && !fit_tag_edges(L, &folded, &d, 30, 230, 20, out));
    assert(lens_frame_build(&wide, edge, &lf, plane));
    for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
    assert(tag_edge_frame(q, &f, norm));
    f.lens = &lf;
    assert(tag_edge_pixel(&f, norm[1].x, norm[1].y, &p, NULL) && fabs(p.x - 220) < 1e-6);
    assert(!tag_edge_pixel(&f, 40 * norm[1].x, 0, &p, NULL));
    return 4;
}

/* Each napa_detect_options call substitutes only its own fits: a replacement left from the previous frame, here one
 * for the very read this frame makes, is not taken. The option does not outlive its call. */
static int check_fresh_table(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_params params = {16, 2, 20, 22, 25, 0};
    napa_detector *det = napa_create();
    napa_detection first[4], second[4];
    render_tag(L, 5, H, img, W, W, 1.0, 1.0, 1.6);
    assert(napa_detect_options(det, img, W, W, W, &params, first, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES) == 1);
    assert(det->placed_n == 1 && memcmp(det->placed[0].to.corners, first[0].corners, sizeof first[0].corners) == 0);
    assert(memcmp(det->placed[0].from.corners, first[0].corners, sizeof first[0].corners) != 0);
    det->placed[0].to.corners[0] += 1;
    assert(napa_detect_options(det, img, W, W, W, &params, second, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES) == 1);
    assert(memcmp(first[0].corners, second[0].corners, sizeof first[0].corners) == 0);
    assert(napa_detect(det, img, W, W, W, &params, second, 4) == 1 && det->placed_n == 0); /* a plain call fits nothing */
    napa_destroy(det);
    return 2;
}

/* The fit's check decode is not a candidate for the soft pass, so the soft pass sees the same candidates either way. */
static int check_soft_candidates(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_params params = {16, 2, 20, 22, 25, 0};
    const unsigned options[2] = {NAPA_OPTION_SOFT_DECODE, NAPA_OPTION_SOFT_DECODE | NAPA_OPTION_FIT_TAG_EDGES};
    napa_detector *det = napa_create();
    napa_detection out[2][4];
    size_t soft[2], blocked[2];
    render_tag(L, 5, H, img, W, W, 1.0, 1.0, 1.6);
    for (int k = 0; k < 2; k++) {
        assert(napa_detect_options(det, img, W, W, W, &params, out[k], 4, 0, 0, options[k]) == 1);
        soft[k] = det->soft_count, blocked[k] = det->blocked_count;
    }
    assert(memcmp(out[0][0].corners, out[1][0].corners, sizeof out[0][0].corners) != 0); /* the fit ran */
    assert(blocked[0] > 0 && blocked[0] == blocked[1] && soft[0] == soft[1]);
    napa_destroy(det);
    return 1;
}

/* Each eligibility condition alone keeps the ordinary corners. */
static int check_eligibility(void) {
    refined_quad q;
    border_correction c;
    memset(&q, 0, sizeof q), memset(&c, 0, sizeof c);
    q.cell = 10, q.side_widths_seen[1] = 2;
    assert(tag_edges_eligible(&q, &c, 0));
    for (int k = 0; k < 8; k++) {
        refined_quad qk = q;
        border_correction ck = c;
        switch (k) {
        case 0: ck.near_frame = 1; break;
        case 1: ck.accepted_curve = 1; break;
        case 2: ck.raw_curve_span = NAPA_CURVED_TAG_MIN; break;
        case 3: qk.weighed = 1; break;
        case 4: qk.cell = 2.99, qk.side_widths_seen[1] = 1; break;
        case 5: qk.side_widths_seen[1] = 0; break;
        case 6: qk.side_widths_seen[1] = 6.01; break;
        default: break;
        }
        assert(!tag_edges_eligible(&qk, &ck, k == 7));
    }
    q.cell = 3, q.side_widths_seen[1] = 1;
    assert(tag_edges_eligible(&q, &c, 0));
    return 9;
}

/* More than half of the planned stations of each outer side, and of each axis' interior lines together, must measure
 * and lie inside the Tukey bound: for each such group in turn, exactly half kept (the others missing, or measured but
 * past the bound) is refused and one more is enough. An axis planned without interior stations is refused. */
static int check_covered(void) {
    static const int line[8] = {0, 8, 9, 17, 2, 5, 11, 16}, group[8] = {0, 1, 2, 3, 4, 4, 5, 5};
    const double sigma = 0.1, in = 0.999 * NAPA_EDGE_TUKEY * sigma, past = 1.001 * NAPA_EDGE_TUKEY * sigma;
    int cases = 0;
    for (int pick = 0; pick < 6; pick++)
        for (int more = 0; more < 2; more++)
            for (int dropped = 0; dropped < 2; dropped++) {
                edge_run run[8] = {{0}};
                edge_row rows[8 * 10] = {{0}};
                double z[8 * 10];
                int n = 0;
                for (int g = 0, seen = 0; g < 8; g++) {
                    run[g].line = line[g], run[g].count = 10;
                    const int half = (pick < 4 ? 5 : 10) + more; /* of the group's 10 or 20 */
                    for (int j = 0; j < 10; j++) {
                        const int keep = group[g] != pick || seen++ < half;
                        if (!keep && !dropped) continue;
                        rows[n].line = line[g], z[n++] = (j & 1 ? -1 : 1) * (keep ? in : past);
                    }
                }
                assert(tag_edge_covered(run, 8, rows, n, z, sigma) == more);
                cases++;
            }
    edge_run none[4] = {{0}};
    edge_row rows[4] = {{0}};
    const double z[4] = {0};
    for (int g = 0; g < 4; g++) none[g].line = rows[g].line = line[g], none[g].count = 1;
    assert(!tag_edge_covered(none, 4, rows, 4, z, sigma));
    return cases + 1;
}

/* Edges from sharp to wider than any cell: segments shorter than their end margins by any amount get no station, and
 * planning them raises no floating-point exception. */
static int check_short_segments(const family_layout *L) {
    int cases = 0, empty = 0;
    for (int trial = 0; trial < 2000; trial++) {
        edge_segment seg[EDGE_MAX_SEGMENTS];
        edge_run run[EDGE_MAX_SEGMENTS];
        static edge_row plan[EDGE_MAX_STATIONS];
        edge_frame f;
        int interior[2], n = 0;
        random_frame(&f, 0.3);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double w = trial % 50 ? uniform(0.5, 12) : 1e10, cov[3] = {w * w, 0, w * w};
        feclearexcept(FE_ALL_EXCEPT);
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        assert(!fetestexcept(FE_DIVBYZERO | FE_INVALID));
        for (int g = 0; g < nseg; g++) n += run[g].count, empty += !run[g].count;
        assert(n <= EDGE_MAX_STATIONS && (trial % 50 || !n));
        cases++;
    }
    assert(empty > 1000);
    return cases;
}

/* On a steeply foreshortened tag the cells shrink along a side, so the end margin, set by the mean cell, leaves some
 * stations' outer rays in a cell of the other colour: tag_edge_room never exceeds the brute-force room there. */
static int check_foreshortened_room(const family_layout *L) {
    static const double q[8] = {60, 40, 150, 72, 150, 108, 60, 140}; /* 100 px on the near side, 36 px on the far one */
    int cases = 0, crossed = 0;
    for (int id = 0; id < 20; id++) {
        edge_segment seg[EDGE_MAX_SEGMENTS];
        edge_run run[EDGE_MAX_SEGMENTS];
        static edge_row plan[EDGE_MAX_STATIONS];
        const double cov[3] = {9, 0, 9};
        edge_frame f;
        vec2 norm[4];
        int interior[2];
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, id, f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        for (int g = 0, i = 0; g < nseg; g++)
            for (int j = 0; j < run[g].count; j++, i++) {
                const edge_run *r = &run[g];
                edge_ray e;
                double room[2];
                assert(tag_edge_ray(&f, plan[i].x, plan[i].y, r->mx, r->my, &e));
                tag_edge_room(&f, r, &plan[i], &e, room);
                const double aside = tag_edge_aside(r->w, e.nx, e.ny);
                for (int side = 0; side < 2; side++) {
                    double least = r->hmax + r->reach;
                    for (int ray = -1; ray <= 1; ray++)
                        least = fmin(least, brute_clearance(&f, plan[i].x + ray * aside * e.tx,
                                                            plan[i].y + ray * aside * e.ty, side ? -e.ex : e.ex,
                                                            side ? -e.ey : e.ey, side, 0, 0.01, r->hmax + r->reach));
                    assert(room[side] <= least - r->reach + 0.01);
                    crossed += least < 0.02;
                    cases++;
                }
            }
    }
    assert(crossed > 0);
    return cases;
}

/* Quads with no usable perspective are refused without dividing by zero, and on one whose horizon lies near the far
 * side a clearance ray may start behind it or far off the template, which leaves no room and no cell to convert. */
static int check_degenerate(const family_layout *L) {
    static const double refused[3][8] = {
        {50, 50, 50, 50, 50, 50, 50, 50},     /* one point */
        {10, 10, 110, 10, 110, 10, 10, 10},   /* a segment */
        {10, 10, 40, 40, 70, 70, 100, 100}};  /* four points of a line */
    static const double steep[8] = {32, 32, 128, 32, 128, 32 + 9.2974678804866162, 32, 352};
    static edge_row plan[EDGE_MAX_STATIONS];
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    edge_frame f;
    vec2 norm[4], corner[4];
    int interior[2], cases = 0, behind = 0, off = 0, again = 0;
    feclearexcept(FE_ALL_EXCEPT);
    for (int k = 0; k < 3; k++, cases++) assert(!tag_edge_frame(refused[k], &f, norm));
    const double G[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, infinite[9] = {1, 0, 0, 0, 1, 0, -0.5, -0.5, 1};
    assert(!tag_edge_corners(G, infinite, corner)), cases++;
    assert(tag_edge_frame(steep, &f, norm));
    f.lens = NULL;
    tag_edge_template(L, 5, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    for (int width = 2; width <= 10; width += 2) {
        const double cov[3] = {width * width, 0, width * width};
        tag_edge_plan(&f, seg, nseg, cov, run, plan, interior);
        for (int g = 0, i = 0; g < nseg; g++)
            for (int j = 0; j < run[g].count; j++, i++, cases++) {
                const edge_row *p = &plan[i];
                const int a = p->line < 9 ? 1 : 0;
                double room[2];
                edge_ray e;
                if (!tag_edge_ray(&f, p->x, p->y, run[g].mx, run[g].my, &e)) continue;
                const double aside = tag_edge_aside(run[g].w, e.nx, e.ny);
                tag_edge_room(&f, &run[g], p, &e, room);
                for (int ray = -1; ray <= 1; ray += 2) {
                    const double x = p->x + ray * aside * e.tx, y = p->y + ray * aside * e.ty;
                    const double T = f.G[6] * x + f.G[7] * y + f.G[8];
                    const double along = 4 + 4 * (f.G[3 * a] * x + f.G[3 * a + 1] * y + f.G[3 * a + 2]) / T;
                    if (T > 0 && along >= -1 && along < 9) continue;
                    for (int side = 0; side < 2; side++) assert(room[side] <= -run[g].reach);
                    if (T > 0) off++;
                    else behind++;
                }
                /* A reach that puts one side ray on the horizon to rounding: its cell overflows an int. */
                const double T0 = f.G[6] * p->x + f.G[7] * p->y + f.G[8], slope = f.G[6] * e.tx + f.G[7] * e.ty;
                if (fabs(slope) < 1e-6) continue;
                edge_run near = run[g];
                near.open[0] = near.open[1] = 0;
                near.reach = fabs(T0 / slope) * (1 - 1e-13), near.w = 2 * near.reach - 1;
                tag_edge_room(&f, &near, p, &e, room);
                assert(room[0] <= -near.reach && room[1] <= -near.reach);
                /* Far past the horizon the same quotient is a cell of the template again, where no room is either. */
                const double back = 4 + 4 * (f.G[3 * a] * e.tx + f.G[3 * a + 1] * e.ty) / slope;
                near.reach *= 1e6, near.w = 2 * near.reach - 1;
                tag_edge_room(&f, &near, p, &e, room);
                assert(room[0] <= -near.reach && room[1] <= -near.reach);
                again += back > -1 && back < 9;
            }
    }
    /* An outer side whose kept stations all coincide has no line to compare. */
    edge_row same[8];
    double none[8] = {0};
    const vec2 unit[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    for (int k = 0; k < 8; k++) same[k] = (edge_row){0.5, 0, 1, 100, 0, 9, 1};
    assert(!tag_edge_supported(same, 8, none, 0.03, unit)), cases++;
    for (int k = 0; k < 8; k++) same[k].x = (k + 0.5) / 8;
    assert(tag_edge_supported(same, 8, none, 0.03, unit)), cases++;
    /* A crossed quad, whose horizon passes through its side midpoints: refused before the lens is measured there. */
    static uint8_t blank[128 * 128];
    napa_lens lens = {NAPA_LENS_BROWN_CONRADY, 100, 100, 60, 60, 0, {-0.3, 0.1}, 0, 0, NULL, NULL};
    const image_view im = {blank, 128, 128, 128, 0, &lens, 0, 0, 0};
    const napa_detection crossed = {.corners = {20, 20, 100, 100, 100, 20, 20, 100}, .id = 5};
    assert(!fit_tag_edges(L, &im, &crossed, 0, 255, 20, corner)), cases++;
    assert(behind > 0 && off > 0 && again > 0 && !fetestexcept(FE_DIVBYZERO | FE_INVALID));
    return cases;
}

int main(void) {
    napa_detector *det = napa_create();
    assert(det != NULL);
    const family_layout *L = &det->fam;
    const int templates = check_templates(L);
    const int jacobian = check_jacobian(), normal = check_normal();
    const int explained = check_explained(), clearance = check_clearance(L), axes = check_axis_coverage(L);
    const int agreement = check_disagreement(), located = check_located(), support = check_support();
    int open[2];
    const int walked = check_open(L, open), screens = check_screen(L) + check_screen_solve();
    printf("open: %d of %d station sides, %d rays walked to cap\n", open[1], open[0] + open[1], walked);
    double worst[2], mean[2];
    const int estimator = check_estimator(worst, mean);
    printf("area estimator: sharp worst %.4f mean %.4f px, blurred worst %.4f mean %.4f px\n", worst[0], mean[0],
           worst[1], mean[1]);
    const int crossings = check_second_edge(), eligibility = check_eligibility(), rays = check_lens_rays();
    int sharp = 0, blurred = 0, clipped = 0, covered = 0, banded = 0, near = 0, far = 0, noisy = 0, warped = 0;
    state = 0x9e3779b97f4a7c15ull; /* the rendered tags do not depend on the checks above */
    const double e_sharp = fit_error(L, 0, 1, 0, 0, 0, &sharp), e_blur = fit_error(L, 1.2, 1, 0, 0, 0, &blurred);
    const double e_clip = fit_error(L, 1.0, 1.6, 0, 0, 0, &clipped), e_near = fit_error(L, 1.0, 1, 0, 0.3, 0, &near);
    fit_error(L, 0, 1, 1, 0, 0, &covered);
    fit_error(L, 1.0, 1, 2, 0, 0, &banded);
    fit_error(L, 1.0, 1, 0, 0.7, 0, &far);
    fit_error(L, 1.0, 1, 0, 0, 120, &noisy);
    plate_bump = 0.02;
    const double e_warp = fit_error(L, 1.0, 1, 0, 0, 0, &warped);
    plate_bump = 0;
    printf("recovery: sharp %d fits worst %.4f px, blurred %d worst %.4f, clipped %d worst %.4f, 0.3 px off %d worst "
           "%.4f; one payload row %d, covered payload %d, 0.7 px off %d, noisy %d, warped plate %d fits (worst %.4f)\n",
           sharp, e_sharp, blurred, e_blur, clipped, e_clip, near, e_near, banded, covered, far, noisy, warped, e_warp);
    /* Corners come from the NAPA corners 0.15 px off; phase errors of the stations (above) do not average out to
     * 0.01 px on a single tag (measured 0.010 sharp, 0.029 blurred, 0.034 clipped and 0.031 px 0.3 px off), so these
     * bounds sit above that. With one payload row of edges too few interior stations measure, with none an axis
     * has no interior station. Corners 0.7 px off are recovered too, but a move past NAPA_EDGE_MOVE_PX is never
     * trusted. Noise of +-120 grey levels leaves too few profiles with a single clean crossing. A payload printed 0.02
     * cell off the border's homography at its centre pulls the fitted corners up to 0.16 px off the border, which its
     * own stations do not support. */
    assert(sharp == 6 && blurred == 6 && clipped == 6 && near == 6 && banded == 0 && covered == 0 && far == 0 &&
           noisy == 0 && warped == 0);
    assert(e_sharp < 0.015 && e_blur < 0.04 && e_clip < 0.04 && e_near < 0.04);
    const int guards = check_station_guards() + check_width_probes(L) + check_width_scale(L) + check_lens_straight(L) +
                       check_profile_bounds() + check_profile_cap() + check_crossing_direction() + check_width_floor() +
                       check_phase(L) + check_weigh() + check_step() + check_prior() + check_occluded_side() +
                       check_plan_ends(L) + check_mirrors() + check_solve_behind() + check_lens_fold() +
                       check_lens_unmapped(L) + check_min_contrast(L) +
                       check_agreement_limit(L) + check_fresh_table(L);
    /* Under noise of +-26 grey levels the stations scatter past the misfit tolerances, which the fit's own measured
     * scale allows for: 9 of these 24 fits are kept (7 to 14 from other random streams), and 2 at most under a fixed
     * scale of 0.03 px. */
    int grainy = 0;
    state = 0x9e3779b97f4a7c15ull;
    for (int batch = 0; batch < 4; batch++)
        assert(fit_error(L, 1.0, 1, 0, 0, 26, &grainy) < 0.2);
    assert(grainy >= 7);
    const int soft = check_soft_candidates(L);
    const int kept = check_covered(), brief = check_short_segments(L), steep = check_foreshortened_room(L);
    const int degenerate = check_degenerate(L);
    printf("tag edge fit: %d templates, %d jacobian, %d normal, %d misfit, %d support, %d agreement, %d located, "
           "%d clearance, %d axis, %d screen, %d lens ray, %d estimator, %d second-edge, %d guard, %d kept, %d short, "
           "%d steep, %d degenerate, %d soft, %d eligibility cases, recovery and gates passed\n",
           templates, jacobian, normal, explained, support, agreement, located, clearance, axes, screens, rays,
           estimator, crossings, guards, kept, brief, steep, degenerate, soft, eligibility);
    napa_destroy(det);
    return 0;
}
