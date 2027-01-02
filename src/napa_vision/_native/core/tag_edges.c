/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* NAPA_OPTION_FIT_TAG_EDGES, edge by edge: one homography fitted to points on every outer and interior edge of a
 * decoded tag36h11 tag. A station joins a few pixel rows across one edge and moves the edge's predicted place by one
 * matched-filter step against what a blurred step reads there (edge_response.c), on the raw pixels. Between passes the
 * same rows give the blur variance across each tag axis and, where the light is clipped, how far true white lies
 * above the clip; a shift per axis toward the dark side takes up what remains. Passes on a subset of rows come first,
 * then one on all of them, and gates refuse a fit the pixels do not bear out; the caller may then fit the whole
 * picture (tag_edge_blur.c). With a camera lens that bends the tag the homography lives in the lens' undistorted
 * plane (lens_frame_build about the given corners) and stations are still measured in pixels, across each edge's
 * image, then mapped back to the plane to first order. Unknowns: G = H^-1 (g22 = 1) in a frame normalised by the plane
 * corners' centre c0 and half mean side s, tag t = (u - 4) / 4 for cells u, v in 0..8, and the shifts b_u (lines
 * u = c) and b_v (lines v = c), px. Residual of an edge point p on tag line L: k * (l.p) / |(l0, l1)| - sigma * b with
 * l = G^T L, k the pixels per frame unit across the line at p (s without a lens) and sigma +1 when the dark cell lies
 * at the larger tag coordinate. The pixel sums run four floats at a time, the lens' cubic, the rows' moments and the
 * Cholesky factor two doubles (lanes.c), the rest is scalar doubles; fixed counts and order; about 77 KB of stack on
 * the deepest path (fit_tag_lines searching for the gain of a clipped light level; 64 KB without) and one edge_tile a
 * thread keeps; libm: sqrt, fabs, floor and ceil, all exact or correctly rounded. */

#define NAPA_EDGE_PROBE_BLUR 0.35   /* px^2 of a probed width's variance that is the pixel's and probe's, not blur */
#define NAPA_EDGE_START_BLUR 0.02   /* least blur variance to start from, px^2 */
#define NAPA_EDGE_MIN_BLUR 0.0025   /* least blur variance, px^2 */
#define NAPA_EDGE_CLIPPED 254       /* light level from which the light is taken to be clipped */
#define NAPA_EDGE_MAX_CELLS 3.0     /* widest ordinary side edge, in cells, of a tag tried */
#define NAPA_EDGE_WIDTH_VARIANCE 6.283185307179586 /* a blurred step's width (contrast over steepest slope)^2
                                                     * over its variance: 2 pi */
#define NAPA_EDGE_LINES_CELLS 0.5   /* widest edge, in cells, measured edge by edge ... */
#define NAPA_EDGE_BLUR_CELLS 0.3    /* ... and past this the whole picture may be fitted where the edges are refused */
#define NAPA_EDGE_PASSES 4          /* passes on a subset of rows before the one on all of them */
#define NAPA_EDGE_COARSE_ROWS 12    /* rows per mean side, about, that those passes read ... */
#define NAPA_EDGE_COARSE_CLIPPED_ROWS 24 /* ... and under clipped light, whose gain is harder to tell */
#define NAPA_EDGE_SETTLED_SD 2.5    /* an edge's reach: blur sds, plus half a pixel's extent across it, ... */
#define NAPA_EDGE_SETTLED_PX 0.1    /* ... plus this, px */
#define NAPA_EDGE_LEVEL_PX 4        /* levels are read out to this far past the reach, px */
#define NAPA_EDGE_BOW_PX 0.035      /* largest bow of the outer sides (tag_edge_straight) ... */
#define NAPA_EDGE_BOW_SE 2.3        /* ... beyond this many of its standard errors */
#define NAPA_RESPONSE_SAME 0.05     /* change in an edge's skew under which the last response table still serves, ... */
#define NAPA_RESPONSE_SAME_PACE 0.004 /* ... and in the px across it from one pixel of a row to the next */
#define NAPA_EDGE_MARGIN 0.4        /* reaches past the last kept pixel that the white margin is checked for clutter */
#define NAPA_EDGE_CLUTTERED 0.25    /* share of a segment's rows with clutter in the white margin that refuses it */
#define NAPA_EDGE_FALL 0.01         /* a keep line falling less than this per pixel does not end a row */
#define NAPA_EDGE_FAR 1e5           /* pixels: past any row's end */
#define NAPA_EDGE_LEVEL_ROWS 8      /* a station's levels are pooled over its neighbours within this many rows */
#define NAPA_EDGE_STATION_ROWS 32   /* most rows read per station: longer edges skip rows */
#define NAPA_EDGE_BLIND 0.3         /* least filter-slope sum of a station, over what its rows give unclipped ... */
#define NAPA_EDGE_BLIND_CLIPPED 0.2 /* ... and under clipped light, where some rows' pixels all lie on the flat */
#define NAPA_EDGE_NEAR_PX 0.5       /* stations this near their predicted place feed the blur equations */
#define NAPA_EDGE_AGREE_SE 3.0      /* NAPA_EDGE_AGREE_PX's allowance, in the interior lines' standard errors */
#define NAPA_EDGE_SUPPORT_PX 0.08   /* NAPA_EDGE_SUPPORT_SE's allowance, px */
#define NAPA_EDGE_MIN_CELL_PX 3.0   /* smallest cell whose edges are fitted one by one, px */
#define NAPA_EDGE_CLEAN 0.6         /* level, from dark to light, a pixel of the white margin reads above */
#define NAPA_EDGE_GAIN_SETTLED 0.05 /* gain step under which the gain has settled */
#define NAPA_EDGE_BLUR_SETTLED 0.2  /* blur variance step, over the variance, plus ... */
#define NAPA_EDGE_BLUR_SETTLED_PX2 0.02 /* ... px^2, under which a blur has settled */
#define NAPA_EDGE_BLUR_GROWTH 0.3   /* px^2 a blur variance may grow by in a step, beyond three times itself */
#define NAPA_EDGE_EARLY_BOW 1.2     /* bow, over its limit, that refuses a tag before the last, full pass */
#define NAPA_EDGE_EARLY_MISFIT 1.5  /* ... and a piece's median residual, over its bound */
#define NAPA_EDGE_EARLY_MOVE 1.2    /* corner move, over its limit, that refuses a tag after any pass before the last */
#define NAPA_EDGE_LENS_STRAIGHT_PX 0.001 /* lens_departure below which a tag is fitted in pixels: a pixel fit moves
                                          * corners by about the departure */
#define NAPA_EDGE_STEP 0.5          /* profile step, px */
#define NAPA_EDGE_CUBIC_PX 0.002    /* px a cubic may stray, at each check, to stand for a tag's lens: up to 0.004 on it */
#define NAPA_EDGE_ANCHOR_PX 1.0     /* px over which a lens' slope at a point stands for the lens: its curve puts a pixel
                                     * that far off under 0.002 px from its place */
#define NAPA_EDGE_ANCHOR_STRETCH 1.5 /* ... unless it takes a px to more than this many of the tag's own, as by a fold,
                                      * where a px can cross it: four calibrated cameras stay under 1.25 */
#define NAPA_EDGE_ASIDE_PX 0.001    /* px a chord's cubic may put a pixel off for how far aside of it that lies */
#define NAPA_EDGE_THIRD_PX 0.1      /* most of a chord's cubic term over its whole length, px: past it the terms it
                                     * leaves out tell in between, as over a whole side through a wide lens */
#define NAPA_EDGE_PROBE_CELLS 0.9   /* width probe half-length, up to NAPA_EDGE_PROBE_PX */
#define NAPA_EDGE_PROBE_PX 16.0     /* holds edges blurred over 20 px; longer probes only cost */
#define NAPA_EDGE_PROBE_SPAN 2.0    /* ... and up to this many ordinary edge widths, ... */
#define NAPA_EDGE_PROBE_LEAST 5.0   /* ... if that is over this, px */
#define NAPA_EDGE_MIN_PROBES 3      /* of the 8 width probes across each axis: fewer do not say how wide it is */
#define NAPA_EDGE_PROBE_WIDTHS 3    /* cap on a probe's width, in half-lengths: a near-flat profile gives a huge one */
#define NAPA_EDGE_WIDTH_FLOOR 0.01  /* px^2: floor of the squared widths' robust scale. Where one axis' probes agree
                                     * exactly, a smaller one weighs the other axis' below the ridge: width 0 */
#define NAPA_EDGE_MIN_WIDTH 0.5     /* floor of the predicted edge width, px */
#define NAPA_EDGE_OUTER_CAP 32      /* stations per outer side: corner precision goes as their root count; fewer
                                     * lean the fit toward the interior lines, which the agreement gate checks it by */
#define NAPA_EDGE_INNER_CAP 2       /* stations per cell of an interior segment: the outer sides carry the corners */
#define NAPA_EDGE_END_PX 0.1        /* segment end margin past the reach: junction blur and corner rounding */
#define NAPA_EDGE_MIN_DELTA 10.0    /* grey levels between a profile's light and dark levels, at least */
#define NAPA_EDGE_MAX_OFFSET_PX 1.0 /* farthest edge point from its station, px, beyond the chord's settled reach */
#define NAPA_EDGE_WEIGHT_CAP 3.0    /* largest station weight, in median weights: a few steep profiles do not lead */
#define NAPA_EDGE_PRIOR_ROOT 0.25   /* prior rows' weight 0.0625, an outer station's being about 1 */
#define NAPA_EDGE_SIGMA_FLOOR 0.03  /* px: robust scales under it are rendering noise, not the edge's */
#define NAPA_EDGE_BOW_FLOOR 0.02    /* ... in the last pass' test for bowed sides, where a station joins many rows */
#define NAPA_EDGE_SUPPORT_FLOOR 0.015 /* ... and in tag_edge_supported, over one side's own line */
#define NAPA_EDGE_HUBER 1.5         /* Huber and Tukey (95% efficient) cut-offs, in robust scales */
#define NAPA_EDGE_TUKEY 4.685
#define NAPA_EDGE_MOVE_PX 1.0       /* largest corner move kept under clipped light or with a lens ... */
#define NAPA_EDGE_MOVE_WIDTHS 0.4   /* ... and else in widths of the widest edge: blur sets how far off they are */
#define NAPA_EDGE_LOCATE_PX 0.5     /* largest standard error of a corner the interior lines alone put there */
#define NAPA_EDGE_MAX_INSET 0.5     /* largest shift, in edge widths across that axis */
#define NAPA_EDGE_OUTER_MISFIT_PX 0.08 /* residual of most of a quarter of an outer side, px */
#define NAPA_EDGE_INNER_MISFIT_PX 0.10 /* ... of an interior line's stations of one polarity */
#define NAPA_EDGE_MISFIT_SE 2.7        /* ... beyond this many standard errors of their median */
#define NAPA_EDGE_SUPPORT_SE 4.0    /* largest corner offset from an outer side's own line, in its standard errors */
#define NAPA_EDGE_AGREE_PX 0.14     /* largest corner distance from where the interior lines alone put it */

enum {
    EDGE_LINES = 18, /* u = 0..8, then v = 0..8 */
    EDGE_MAX_SEGMENTS = 144,
    EDGE_MAX_SAMPLES = 256, /* a multiple of 4: profile_fixed stores four at a time */
    EDGE_MAX_STATIONS = 4 * NAPA_EDGE_OUTER_CAP + 2 * 7 * 8 * NAPA_EDGE_INNER_CAP,
    EDGE_LINE_STATIONS = NAPA_EDGE_OUTER_CAP > 8 * NAPA_EDGE_INNER_CAP ? NAPA_EDGE_OUTER_CAP : 8 * NAPA_EDGE_INNER_CAP,
    EDGE_PROBES = 16,
    EDGE_MIN_PIECE = 2, /* stations of a piece judged by tag_edge_explained */
    EDGE_LOOKS = 8,     /* moves of an edge_anchor for one pixel; two are the rule from half a side away */
    EDGE_TOGETHER = 16, /* rows measured step by step together ... */
    EDGE_STRIP = 384, /* ... of at most this many pixels, less 8 */
    EDGE_TILE_BYTES = 1 << 15, /* largest edge_tile: well within a Cortex-A76's second-level cache */
    EDGE_PARAMS = 10,
    EDGE_MAX_PARAMS = 16, /* the whole-tag fit's (tag_edge_blur.c) */
    EDGE_PRIORS = 8 /* two outer lines through each given corner */
};

typedef struct {
    signed char line, a0, a1, sigma; /* cells [a0, a1] along line; sigma +1: dark at the larger coordinate */
} edge_segment;

typedef struct {
    double x, y, root, k, along; /* edge point, normalised frame; square root of its weight; pixels per frame unit
                                  * across its line there; tag coordinate along an outer line, -1..1 */
    int line, sigma;             /* sigma 0: a prior row, without the shift */
} edge_row;

typedef struct {
    double c0x, c0y, s, inv_s, G[9], H[9]; /* inv_s = 1 / s; H = adj(G) / its centre weight, tag t -> frame */
    signed char colour[10][10];     /* [v + 1][u + 1] for cells -1..8: 1 light, 0 dark */
    const napa_lens *lens;          /* NULL: frame = (image - c0) / s; else (plane - c0) / s, or of the plane's stand-in */
    double ray[9];                  /* with a lens, homography from the frame to the rays its pixels see, ... */
    double cubic[10][2], reach;     /* ... and the pixel as a cubic of the frame point, neither coordinate past reach */
} edge_frame;

/* A frame point's pixel p, the unit pixel normal n there of a line with unit frame normal m, the frame steps per pixel
 * along n (e) and along the tangent (-ny, nx) (t), and k, pixels per frame unit along m. */
typedef struct {
    vec2 p;
    double nx, ny, ex, ey, tx, ty, k;
} edge_ray;

/* Quiet ring light, border dark, payload light where the rotation-0 code bit is set. */
static void tag_edge_template(const family_layout *L, int id, signed char colour[10][10]) {
    const uint64_t code = L->codes[id];
    for (int v = -1; v <= 8; v++)
        for (int u = -1; u <= 8; u++) colour[v + 1][u + 1] = (signed char)(u < 0 || v < 0 || u > 7 || v > 7);
    for (int k = 0; k < L->nbits; k++) {
        const int u = L->cell[k] % L->grid - L->outer, v = L->cell[k] / L->grid - L->outer;
        colour[v + 1][u + 1] = (signed char)((code >> (L->nbits - 1 - k)) & 1);
    }
}

/* Maximal same-polarity runs of unit cell edges: lines u = c, then v = c, c ascending, cells ascending. */
static int tag_edge_segments(signed char colour[10][10], edge_segment *seg) {
    int n = 0;
    for (int line = 0; line < EDGE_LINES; line++) {
        const int c = line % 9;
        int open = 0;
        for (int r = 0; r < 8; r++) {
            const int lo = line < 9 ? colour[r + 1][c] : colour[c][r + 1];
            const int hi = line < 9 ? colour[r + 1][c + 1] : colour[c + 1][r + 1];
            const signed char sigma = (signed char)(hi == 0 ? 1 : -1);
            if (lo == hi) open = 0;
            else if (open && seg[n - 1].sigma == sigma) seg[n - 1].a1 = (signed char)(r + 1);
            else seg[n++] = (edge_segment){(signed char)line, (signed char)r, (signed char)(r + 1), sigma}, open = 1;
        }
    }
    return n;
}

static void adjugate3(const double m[9], double a[9]) {
    a[0] = m[4] * m[8] - m[5] * m[7], a[1] = m[2] * m[7] - m[1] * m[8], a[2] = m[1] * m[5] - m[2] * m[4];
    a[3] = m[5] * m[6] - m[3] * m[8], a[4] = m[0] * m[8] - m[2] * m[6], a[5] = m[2] * m[3] - m[0] * m[5];
    a[6] = m[3] * m[7] - m[4] * m[6], a[7] = m[1] * m[6] - m[0] * m[7], a[8] = m[0] * m[4] - m[1] * m[3];
}

/* Whether a line carries an outer side of the tag. */
static int tag_edge_outer(int line) { return line % 9 == 0 || line % 9 == 8; }
#define EDGE_OUTER_LINES (1u | 1u << 8 | 1u << 9 | 1u << 17) /* ... a bit each */

/* The outer sides' segments and the interior ones at least `cells` long, into out; returns how many. A pass on few rows
 * spends more on a segment of one cell than its row or two tell. */
static int tag_edge_longer(const edge_segment *seg, int nseg, int cells, edge_segment *out) {
    int n = 0;
    for (int g = 0; g < nseg; g++)
        if (tag_edge_outer(seg[g].line) || seg[g].a1 - seg[g].a0 >= cells) out[n++] = seg[g];
    return n;
}

/* l = G^T L for line u = c or v = c. */
static void tag_edge_line(const double G[9], int line, double l[3]) {
    const int m = line < 9 ? 0 : 3;
    const double tau = (line % 9 - 4) * 0.25;
    for (int j = 0; j < 3; j++) l[j] = G[m + j] - tau * G[6 + j];
}

/* Frame point of cell coordinates (u, v). Callers stay in the square 0..8, which is in front once its corners are
 * (tag_edge_corners): the weight is affine in (u, v). */
static void tag_edge_point(const double H[9], double u, double v, double *x, double *y) {
    const double tu = (u - 4) * 0.25, tv = (v - 4) * 0.25, inv = 1 / (H[6] * tu + H[7] * tv + H[8]);
    *x = (H[0] * tu + H[1] * tv + H[2]) * inv, *y = (H[3] * tu + H[4] * tv + H[5]) * inv;
}

static void tag_edge_on_line(const double H[9], int line, double along, double *x, double *y) {
    const double c = line % 9;
    if (line < 9) tag_edge_point(H, c, along, x, y);
    else tag_edge_point(H, along, c, x, y);
}

/* H from G, scaled so the tag centre has weight 1; 0 when the centre is not in front. */
static int tag_edge_inverse(const double G[9], double H[9]) {
    adjugate3(G, H);
    if (!(H[8] > 0)) return 0;
    const double inv = 1 / H[8];
    for (int k = 0; k < 9; k++) H[k] *= inv;
    return 1;
}

/* Frame corners (0,0), (8,0), (8,8), (0,8) of H = tag_edge_inverse(G); 0 unless each lies in front of H, which also
 * keeps them finite, and of G, which a mirrored one (det(G) < 0) puts them behind. */
static int tag_edge_corners(const double G[9], const double H[9], vec2 corner[4]) {
    static const double cu[4] = {0, 8, 8, 0}, cv[4] = {0, 0, 8, 8};
    for (int k = 0; k < 4; k++) {
        if (!(H[6] * (cu[k] - 4) * 0.25 + H[7] * (cv[k] - 4) * 0.25 + H[8] > 0)) return 0;
        tag_edge_point(H, cu[k], cv[k], &corner[k].x, &corner[k].y);
        if (!(G[6] * corner[k].x + G[7] * corner[k].y + G[8] > 0)) return 0;
    }
    return 1;
}

/* The normalised frame of corners q (canonical order, plane coordinates) and G from them; 0 when the tag centre is not
 * in front of G (a mirrored quad, or non-finite or coincident corners, whose NaN reaches H's centre weight). Callers
 * then test the corners (tag_edge_corners): in front of G is in front of the given corners, which H maps the tag
 * corners to. */
static int tag_edge_frame(const double q[8], edge_frame *f, vec2 norm[4]) {
    double Hs[9], H0[9];
    f->c0x = f->c0y = f->s = 0;
    for (int k = 0; k < 4; k++) {
        f->c0x += 0.25 * q[2 * k], f->c0y += 0.25 * q[2 * k + 1];
        f->s += 0.125 * vec_length(q[2 * ((k + 1) & 3)] - q[2 * k], q[2 * ((k + 1) & 3) + 1] - q[2 * k + 1]);
    }
    if (!(f->s > 0)) return 0;
    f->inv_s = 1 / f->s;
    for (int k = 0; k < 4; k++) norm[k] = (vec2){(q[2 * k] - f->c0x) / f->s, (q[2 * k + 1] - f->c0y) / f->s};
    /* H0 = square_to_quad(norm) * A, A taking t in [-1, 1] to [0, 1]. */
    square_to_quad(norm, Hs);
    for (int r = 0; r < 3; r++) {
        H0[3 * r] = 0.5 * Hs[3 * r], H0[3 * r + 1] = 0.5 * Hs[3 * r + 1];
        H0[3 * r + 2] = 0.5 * Hs[3 * r] + 0.5 * Hs[3 * r + 1] + Hs[3 * r + 2];
    }
    adjugate3(H0, f->G);
    if (f->G[8] == 0) return 0;
    const double unit = 1 / f->G[8];
    for (int k = 0; k < 9; k++) f->G[k] *= unit;
    return tag_edge_inverse(f->G, f->H);
}

/* The pixel of frame point (x, y) by the lens itself, and its slopes as tag_edge_pixel's. */
static int tag_edge_project(const edge_frame *f, double x, double y, vec2 *p, double J[4]) {
    const double *R = f->ray;
    const double r[3] = {R[0] * x + R[1] * y + R[2], R[3] * x + R[4] * y + R[5], R[6] * x + R[7] * y + R[8]};
    double D[2][3];
    if (J == NULL) return lens_project_d(f->lens, r, p, NULL);
    if (!lens_project_d(f->lens, r, p, D)) return 0;
    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 2; k++) J[2 * i + k] = D[i][0] * R[k] + D[i][1] * R[3 + k] + D[i][2] * R[6 + k];
    return 1;
}

static int tag_edge_pixel(const edge_frame *f, double x, double y, vec2 *p, double J[4]);

/* Fits f->cubic, terms 1, x, x^2, x^3, y, xy, x^2 y, y^2, x y^2, y^3, to the lens over the tag and a tenth more, unless
 * it strays over NAPA_EDGE_CUBIC_PX. A tag takes hundreds of looks through its lens, this 20: 16 at the 4 x 4 Chebyshev
 * nodes, whose sums give the Chebyshev terms' weights c, and with them the mixed terms the cubic leaves out. x^4 and y^4
 * alone read 0 at every node, and x^5 and y^5 as cubics, so each axis is also checked at both its ends, on a node of the
 * other, where that one's own read 0. */
static void tag_edge_cubic(edge_frame *f) {
    static const double node[4] = {0.92387953251128674, 0.38268343236508977, -0.38268343236508977,
                                   -0.92387953251128674};
    double T[4][4], at[2][4][4], c[4][4], reach = 0; /* T[i][k]: Chebyshev polynomial i at node k, times its weight */
    vec2 corner[4], p;
    f->reach = -1;
    if (!tag_edge_corners(f->G, f->H, corner)) return;
    for (int k = 0; k < 4; k++) {
        if (fabs(corner[k].x) > reach) reach = fabs(corner[k].x);
        if (fabs(corner[k].y) > reach) reach = fabs(corner[k].y);
    }
    reach *= 1.1;
    for (int k = 0; k < 4; k++) {
        const double t = node[k];
        T[0][k] = 0.25, T[1][k] = 0.5 * t, T[2][k] = t * t - 0.5, T[3][k] = t * (2 * t * t - 1.5);
        for (int l = 0; l < 4; l++) {
            if (!tag_edge_project(f, reach * t, reach * node[l], &p, NULL)) return;
            at[0][k][l] = p.x, at[1][k][l] = p.y;
        }
    }
    const double a = 1 / reach, a2 = a * a, a3 = a2 * a;
    for (int d = 0; d < 2; d++) {
        double left = 0;
        for (int i = 0; i < 4; i++) {
            double row[4] = {0};
            for (int k = 0; k < 4; k++)
                for (int l = 0; l < 4; l++) row[l] += T[i][k] * at[d][k][l];
            for (int j = 0; j < 4; j++) {
                c[i][j] = row[0] * T[j][0] + row[1] * T[j][1] + row[2] * T[j][2] + row[3] * T[j][3];
                if (i + j > 3) left += fabs(c[i][j]);
            }
        }
        if (!(left <= NAPA_EDGE_CUBIC_PX)) return;
        const double terms[10] = {
            c[0][0] - c[2][0] - c[0][2], (c[1][0] - 3 * c[3][0] - c[1][2]) * a, 2 * c[2][0] * a2, 4 * c[3][0] * a3,
            (c[0][1] - 3 * c[0][3] - c[2][1]) * a, c[1][1] * a2, 2 * c[2][1] * a3, 2 * c[0][2] * a2,
            2 * c[1][2] * a3, 4 * c[0][3] * a3};
        for (int k = 0; k < 10; k++) f->cubic[k][d] = terms[k];
    }
    f->reach = reach;
    for (int k = 0; k < 4; k++) {
        const double end = k & 1 ? -reach : reach, x = k < 2 ? end : reach * node[1], y = k < 2 ? reach * node[1] : end;
        vec2 q;
        if (!tag_edge_pixel(f, x, y, &p, NULL) || !tag_edge_project(f, x, y, &q, NULL) ||
            !(vec_length(p.x - q.x, p.y - q.y) <= NAPA_EDGE_CUBIC_PX)) {
            f->reach = -1;
            return;
        }
    }
}

/* Puts f behind a lens: its frame lies in the lens' plane or, with warp, in what that homography takes to the plane. */
static void tag_edge_through(edge_frame *f, const lens_frame *lens, const double *warp) {
    static const double same[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double *W = warp != NULL ? warp : same;
    double P[3][3]; /* frame to plane; the frame's origin lies on the tag, in front of the camera */
    for (int r = 0; r < 3; r++) {
        P[r][0] = W[3 * r] * f->s, P[r][1] = W[3 * r + 1] * f->s;
        P[r][2] = W[3 * r] * f->c0x + W[3 * r + 1] * f->c0y + W[3 * r + 2];
    }
    const double way = P[2][2] < 0 ? -1 : 1;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            f->ray[3 * r + c] = way * (P[2][c] * lens->e[2][r] +
                                       (P[0][c] * lens->e[0][r] + P[1][c] * lens->e[1][r]) * lens->inv_scale);
    f->lens = lens->L;
    tag_edge_cubic(f);
}

/* Pixel point of frame point (x, y) and J, pixels per frame unit there (row-major; NULL to skip); 0 when the lens
 * cannot map it. */
static int tag_edge_pixel(const edge_frame *f, double x, double y, vec2 *p, double J[4]) {
    if (f->lens == NULL) {
        *p = (vec2){f->c0x + f->s * x, f->c0y + f->s * y};
        if (J != NULL) J[0] = J[3] = f->s, J[1] = J[2] = 0;
        return 1;
    }
    if (!(fabs(x) <= f->reach && fabs(y) <= f->reach)) return tag_edge_project(f, x, y, p, J);
    /* Both pixel coordinates at once. */
    two_doubles q[10];
    for (int k = 0; k < 10; k++) q[k] = two_load(f->cubic[k]);
    const two_doubles by = two_add_scaled(q[5], q[6], x), yy = two_add_scaled(q[7], q[8], x);
    const two_doubles y1 = two_add_scaled(q[4], by, x);
    const two_doubles along = two_add_scaled(q[0], two_add_scaled(q[1], two_add_scaled(q[2], q[3], x), x), x);
    double at[2], in[2][2];
    two_store(at, two_add_scaled(along, two_add_scaled(y1, two_add_scaled(yy, q[9], y), y), y));
    *p = (vec2){at[0], at[1]};
    if (J == NULL) return 1;
    const two_doubles x1 = two_add_scaled(q[1], two_add_scaled(two_scaled(q[2], 2), q[3], 3 * x), x);
    two_store(in[0], two_add_scaled(x1, two_add_scaled(two_add_scaled(by, q[6], x), q[8], y), y));
    two_store(in[1], two_add_scaled(y1, two_add_scaled(two_scaled(yy, 2), q[9], 3 * y), y));
    J[0] = in[0][0], J[1] = in[1][0], J[2] = in[0][1], J[3] = in[1][1];
    return 1;
}

/* A frame point, its pixel and the lens' slope back there, frame units per px. */
typedef struct {
    double x, y, back[4];
    vec2 p;
} edge_anchor;

/* 0, leaving at as it was, when the lens cannot map frame point (x, y) or folds there. */
static int tag_edge_anchor(const edge_frame *f, double x, double y, edge_anchor *at) {
    vec2 p;
    double J[4];
    if (!tag_edge_pixel(f, x, y, &p, J)) return 0;
    const double det = J[0] * J[3] - J[1] * J[2];
    if (!(det > 0)) return 0;
    const double inv = 1 / det;
    at->x = x, at->y = y, at->p = p;
    at->back[0] = J[3] * inv, at->back[1] = -J[1] * inv, at->back[2] = -J[2] * inv, at->back[3] = J[0] * inv;
    return 1;
}

/* The frame point (x, y) of a pixel, by the slope at the anchor returned: near or, moved there, one that lies
 * NAPA_EDGE_ANCHOR_PX away at most. Near moves with it, once for a pixel some px off, so points in turn along an edge
 * cost one look through the lens each. By a fold, where the slope back stretches, the anchor moves until it is there and
 * near stays: from so steep a place the way to the next point can end anywhere. NULL when the lens cannot map a point on
 * the way. */
static const edge_anchor *tag_edge_unproject(const edge_frame *f, vec2 pixel, edge_anchor *near, edge_anchor *moved,
                                             double *x, double *y) {
    const double s2 = f->inv_s * f->inv_s;
    const edge_anchor *at = near;
    for (int look = 0;; look++) {
        const double ex = pixel.x - at->p.x, ey = pixel.y - at->p.y, e2 = ex * ex + ey * ey;
        const double *b = at->back, dx = b[0] * ex + b[1] * ey, dy = b[2] * ex + b[3] * ey, d2 = dx * dx + dy * dy;
        *x = at->x + b[0] * ex + b[1] * ey, *y = at->y + b[2] * ex + b[3] * ey;
        if (e2 <= NAPA_EDGE_ANCHOR_PX * NAPA_EDGE_ANCHOR_PX) {
            if (d2 < NAPA_EDGE_ANCHOR_STRETCH * NAPA_EDGE_ANCHOR_STRETCH * s2 * e2) {
                if (at == moved) *near = *moved;
                return at;
            }
            if (d2 <= 1e-12 * s2) return at; /* there, to a millionth of a px */
        }
        if (look == EDGE_LOOKS || !tag_edge_anchor(f, *x, *y, moved)) return NULL;
        at = moved;
    }
}

/* The edge_ray of frame point (x, y) and unit frame normal (mx, my): n along J^-T m, which is normal to the line's
 * image; 0 when the lens cannot map the point or folds there. */
static int tag_edge_ray(const edge_frame *f, double x, double y, double mx, double my, edge_ray *r) {
    double J[4];
    if (f->lens == NULL) { /* J = s I */
        const double inv = f->inv_s;
        r->p = (vec2){f->c0x + f->s * x, f->c0y + f->s * y};
        r->nx = mx, r->ny = my, r->k = f->s;
        r->ex = mx * inv, r->ey = my * inv, r->tx = -my * inv, r->ty = mx * inv;
        return 1;
    }
    if (!tag_edge_pixel(f, x, y, &r->p, J)) return 0;
    const double det = J[0] * J[3] - J[1] * J[2];
    if (!(det > 0)) return 0;
    const double qx = (J[3] * mx - J[2] * my) / det, qy = (J[0] * my - J[1] * mx) / det, q = vec_length(qx, qy);
    if (!(q > 0 && q < HUGE_VAL)) return 0;
    r->nx = qx / q, r->ny = qy / q, r->k = 1 / q;
    r->ex = (J[3] * r->nx - J[1] * r->ny) / det, r->ey = (J[0] * r->ny - J[2] * r->nx) / det;
    r->tx = (-J[3] * r->ny - J[1] * r->nx) / det, r->ty = (J[2] * r->ny + J[0] * r->nx) / det;
    return 1;
}

/* K samples NAPA_EDGE_STEP apart from (x, y) along (dx, dy), through fit_sides' fixed-point sampler (16.16 positions,
 * 8.24 values) and its endpoint test; 0 when any falls outside [0, w - 1) x [0, h - 1). */
static int tag_edge_samples(const image_view *im, double x, double y, double dx, double dy, int K, uint32_t *prof) {
    if (!(x >= 0 && y >= 0 && x < im->w - 1 && y < im->h - 1)) return 0;
    const double ixd = dx * NAPA_EDGE_STEP * 65536.0, iyd = dy * NAPA_EDGE_STEP * 65536.0;
    const int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
    const int32_t fxp = (int32_t)(x * 65536.0), fyp = (int32_t)(y * 65536.0);
    const int64_t endx = fxp + (int64_t)(K - 1) * ixp, endy = fyp + (int64_t)(K - 1) * iyp;
    if (!(endx >= 0 && endy >= 0 && endx < ((int64_t)(im->w - 1) << 16) && endy < ((int64_t)(im->h - 1) << 16)))
        return 0;
    profile_fixed(im->p, im->stride, fxp, fyp, ixp, iyp, K, prof);
    return 1;
}

/* The last sample of a profile before it crosses level mid, when it does so exactly once, light to dark (a clean edge
 * with nothing else in reach); else -1. Samples are integers: mid in their unit. */
static int tag_edge_one_crossing(const uint32_t *v, int K, double mid) {
    const uint32_t level = (uint32_t)ceil(mid); /* v >= mid */
    int n = 0, at = 0, above = v[0] >= level;
    for (int j = 0; j + 1 < K; j++) {
        const int next = v[j + 1] >= level, cross = above != next;
        n += cross, at = cross ? j : at, above = next;
    }
    return n == 1 && v[at] >= level ? at : -1;
}

/* median_of's value of a[0, n), which it reorders: one quickselect, which leaves the k smallest values before position
 * k, whose partition moves values without data-dependent branches (select_kth's mispredictions cost a Cortex-A76 a
 * tenth of the fit). A pivot at its range's minimum gathers its ties: repeated values (clipped levels, whole-pixel
 * cells) would otherwise leave the range one at a time. */
static NAPA_NOINLINE double tag_edge_median(double *a, int n) {
    double buf[EDGE_MAX_STATIONS];
    double *src = a, *dst = buf;
    const int k = n / 2;
    int lo = 0, hi = n - 1, has_left = 0;
    double left_max = 0;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        const double p = src[mid];
        src[mid] = src[hi];
        int l = lo, r = hi;
        for (int i = lo; i < hi; i++) {
            const double x = src[i];
            const int lt = x < p;
            dst[l] = x, dst[r] = x;
            l += lt, r -= !lt;
        }
        dst[l] = p;
        if (l == lo && k > lo) {
            src[lo] = p;
            int le = lo + 1, gt = hi;
            for (int i = lo + 1; i <= hi; i++) {
                const double x = dst[i];
                const int eq = !(p < x);
                src[le] = x, src[gt] = x;
                le += eq, gt -= !eq;
            }
            if (k < le) return p;
            if (!has_left || p > left_max) left_max = p, has_left = 1;
            lo = le;
            continue;
        }
        double *tmp = src;
        src = dst, dst = tmp;
        if (l == k) break;
        if (k < l) hi = l - 1;
        else {
            if (!has_left || p > left_max) left_max = p, has_left = 1;
            lo = l + 1;
        }
    }
    const double upper = src[k];
    if (n & 1) return upper;
    double lower = has_left ? left_max : src[lo];
    for (int i = lo; i < k; i++)
        if (src[i] > lower) lower = src[i];
    return 0.5 * (lower + upper);
}

/* Blur covariance (a, b, c) with width^2 = a nx^2 + 2 b nx ny + c ny^2, from 4 profiles per outer side, one cell
 * deep, width = tag contrast / steepest slope; 3 Huber-reweighted least-squares passes. Profiles that cross the
 * tag's mid level more than once (a narrow quiet zone, an occluder) are left out. Where opposite sides blur unlike, the
 * form can go negative in between the two side directions; it is only asked for directions near those. */
static int tag_edge_width_model(const edge_frame *f, const image_view *im, double black, double white, double width,
                                double cov[3]) {
    static const int outer[4] = {0, 8, 9, 17};
    double row[EDGE_PROBES][3], w2[EDGE_PROBES], wt[EDGE_PROBES], res[EDGE_PROBES], scratch[EDGE_PROBES];
    uint32_t prof[EDGE_MAX_SAMPLES];
    const double delta = white - black, mid = 0.5 * (white + black), wide = NAPA_EDGE_PROBE_SPAN * width;
    const double least = wide > NAPA_EDGE_PROBE_LEAST ? wide : NAPA_EDGE_PROBE_LEAST;
    const double most = least < NAPA_EDGE_PROBE_PX ? least : NAPA_EDGE_PROBE_PX;
    int m = 0, across[2] = {0, 0};
    for (int i = 0; i < 4; i++) {
        const int line = outer[i], c = line % 9;
        const double sigma = c == 0 ? 1 : -1;
        double l[3], li[3];
        tag_edge_line(f->G, line, l);
        tag_edge_line(f->G, line + (c == 0 ? 1 : -1), li);
        const double N = vec_length(l[0], l[1]), Ni = vec_length(li[0], li[1]);
        for (int j = 0; j < EDGE_PROBES / 4; j++) {
            double x, y;
            edge_ray r;
            tag_edge_on_line(f->H, line, 1 + 2 * j, &x, &y);
            if (!tag_edge_ray(f, x, y, sigma * l[0] / N, sigma * l[1] / N, &r)) continue;
            double half = NAPA_EDGE_PROBE_CELLS * r.k * fabs(li[0] * x + li[1] * y + li[2]) / Ni;
            if (!(half >= 0)) continue; /* a degenerate frame: NaN */
            if (half > most) half = most;
            const int nh = (int)floor(half / NAPA_EDGE_STEP), K = 2 * nh + 1;
            const double back = nh * NAPA_EDGE_STEP;
            if (!tag_edge_samples(im, r.p.x - back * r.nx, r.p.y - back * r.ny, r.nx, r.ny, K, prof)) continue;
            if (tag_edge_one_crossing(prof, K, mid * 16777216.0) < 0) continue;
            int64_t g = 0;
            for (int k = 1; k + 1 < K; k++)
                if ((int64_t)prof[k - 1] - prof[k + 1] > g) g = (int64_t)prof[k - 1] - prof[k + 1];
            /* One crossing makes the slope there positive. */
            double w = delta / (g * (1.0 / 16777216.0) / (2 * NAPA_EDGE_STEP));
            if (w > NAPA_EDGE_PROBE_WIDTHS * half) w = NAPA_EDGE_PROBE_WIDTHS * half;
            row[m][0] = r.nx * r.nx, row[m][1] = 2 * r.nx * r.ny, row[m][2] = r.ny * r.ny;
            w2[m] = w * w, wt[m] = 1, m++, across[i / 2]++;
        }
    }
    /* Two opposite sides alone would leave the other axis' widths to what little skew their normals have. */
    if (across[0] < NAPA_EDGE_MIN_PROBES || across[1] < NAPA_EDGE_MIN_PROBES) return 0;
    for (int it = 0; it < 3; it++) {
        double a[12] = {0};
        for (int i = 0; i < m; i++)
            for (int p = 0; p < 3; p++) {
                for (int q = 0; q < 3; q++) a[p * 4 + q] += wt[i] * row[i][p] * row[i][q];
                a[p * 4 + 3] += wt[i] * row[i][p] * w2[i];
            }
        /* Two side directions leave b free on an unskewed tag: a tiny ridge holds it at 0 there. */
        const double ridge = 1e-9 * (a[0] + a[5] + a[10]);
        for (int p = 0; p < 3; p++) a[p * 4 + p] += ridge;
        if (!solve_linear(a, 3, cov)) return 0;
        for (int i = 0; i < m; i++)
            res[i] = fabs(w2[i] - (row[i][0] * cov[0] + row[i][1] * cov[1] + row[i][2] * cov[2]));
        memcpy(scratch, res, sizeof(double) * (size_t)m); /* res keeps its order for the weights */
        const double spread = 1.4826 * tag_edge_median(scratch, m);
        const double scale = spread > NAPA_EDGE_WIDTH_FLOOR ? spread : NAPA_EDGE_WIDTH_FLOOR;
        for (int i = 0; i < m; i++) wt[i] = res[i] <= NAPA_EDGE_HUBER * scale ? 1 : NAPA_EDGE_HUBER * scale / res[i];
    }
    return 1;
}

static double tag_edge_width(const double cov[3], double nx, double ny) {
    const double w2 = cov[0] * nx * nx + 2 * cov[1] * nx * ny + cov[2] * ny * ny;
    return w2 > NAPA_EDGE_MIN_WIDTH * NAPA_EDGE_MIN_WIDTH ? sqrt(w2) : NAPA_EDGE_MIN_WIDTH;
}

/* The pixels of the tag's grid corners, [v][u], NaN, which no chord accepts, where the lens cannot map one, and their
 * frame points. */
typedef struct {
    vec2 at[9][9], frame[9][9];
} edge_grid;

static void tag_edge_grid(const edge_frame *f, edge_grid *grid) {
    for (int v = 0; v < 9; v++)
        for (int u = 0; u < 9; u++) {
            double x, y;
            tag_edge_point(f->H, u, v, &x, &y);
            grid->frame[v][u] = (vec2){x, y};
            if (!tag_edge_pixel(f, x, y, &grid->at[v][u], NULL)) grid->at[v][u] = (vec2){NAN, NAN};
        }
}

/* The corner `along` cells along a line, of a grid's pixels or frame points. */
static const vec2 *tag_edge_node(const vec2 at[9][9], int line, int along) {
    return line < 9 ? &at[along][line] : &at[line - 9][along];
}

/* A segment in the image: its start p, unit tangent t toward cell a1 and unit normal n of its chord, toward the dark
 * side, its length, and the edge's departure from the chord, bow a (length - a) px at a, the lens'. Past settled px the
 * response is flat. A pixel a along t and y past the edge along n belongs to side 0 (dark, y > 0) or 1 (light) and
 * counts while keep[side][k] . (a, y, 1) >= 0 for k = 0..2: clear of the edges that cross the segment at its two ends
 * and of the next parallel one. The white margin counts as deep as the border beside it. */
typedef struct {
    vec2 p, t, n;
    double length, settled, bow, keep[2][3][3];
    edge_anchor middle, near; /* with a lens, the edge's middle, and the same, then a point placed since; ... */
    double curve[2][3], aside, k; /* ... its tag_edge_curve, px aside of the chord at which it still holds, and the
                                   * pixels per frame unit across it; ... */
    double line[3], line_length; /* ... and the edge's line, |(l0, l1)| */
    double from, to; /* a pixel row that crosses the edge outside [from, to] keeps none */
    double depth; /* of the shallower side's cells, px, at most */
} edge_chord;

/* Pixels per frame unit across the line of chord c by the lens' slope back at a point of it; 0 when there are none. */
static double tag_edge_across(const edge_chord *c, const double b[4]) {
    const double *l = c->line, k = c->line_length / vec_length(b[0] * l[0] + b[2] * l[1], b[1] * l[0] + b[3] * l[1]);
    return k < HUGE_VAL ? k : 0;
}

/* The row of a measured edge point at pixel (x, y) on chord c of segment s: its frame point, the pixels per frame unit
 * across the line there and, when outer, its tag coordinate along the line; 0 when the lens cannot map it. Near the
 * edge its frame point is the chord's own cubic's, which costs no look through the lens; else one from c->near on. */
static NAPA_FORCE_INLINE int tag_edge_place(const edge_frame *f, double x, double y, const edge_segment *s,
                                            int outer, edge_chord *c, edge_row *out) {
    double X = (x - f->c0x) * f->inv_s, Y = (y - f->c0y) * f->inv_s, k = f->s;
    if (f->lens != NULL) {
        const edge_anchor *at = &c->middle;
        const double ex = x - at->p.x, ey = y - at->p.y, *b = at->back;
        const double e = ex * c->t.x + ey * c->t.y, n = ex * c->n.x + ey * c->n.y;
        if (fabs(n) <= c->aside) {
            const double *u = c->curve[0], *v = c->curve[1];
            X = at->x + b[0] * ex + b[1] * ey + ((u[0] + u[1] * e) * e + u[2] * n) * e;
            Y = at->y + b[2] * ex + b[3] * ey + ((v[0] + v[1] * e) * e + v[2] * n) * e;
            k = c->k;
        } else {
            edge_anchor moved;
            if (!(at = tag_edge_unproject(f, (vec2){x, y}, &c->near, &moved, &X, &Y))) return 0;
            k = tag_edge_across(c, at->back);
        }
        if (!(k > 0)) return 0;
    }
    const double *g = f->G + (s->line < 9 ? 3 : 0), w = f->G[6] * X + f->G[7] * Y + f->G[8];
    if (!(w > 0)) return 0; /* on or behind the tag's horizon */
    /* The checks of a side's parts alone ask how far along it a point lies, and the division costs. */
    const double along = outer ? (g[0] * X + g[1] * Y + g[2]) / w : 0;
    *out = (edge_row){X, Y, 0, k, along, s->line, s->sigma};
    return 1;
}

/* With c's middle at hand, how far a frame point lies from where the lens' slope there puts it: e px along the chord
 * from the middle and n px aside of it, ((curve[0] + curve[1] e) e + curve[2] n) e + rest n^2, each coordinate's four
 * from the ends of the segment and of the same stretch of a parallel line of the grid, where it is right. The middle
 * lies on the edge and not the chord, so the segment's own ends lie aside of it too, by the lens' bow. Points are
 * placed without the last term, which sets how far aside the rest holds. */
static void tag_edge_curve(const edge_frame *f, const edge_grid *grid, const edge_segment *s, edge_chord *c) {
    const edge_anchor *m = &c->middle;
    const int beside = s->line % 9 ? s->line - 1 : s->line + 1;
    double off[2][2][2], e[2][2], n[2][2];
    for (int line = 0; line < 2; line++)
        for (int end = 0; end < 2; end++) {
            const int along = end ? s->a1 : s->a0, l = line ? beside : s->line;
            const vec2 q = *tag_edge_node(grid->at, l, along), p = *tag_edge_node(grid->frame, l, along);
            const double ex = q.x - m->p.x, ey = q.y - m->p.y;
            e[line][end] = ex * c->t.x + ey * c->t.y, n[line][end] = ex * c->n.x + ey * c->n.y;
            off[line][end][0] = p.x - m->x - m->back[0] * ex - m->back[1] * ey;
            off[line][end][1] = p.y - m->y - m->back[2] * ex - m->back[3] * ey;
        }
    /* The first two terms meet any value at the segment's two ends, so they take back what those in n e (lean) and n^2
     * (bulge) are there; the other line's ends then give these two. */
    const double per0 = 1 / e[0][0], per1 = 1 / e[0][1], per = 1 / c->length, own = n[0][0];
    const double lean1 = own * (per1 - per0) * per, lean0 = own * per0 - lean1 * e[0][0];
    const double bulge1 = lean1 * own * (per1 + per0), bulge0 = own * own * per0 * per0 - bulge1 * e[0][0];
    double by[2][2]; /* the two terms at the other line's ends, less that */
    for (int end = 0; end < 2; end++) {
        const double a = e[1][end], y = n[1][end];
        by[end][0] = (y - (lean0 + lean1 * a) * a) * a, by[end][1] = y * y - (bulge0 + bulge1 * a) * a * a;
    }
    const double inv = 1 / (by[0][0] * by[1][1] - by[1][0] * by[0][1]);
    double third = 0, across = 0, all = 0;
    for (int d = 0; d < 2; d++) {
        double *to = c->curve[d], left[2];
        const double end0 = off[0][0][d] * per0 * per0, to1 = (off[0][1][d] * per1 * per1 - end0) * per;
        const double to0 = end0 - to1 * e[0][0];
        for (int end = 0; end < 2; end++)
            left[end] = off[1][end][d] - (to0 + to1 * e[1][end]) * e[1][end] * e[1][end];
        const double rest = (by[0][0] * left[1] - by[1][0] * left[0]) * inv;
        to[2] = (left[0] * by[1][1] - left[1] * by[0][1]) * inv;
        to[0] = to0 - to[2] * lean0 - rest * bulge0, to[1] = to1 - to[2] * lean1 - rest * bulge1;
        third = fmax(third, fabs(to[1])), across = fmax(across, fabs(rest));
        all += fabs(to[0]) + fabs(to[1]) + fabs(to[2]) + fabs(rest); /* fmax would drop a NaN */
    }
    const double most = NAPA_EDGE_ASIDE_PX / (across * f->s);
    c->aside = most < NAPA_EDGE_ANCHOR_PX * NAPA_EDGE_ANCHOR_PX ? sqrt(most) : NAPA_EDGE_ANCHOR_PX;
    if (!(all < HUGE_VAL && third * f->s * c->length * c->length * c->length <= NAPA_EDGE_THIRD_PX)) c->aside = -1;
}

static int tag_edge_chord(const edge_frame *f, const edge_grid *grid, const edge_segment *s, double sd, edge_chord *c) {
    const int at = s->line % 9;
    const vec2 q0 = *tag_edge_node(grid->at, s->line, s->a0), q1 = *tag_edge_node(grid->at, s->line, s->a1);
    const double len = vec_length(q1.x - q0.x, q1.y - q0.y);
    if (!(len > 2)) return 0;
    const double inv_length = 1 / len;
    const double tx = (q1.x - q0.x) * inv_length, ty = (q1.y - q0.y) * inv_length;
    const double settled = NAPA_EDGE_SETTLED_SD * sd + 0.5 * (fabs(tx) + fabs(ty)) + NAPA_EDGE_SETTLED_PX;
    const double end = settled + NAPA_EDGE_END_PX;
    if (!(len > 2 * end)) return 0;
    double nx = 0, ny = 0, from = len, to = 0, depth = HUGE_VAL;
    for (int side = 0; side < 2; side++) {
        const int step = side ? -s->sigma : s->sigma, outside = at + step < 0 || at + step > 8;
        const double sign = side ? -1 : 1;
        const int nline = s->line + (outside ? -step : step);
        const vec2 g0 = *tag_edge_node(grid->at, nline, s->a0), g1 = *tag_edge_node(grid->at, nline, s->a1);
        const double dx0 = outside ? q0.x - g0.x : g0.x - q0.x, dy0 = outside ? q0.y - g0.y : g0.y - q0.y;
        const double dx1 = outside ? q1.x - g1.x : g1.x - q1.x, dy1 = outside ? q1.y - g1.y : g1.y - q1.y;
        if (!side) {
            const double turn = dy0 * tx - dx0 * ty < 0 ? -1 : 1;
            nx = -turn * ty, ny = turn * tx;
        }
        const double along0 = dx0 * tx + dy0 * ty, across0 = dx0 * nx + dy0 * ny;
        const double along1 = dx1 * tx + dy1 * ty, across1 = dx1 * nx + dy1 * ny;
        if (!(sign * across0 > 0) || !(sign * across1 > 0)) return 0;
        depth = fmin(depth, fmax(fabs(across0), fabs(across1)));
        const double inv = 1 / (across0 * across1);
        const double lean0 = along0 * across1 * inv, lean1 = along1 * across0 * inv;
        const double end0 = end * sqrt(1 + lean0 * lean0), end1 = end * sqrt(1 + lean1 * lean1);
        const double run = len + along1 - along0; /* the next parallel edge's length along the chord */
        if (!(run > 0)) return 0;
        const double tilt = sign * (across1 - across0) / run;
        double (*kp)[3] = c->keep[side];
        kp[0][0] = 1, kp[0][1] = -lean0, kp[0][2] = -end0;
        kp[1][0] = -1, kp[1][1] = lean1, kp[1][2] = len - end1;
        kp[2][0] = tilt, kp[2][1] = -sign, kp[2][2] = sign * across0 - tilt * along0 - settled;
        if (end0 < from) from = end0;
        const double to1 = len - end1;
        if (to1 > to) to = to1;
    }
    c->p = q0, c->t = (vec2){tx, ty}, c->n = (vec2){nx, ny};
    c->length = len, c->settled = settled, c->from = from, c->to = to, c->bow = 0, c->depth = depth;
    if (f->lens == NULL) return 1;
    double x, y;
    tag_edge_on_line(f->H, s->line, 0.5 * (s->a0 + s->a1), &x, &y);
    if (!tag_edge_anchor(f, x, y, &c->near)) return 0;
    tag_edge_line(f->G, s->line, c->line), c->line_length = vec_length(c->line[0], c->line[1]);
    const double dx = c->near.p.x - q0.x, dy = c->near.p.y - q0.y, half = dx * tx + dy * ty;
    if (!(half > 0 && half < len)) return 0;
    c->bow = (dx * nx + dy * ny) / (half * (len - half));
    c->middle = c->near, c->k = tag_edge_across(c, c->near.back);
    tag_edge_curve(f, grid, s, c);
    return 1;
}

/* Whether an interior segment's rows, its edge `shift` px past the chord, can read a level on both sides: a pixel past
 * the blur of the edge, c->settled, and as far from the next one. No station comes of a segment that cannot. */
static int tag_edge_levelled(const edge_chord *c, double shift) {
    const double most = fabs(shift) + 0.25 * fabs(c->bow) * c->length * c->length;
    return c->depth + most > (2 - 1e-6) * c->settled;
}

/* Sums over the pixels of one station's rows. place, tilt, blur and gain: of the response's entries of those names;
 * the _by ones, of each row's times the px its pixels lie past their entries; along, of its place sums times its
 * crossing's position along the edge; read, of its weights times the readings. level and count: the readings past the
 * response, per side (0 dark, 1 light). */
typedef struct {
    int level[2], count[2];
    int blocked, cluttered; /* rows that met the wrong colour past the response; with something in the white margin */
} edge_level_sums;

typedef struct {
    four_floats place, place_by, along, read;
    int level[2], count[2];
    int blocked, cluttered; /* rows that met the wrong colour past the response; with something in the white margin */
    four_floats tilt, tilt_by, blur, blur_by, gain, gain_by;
} edge_sums;

/* What the rows of a segment share. Distances are in pixels of the row, each pace px further across the edge than the
 * last, from its crossing; side 0 is the dark one and 1 the light. limit: how far rows crossing at a along the chord
 * may go toward either side for each keep[side][k] of the chord, slope a + limit: two rows' dark and light sides. */
typedef struct {
    const edge_response *q;
    four_floats slope[3], limit[3];
    float settled, range, farthest, clutter; /* clutter: pixels past limit 2 that the white margin is checked to */
    float by_step; /* px across the edge per table entry */
    uint64_t dark, light, clean; /* in every byte: a dark pixel reads under dark, a light one light or more; the white
                                  * margin reads clean or more */
    int last, outer, reach, back; /* the last pixel; reach: pixels a row reads to either side of its crossing, at most;
                                   * back: the dark side is the row's first pixels' */
} edge_walk;

/* The pixels of a tag and some way around it with columns turned to rows, so that what is read down the image lies side
 * by side as well: the image's pixel (x, y), from (x0, y0) to before (x1, y1), is p[(x - x0) * stride + y - y0]. */
typedef struct {
    const uint8_t *p;
    ptrdiff_t stride;
    int x0, y0, x1, y1;
} edge_tile;

/* What the stations of a pass share: the edges' shift per tag axis (the px they lie toward their dark side), blur
 * variance per axis, the clipped light's gain, the least contrast, mid grey, the row spacing, and the tag's tile, NULL
 * for none. */
typedef struct {
    double shift[2], blur[2], gain, min_delta, mid, clean;
    int every;
    const edge_tile *tile;
} edge_pass;

/* A grey level in every byte: pixels at or over it are those at or over x. */
static uint64_t tag_edge_level(double x) {
    const double up = ceil(x);
    return UINT64_C(0x0101010101010101) * (uint64_t)(up > 0 ? up < 255 ? up : 255 : 0);
}

/* The rows whose next pixel lies da further along chord c and dn nearer the dark side, of an edge `shift` px from the
 * chord toward that side; the rows' own fields are the caller's. */
static void tag_edge_walk_at(const edge_chord *c, const edge_response *q, double pace, double range,
                             const edge_pass *pass, double shift, double dn, double da, edge_walk *t) {
    const double inv = 1 / dn;
    t->q = q, t->dark = tag_edge_level(floor(pass->mid) + 1), t->light = tag_edge_level(pass->mid);
    t->clean = tag_edge_level(pass->clean), t->by_step = (float)(pace / NAPA_RESPONSE_STEPS);
    t->settled = (float)(c->settled * inv), t->range = (float)(range * inv);
    t->farthest = (float)((c->settled + NAPA_EDGE_LEVEL_PX) * inv);
    t->reach = (int)(t->farthest + (t->settled > t->range ? t->settled : t->range)) + 2;
    float slope[2], limit[2];
    for (int k = 0; k < 3; k++) {
        for (int side = 0; side < 2; side++) {
            /* Where a keep line falls on the way out, its value at the crossing over its fall per pixel; where it does
             * not, no limit if that value is positive and none kept if it is not. */
            const double *h = c->keep[side][k], turn = (side ? -1 : 1) * (h[0] * da + h[1] * dn);
            const double unit = turn < -NAPA_EDGE_FALL ? -1 / turn : NAPA_EDGE_FAR;
            slope[side] = (float)(h[0] * unit), limit[side] = (float)((h[1] * shift + h[2]) * unit);
            if (k == 2) t->clutter = (float)(NAPA_EDGE_MARGIN * c->settled * unit);
        }
        t->slope[k] = four_of(slope[0], slope[1], slope[0], slope[1]);
        t->limit[k] = four_of(limit[0], limit[1], limit[0], limit[1]);
    }
}

static inline void tag_edge_walk(const edge_chord *c, const edge_response *q, const edge_pass *pass, double shift,
                                 double dn, double da, edge_walk *t) {
    tag_edge_walk_at(c, q, q->pace, q->range, pass, shift, dn, da, t);
}

/* A few rows' places and extents: each one's crossing pixel, below, part, how far past it toward the last pixel, and
 * a, along the chord; and, at 2 k + side for row k, pixels counted outward from the crossing: kept, before the first
 * past the response, and in its table; and the limits themselves, for the scan of the white margin. */
typedef struct {
    int32_t below[EDGE_TOGETHER], kept[2 * EDGE_TOGETHER], flat[2 * EDGE_TOGETHER], in[2 * EDGE_TOGETHER];
    float part[EDGE_TOGETHER], a[EDGE_TOGETHER], ends[2 * EDGE_TOGETHER], beside[2 * EDGE_TOGETHER];
} edge_reach;

/* The m rows' extents from below, part and a. */
static NAPA_FORCE_INLINE void tag_edge_extents(const edge_walk *t, edge_reach *r, int m) {
    if (m & 1) r->part[m] = r->part[m - 1], r->a[m] = r->a[m - 1];
    const four_floats l0 = t->limit[0], s0 = t->slope[0], l1 = t->limit[1], s1 = t->slope[1];
    const four_floats l2 = t->limit[2], s2 = t->slope[2];
    const four_floats far = four_all(t->farthest), set = four_all(t->settled), rng = four_all(t->range);
    const four_floats neg1 = four_all(-1);
    const int back = t->back, outer = t->outer;
    for (int k = 0; k < m; k += 2) {
        /* A side's first pixel lies part, or 1 - part, from the crossing: rest is what that leaves of a pixel, so that
         * the side's pixels within x are the whole part of x + rest. */
        const float p0 = r->part[k], p1 = r->part[k + 1], q0 = 1 - p0, q1 = 1 - p1;
        const four_floats rest = back ? four_of(q0, p0, q1, p1) : four_of(p0, q0, p1, q1);
        const four_floats a = four_of(r->a[k], r->a[k], r->a[k + 1], r->a[k + 1]);
        const four_floats ends = four_least(four_add_mul(l0, s0, a), four_add_mul(l1, s1, a));
        const four_floats beside = four_add_mul(l2, s2, a);
        /* Not under -1, which is as good as none, nor NaN: neither converts to an integer. */
        const four_floats steps = four_most(four_least(far, four_least(ends, beside)), neg1);
        four_ints(&r->kept[2 * k], four_add(steps, rest));
        four_ints(&r->flat[2 * k], four_add(set, rest));
        four_ints(&r->in[2 * k], four_add(rng, rest));
        if (outer) four_store(&r->ends[2 * k], ends), four_store(&r->beside[2 * k], beside);
    }
}

/* Walks one side (0 dark, 1 light) of row k outward from its crossing pixel at `middle`. */
static NAPA_FORCE_INLINE void tag_edge_levels_side(const edge_walk *t, const uint8_t *middle, edge_reach *r, int k,
                                                   int side, int up, int outer, int inside, int level[2], int count[2],
                                                   int *blocked, int *cluttered) {
    const uint8_t *p = middle + up;
    int n = r->kept[2 * k + side], from = r->flat[2 * k + side];
    int room = 0;
    if (!inside) {
        const int below = r->below[k];
        room = up ? t->last - below : below + 1;
        n = n < room ? n : room, from = from < room ? from : room;
    }
    if (side && outer) {
        const float part = up ? 1 - r->part[k] : r->part[k]; /* from the crossing to the first pixel */
        /* Whatever stands in the white margin darkens the pixels before it too: stop clear of it. */
        const float all = t->farthest + t->settled, near = r->beside[2 * k + 1] + t->clutter;
        const float scan = (all < near ? all : near) + (1 - part);
        int last = r->ends[2 * k + 1] >= part && scan > 0 ? (int)scan : 0;
        if (!inside && last > room) last = room;
        for (int i = from; i < last; i += 8) {
            const int left = last - i < 8 ? last - i : 8;
            uint64_t dirty = ~eight_reach(eight_pixels(up ? p + i : p - i - 7), t->clean) & NAPA_BYTES_HIGH;
            dirty = up ? dirty << 8 * (8 - left) : dirty >> 8 * (8 - left);
            if (!dirty) continue;
            const int at = i + (up ? (napa_ctz64(dirty) >> 3) - (8 - left) : (napa_clz64(dirty) >> 3) - (8 - left));
            const float stop = (float)at - t->settled; /* pixels to there */
            const int before = stop >= 0 ? (int)stop + 1 : 0;
            n = before < n ? before : n;
            (*cluttered)++, *blocked += part + stop < 0.5f * t->settled;
            break;
        }
    }
    if (n > from) {
        const int few = n - from; /* at most NAPA_EDGE_LEVEL_PX over 0.7, rounded up */
        const uint64_t v = eight_pixels(up ? p + from : p - from - 7);
        const uint64_t wrong = side ? ~eight_reach(v, t->light) & NAPA_BYTES_HIGH : eight_reach(v, t->dark);
        const int right = up ? napa_ctz64(wrong | UINT64_C(1) << (8 * few + 7)) >> 3
                             : napa_clz64(wrong | UINT64_C(1) << (63 - 8 * few)) >> 3;
        *blocked += right < few, n = from + right;
        level[side] += eight_sum(up ? v << 8 << 8 * (7 - right) : v >> 8 >> 8 * (7 - right));
        count[side] += right;
    }
    n = n > 0 ? n : 0;
    r->in[2 * k + side] = n < r->in[2 * k + side] ? n : r->in[2 * k + side];
}

/* Walks row k, its crossing's pixel at `middle`, outward on either side of the edge, to `farthest` at most, until a
 * pixel is not kept or, past the response, has the other side's colour: its levels there go to s, and in becomes the
 * pixels to sum. inside: every pixel it may look at is in the image. */
static NAPA_FORCE_INLINE void tag_edge_levels(const edge_walk *t, const uint8_t *middle, edge_reach *r, int k,
                                              int inside, edge_sums *s) {
    tag_edge_levels_side(t, middle, r, k, 0, !t->back, 0, inside, s->level, s->count, &s->blocked, &s->cluttered);
    tag_edge_levels_side(t, middle, r, k, 1, t->back, t->outer, inside, s->level, s->count, &s->blocked, &s->cluttered);
}

static NAPA_FORCE_INLINE void tag_edge_levels_loop(const edge_walk *t, const uint8_t *middle[EDGE_TOGETHER],
                                                   edge_reach *r, int m, int lo, int seen, int back, int outer,
                                                   int inside, int st, int rem, int join, edge_sums *sums) {
    for (int k = 0; k < m; k++) {
        if ((seen >> k) & 1) {
            middle[k] += r->below[k] - lo;
            tag_edge_levels_side(t, middle[k], r, k, 0, !back, 0, inside, sums[st].level, sums[st].count,
                                 &sums[st].blocked, &sums[st].cluttered);
            tag_edge_levels_side(t, middle[k], r, k, 1, back, outer, inside, sums[st].level, sums[st].count,
                                 &sums[st].blocked, &sums[st].cluttered);
        } else r->in[2 * k] = r->in[2 * k + 1] = 0;
        if (++rem == join) rem = 0, st++;
    }
}

static NAPA_FORCE_INLINE void tag_edge_levels_loop_compact(const edge_walk *t, const uint8_t *middle[EDGE_TOGETHER],
                                                           edge_reach *r, int m, int lo, int seen, int back, int outer,
                                                           int inside, int st, int rem, int join,
                                                           edge_level_sums *sums) {
    for (int k = 0; k < m; k++) {
        if ((seen >> k) & 1) {
            middle[k] += r->below[k] - lo;
            tag_edge_levels_side(t, middle[k], r, k, 0, !back, 0, inside, sums[st].level, sums[st].count,
                                 &sums[st].blocked, &sums[st].cluttered);
            tag_edge_levels_side(t, middle[k], r, k, 1, back, outer, inside, sums[st].level, sums[st].count,
                                 &sums[st].blocked, &sums[st].cluttered);
        } else r->in[2 * k] = r->in[2 * k + 1] = 0;
        if (++rem == join) rem = 0, st++;
    }
}

/* Adds row k's pixels in the response to s: every one's entry is NAPA_RESPONSE_STEPS past the one before, and all lie
 * `by` px short of their entries. sums: 0 for the edge's place, 1 for the blur too, 2 for the gain too. */
static NAPA_FORCE_INLINE void tag_edge_add(const edge_walk *t, const uint8_t *middle, const edge_reach *r, int k,
                                           int sums, edge_sums *s) {
    const edge_response *q = t->q;
    const int back = t->back, dark = r->in[2 * k], light = r->in[2 * k + 1], n = dark + light;
    /* Toward the dark side: the crossing's place past the light side's first pixel. */
    const float part = back ? 1 - r->part[k] : r->part[k], fine = part * NAPA_RESPONSE_STEPS;
    const int phase = (int)fine < NAPA_RESPONSE_STEPS ? (int)fine : NAPA_RESPONSE_STEPS - 1;
    const float by = (fine - (float)phase - 0.5f) * t->by_step;
    int e = RESPONSE_CENTRE - 1 - phase - NAPA_RESPONSE_STEPS * (light - 1);
    const int next = back ? -1 : 1;
    const uint8_t *p = middle + back - (light - 1) * next;
    four_floats place = four_zero(), read = place, tilt = place, blur = place, gain = place;
    for (int i = 0; i < n; i++, e += NAPA_RESPONSE_STEPS, p += next) {
        read = four_add_scaled(read, four_load(q->weight[e]), *p);
        place = four_add(place, four_load(q->place[e]));
        if (sums) tilt = four_add(tilt, four_load(q->tilt[e])), blur = four_add(blur, four_load(q->blur[e]));
        if (sums > 1) gain = four_add(gain, four_load(q->gain[e]));
    }
    s->read = four_add(s->read, read), s->place = four_add(s->place, place);
    s->place_by = four_add_scaled(s->place_by, place, by), s->along = four_add_scaled(s->along, place, r->a[k]);
    if (!sums) return;
    s->tilt = four_add(s->tilt, tilt), s->tilt_by = four_add_scaled(s->tilt_by, tilt, by);
    s->blur = four_add(s->blur, blur), s->blur_by = four_add_scaled(s->blur_by, blur, by);
    if (sums > 1) s->gain = four_add(s->gain, gain), s->gain_by = four_add_scaled(s->gain_by, gain, by);
}

/* Pixels lo to hi of m rows of the image, as rows of consecutive pixels, row k's pixel lo at at[k]: in the image where
 * they lie so there, else in strip, where pixels outside the image read 0. Pixel 0 of the first row is at `row`, of
 * each next one `down` on; a row's `size` pixels lie `across` apart, and the image holds `beside` rows from it. */
static inline void tag_edge_strip(const uint8_t *row, ptrdiff_t down, ptrdiff_t across, int m, int lo, int hi, int size,
                                  int beside, uint8_t strip[EDGE_TOGETHER * EDGE_STRIP],
                                  const uint8_t *at[EDGE_TOGETHER]) {
    if (across == 1 && lo >= 0 && hi < size) {
        for (int k = 0; k < m; k++) at[k] = row + k * down + lo;
        return;
    }
    /* Columns side by side turn eight by eight. */
    const int turned = down == 1 && lo >= 0 && lo + (hi - lo + 8) / 8 * 8 <= size && beside >= (m + 7) / 8 * 8;
    for (int k = 0; k < m; k++) at[k] = strip + k * EDGE_STRIP;
    if (turned) {
        for (int k = 0; k < m; k += 8)
            for (int i = lo; i <= hi; i += 8)
                eight_turn(row + k + i * across, across, strip + k * EDGE_STRIP + (i - lo), EDGE_STRIP);
        return;
    }
    for (int k = 0; k < m; k++)
        for (int i = lo; i <= hi; i++)
            strip[k * EDGE_STRIP + (i - lo)] = i >= 0 && i < size ? row[k * down + i * across] : 0;
}

/* As tag_edge_strip, gathering only each seen row's needed span [rlo, rhi] from walk/reach into strip. */
static void tag_edge_strip_rows(const uint8_t *row, ptrdiff_t down, ptrdiff_t across, int m, int lo, int hi, int size,
                                int beside, const edge_walk *t, const edge_reach *r, int seen,
                                uint8_t strip[EDGE_TOGETHER * EDGE_STRIP], const uint8_t *at[EDGE_TOGETHER]) {
    if (across == 1 && lo >= 0 && hi < size) {
        for (int k = 0; k < m; k++) at[k] = row + k * down + lo;
        return;
    }
    int rlo[EDGE_TOGETHER], rhi[EDGE_TOGETHER];
    const int back = t->back, sd = back ? 0 : 1, su = back ? 1 : 0;
    const float all = t->farthest + t->settled;
    for (int k = 0; k < m; k++) {
        at[k] = strip + k * EDGE_STRIP;
        if (!((seen >> k) & 1)) continue;
        const int below = r->below[k];
        int d_lo = r->in[2 * k + sd], d_hi = r->in[2 * k + su];
        if (r->kept[2 * k + sd] > r->flat[2 * k + sd]) {
            const int lv = r->flat[2 * k + sd] + 7;
            if (lv > d_lo) d_lo = lv;
        }
        if (r->kept[2 * k + su] > r->flat[2 * k + su]) {
            const int lv = r->flat[2 * k + su] + 8;
            if (lv > d_hi) d_hi = lv;
        }
        if (t->outer) {
            const float near = r->beside[2 * k + 1] + t->clutter;
            const float lim = (all < near ? all : near) + 1.0f;
            if (lim > 0) {
                const int cl = (int)lim + 7;
                if (back) {
                    if (cl > d_hi) d_hi = cl;
                } else if (cl > d_lo) d_lo = cl;
            }
        }
        int a = below - d_lo, b = below + d_hi;
        if (a < lo) a = lo;
        if (b > hi) b = hi;
        rlo[k] = a, rhi[k] = b;
    }
    const int turned = down == 1 && lo >= 0 && lo + (hi - lo + 8) / 8 * 8 <= size && beside >= (m + 7) / 8 * 8;
    if (turned) {
        for (int k0 = 0; k0 < m; k0 += 8) {
            int glo = hi + 1, ghi = lo - 1;
            const int kend = k0 + 8 < m ? k0 + 8 : m;
            for (int k = k0; k < kend; k++) {
                if (!((seen >> k) & 1)) continue;
                if (rlo[k] < glo) glo = rlo[k];
                if (rhi[k] > ghi) ghi = rhi[k];
            }
            if (glo > ghi) continue;
            glo = lo + ((glo - lo) & ~7);
            for (int i = glo; i <= ghi; i += 8)
                eight_turn(row + k0 + i * across, across, strip + k0 * EDGE_STRIP + (i - lo), EDGE_STRIP);
        }
        return;
    }
    for (int k = 0; k < m; k++) {
        if (!((seen >> k) & 1)) continue;
        const int a = rlo[k], b = rhi[k];
        uint8_t *dst = strip + k * EDGE_STRIP + (a - lo);
        const uint8_t *base = row + k * down;
        if (a >= 0 && b < size) {
            if (across == 1) memcpy(dst, base + a, (size_t)(b - a + 1));
            else {
                const uint8_t *src = base + (ptrdiff_t)a * across;
                for (int i = a; i <= b; i++, src += across) *dst++ = *src;
            }
        } else {
            for (int i = a; i <= b; i++) *dst++ = i >= 0 && i < size ? base[(ptrdiff_t)i * across] : 0;
        }
    }
}

/* The m rows from j0 on, `every` apart, that a segment crosses, along x when by_row and else along y: tag_edge_strip_rows,
 * or the image or the pass' tile themselves where they hold all of the rows' pixels lo to hi. */
static NAPA_FORCE_INLINE void tag_edge_rows(const image_view *im, const edge_pass *pass, int by_row, int j0, int every,
                                            int m, int lo, int hi, const edge_walk *t, const edge_reach *r, int seen,
                                            uint8_t strip[EDGE_TOGETHER * EDGE_STRIP], const uint8_t *at[EDGE_TOGETHER]) {
    const edge_tile *tile = pass->tile;
    const ptrdiff_t across = by_row ? 1 : (ptrdiff_t)im->stride, down = by_row ? (ptrdiff_t)im->stride : 1;
    if (!by_row && tile != NULL && j0 >= tile->x0 && j0 + (m - 1) * every < tile->x1 && lo >= tile->y0 && hi < tile->y1) {
        const uint8_t *row = tile->p + (j0 - tile->x0) * tile->stride + (lo - tile->y0);
        for (int k = 0; k < m; k++) at[k] = row + k * every * tile->stride;
        return;
    }
    const int size = by_row ? im->w : im->h, rows = by_row ? im->h : im->w;
    tag_edge_strip_rows(im->p + j0 * down, every * down, across, m, lo, hi, size, rows - j0, t, r, seen, strip, at);
}

static NAPA_FORCE_INLINE int tag_edge_crossings(int m, int j0, int every, int size, double p, double r, double rn,
                                                double da, double ra, double inv_ra, double inv_dn, double shift,
                                                double bow, double length, edge_reach *reach, int *lo_out,
                                                int *hi_out) {
    int lo = size, hi = -1, seen = 0;
    double jj = j0;
    const double dstep = every;
    if (bow == 0.0) {
        const double y0 = shift + 0.0;
        for (int k = 0; k < m; k++, jj += dstep) {
            const double off = jj - r, cross = p + (y0 - off * rn) * inv_dn;
            const int in = cross >= 0 && cross < size - 1;
            if (in) {
                const double fl = floor(cross);
                const int below = (int)fl;
                reach->below[k] = below, reach->part[k] = (float)(cross - fl);
                reach->a[k] = (float)((cross - p) * da + off * ra), seen |= 1 << k;
                if (below < lo) lo = below;
                if (below > hi) hi = below;
            } else reach->below[k] = 0, reach->part[k] = 0, reach->a[k] = 0;
        }
    } else {
        for (int k = 0; k < m; k++, jj += dstep) {
            const double off = jj - r, at = off * inv_ra, y = shift + bow * at * (length - at);
            const double cross = p + (y - off * rn) * inv_dn;
            const int in = cross >= 0 && cross < size - 1;
            if (in) {
                const double fl = floor(cross);
                const int below = (int)fl;
                reach->below[k] = below, reach->part[k] = (float)(cross - fl);
                reach->a[k] = (float)((cross - p) * da + off * ra), seen |= 1 << k;
                if (below < lo) lo = below;
                if (below > hi) hi = below;
            } else reach->below[k] = 0, reach->part[k] = 0, reach->a[k] = 0;
        }
    }
    *lo_out = lo, *hi_out = hi;
    return seen;
}

/* Normal equations for the blur variance along one tag axis and the clipped light's gain (s and g below), each run's
 * own offset and tilt eliminated: what is left is how readings change with their pixel's place across the edge, not
 * where the edge is. scatter is the stations' weighted square distance from their run's line, weight their weight. */
typedef struct {
    double s, g, ss, gg, sg, scatter, weight;
} edge_blur;

typedef struct {
    int line, seen, cluttered, planned; /* rows joined; those with something in the white margin; stations, less those
                                         * whose pixels cannot tell where the edge is, all clipped */
} edge_run;

static NAPA_NOINLINE void edge_resp_fast_fill(edge_resp_fast *q, int ph, int slot0, int light, int dark, int sums) {
    const float (*wt)[4] = (const float (*)[4])q->u.weight[ph] + slot0;
    const float *lp = q->lit[ph] + slot0;
    const int n = dark + light;
    four_floats pl = four_zero(), ti = pl, bl = pl, ga = pl;
    for (int i = 0; i < n; i++) {
        const float f = wt[i][0], s1 = wt[i][1], v = wt[i][2], u = wt[i][3], l = lp[i];
        const four_floats row = four_of(1, l, s1, 0);
        pl = four_add(pl, four_scaled(row, f));
        ti = four_add(ti, sums > 1 ? four_of(s1, l * s1, s1 * s1, v * u) : four_scaled(row, s1));
        bl = four_add(bl, four_scaled(four_of(1, l, s1, v), v));
        if (sums > 1) ga = four_add(ga, four_scaled(four_of(1, l, s1, u), u));
    }
    q->c_place[ph] = pl, q->c_tilt[ph] = ti, q->c_blur[ph] = bl;
    if (sums > 1) q->c_gain[ph] = ga;
    q->c_light[ph] = (int16_t)light, q->c_dark[ph] = (int16_t)dark;
}

/* Adds row k's pixels in the response to s using the phase-grouped edge_resp_fast table. */
static NAPA_FORCE_INLINE void tag_edge_add_fast(const edge_walk *t, edge_resp_fast *q, const uint8_t *middle,
                                                const edge_reach *r, int k, int sums, edge_sums *s) {
    const int back = t->back, dark = r->in[2 * k], light = r->in[2 * k + 1], n = dark + light;
    if (n == 0) return;
    const float part = back ? 1 - r->part[k] : r->part[k], fine = part * NAPA_RESPONSE_STEPS;
    const int phase = (int)fine < NAPA_RESPONSE_STEPS ? (int)fine : NAPA_RESPONSE_STEPS - 1;
    const float by = (fine - (float)phase - 0.5f) * t->by_step;
    const int ph = (NAPA_RESPONSE_STEPS - 1) - phase;
    const int slot0 = (RESPONSE_CENTRE / NAPA_RESPONSE_STEPS) - light;
    const int next = back ? -1 : 1;
    const uint8_t *p = middle + back - (light - 1) * next;
    if (sums == 0) {
        const float (*pl)[4] = (const float (*)[4])q->u.place[ph] + slot0;
        float rd0 = 0;
        four_floats place = four_zero();
        if (next == 1) {
            for (int i = 0; i < n; i++) {
                const four_floats row = four_load(pl[i]);
                rd0 += pl[i][0] * (float)p[i];
                place = four_add(place, row);
            }
        } else {
            for (int i = 0; i < n; i++) {
                const four_floats row = four_load(pl[i]);
                rd0 += pl[i][0] * (float)p[-i];
                place = four_add(place, row);
            }
        }
        s->read = four_add(s->read, four_of(rd0, 0, 0, 0)), s->place = four_add(s->place, place);
        s->place_by = four_add_scaled(s->place_by, place, by), s->along = four_add_scaled(s->along, place, r->a[k]);
        return;
    }
    const float (*wt)[4] = (const float (*)[4])q->u.weight[ph] + slot0;
    four_floats read = four_zero();
    if (next == 1) {
        for (int i = 0; i < n; i++) read = four_add_scaled(read, four_load(wt[i]), (float)p[i]);
    } else {
        for (int i = 0; i < n; i++) read = four_add_scaled(read, four_load(wt[i]), (float)p[-i]);
    }
    if (q->c_light[ph] != light || q->c_dark[ph] != dark) edge_resp_fast_fill(q, ph, slot0, light, dark, sums);
    const four_floats place = q->c_place[ph], tilt = q->c_tilt[ph], blur = q->c_blur[ph];
    s->read = four_add(s->read, read), s->place = four_add(s->place, place);
    s->place_by = four_add_scaled(s->place_by, place, by), s->along = four_add_scaled(s->along, place, r->a[k]);
    s->tilt = four_add(s->tilt, tilt), s->tilt_by = four_add_scaled(s->tilt_by, tilt, by);
    s->blur = four_add(s->blur, blur), s->blur_by = four_add_scaled(s->blur_by, blur, by);
    if (sums > 1) {
        const four_floats gain = q->c_gain[ph];
        s->gain = four_add(s->gain, gain), s->gain_by = four_add_scaled(s->gain_by, gain, by);
    }
}

/* A response table that serves segment s and as many of the `after` ones past it on its axis as it can: made for the
 * middle of their directions, no edge's further from it than NAPA_RESPONSE_SAME and NAPA_RESPONSE_SAME_PACE allow.
 * (nx, ny): s' own normal. */
static void tag_edge_table(const edge_grid *grid, const edge_segment *s, int after, double nx, double ny, double blur,
                           double gain, int sums, edge_resp_fast *q) {
    double least[2] = {fmin(fabs(nx), fabs(ny)), fmax(fabs(nx), fabs(ny))}, most[2] = {least[0], least[1]};
    for (int g = 1; g <= after; g++) {
        const vec2 a = *tag_edge_node(grid->at, s[g].line, s[g].a0), b = *tag_edge_node(grid->at, s[g].line, s[g].a1);
        const double dx = fabs(b.x - a.x), dy = fabs(b.y - a.y), inv = 1 / vec_length(dx, dy);
        const double skew = fmin(dx, dy) * inv, pace = fmax(dx, dy) * inv;
        const double low[2] = {fmin(least[0], skew), fmin(least[1], pace)};
        const double high[2] = {fmax(most[0], skew), fmax(most[1], pace)};
        /* A hair less than twice: rounding leaves the ends within reach of the middle. */
        if (!(high[0] - low[0] <= 1.999 * NAPA_RESPONSE_SAME && high[1] - low[1] <= 1.999 * NAPA_RESPONSE_SAME_PACE))
            break;
        memcpy(least, low, sizeof least), memcpy(most, high, sizeof most);
    }
    edge_resp_fast_make(q, 0.5 * (least[1] + most[1]), 0.5 * (least[0] + most[0]), blur, gain, sums);
}

/* The stations of segment s into out: each joins consecutive rows (or columns, the nearer across the edge), and its
 * point is the edge's predicted place moved by one matched-filter step. Levels are pooled over the neighbours
 * within NAPA_EDGE_LEVEL_ROWS. after: of the segments after s, those on its axis, which q may serve too. blur, when not
 * NULL, receives the run's equations. Returns the stations measured. */
static int tag_edge_stations(const edge_frame *f, const edge_grid *grid, const image_view *im, const edge_segment *s,
                             int after, const edge_pass *pass, edge_resp_fast *q, edge_blur *blur, edge_run *run,
                             edge_row *out) {
    edge_sums sums[EDGE_LINE_STATIONS];
    const int axis = s->line >= 9, outer = tag_edge_outer(s->line);
    edge_chord c;
    run->line = s->line, run->seen = run->planned = run->cluttered = 0;
    if (!tag_edge_chord(f, grid, s, sqrt(pass->blur[axis]), &c)) return 0;
    const double settled = c.settled;
    const double skew = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.x) : fabs(c.n.y);
    const double pace = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.y) : fabs(c.n.x);
    const int sums_of = blur == NULL ? 0 : pass->gain > 1 ? 2 : 1;
    const int by_row = fabs(c.n.x) >= fabs(c.n.y);
    const double dn = by_row ? c.n.x : c.n.y, rn = by_row ? c.n.y : c.n.x;
    const double da = by_row ? c.t.x : c.t.y, ra = by_row ? c.t.y : c.t.x;
    const double p = by_row ? c.p.x : c.p.y, r = by_row ? c.p.y : c.p.x;
    const int size = by_row ? im->w : im->h, rows = by_row ? im->h : im->w;
    const double r0 = r + (ra > 0 ? c.from : c.to) * ra, r1 = r + (ra > 0 ? c.to : c.from) * ra;
    if (!(r1 >= 0 && r0 <= rows - 1)) return 0;
    const int first = r0 > 0 ? (int)ceil(r0) : 0, last = r1 < rows - 1 ? (int)floor(r1) : rows - 1;
    const int cap = outer ? NAPA_EDGE_OUTER_CAP : NAPA_EDGE_INNER_CAP * (s->a1 - s->a0), span = last - first + 1;
    if (span < 1) return 0;
    const int wide = (span + NAPA_EDGE_STATION_ROWS * cap - 1) / (NAPA_EDGE_STATION_ROWS * cap);
    const int every = wide > pass->every ? wide : pass->every, taken = (span + every - 1) / every;
    const int join = (taken + cap - 1) / cap, count = (taken + join - 1) / join;
    const double shift = pass->shift[axis], bow = c.bow;
    run->seen = taken;
    if (!outer && !tag_edge_levelled(&c, shift)) return 0;
    if (!(fabs(q->skew - skew) <= NAPA_RESPONSE_SAME && fabs(q->pace - pace) <= NAPA_RESPONSE_SAME_PACE))
        tag_edge_table(grid, s, after, c.n.x, c.n.y, pass->blur[axis], pass->gain, sums_of, q);
    edge_walk walk;
    walk.back = dn < 0, walk.last = size - 1, walk.outer = outer;
    tag_edge_walk_at(&c, NULL, q->pace, q->range, pass, shift, pace, walk.back ? -da : da, &walk);
    {
        const four_floats z0 = four_zero();
        for (int k = 0; k < count; k++) {
            sums[k].place = sums[k].place_by = sums[k].along = sums[k].read = z0;
            sums[k].level[0] = sums[k].level[1] = sums[k].count[0] = sums[k].count[1] = 0;
            sums[k].blocked = sums[k].cluttered = 0;
            if (sums_of > 0)
                sums[k].tilt = sums[k].tilt_by = sums[k].blur = sums[k].blur_by = sums[k].gain = sums[k].gain_by = z0;
        }
    }
    /* A few rows at a time through each step in turn: one row's steps wait on each other, the next rows' do not. */
    const double inv_ra = 1 / ra, inv_dn = 1 / dn, inv_length = 1 / c.length;
    const int begin = first + (span - 1) % every / 2;
    uint8_t strip[EDGE_TOGETHER * EDGE_STRIP];
    const uint8_t *middle[EDGE_TOGETHER]; /* each row's crossing's pixel */
    for (int k0 = 0; k0 < taken; k0 += EDGE_TOGETHER) {
        edge_reach reach;
        const int m = taken - k0 < EDGE_TOGETHER ? taken - k0 : EDGE_TOGETHER, j0 = begin + k0 * every;
        int lo, hi;
        const int seen = tag_edge_crossings(m, j0, every, size, p, r, rn, da, ra, inv_ra, inv_dn, shift, bow, c.length,
                                            &reach, &lo, &hi);
        if (!seen) continue;
        tag_edge_extents(&walk, &reach, m);
        lo -= walk.reach + 8, hi += walk.reach + 8; /* read eight at a time */
        if (hi - lo + 8 > EDGE_STRIP) return 0;
        const int inside = lo >= 0 && hi < size;
        tag_edge_rows(im, pass, by_row, j0, every, m, lo, hi, &walk, &reach, seen, strip, middle);
        const int st0 = k0 / join, rem0 = k0 % join;
        if (inside) {
            if (!walk.back) {
                if (!outer) tag_edge_levels_loop(&walk, middle, &reach, m, lo, seen, 0, 0, 1, st0, rem0, join, sums);
                else tag_edge_levels_loop(&walk, middle, &reach, m, lo, seen, 0, 1, 1, st0, rem0, join, sums);
            } else {
                if (!outer) tag_edge_levels_loop(&walk, middle, &reach, m, lo, seen, 1, 0, 1, st0, rem0, join, sums);
                else tag_edge_levels_loop(&walk, middle, &reach, m, lo, seen, 1, 1, 1, st0, rem0, join, sums);
            }
        } else {
            tag_edge_levels_loop(&walk, middle, &reach, m, lo, seen, walk.back, outer, 0, st0, rem0, join, sums);
        }
        int st = st0, rem = rem0;
        if (sums_of == 0)
            for (int k = 0; k < m; k++) {
                if (reach.in[2 * k] + reach.in[2 * k + 1])
                    tag_edge_add_fast(&walk, q, middle[k], &reach, k, 0, &sums[st]);
                if (++rem == join) rem = 0, st++;
            }
        else if (sums_of == 1)
            for (int k = 0; k < m; k++) {
                if (reach.in[2 * k] + reach.in[2 * k + 1])
                    tag_edge_add_fast(&walk, q, middle[k], &reach, k, 1, &sums[st]);
                if (++rem == join) rem = 0, st++;
            }
        else
            for (int k = 0; k < m; k++) {
                if (reach.in[2 * k] + reach.in[2 * k + 1])
                    tag_edge_add_fast(&walk, q, middle[k], &reach, k, 2, &sums[st]);
                if (++rem == join) rem = 0, st++;
            }
    }
    const double least = (pass->gain > 1 ? NAPA_EDGE_BLIND_CLIPPED : NAPA_EDGE_BLIND) * q->info * join / fabs(dn);
    const int near = (NAPA_EDGE_LEVEL_ROWS + every * join - 1) / (every * join);
    int level_to[EDGE_LINE_STATIONS + 1][2], count_to[EDGE_LINE_STATIONS + 1][2]; /* sums over the stations before */
    memset(level_to[0], 0, sizeof level_to[0]), memset(count_to[0], 0, sizeof count_to[0]);
    for (int k = 0; k < count; k++)
        for (int side = 0; side < 2; side++) {
            level_to[k + 1][side] = level_to[k][side] + sums[k].level[side];
            count_to[k + 1][side] = count_to[k][side] + sums[k].count[side];
        }
    double e[14] = {0}, scatter = 0;
    int n = 0;
    for (int k = 0; k < count; k++) {
        const edge_sums *u = &sums[k];
        run->cluttered += u->cluttered;
        float at[4], by[4], along[4], read[4]; /* at: the place sums of 1, light and slope */
        four_store(at, u->place), four_store(by, u->place_by), four_store(along, u->along), four_store(read, u->read);
        if (!(at[2] > least)) continue;
        const int from = k > near ? k - near : 0, to = k + near < count ? k + near + 1 : count;
        const int seen[2] = {count_to[to][0] - count_to[from][0], count_to[to][1] - count_to[from][1]};
        if (seen[0] < 2 || seen[1] < 2) {
            run->planned += u->blocked > 0;
            continue;
        }
        run->planned++;
        const double inv_seen = 1 / ((double)seen[0] * seen[1]);
        const double low = (double)(level_to[to][0] - level_to[from][0]) * seen[1];
        const double high = (double)(level_to[to][1] - level_to[from][1]) * seen[0];
        const double dark = low * inv_seen, delta = (high - low) * inv_seen;
        if (!(delta >= pass->min_delta) || 2 * u->blocked > join) continue;
        const double slope = at[2], left = read[0] - dark * at[0] - delta * ((double)at[1] + by[2]);
        const double per = 1 / (delta * slope), off = left * per;
        if (!(fabs(off) <= NAPA_EDGE_MAX_OFFSET_PX + settled)) continue;
        const double a = along[2] * (delta * per), y = off + shift + bow * a * (c.length - a);
        if (blur != NULL && fabs(off) < NAPA_EDGE_NEAR_PX) {
            float m[3][4], m_by[3][4]; /* the slope's, spread's and lift's sums, as at's */
            four_store(m[0], u->tilt), four_store(m[1], u->blur), four_store(m[2], u->gain);
            four_store(m_by[0], u->tilt_by), four_store(m_by[1], u->blur_by), four_store(m_by[2], u->gain_by);
            const double t = a * inv_length - 0.5, dd = delta * delta, w = dd * m[0][2];
            double pull[3];
            for (int g = 0; g < 3; g++)
                pull[g] = delta * (read[1 + g] - dark * m[g][0] - delta * ((double)m[g][1] + m_by[g][2]));
            const double rt = pull[0], rs = pull[1], rg = pull[2], sp = dd * m[1][2], gp = dd * m[2][2];
            e[0] += w, e[1] += w * t, e[2] += w * t * t, e[3] += sp, e[4] += sp * t, e[5] += gp;
            e[6] += gp * t, e[7] += dd * m[1][3], e[8] += dd * m[2][3], e[9] += dd * m[0][3], e[10] += rt;
            e[11] += rt * t, e[12] += rs, e[13] += rg, scatter += rt * rt / w;
        }
        const double px = c.p.x + a * c.t.x + y * c.n.x, py = c.p.y + a * c.t.y + y * c.n.y;
        if (tag_edge_place(f, px, py, s, outer, &c, &out[n])) out[n++].root = delta * delta * slope;
    }
    const double det = e[0] * e[2] - e[1] * e[1];
    if (blur != NULL && n >= EDGE_MIN_PIECE && det > 1e-6 * e[0] * e[0]) {
#define LEFT(a0, a1, b0, b1) (((a0) * (e[2] * (b0) - e[1] * (b1)) + (a1) * (e[0] * (b1) - e[1] * (b0))) / det)
        blur->s += e[12] - LEFT(e[3], e[4], e[10], e[11]), blur->ss += e[7] - LEFT(e[3], e[4], e[3], e[4]);
        blur->g += e[13] - LEFT(e[5], e[6], e[10], e[11]), blur->gg += e[8] - LEFT(e[5], e[6], e[5], e[6]);
        blur->sg += e[9] - LEFT(e[5], e[6], e[3], e[4]);
        blur->scatter += scatter - LEFT(e[10], e[11], e[10], e[11]), blur->weight += e[0];
#undef LEFT
    }
    return n;
}

typedef struct {
    double n[EDGE_LINES][3], inv[EDGE_LINES]; /* each line l / |(l0, l1)|, and 1 / |(l0, l1)| */
} edge_lines;

static void tag_edge_lines(const double G[9], edge_lines *ls) {
    for (int line = 0; line < EDGE_LINES; line++) {
        double l[3];
        tag_edge_line(G, line, l);
        ls->inv[line] = 1 / vec_length(l[0], l[1]);
        for (int k = 0; k < 3; k++) ls->n[line][k] = l[k] * ls->inv[line];
    }
}

/* Pixel residual of row r and u = k (D0, D1, D2) and sigma, D the foot of the perpendicular over |(l0, l1)|: the
 * derivatives are u0, u1, u2 for g(m, 0..2) with m the line's axis, -tau u0, -tau u1 for g20, g21 (tau the line's tag
 * coordinate) and -u3 for the line's axis shift. */
static double tag_edge_terms(const edge_lines *ls, const double inset[2], const edge_row *r, double u[4]) {
    const double *l = ls->n[r->line], inv = ls->inv[r->line] * r->k;
    const double d = l[0] * r->x + l[1] * r->y + l[2];
    u[0] = (r->x - d * l[0]) * inv, u[1] = (r->y - d * l[1]) * inv, u[2] = inv, u[3] = r->sigma;
    return r->k * d - u[3] * inset[r->line >= 9];
}

/* The non-zero derivatives of a line's rows: J[k] = coeff[k] u[edge_pick[k]] at parameter at[k]. */
static const int edge_pick[6] = {0, 1, 2, 0, 1, 3};

static void tag_edge_pattern(int line, double coeff[6], int at[6]) {
    const double tau = (line % 9 - 4) * 0.25;
    const int m = line < 9 ? 0 : 3;
    coeff[0] = coeff[1] = coeff[2] = 1, coeff[3] = coeff[4] = -tau, coeff[5] = -1;
    at[0] = m, at[1] = m + 1, at[2] = m + 2, at[3] = 6, at[4] = 7, at[5] = 8 + (line >= 9);
}

/* Robust scale of residuals z about zero, the fit's centre: 1.4826 median abs(z), floored; absz receives abs(z),
 * reordered. */
static double tag_edge_scale(const double *z, int n, double floor, double *absz) {
    for (int i = 0; i < n; i++) absz[i] = fabs(z[i]);
    const double sigma = 1.4826 * tag_edge_median(absz, n);
    return sigma > floor ? sigma : floor;
}

/* The Huber and Tukey cut-offs at robust scale sigma, and the Tukey one's inverse: one division per scale, not per
 * row. */
typedef struct {
    double huber, tukey, inv_tukey;
} edge_cuts;

static edge_cuts tag_edge_cuts(double sigma) {
    return (edge_cuts){NAPA_EDGE_HUBER * sigma, NAPA_EDGE_TUKEY * sigma, 1 / (NAPA_EDGE_TUKEY * sigma)};
}

/* Huber, or Tukey when tukey, weight of a weighted residual a >= 0 at cut-offs c. */
static double tag_edge_robust(double a, const edge_cuts *c, int tukey) {
    if (tukey) {
        if (!(a < c->tukey)) return 0;
        const double u = a * c->inv_tukey;
        return (1 - u * u) * (1 - u * u);
    }
    return a <= c->huber ? 1 : c->huber / a;
}

/* Weighted residuals root * r of the stations [0, n). */
static void tag_edge_scaled_residuals(const edge_lines *ls, const double inset[2], const edge_row *rows, int n,
                                      double *z) {
    for (int i = 0, next; i < n; i = next) {
        const int line = rows[i].line;
        const double l0 = ls->n[line][0], l1 = ls->n[line][1], l2 = ls->n[line][2], ins = inset[line >= 9];
        for (next = i; next < n && rows[next].line == line; next++) {
            const double d = l0 * rows[next].x + l1 * rows[next].y + l2;
            z[next] = (rows[next].k * d - (double)rows[next].sigma * ins) * rows[next].root;
        }
    }
}

/* The moments, sum w u u^T (upper) and then sum w u r, of every line's rows among rows [0, nall), the stations [0, n)
 * robustly weighted at scale sigma (w receives their final weights) and the prior rows after them at root^2 alone. A
 * line's rows share their derivative pattern, so its moments make up the normal equations at 14 products a row instead
 * of 27. Returns the lines that have rows, a bit each. */
static unsigned tag_edge_moments(const edge_lines *ls, const double inset[2], const edge_row *rows, int n, int nall,
                                 double sigma, int tukey, double *w, double M[EDGE_LINES][14]) {
    unsigned active = 0;
    const edge_cuts cuts = tag_edge_cuts(sigma);
    for (int i = 0, next; i < n; i = next) {
        const int line = rows[i].line;
        const double l0 = ls->n[line][0], l1 = ls->n[line][1], l2 = ls->n[line][2];
        const double linv = ls->inv[line], ins = inset[line >= 9];
        two_doubles sums[7];
        for (int k = 0; k < 7; k++) sums[k] = two_of(0, 0);
        for (next = i; next < n && rows[next].line == line; next++) {
            const edge_row *row = &rows[next];
            const double d = l0 * row->x + l1 * row->y + l2, u3 = row->sigma;
            const double r = row->k * d - u3 * ins, root = row->root, omega = root * root, a = fabs(r) * root;
            double wi;
            if (tukey) {
                if (a >= cuts.tukey) {
                    w[next] = 0;
                    continue;
                }
                const double t = a * cuts.inv_tukey, s = 1 - t * t;
                wi = omega * (s * s);
            } else {
                wi = a <= cuts.huber ? omega : omega * (cuts.huber / a);
            }
            w[next] = wi;
            const double inv = linv * row->k;
            const double u0 = (row->x - d * l0) * inv, u1 = (row->y - d * l1) * inv;
            const double w0 = wi * u0, w1 = wi * u1, w2 = wi * inv, w3 = wi * u3;
            const two_doubles uu = two_of(u0, u1), vu = two_of(inv, u3);
            sums[0] = two_add_scaled(sums[0], uu, w0), sums[1] = two_add_scaled(sums[1], vu, w0);
            sums[2] = two_add_scaled(sums[2], two_of(u1, inv), w1);
            sums[3] = two_add_scaled(sums[3], two_of(u3, r), w1);
            sums[4] = two_add_scaled(sums[4], vu, w2), sums[5] = two_add_scaled(sums[5], two_of(u3, r), w3);
            sums[6] = two_add_scaled(sums[6], two_of(w0, w2), r);
        }
        double to[7][2];
        for (int k = 0; k < 7; k++) two_store(to[k], sums[k]);
        const double sum[14] = {to[0][0], to[0][1], to[1][0], to[1][1], to[2][0], to[2][1], to[3][0],
                                to[4][0], to[4][1], to[5][0], to[6][0], to[3][1], to[6][1], to[5][1]};
        double *m = M[line];
        if (active & (1u << line)) {
            for (int k = 0; k < 14; k++) m[k] += sum[k];
        } else {
            active |= 1u << line;
            for (int k = 0; k < 14; k++) m[k] = sum[k];
        }
    }
    for (int i = n; i < nall; i++) {
        const int line = rows[i].line;
        double u[4];
        const double r = tag_edge_terms(ls, inset, &rows[i], u), wi = rows[i].root * rows[i].root;
        const double w0 = wi * u[0], w1 = wi * u[1], w2 = wi * u[2], w3 = wi * u[3];
        const double sum[14] = {w0 * u[0], w0 * u[1], w0 * u[2], w0 * u[3], w1 * u[1], w1 * u[2], w1 * u[3],
                                w2 * u[2], w2 * u[3], w3 * u[3], w0 * r,    w1 * r,    w2 * r,    w3 * r};
        double *m = M[line];
        if (active & (1u << line)) {
            for (int k = 0; k < 14; k++) m[k] += sum[k];
        } else {
            active |= 1u << line;
            for (int k = 0; k < 14; k++) m[k] = sum[k];
        }
    }
    return active;
}

/* The normal equations of the lines whose bits are set, from their moments; upper triangle mirrored. */
static void tag_edge_equations(double M[EDGE_LINES][14], unsigned lines, double A[EDGE_PARAMS][EDGE_PARAMS + 1]) {
    memset(A, 0, sizeof(double) * EDGE_PARAMS * (EDGE_PARAMS + 1));
    for (int line = 0; line < EDGE_LINES; line++) {
        if (!(lines & (1u << line))) continue;
        const double *m = M[line];
        const double tau = (line % 9 - 4) * 0.25, nt = -tau, tau2 = nt * nt;
        const int axis = line >= 9, g = axis ? 3 : 0, sh = 8 + axis;
        A[g][g] += m[0], A[g][g + 1] += m[1], A[g][g + 2] += m[2];
        A[g][6] += nt * m[0], A[g][7] += nt * m[1], A[g][sh] += -m[3], A[g][EDGE_PARAMS] -= m[10];
        A[g + 1][g + 1] += m[4], A[g + 1][g + 2] += m[5];
        A[g + 1][6] += nt * m[1], A[g + 1][7] += nt * m[4], A[g + 1][sh] += -m[6], A[g + 1][EDGE_PARAMS] -= m[11];
        A[g + 2][g + 2] += m[7], A[g + 2][6] += nt * m[2], A[g + 2][7] += nt * m[5], A[g + 2][sh] += -m[8];
        A[g + 2][EDGE_PARAMS] -= m[12];
        A[6][6] += tau2 * m[0], A[6][7] += tau2 * m[1], A[6][sh] += tau * m[3], A[6][EDGE_PARAMS] -= nt * m[10];
        A[7][7] += tau2 * m[4], A[7][sh] += tau * m[6], A[7][EDGE_PARAMS] -= nt * m[11];
        A[sh][sh] += m[9], A[sh][EDGE_PARAMS] -= -m[13];
    }
    for (int p = 0; p < EDGE_PARAMS; p++)
        for (int q = 0; q < p; q++) A[p][q] = A[q][p];
}

/* Whether the fit explains its stations piece by piece: no quarter of an outer side, and no interior line's stations of
 * one polarity, lies mostly to one side past its tolerance plus NAPA_EDGE_MISFIT_SE standard errors (a median's, 1.2533
 * sigma / sqrt(count), at unit weight). Half a piece may: that can be one dirty or misprinted cell. Stations the robust
 * weights dropped count: an occluder drops a few of a piece, but cells of uneven width, a shift that varies over the
 * tag, a crease, a lens or clutter beside a side move whole pieces, which the weights would hide. z holds the stations'
 * weighted residuals; pieces under EDGE_MIN_PIECE stations are not judged. A line's rows are contiguous: stations are
 * planned segment by segment, and segments line by line. */
static int tag_edge_explained(const edge_row *rows, int n, const double *z, double sigma, double margin) {
    double piece[4][EDGE_LINE_STATIONS]; /* no line has more stations of one polarity */
    for (int i0 = 0, i1 = 0; i0 < n; i0 = i1) {
        const int line = rows[i0].line, outer = tag_edge_outer(line);
        int count[4] = {0};
        for (; i1 < n && rows[i1].line == line; i1++) {
            const double a = rows[i1].along; /* a measured point can lie just past its side's ends, or be NaN */
            const int p = outer ? (a >= 0.5 ? 3 : a >= 0 ? 2 : a >= -0.5 ? 1 : 0) : rows[i1].sigma > 0;
            piece[p][count[p]++] = z[i1] / rows[i1].root;
        }
        for (int p = 0; p < (outer ? 4 : 2); p++) {
            const int m = count[p];
            if (m < EDGE_MIN_PIECE) continue;
            const double tolerance = outer ? NAPA_EDGE_OUTER_MISFIT_PX : NAPA_EDGE_INNER_MISFIT_PX;
            const double bound = margin * (tolerance + NAPA_EDGE_MISFIT_SE * 1.2533 * sigma / sqrt(m));
            int above = 0, below = 0;
            for (int k = 0; k < m; k++) above += !(piece[p][k] <= bound), below += !(piece[p][k] >= -bound);
            if (2 * above > m || 2 * below > m) return 0;
        }
    }
    return 1;
}

/* Whether at least half the stations planned on each outer side, and on each tag axis' interior lines, measured and
 * kept a Tukey weight at scale sigma. A side or axis hidden or cluttered away otherwise leaves its parameters to the
 * rest, and the tests below, judging only kept stations, agree with the fit by default. z holds the weighted
 * residuals. */
static int tag_edge_covered(const edge_run *run, int nseg, const edge_row *rows, int n, const double *z,
                            double sigma) {
    int balance[2][3] = {{0}}; /* [axis][interior, low side, high side]: twice the kept stations less the planned */
    int seen[2][3] = {{0}}; /* rows measured, of any weight */
    for (int g = 0; g < nseg; g++) {
        const int c = run[g].line % 9;
        balance[run[g].line >= 9][c == 0 ? 1 : c == 8 ? 2 : 0] -= run[g].planned;
        seen[run[g].line >= 9][c == 0 ? 1 : c == 8 ? 2 : 0] += run[g].seen;
    }
    for (int i = 0; i < n; i++) {
        const int c = rows[i].line % 9;
        if (fabs(z[i]) < NAPA_EDGE_TUKEY * sigma) balance[rows[i].line >= 9][c == 0 ? 1 : c == 8 ? 2 : 0] += 2;
    }
    for (int k = 0; k < 6; k++)
        if (balance[k / 3][k % 3] < 0 || !seen[k / 3][k % 3]) return 0;
    return 1;
}

/* Whether the outer border alone supports the fitted corners (frame points): through each outer side's stations, the
 * weighted least-squares line of their residuals against position between the side's two corners, at final Tukey
 * weights, lies within NAPA_EDGE_SUPPORT_PX plus NAPA_EDGE_SUPPORT_SE standard errors of zero at both corners, at the
 * side's own robust scale about that line. Interior lines off the border's homography (a warped plate, clipping that
 * moves the cells' edges unlike the border's) pull the corners off the border and leave its residuals running away
 * toward a corner, which the misfit test's quarter medians, judged against their tolerance, average out. Sides of fewer
 * than EDGE_MIN_PIECE kept stations are not judged; z holds the weighted residuals at scale sigma, and a line's rows
 * are contiguous. */
static int tag_edge_supported(const edge_row *rows, int n, const double *z, double sigma, const vec2 corner[4]) {
    double at[NAPA_EDGE_OUTER_CAP], off[NAPA_EDGE_OUTER_CAP]; /* no outer side has more stations */
    int kept[NAPA_EDGE_OUTER_CAP];
    const edge_cuts cuts = tag_edge_cuts(sigma);
    for (int i0 = 0, i1; i0 < n; i0 = i1) {
        const int line = rows[i0].line, u = line < 9, high = line % 9 == 8;
        for (i1 = i0; i1 < n && rows[i1].line == line; i1++) {}
        if (!tag_edge_outer(line)) continue;
        const vec2 a = corner[u ? high : 3 * high], b = corner[u ? 3 - high : 1 + high];
        const double dx = b.x - a.x, dy = b.y - a.y, inv = 1 / (dx * dx + dy * dy);
        double m00 = 0, m01 = 0, m11 = 0, g0 = 0, g1 = 0;
        int m = 0;
        for (int i = i0; i < i1; i++) {
            const double wt = rows[i].root * rows[i].root * tag_edge_robust(fabs(z[i]), &cuts, 1);
            if (!(wt > 0)) continue;
            const double s = ((rows[i].x - a.x) * dx + (rows[i].y - a.y) * dy) * inv, t = 1 - s;
            const double r = z[i] / rows[i].root;
            m00 += wt * t * t, m01 += wt * s * t, m11 += wt * s * s, g0 += wt * t * r, g1 += wt * s * r;
            at[m] = s, kept[m++] = i;
        }
        if (m < EDGE_MIN_PIECE) continue;
        /* e0, e1: the line at the two corners; their variances are own^2 (m11, m00) / det. */
        const double det = m00 * m11 - m01 * m01;
        if (!(det > 0)) return 0;
        const double e0 = (m11 * g0 - m01 * g1) / det, e1 = (m00 * g1 - m01 * g0) / det;
        for (int k = 0; k < m; k++) off[k] = z[kept[k]] - rows[kept[k]].root * (e0 + (e1 - e0) * at[k]);
        const double own = tag_edge_scale(off, m, NAPA_EDGE_SUPPORT_FLOOR, off);
        const double bound = NAPA_EDGE_SUPPORT_SE * own / sqrt(det);
        if (!(fabs(e0) <= NAPA_EDGE_SUPPORT_PX + bound * sqrt(m11)) ||
            !(fabs(e1) <= NAPA_EDGE_SUPPORT_PX + bound * sqrt(m00)))
            return 0;
    }
    return 1;
}

/* The Gauss-Newton step of normal equations A (solved in place), with a tiny ridge for rank-deficient ones. */
static int tag_edge_step(double A[EDGE_PARAMS][EDGE_PARAMS + 1], double step[EDGE_PARAMS]) {
    double trace = 0;
    for (int p = 0; p < EDGE_PARAMS; p++) trace += A[p][p];
    for (int p = 0; p < EDGE_PARAMS; p++) A[p][p] += 1e-9 * trace / EDGE_PARAMS;
    return solve_linear(&A[0][0], EDGE_PARAMS, step);
}

/* Gauss-Newton from f on stations [0, n) and the prior rows after them: a step at the robust scale of its starting
 * residuals with Huber weights and, when last, a second with Tukey ones; other passes are followed by the next one's.
 * Moves f's maps and inset and sets the frame corners; 0 when a step cannot be taken or puts a corner behind the
 * camera. */
static int tag_edge_solve(edge_frame *f, const edge_row *rows, int n, int last, double inset[2], vec2 corner[4],
                          double *z, double *w) {
    double M[EDGE_LINES][14], A[EDGE_PARAMS][EDGE_PARAMS + 1], step[EDGE_PARAMS];
    edge_lines ls;
    for (int step_no = 0; step_no < 1 + last; step_no++) {
        const int tukey = last && step_no;
        tag_edge_lines(f->G, &ls);
        tag_edge_scaled_residuals(&ls, inset, rows, n, z);
        const double sigma_r = tag_edge_scale(z, n, NAPA_EDGE_SIGMA_FLOOR, w);
        tag_edge_equations(M, tag_edge_moments(&ls, inset, rows, n, n + EDGE_PRIORS, sigma_r, tukey, w, M), A);
        if (!tag_edge_step(A, step)) return 0;
        for (int p = 0; p < 8; p++) f->G[p] += step[p];
        inset[0] += step[8], inset[1] += step[9];
        if (!tag_edge_inverse(f->G, f->H) || !tag_edge_corners(f->G, f->H, corner)) return 0;
    }
    return 1;
}

/* L of A = L L^T, for n normal equations A of n + 1 columns: its columns side by side, each from its diagonal on, which
 * is inverted. 0 unless A is positive definite. */
static int tag_edge_cholesky(const double *A, int n, double *L) {
    for (int p = 0; p < n; p++) {
        double *col = L + p * n;
        for (int r = p; r < n; r++) col[r] = A[p * (n + 1) + r];
        for (int k = 0; k < p; k++) {
            const double *before = L + k * n, by = -before[p];
            int r = p;
            for (; r + 1 < n; r += 2) two_store(col + r, two_add_scaled(two_load(col + r), two_load(before + r), by));
            if (r < n) col[r] += by * before[r];
        }
        if (!(col[p] > 0)) return 0;
        col[p] = 1 / sqrt(col[p]);
        for (int r = p + 1; r < n; r++) col[r] *= col[p];
    }
    return 1;
}

/* g to L^-1 g. */
static void tag_edge_forward(const double *L, int n, double *g) {
    for (int p = 0; p < n; p++) {
        const double *col = L + p * n;
        g[p] *= col[p];
        for (int r = p + 1; r < n; r++) g[r] -= col[r] * g[p];
    }
}

/* g to L^-T g. */
static void tag_edge_back(const double *L, int n, double *g) {
    for (int p = n - 1; p >= 0; p--) {
        const double *col = L + p * n;
        for (int r = p + 1; r < n; r++) g[p] -= col[r] * g[r];
        g[p] *= col[p];
    }
}

/* |L^-1 g|^2, the variance at unit noise of what g holds the derivatives of. Overwrites g. */
static double tag_edge_variance(const double *L, int n, double *g) {
    double var = 0;
    tag_edge_forward(L, n, g);
    for (int p = 0; p < n; p++) var += g[p] * g[p];
    return var;
}

/* The largest standard error, px, to which the stations, with normal equations A at robust scale sigma, locate a fitted
 * frame corner, as its root-mean-square distance in the image: sigma |L^-1 g| over both pixel coordinates, with L the
 * Cholesky factor of A and g a coordinate's derivatives; HUGE_VAL when A is not positive definite. Along a direction
 * the stations leave free, such as a shift that edges of one polarity cannot tell from a translation, tag_edge_step's
 * ridge makes the step 0, which would read as agreement. */
static double tag_edge_located(const edge_frame *f, const edge_lines *ls, double A[EDGE_PARAMS][EDGE_PARAMS + 1],
                               const vec2 corner[4], double sigma) {
    const double none[2] = {0, 0};
    double most = 0;
    double L[EDGE_PARAMS * EDGE_PARAMS];
    if (!tag_edge_cholesky(&A[0][0], EDGE_PARAMS, L)) return HUGE_VAL;
    for (int k = 0; k < 4; k++) {
        const int lines[2] = {k == 1 || k == 2 ? 8 : 0, k >= 2 ? 17 : 9};
        const double *m = ls->n[lines[0]], *n = ls->n[lines[1]], cross = 1 / (m[0] * n[1] - m[1] * n[0]);
        /* The corner's step per unit distance from each of its outer lines, along the other one. */
        const double e[2][2] = {{n[1] * cross, -n[0] * cross}, {-m[1] * cross, m[0] * cross}};
        double J[4], g[2][EDGE_PARAMS] = {{0}}, var = 0;
        vec2 p0;
        if (!tag_edge_pixel(f, corner[k].x, corner[k].y, &p0, J)) return HUGE_VAL;
        for (int side = 0; side < 2; side++) {
            const edge_row r = {corner[k].x, corner[k].y, 1, 1, 0, lines[side], 0};
            double u[4], coeff[6];
            int at[6];
            tag_edge_terms(ls, none, &r, u);
            tag_edge_pattern(r.line, coeff, at);
            for (int c = 0; c < 2; c++) {
                const double step = J[2 * c] * e[side][0] + J[2 * c + 1] * e[side][1];
                for (int a = 0; a < 5; a++) g[c][at[a]] += step * coeff[a] * u[edge_pick[a]];
            }
        }
        for (int c = 0; c < 2; c++) var += tag_edge_variance(L, EDGE_PARAMS, g[c]);
        if (!(var <= HUGE_VAL)) return HUGE_VAL; /* NaN */
        if (var > most) most = var;
    }
    return sigma * sqrt(most);
}

/* Largest distance, px, between the fitted corners and those the interior lines imply alone: one Gauss-Newton step from
 * the fit on the interior stations' normal equations Ai. The outer lines meet at the corners, so their stations decide
 * them; a bias that moves the outer edges but not the interior ones (clutter in a narrow quiet zone, clipping that
 * varies along a side) leaves corners that the interior lines disagree with. HUGE_VAL when the step cannot be taken. */
static double tag_edge_disagreement(const edge_frame *f, double Ai[EDGE_PARAMS][EDGE_PARAMS + 1],
                                    const vec2 fitted[4]) {
    double step[EDGE_PARAMS], G[9], H[9], worst = 0;
    vec2 corner[4];
    if (!tag_edge_step(Ai, step)) return HUGE_VAL;
    memcpy(G, f->G, sizeof G);
    for (int p = 0; p < 8; p++) G[p] += step[p];
    if (!tag_edge_inverse(G, H) || !tag_edge_corners(G, H, corner)) return HUGE_VAL;
    for (int k = 0; k < 4; k++) {
        vec2 p;
        if (!tag_edge_pixel(f, corner[k].x, corner[k].y, &p, NULL)) return HUGE_VAL;
        const double d = vec_length(p.x - fitted[k].x, p.y - fitted[k].y);
        if (d > worst) worst = d;
    }
    return worst;
}

/* Station weights [0, n), carried in root: normalised by their median, capped, then square-rooted; and the
 * prior rows after them, the two outer lines through each given corner, without the shift. */
static void tag_edge_weigh(edge_row *rows, int n, const vec2 norm[4], double s, double *z) {
    for (int i = 0; i < n; i++) z[i] = rows[i].root;
    const double unit = 1 / tag_edge_median(z, n);
    for (int i = 0; i < n; i++) {
        const double omega = rows[i].root * unit;
        rows[i].root = sqrt(omega < NAPA_EDGE_WEIGHT_CAP ? omega : NAPA_EDGE_WEIGHT_CAP);
    }
    for (int k = 0; k < 4; k++) {
        rows[n + 2 * k] = (edge_row){norm[k].x, norm[k].y, NAPA_EDGE_PRIOR_ROOT, s, 0, k == 1 || k == 2 ? 8 : 0, 0};
        rows[n + 2 * k + 1] = (edge_row){norm[k].x, norm[k].y, NAPA_EDGE_PRIOR_ROOT, s, 0, k >= 2 ? 17 : 9, 0};
    }
}

/* Station sums for one trial and for four clipped trials (4-wide SoA) of the clipped-light gain search. */
typedef struct {
    float place[3], tilt[3];
    float place_by2, along2, tilt_by2, read0, read1;
} edge_gain_sums;

typedef struct {
    four_floats place[3], tilt[3], place_by2, along2, tilt_by2, read0, read1;
} edge_gain_sums4;

static NAPA_NOINLINE void edge_gain_resp_fill(edge_gain_resp *gt, int ph, int slot0, int nr, int light, int dark) {
    const float *w0 = gt->w0[ph] + slot0, *w1 = gt->w1[ph] + slot0, *lp = gt->lit[ph] + slot0;
    four_floats pl = four_zero(), ti = pl;
    for (int i = 0; i < nr; i++) {
        const four_floats row = four_of(1, lp[i], w1[i], 0);
        pl = four_add(pl, four_scaled(row, w0[i]));
        ti = four_add(ti, four_scaled(row, w1[i]));
    }
    gt->c_place[ph] = pl, gt->c_tilt[ph] = ti;
    gt->c_light[ph] = (int16_t)light, gt->c_dark[ph] = (int16_t)dark;
}

static NAPA_NOINLINE void edge_gain_resp4_fill(edge_gain_resp4 *g4, int ph, int slot0, int nr, int light, int dark) {
    const float (*w)[2][4] = (const float (*)[2][4])g4->w[ph] + slot0;
    const float (*lp)[4] = (const float (*)[4])g4->lit[ph] + slot0;
    four_floats p0 = four_zero(), p1 = p0, p2 = p0, t0 = p0, t1 = p0, t2 = p0;
    for (int i = 0; i < nr; i++) {
        const four_floats f = four_load(w[i][0]), s = four_load(w[i][1]), l = four_load(lp[i]);
        p0 = four_add(p0, f), p1 = four_add_mul(p1, l, f), p2 = four_add_mul(p2, s, f);
        t0 = four_add(t0, s), t1 = four_add_mul(t1, l, s), t2 = four_add_mul(t2, s, s);
    }
    g4->c_place[0][ph] = p0, g4->c_place[1][ph] = p1, g4->c_place[2][ph] = p2;
    g4->c_tilt[0][ph] = t0, g4->c_tilt[1][ph] = t1, g4->c_tilt[2][ph] = t2;
    g4->c_light[ph] = (int16_t)light, g4->c_dark[ph] = (int16_t)dark;
}

/* Counts in n a trial's stations that tag_edge_place takes, this one a along chord c and y past it, up to the
 * EDGE_MIN_PIECE it needs. near: the trial's own c->near, so that no trial depends on where another one looked. */
static NAPA_FORCE_INLINE void tag_edge_count(const edge_frame *f, double a, double y, const edge_segment *s,
                                             edge_chord *c, edge_anchor *near, int *n) {
    if (*n >= EDGE_MIN_PIECE) return;
    const double px = c->p.x + a * c->t.x + y * c->n.x, py = c->p.y + a * c->t.y + y * c->n.y;
    edge_row row;
    if (f->lens != NULL) c->near = *near;
    *n += tag_edge_place(f, px, py, s, 0, c, &row);
    if (f->lens != NULL) *near = c->near;
}

/* Evaluates an optional single trial (gr0) and/or four clipped trials (gr4) sharing blur_v on one outer segment,
 * accumulating scatter and weight. Bit-identical to calling tag_edge_stations once per trial. */
static NAPA_NOINLINE void tag_edge_gain_segment(const edge_frame *f, const edge_grid *grid, const image_view *im,
                                                const edge_segment *s, const edge_pass *pass, double blur_v,
                                                double gain0, edge_gain_resp *gr0, const double *gains4,
                                                edge_gain_resp4 *gr4, edge_response_base *base, double *scatter0,
                                                double *weight0, double *scatter4, double *weight4) {
    edge_chord c;
    if (!tag_edge_chord(f, grid, s, sqrt(blur_v), &c)) return;
    const double settled = c.settled;
    const double skew = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.x) : fabs(c.n.y);
    const double pace = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.y) : fabs(c.n.x);
    if (!(fabs(base->skew - skew) <= NAPA_RESPONSE_SAME && fabs(base->pace - pace) <= NAPA_RESPONSE_SAME_PACE)) {
        edge_response_base_make(base, c.n.x, c.n.y, blur_v);
        if (gr0 != NULL) edge_gain_resp_make(gr0, base, gain0);
        if (gr4 != NULL) edge_gain_resp4_make(gr4, base, gains4);
    }
    const int by_row = fabs(c.n.x) >= fabs(c.n.y);
    const double dn = by_row ? c.n.x : c.n.y, rn = by_row ? c.n.y : c.n.x;
    const double da = by_row ? c.t.x : c.t.y, ra = by_row ? c.t.y : c.t.x;
    const double p = by_row ? c.p.x : c.p.y, r = by_row ? c.p.y : c.p.x;
    const int size = by_row ? im->w : im->h, rows = by_row ? im->h : im->w;
    const double r0 = r + (ra > 0 ? c.from : c.to) * ra, r1 = r + (ra > 0 ? c.to : c.from) * ra;
    if (!(r1 >= 0 && r0 <= rows - 1)) return;
    const int first = r0 > 0 ? (int)ceil(r0) : 0, last = r1 < rows - 1 ? (int)floor(r1) : rows - 1;
    const int cap = NAPA_EDGE_OUTER_CAP, span = last - first + 1;
    if (span < 1) return;
    const int wide = (span + NAPA_EDGE_STATION_ROWS * cap - 1) / (NAPA_EDGE_STATION_ROWS * cap);
    const int every = wide > pass->every ? wide : pass->every, taken = (span + every - 1) / every;
    const int join = (taken + cap - 1) / cap, count = (taken + join - 1) / join;
    const double bow = c.bow;
    edge_walk walk;
    walk.back = dn < 0, walk.last = size - 1, walk.outer = 1;
    tag_edge_walk_at(&c, NULL, base->pace, base->range, pass, 0, pace, walk.back ? -da : da, &walk);
    edge_level_sums lsums[NAPA_EDGE_OUTER_CAP];
    edge_gain_sums gsums0[NAPA_EDGE_OUTER_CAP];
    edge_gain_sums4 gsums4[NAPA_EDGE_OUTER_CAP];
    memset(lsums, 0, (size_t)count * sizeof lsums[0]);
    const four_floats z0 = four_zero();
    if (gr0 != NULL) memset(gsums0, 0, (size_t)count * sizeof gsums0[0]);
    if (gr4 != NULL)
        for (int k = 0; k < count; k++) {
            gsums4[k].place[0] = gsums4[k].place[1] = gsums4[k].place[2] = z0;
            gsums4[k].tilt[0] = gsums4[k].tilt[1] = gsums4[k].tilt[2] = z0;
            gsums4[k].place_by2 = gsums4[k].along2 = gsums4[k].tilt_by2 = z0;
            gsums4[k].read0 = gsums4[k].read1 = z0;
        }
    const double inv_ra = 1 / ra, inv_dn = 1 / dn, inv_length = 1 / c.length;
    const int begin = first + (span - 1) % every / 2;
    const int back = walk.back, next = back ? -1 : 1;
    uint8_t strip[EDGE_TOGETHER * EDGE_STRIP];
    const uint8_t *middle[EDGE_TOGETHER];
    for (int k0 = 0; k0 < taken; k0 += EDGE_TOGETHER) {
        edge_reach reach;
        const int m = taken - k0 < EDGE_TOGETHER ? taken - k0 : EDGE_TOGETHER, j0 = begin + k0 * every;
        int lo, hi;
        const int seen = tag_edge_crossings(m, j0, every, size, p, r, rn, da, ra, inv_ra, inv_dn, 0.0, bow, c.length,
                                            &reach, &lo, &hi);
        if (!seen) continue;
        tag_edge_extents(&walk, &reach, m);
        lo -= walk.reach + 8, hi += walk.reach + 8;
        if (hi - lo + 8 > EDGE_STRIP) return;
        const int inside = lo >= 0 && hi < size;
        tag_edge_rows(im, pass, by_row, j0, every, m, lo, hi, &walk, &reach, seen, strip, middle);
        const int st0 = k0 / join, rem0 = k0 % join;
        if (inside) {
            if (!back) tag_edge_levels_loop_compact(&walk, middle, &reach, m, lo, seen, 0, 1, 1, st0, rem0, join, lsums);
            else tag_edge_levels_loop_compact(&walk, middle, &reach, m, lo, seen, 1, 1, 1, st0, rem0, join, lsums);
        } else {
            tag_edge_levels_loop_compact(&walk, middle, &reach, m, lo, seen, back, 1, 0, st0, rem0, join, lsums);
        }
        int st = st0, rem = rem0;
        for (int k = 0; k < m; k++) {
            const int dark = reach.in[2 * k], light = reach.in[2 * k + 1], nr = dark + light;
            if (nr > 0) {
                const float part = back ? 1 - reach.part[k] : reach.part[k], fine = part * NAPA_RESPONSE_STEPS;
                const int phase = (int)fine < NAPA_RESPONSE_STEPS ? (int)fine : NAPA_RESPONSE_STEPS - 1;
                const float by = (fine - (float)phase - 0.5f) * walk.by_step, ak = reach.a[k];
                const int ph = (NAPA_RESPONSE_STEPS - 1) - phase;
                const int slot0 = (RESPONSE_CENTRE / NAPA_RESPONSE_STEPS) - light;
                const uint8_t *const p0 = middle[k] + back - (light - 1) * next;
                if (gr0 != NULL) {
                    const float *w0 = gr0->w0[ph] + slot0, *w1 = gr0->w1[ph] + slot0;
                    float rd0 = 0, rd1 = 0;
                    const uint8_t *px = p0;
                    for (int i = 0; i < nr; i++, px += next) {
                        const float v = (float)*px;
                        rd0 += w0[i] * v, rd1 += w1[i] * v;
                    }
                    if (gr0->c_light[ph] != light || gr0->c_dark[ph] != dark)
                        edge_gain_resp_fill(gr0, ph, slot0, nr, light, dark);
                    edge_gain_sums *gs = &gsums0[st];
                    float plv[4], tiv[4];
                    four_store(plv, gr0->c_place[ph]), four_store(tiv, gr0->c_tilt[ph]);
                    gs->read0 += rd0, gs->read1 += rd1;
                    gs->place[0] += plv[0], gs->place[1] += plv[1], gs->place[2] += plv[2];
                    gs->place_by2 += plv[2] * by, gs->along2 += plv[2] * ak;
                    gs->tilt[0] += tiv[0], gs->tilt[1] += tiv[1], gs->tilt[2] += tiv[2];
                    gs->tilt_by2 += tiv[2] * by;
                }
                if (gr4 != NULL) {
                    const float (*w)[2][4] = (const float (*)[2][4])gr4->w[ph] + slot0;
                    four_floats rd0 = z0, rd1 = z0;
                    const uint8_t *px = p0;
                    for (int i = 0; i < nr; i++, px += next) {
                        const float v = (float)*px;
                        rd0 = four_add_scaled(rd0, four_load(w[i][0]), v);
                        rd1 = four_add_scaled(rd1, four_load(w[i][1]), v);
                    }
                    if (gr4->c_light[ph] != light || gr4->c_dark[ph] != dark)
                        edge_gain_resp4_fill(gr4, ph, slot0, nr, light, dark);
                    edge_gain_sums4 *gs = &gsums4[st];
                    const four_floats p2 = gr4->c_place[2][ph], t2 = gr4->c_tilt[2][ph];
                    gs->read0 = four_add(gs->read0, rd0), gs->read1 = four_add(gs->read1, rd1);
                    gs->place[0] = four_add(gs->place[0], gr4->c_place[0][ph]);
                    gs->place[1] = four_add(gs->place[1], gr4->c_place[1][ph]);
                    gs->place[2] = four_add(gs->place[2], p2);
                    gs->place_by2 = four_add_scaled(gs->place_by2, p2, by);
                    gs->along2 = four_add_scaled(gs->along2, p2, ak);
                    gs->tilt[0] = four_add(gs->tilt[0], gr4->c_tilt[0][ph]);
                    gs->tilt[1] = four_add(gs->tilt[1], gr4->c_tilt[1][ph]);
                    gs->tilt[2] = four_add(gs->tilt[2], t2);
                    gs->tilt_by2 = four_add_scaled(gs->tilt_by2, t2, by);
                }
            }
            if (++rem == join) rem = 0, st++;
        }
    }
    const int near = (NAPA_EDGE_LEVEL_ROWS + every * join - 1) / (every * join);
    int level_to[NAPA_EDGE_OUTER_CAP + 1][2], count_to[NAPA_EDGE_OUTER_CAP + 1][2];
    level_to[0][0] = level_to[0][1] = count_to[0][0] = count_to[0][1] = 0;
    for (int k = 0; k < count; k++)
        for (int side = 0; side < 2; side++) {
            level_to[k + 1][side] = level_to[k][side] + lsums[k].level[side];
            count_to[k + 1][side] = count_to[k][side] + lsums[k].count[side];
        }
    double dark_k[NAPA_EDGE_OUTER_CAP], delta_k[NAPA_EDGE_OUTER_CAP];
    int valid_k[NAPA_EDGE_OUTER_CAP];
    for (int k = 0; k < count; k++) {
        const int from = k > near ? k - near : 0, to = k + near < count ? k + near + 1 : count;
        const int seen[2] = {count_to[to][0] - count_to[from][0], count_to[to][1] - count_to[from][1]};
        if (seen[0] < 2 || seen[1] < 2 || 2 * lsums[k].blocked > join) {
            valid_k[k] = 0;
            continue;
        }
        const double inv_seen = 1 / ((double)seen[0] * seen[1]);
        const double low = (double)(level_to[to][0] - level_to[from][0]) * seen[1];
        const double high = (double)(level_to[to][1] - level_to[from][1]) * seen[0];
        dark_k[k] = low * inv_seen, delta_k[k] = (high - low) * inv_seen;
        valid_k[k] = delta_k[k] >= pass->min_delta;
    }
    const double scale_least = (double)join / fabs(dn);
    edge_anchor near_trial[5];
    if (f->lens != NULL)
        for (int t = 0; t < 5; t++) near_trial[t] = c.near;
    if (gr0 != NULL) {
        const double least = (gr0->clipped ? NAPA_EDGE_BLIND_CLIPPED : NAPA_EDGE_BLIND) * gr0->info * scale_least;
        double e0 = 0, e1 = 0, e2 = 0, e10 = 0, e11 = 0, scatter = 0;
        int nt = 0;
        for (int k = 0; k < count; k++) {
            if (!valid_k[k]) continue;
            const edge_gain_sums *gs = &gsums0[k];
            if (!(gs->place[2] > least)) continue;
            const double dark = dark_k[k], delta = delta_k[k];
            const double slope = gs->place[2];
            const double left = gs->read0 - dark * gs->place[0] - delta * ((double)gs->place[1] + gs->place_by2);
            const double per = 1 / (delta * slope), off = left * per;
            if (!(fabs(off) <= NAPA_EDGE_MAX_OFFSET_PX + settled)) continue;
            const double a = gs->along2 * (delta * per), y = off + bow * a * (c.length - a);
            if (fabs(off) < NAPA_EDGE_NEAR_PX) {
                const double tt = a * inv_length - 0.5, dd = delta * delta, w = dd * gs->tilt[2];
                const double rt =
                    delta * (gs->read1 - dark * gs->tilt[0] - delta * ((double)gs->tilt[1] + gs->tilt_by2));
                e0 += w, e1 += w * tt, e2 += w * tt * tt, e10 += rt, e11 += rt * tt, scatter += rt * rt / w;
            }
            tag_edge_count(f, a, y, s, &c, &near_trial[4], &nt);
        }
        const double det = e0 * e2 - e1 * e1;
        if (nt >= EDGE_MIN_PIECE && det > 1e-6 * e0 * e0) {
            const double left = (e10 * (e2 * e10 - e1 * e11) + e11 * (e0 * e11 - e1 * e10)) / det;
            *scatter0 += scatter - left, *weight0 += e0;
        }
    }
    if (gr4 != NULL) {
        double least4[4], e0[4] = {0}, e1[4] = {0}, e2[4] = {0}, e10[4] = {0}, e11[4] = {0}, sc[4] = {0};
        int nt[4] = {0};
        for (int t = 0; t < 4; t++) least4[t] = NAPA_EDGE_BLIND_CLIPPED * gr4->info[t] * scale_least;
        for (int k = 0; k < count; k++) {
            if (!valid_k[k]) continue;
            const edge_gain_sums4 *gs = &gsums4[k];
            float p0[4], p1[4], p2[4], pb[4], al[4], rd0[4], rd1[4], t0[4], t1[4], t2[4], tb[4];
            four_store(p0, gs->place[0]), four_store(p1, gs->place[1]), four_store(p2, gs->place[2]);
            four_store(pb, gs->place_by2), four_store(al, gs->along2);
            four_store(rd0, gs->read0), four_store(rd1, gs->read1);
            four_store(t0, gs->tilt[0]), four_store(t1, gs->tilt[1]), four_store(t2, gs->tilt[2]);
            four_store(tb, gs->tilt_by2);
            const double dark = dark_k[k], delta = delta_k[k], dd = delta * delta;
            for (int t = 0; t < 4; t++) {
                if (!(p2[t] > least4[t])) continue;
                const double slope = p2[t], left = rd0[t] - dark * p0[t] - delta * ((double)p1[t] + pb[t]);
                const double per = 1 / (delta * slope), off = left * per;
                if (!(fabs(off) <= NAPA_EDGE_MAX_OFFSET_PX + settled)) continue;
                const double a = al[t] * (delta * per), y = off + bow * a * (c.length - a);
                if (fabs(off) < NAPA_EDGE_NEAR_PX) {
                    const double tt = a * inv_length - 0.5, w = dd * t2[t];
                    const double rt = delta * (rd1[t] - dark * t0[t] - delta * ((double)t1[t] + tb[t]));
                    e0[t] += w, e1[t] += w * tt, e2[t] += w * tt * tt;
                    e10[t] += rt, e11[t] += rt * tt, sc[t] += rt * rt / w;
                }
                tag_edge_count(f, a, y, s, &c, &near_trial[t], &nt[t]);
            }
        }
        for (int t = 0; t < 4; t++) {
            const double det = e0[t] * e2[t] - e1[t] * e1[t];
            if (nt[t] >= EDGE_MIN_PIECE && det > 1e-6 * e0[t] * e0[t]) {
                const double left = (e10[t] * (e2[t] * e10[t] - e1[t] * e11[t]) +
                                     e11[t] * (e0[t] * e11[t] - e1[t] * e10[t])) /
                                    det;
                scatter4[t] += sc[t] - left, weight4[t] += e0[t];
            }
        }
    }
}

/* Clipped-light gain search over the outer segments in one shared strip/levels pass per blur variance. */
static NAPA_NOINLINE void tag_edge_gain_search(const edge_frame *f, const edge_grid *grid, const image_view *im,
                                               const edge_segment *outer_seg, int outer, edge_pass *pass, int coarse) {
    static const double gains[5] = {1.0, 1.2, 1.5, 1.9, 2.5};
    edge_pass trial = *pass;
    trial.every = coarse > 1 ? coarse : 1;
    edge_response_base base_start, base_k0;
    edge_gain_resp gr_k0;
    edge_gain_resp4 gr_start4;
    double s_acc[5][2] = {{0}}, w_acc[5][2] = {{0}};
    for (int g = 0; g < outer; g++) {
        const int axis = outer_seg[g].line >= 9;
        if (g == 0 || axis != (outer_seg[g - 1].line >= 9)) {
            base_start.skew = base_start.pace = -1;
            base_k0.skew = base_k0.pace = -1;
        }
        if (pass->blur[axis] == NAPA_EDGE_START_BLUR) {
            double sa0 = 0, wa0 = 0, sa[4] = {0}, wa[4] = {0};
            tag_edge_gain_segment(f, grid, im, &outer_seg[g], &trial, NAPA_EDGE_START_BLUR, gains[0], &gr_k0,
                                  gains + 1, &gr_start4, &base_start, &sa0, &wa0, sa, wa);
            s_acc[0][axis] += sa0, w_acc[0][axis] += wa0;
            for (int t = 0; t < 4; t++) s_acc[t + 1][axis] += sa[t], w_acc[t + 1][axis] += wa[t];
        } else {
            double sa0 = 0, wa0 = 0, sa[4] = {0}, wa[4] = {0};
            tag_edge_gain_segment(f, grid, im, &outer_seg[g], &trial, pass->blur[axis], gains[0], &gr_k0, NULL, NULL,
                                  &base_k0, &sa0, &wa0, NULL, NULL);
            s_acc[0][axis] += sa0, w_acc[0][axis] += wa0;
            tag_edge_gain_segment(f, grid, im, &outer_seg[g], &trial, NAPA_EDGE_START_BLUR, 0, NULL, gains + 1,
                                  &gr_start4, &base_start, NULL, NULL, sa, wa);
            for (int t = 0; t < 4; t++) s_acc[t + 1][axis] += sa[t], w_acc[t + 1][axis] += wa[t];
        }
    }
    double least = HUGE_VAL;
    int best_t = -1;
    for (int t = 0; t < 5; t++) {
        const double weight = w_acc[t][0] + w_acc[t][1];
        if (!(weight > 0)) continue;
        const double scatter = (s_acc[t][0] + s_acc[t][1]) / weight;
        if (scatter < least) least = scatter, best_t = t;
    }
    if (best_t > 0) pass->gain = gains[best_t], pass->blur[0] = pass->blur[1] = NAPA_EDGE_START_BLUR;
}

/* One pass over the first nseg segments with a prebuilt grid. */
static NAPA_NOINLINE int tag_edge_measure_grid(const edge_frame *f, const edge_grid *grid, const image_view *im,
                                               const edge_segment *seg, int nseg, const edge_pass *pass,
                                               edge_blur blur[2], edge_run *run, edge_row *rows) {
    edge_resp_fast response; /* one table at a time: segments come axis by axis, and each axis has its own blur */
    int n = 0;
    if (blur != NULL) memset(blur, 0, 2 * sizeof *blur);
    for (int g = 0, axis = 0, end = 0; g < nseg; g++) {
        if (g == end) { /* the next axis' segments, up to end */
            axis = seg[g].line >= 9, response.skew = response.pace = -1;
            while (end < nseg && (seg[end].line >= 9) == axis) end++;
        }
        n += tag_edge_stations(f, grid, im, &seg[g], end - g - 1, pass, &response, blur ? &blur[axis] : NULL, &run[g],
                               &rows[n]);
    }
    return n;
}

/* A Gauss-Newton step of the blur variances and, for clipped light, of the gain they share; whether it was small. */
static int tag_edge_sharpen(edge_pass *pass, const edge_blur b[2]) {
    double step = 0, num = 0, den = 0;
    int small;
    if (pass->gain > 1) {
        for (int k = 0; k < 2; k++)
            if (b[k].ss > 0) num += b[k].g - b[k].sg * b[k].s / b[k].ss, den += b[k].gg - b[k].sg * b[k].sg / b[k].ss;
        if (den > 0) step = num / den;
        step = step > 0.3 ? 0.3 : step < -0.3 ? -0.3 : step;
        pass->gain = pass->gain + step > 1 ? pass->gain + step : 1;
    }
    small = fabs(step) <= NAPA_EDGE_GAIN_SETTLED;
    for (int k = 0; k < 2; k++) {
        if (!(b[k].ss > 0)) continue;
        const double v = pass->blur[k], to = v + (b[k].s - b[k].sg * step) / b[k].ss;
        const double most = 3 * v + NAPA_EDGE_BLUR_GROWTH,
                     least = 0.4 * v > NAPA_EDGE_MIN_BLUR ? 0.4 * v : NAPA_EDGE_MIN_BLUR;
        pass->blur[k] = to < most ? to > least ? to : least : most;
        small &= fabs(pass->blur[k] - v) <= NAPA_EDGE_BLUR_SETTLED * v + NAPA_EDGE_BLUR_SETTLED_PX2;
    }
    return small;
}

/* Whether each of the frame points `corner` lies within `most` px of d's corners in the image, where they go to
 * fitted; 0 too when the lens cannot map one. */
static int tag_edge_near(const edge_frame *f, const vec2 corner[4], const napa_detection *d, double most,
                         vec2 fitted[4]) {
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(f, corner[k].x, corner[k].y, &fitted[k], NULL)) return 0;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= most)) return 0;
    }
    return 1;
}

/* Whether the outer sides are straight: their bow, px from middle to end and rms over the sides, is within
 * NAPA_EDGE_BOW_PX and NAPA_EDGE_BOW_SE of its standard errors. An uncalibrated lens bows them, and where straight
 * lines along bowed sides meet lies over twice the bow from the corner. */
static int tag_edge_straight(const edge_row *rows, int n, const double *z, double sigma, double margin) {
    double bend = 0, weight = 0;
    int sides = 0;
    for (int i0 = 0, i1 = 0; i0 < n; i0 = i1) {
        const int line = rows[i0].line;
        double s[5] = {0}; /* weight, and weighted along^2, its square, residual and the product of the two */
        for (; i1 < n && rows[i1].line == line; i1++) {
            if (!tag_edge_outer(line) || !(fabs(z[i1]) < NAPA_EDGE_TUKEY * sigma)) continue;
            const double w = rows[i1].root * rows[i1].root, q = rows[i1].along * rows[i1].along,
                         off = z[i1] / rows[i1].root;
            s[0] += w, s[1] += w * q, s[2] += w * q * q, s[3] += w * off, s[4] += w * off * q;
        }
        const double spread = s[0] > 0 ? s[2] - s[1] * s[1] / s[0] : 0, pull = s[0] > 0 ? s[4] - s[1] * s[3] / s[0] : 0;
        if (spread > 0) bend += pull * pull / spread, weight += spread, sides++;
    }
    return bend <= margin * margin * (NAPA_EDGE_BOW_PX * NAPA_EDGE_BOW_PX * weight +
                                      NAPA_EDGE_BOW_SE * NAPA_EDGE_BOW_SE * sigma * sigma * sides);
}

/* The tile of the tag with pixel corners q, whose edges have blur sd at most sd, in `turned`, which it grows; t->p is
 * NULL when it would pass EDGE_TILE_BYTES or memory runs out. */
static void tag_edge_turn(const image_view *im, const double q[8], double sd, byte_buffer *turned, edge_tile *t) {
    double low[2] = {q[0], q[1]}, high[2] = {q[0], q[1]};
    for (int k = 2; k < 8; k++) low[k & 1] = fmin(low[k & 1], q[k]), high[k & 1] = fmax(high[k & 1], q[k]);
    /* Rows reach 2 settled + NAPA_EDGE_LEVEL_PX off their edge along a normal up to 45 degrees off them, and 10 more. */
    const double beside = 4, past = 18 + 8 * sd;
    t->p = NULL;
    if (!(high[0] - low[0] < EDGE_TILE_BYTES && high[1] - low[1] + 2 * past < EDGE_TILE_BYTES)) return;
    if (!(low[0] < im->w && high[0] > 0 && low[1] < im->h && high[1] > 0)) return;
    t->x0 = (int)fmax(floor(low[0] - beside), 0), t->x1 = (int)fmin(high[0] + beside + 1, im->w);
    t->y0 = (int)fmax(floor(low[1] - past), 0), t->y1 = (int)fmin(high[1] + past + 1, im->h);
    const int w = t->x1 - t->x0, h = t->y1 - t->y0;
    if (w < 8 || h < 8) return;
    t->stride = (h + 7) & ~7;
    const size_t need = (size_t)t->stride * (size_t)w;
    if (need > EDGE_TILE_BYTES) return;
    if (turned->capacity < need) {
        uint8_t *grown = (uint8_t *)realloc(turned->p, need);
        if (grown == NULL) return;
        turned->p = grown, turned->capacity = need;
    }
    t->p = turned->p;
    /* The last eight rows and columns overlap those before them. */
    for (int y = 0; y < h; y += 8)
        for (int x = 0, r = y < h - 8 ? y : h - 8; x < w; x += 8) {
            const int c = x < w - 8 ? x : w - 8;
            eight_turn(im->p + (ptrdiff_t)(t->y0 + r) * im->stride + t->x0 + c, im->stride, turned->p + c * t->stride + r,
                       t->stride);
        }
}

#define NAPA_NOISE_SHARED 1.6       /* variance of the corners over what stations or pixels that share readings tell,
                                     * from rendered tags */
#define NAPA_NOISE_LEAST_PX 0.005   /* least noise of a station taken from its residuals, px: a render's can be 0 */
#define NAPA_NOISE_ORDINARY_PX 0.2  /* typical error of a corner coordinate no fit replaced, px */

/* Standard deviation of a fitted corner coordinate, px, as the root mean square over all eight, from the Cholesky
 * factor L of the n normal equations a tag fit solved, G's first 8 entries (tag_edges.c) first, and its residuals'
 * variance. The shifts, blur, light and tone solved for alongside count as unknown. HUGE_VAL when the lens cannot
 * tell. */
static double tag_edge_noise(const edge_frame *f, const double *L, int n, double variance) {
    static const double tu[4] = {-1, 1, 1, -1}, tv[4] = {-1, -1, 1, 1};
    double sum = 0;
    const double *G = f->G, unit = G[0] * f->H[0] + G[1] * f->H[3] + G[2] * f->H[6]; /* G H = unit I */
    for (int k = 0; k < 4; k++) {
        double x, y, D[4];
        vec2 p;
        tag_edge_point(f->H, 4 + 4 * tu[k], 4 + 4 * tv[k], &x, &y);
        if (!tag_edge_pixel(f, x, y, &p, D)) return HUGE_VAL;
        for (int c = 0; c < 2; c++) {
            double g[EDGE_MAX_PARAMS] = {0}; /* the coordinate's derivatives: G + dG takes the corner from x - G^-1 dG x */
            for (int a = 0; a < 8; a++) {
                const double *col = f->H + a / 3, by = -(a % 3 == 0 ? x : a % 3 == 1 ? y : 1) / unit;
                g[a] = by * (D[2 * c] * (col[0] - x * col[6]) + D[2 * c + 1] * (col[3] - y * col[6]));
            }
            sum += tag_edge_variance(L, n, g);
        }
    }
    const double noise = sqrt(variance * sum / 8);
    return noise > 0 ? noise : HUGE_VAL;
}

/* Fitted corners from the points on the tag's edges, or 0: a fit that runs off or misfits, is far moved,
 * shifts past half its axis' edge width, lost half the stations of an outer side or of an axis' interior lines, leaves
 * stations unexplained, puts a corner where the outer sides' own stations do not, or whose interior lines alone cannot
 * locate the corners or put them elsewhere, or a lens that cannot map the tag. */
static NAPA_NOINLINE int fit_tag_lines(const edge_frame *init, const vec2 norm[4], const image_view *im,
                                       const edge_segment *seg, int nseg, const napa_detection *d, double black,
                                       double white, const double axis[2], double min_delta, byte_buffer *turned,
                                       int *whole, vec2 fitted[4], double *noise_px) {
    edge_frame f = *init;
    edge_run run[EDGE_MAX_SEGMENTS];
    edge_row rows[EDGE_MAX_STATIONS + EDGE_PRIORS];
    double z[EDGE_MAX_STATIONS], w[EDGE_MAX_STATIONS];
    double M[EDGE_LINES][14], A[EDGE_PARAMS][EDGE_PARAMS + 1], inset[2] = {0, 0};
    vec2 corner[4];
    edge_pass pass = {.gain = 1, .min_delta = min_delta, .mid = 0.5 * (black + white),
                      .clean = black + NAPA_EDGE_CLEAN * (white - black), .every = 1};
    for (int k = 0; k < 2; k++) {
        const double v = axis[k] * axis[k] / NAPA_EDGE_WIDTH_VARIANCE - NAPA_EDGE_PROBE_BLUR;
        pass.blur[k] = v > NAPA_EDGE_START_BLUR ? v : NAPA_EDGE_START_BLUR;
    }
    edge_tile tile;
    tag_edge_turn(im, d->corners, sqrt(fmax(pass.blur[0], pass.blur[1])), turned, &tile);
    if (tile.p != NULL) pass.tile = &tile;
    edge_blur blur[2];
    edge_segment some[EDGE_MAX_SEGMENTS]; /* those the passes before the last read */
    const int clipped = white >= NAPA_EDGE_CLIPPED;
    /* 2 s: the mean side, px. A lens' plane can stretch it without bound; a spacing past any image is one row. */
    const double spacing = 2 * f.s / (clipped ? NAPA_EDGE_COARSE_CLIPPED_ROWS : NAPA_EDGE_COARSE_ROWS);
    const int coarse = spacing < NAPA_MAX_SIDE ? (int)spacing : NAPA_MAX_SIDE;
    const double share = NAPA_EDGE_MOVE_WIDTHS * (axis[0] > axis[1] ? axis[0] : axis[1]);
    const double farthest = clipped || f.lens != NULL || share > NAPA_EDGE_MOVE_PX ? NAPA_EDGE_MOVE_PX : share;
    edge_grid grid;
    int has_grid = 0;
    if (clipped) {
        /* Clipped light hides how far true white lies above it, and starting far from it the steps below stall: of a
         * few gains, the one that leaves the outer edges' blur equations the least scatter. Each gain starts from
         * NAPA_EDGE_START_BLUR, not the probed blur: a clipped edge reads wider than its blur, and the winner's blur
         * equations then set the blur afresh. */
        const int outer = tag_edge_longer(seg, nseg, 9, some);
        tag_edge_grid(&f, &grid);
        has_grid = 1;
        tag_edge_gain_search(&f, &grid, im, some, outer, &pass, coarse);
    }
    int n = 0;
    const int nsome = tag_edge_longer(seg, nseg, clipped ? 1 : 2, some);
    for (int left = NAPA_EDGE_PASSES; left >= 0; left--) {
        const int nread = left ? nsome : nseg;
        pass.every = left && coarse > 1 ? coarse : 1;
        pass.shift[0] = inset[0], pass.shift[1] = inset[1];
        if (!has_grid) tag_edge_grid(&f, &grid);
        has_grid = 0;
        n = tag_edge_measure_grid(&f, &grid, im, left ? some : seg, nread, &pass, left ? blur : NULL, run, rows);
        if (n < EDGE_PARAMS) return 0;
        for (int g = 0; g < nread; g++)
            if (run[g].cluttered > NAPA_EDGE_CLUTTERED * run[g].seen) return *whole = 1, 0;
        tag_edge_weigh(rows, n, norm, f.s, z);
        const int last = !left;
        if (left && tag_edge_sharpen(&pass, blur)) left = 1;
        if (!tag_edge_solve(&f, rows, n, last, inset, corner, z, w)) return 0;
        /* Sides bowed, pieces off or corners moved well past the limits already on the coarse rows: refuse before the
         * full pass. The move is judged after every pass and, under clipped light, which seldom settles sooner, the
         * pieces from the second pass on: the first one's gain can misplace pieces that later ones explain. A tag whose
         * whole picture may be fitted next waits for the last coarse pass, so that a bowed one is known as such. */
        const int early = left == 1 || (left && !*whole);
        if (left == 1 || (early && clipped && left < NAPA_EDGE_PASSES)) {
            edge_lines ls;
            tag_edge_lines(f.G, &ls);
            tag_edge_scaled_residuals(&ls, inset, rows, n, z);
            const double sigma_r = tag_edge_scale(z, n, NAPA_EDGE_SIGMA_FLOOR, w);
            if (left == 1 && !tag_edge_straight(rows, n, z, sigma_r, NAPA_EDGE_EARLY_BOW)) return *whole = 0, 0;
            if (!tag_edge_explained(rows, n, z, sigma_r, NAPA_EDGE_EARLY_MISFIT)) return 0;
        }
        if (early && !tag_edge_near(&f, corner, d, NAPA_EDGE_EARLY_MOVE * farthest, fitted)) return 0;
    }
    if (!(fabs(inset[0]) <= NAPA_EDGE_MAX_INSET * axis[0]) || !(fabs(inset[1]) <= NAPA_EDGE_MAX_INSET * axis[1]))
        return 0;
    if (!tag_edge_near(&f, corner, d, farthest, fitted)) return 0;
    /* The final residuals and their robust scale, which the misfit and support tests and the interior lines' equations
     * (final Tukey weights, stations only) share. */
    edge_lines ls;
    tag_edge_lines(f.G, &ls);
    tag_edge_scaled_residuals(&ls, inset, rows, n, z);
    const double scatter = tag_edge_scale(z, n, NAPA_NOISE_LEAST_PX, w), own = fmax(scatter, NAPA_EDGE_BOW_FLOOR);
    const double sigma_r = own > NAPA_EDGE_SIGMA_FLOOR ? own : NAPA_EDGE_SIGMA_FLOOR;
    if (!tag_edge_covered(run, nseg, rows, n, z, sigma_r)) return 0;
    if (!tag_edge_straight(rows, n, z, own, 1)) return *whole = 0, 0;
    if (!tag_edge_explained(rows, n, z, sigma_r, 1)) return 0;
    if (!tag_edge_supported(rows, n, z, sigma_r, corner)) return 0;
    const unsigned lines = tag_edge_moments(&ls, inset, rows, n, n, sigma_r, 1, w, M);
    tag_edge_equations(M, lines & ~EDGE_OUTER_LINES, A);
    const double error = tag_edge_located(&f, &ls, A, corner, sigma_r);
    if (!(error <= NAPA_EDGE_LOCATE_PX)) return 0;
    const double agree = NAPA_EDGE_AGREE_SE * error;
    if (!(tag_edge_disagreement(&f, A, fitted) <= sqrt(NAPA_EDGE_AGREE_PX * NAPA_EDGE_AGREE_PX + agree * agree)))
        return 0;
    tag_edge_equations(M, lines, A);
    double L[EDGE_PARAMS * EDGE_PARAMS];
    *noise_px = tag_edge_cholesky(&A[0][0], EDGE_PARAMS, L)
                    ? tag_edge_noise(&f, L, EDGE_PARAMS, NAPA_NOISE_SHARED * scatter * scatter) : HUGE_VAL;
    return 1;
}
