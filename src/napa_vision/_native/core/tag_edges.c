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
 * at the larger tag coordinate. The pixel sums run four floats at a time (lanes.c), the rest is scalar doubles; fixed
 * counts and order; stack only, about 65 KB on the deepest path (a pass inside fit_tag_lines); libm: sqrt, fabs,
 * floor and ceil, all exact or correctly rounded. */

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
#define NAPA_EDGE_MIN_CELL_PX 3.0   /* smallest cell of a tag tried, px */
#define NAPA_EDGE_CLEAN 0.6         /* level, from dark to light, a pixel of the white margin reads above */
#define NAPA_EDGE_GAIN_SETTLED 0.05 /* gain step under which the gain has settled */
#define NAPA_EDGE_BLUR_SETTLED 0.2  /* blur variance step, over the variance, plus ... */
#define NAPA_EDGE_BLUR_SETTLED_PX2 0.02 /* ... px^2, under which a blur has settled */
#define NAPA_EDGE_BLUR_GROWTH 0.3   /* px^2 a blur variance may grow by in a step, beyond three times itself */
#define NAPA_EDGE_EARLY_BOW 1.2     /* bow, over its limit, that refuses a tag before the last, full pass */
#define NAPA_EDGE_EARLY_MISFIT 1.5  /* ... and a piece's median residual, over its bound */
#define NAPA_EDGE_LENS_STRAIGHT_PX 0.001 /* lens_departure below which a tag is fitted in pixels: a pixel fit moves
                                          * corners by about the departure */
#define NAPA_EDGE_STEP 0.5          /* profile step, px */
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
    EDGE_TOGETHER = 16, /* rows measured step by step together ... */
    EDGE_STRIP = 384, /* ... of at most this many pixels, less 8 */
    EDGE_PARAMS = 10,
    EDGE_PRIORS = 8 /* two outer lines through each given corner */
};

typedef struct {
    signed char line, a0, a1, sigma; /* cells [a0, a1] along line; sigma +1: dark at the larger coordinate */
} edge_segment;

typedef struct {
    double x, y, root, k, along; /* edge point, normalised frame; square root of its weight; pixels per frame unit
                                  * across its line there; tag coordinate along the line, -1..1 */
    int line, sigma;             /* sigma 0: a prior row, without the shift */
} edge_row;

typedef struct {
    double c0x, c0y, s, inv_s, G[9], H[9]; /* inv_s = 1 / s; H = adj(G) / its centre weight, tag t -> frame */
    signed char colour[10][10];     /* [v + 1][u + 1] for cells -1..8: 1 light, 0 dark */
    const lens_frame *lens;         /* frame = (plane - c0) / s; NULL: the plane is the image */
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

/* Pixel point of frame point (x, y) and J, pixels per frame unit there (row-major; NULL to skip); 0 when the lens
 * cannot map it. */
static int tag_edge_pixel(const edge_frame *f, double x, double y, vec2 *p, double J[4]) {
    const double px = f->c0x + f->s * x, py = f->c0y + f->s * y;
    double Jp[4];
    if (f->lens == NULL) {
        *p = (vec2){px, py};
        if (J != NULL) J[0] = J[3] = f->s, J[1] = J[2] = 0;
        return 1;
    }
    if (J == NULL) return lens_from_plane(f->lens, px, py, p);
    if (!lens_from_plane_d(f->lens, px, py, p, Jp)) return 0;
    for (int k = 0; k < 4; k++) J[k] = f->s * Jp[k];
    return 1;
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
static double tag_edge_median(double *a, int n) {
    const int k = n / 2;
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const double p = a[lo + (hi - lo) / 2];
        int at = lo;
        a[lo + (hi - lo) / 2] = a[hi];
        for (int i = lo; i < hi; i++) {
            const double x = a[i];
            a[i] = a[at], a[at] = x, at += x < p;
        }
        a[hi] = a[at], a[at] = p;
        if (at == lo && k > lo) {
            for (int i = lo + 1; i <= hi; i++) {
                const double x = a[i];
                a[i] = a[at + 1], a[at + 1] = x, at += !(p < x);
            }
            if (k <= at) break;
            lo = at + 1;
            continue;
        }
        if (at == k) break;
        if (k < at) hi = at - 1;
        else lo = at + 1;
    }
    const double upper = a[k];
    if (n & 1) return upper;
    double lower = a[0];
    for (int i = 1; i < k; i++)
        if (a[i] > lower) lower = a[i];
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

/* The row of a measured edge point at pixel (x, y) on a line: its frame point, the pixels per frame unit across the
 * line there and its tag coordinate along it; 0 when the lens cannot map it. */
static int tag_edge_place(const edge_frame *f, double x, double y, int line, int sigma, edge_row *out) {
    vec2 q = {x, y};
    double ray[3], J[4], l[3];
    if (f->lens != NULL && (!lens_ray(f->lens->L, q, ray) || !lens_to_plane(f->lens, ray, &q))) return 0;
    const double X = (q.x - f->c0x) * f->inv_s, Y = (q.y - f->c0y) * f->inv_s, *g = f->G + (line < 9 ? 3 : 0);
    const double w = f->G[6] * X + f->G[7] * Y + f->G[8];
    if (!(w > 0)) return 0; /* on or behind the tag's horizon */
    *out = (edge_row){X, Y, 0, f->s, (g[0] * X + g[1] * Y + g[2]) / w, line, sigma};
    if (f->lens == NULL) return 1;
    vec2 p;
    if (!tag_edge_pixel(f, X, Y, &p, J)) return 0;
    const double det = J[0] * J[3] - J[1] * J[2];
    if (!(det > 0)) return 0;
    tag_edge_line(f->G, line, l);
    const double inv = 1 / (vec_length(l[0], l[1]) * det);
    const double across = vec_length((J[3] * l[0] - J[2] * l[1]) * inv, (J[0] * l[1] - J[1] * l[0]) * inv);
    if (!(across > 0 && across < HUGE_VAL)) return 0;
    out->k = 1 / across;
    return 1;
}

/* The pixels of the tag's grid corners, [v][u]; NaN, which no chord accepts, where the lens cannot map one. */
typedef struct {
    vec2 at[9][9];
} edge_grid;

static void tag_edge_grid(const edge_frame *f, edge_grid *grid) {
    for (int v = 0; v < 9; v++)
        for (int u = 0; u < 9; u++) {
            double x, y;
            tag_edge_point(f->H, u, v, &x, &y);
            if (!tag_edge_pixel(f, x, y, &grid->at[v][u], NULL)) grid->at[v][u] = (vec2){NAN, NAN};
        }
}

/* The corner `along` cells along a line. */
static const vec2 *tag_edge_node(const edge_grid *grid, int line, int along) {
    return line < 9 ? &grid->at[along][line] : &grid->at[line - 9][along];
}

/* A segment in the image: its start p, unit tangent t toward cell a1 and unit normal n of its chord, toward the dark
 * side, its length, and the edge's departure from the chord, bow a (length - a) px at a, the lens'. Past settled px the
 * response is flat. A pixel a along t and y past the edge along n belongs to side 0 (dark, y > 0) or 1 (light) and
 * counts while keep[side][k] . (a, y, 1) >= 0 for k = 0..2: clear of the edges that cross the segment at its two ends
 * and of the next parallel one. The white margin counts as deep as the border beside it. */
typedef struct {
    vec2 p, t, n;
    double length, settled, bow, keep[2][3][3];
    double from, to; /* a pixel row that crosses the edge outside [from, to] keeps none */
} edge_chord;

static int tag_edge_chord(const edge_frame *f, const edge_grid *grid, const edge_segment *s, double sd, edge_chord *c) {
    const int at = s->line % 9;
    const vec2 q[2] = {*tag_edge_node(grid, s->line, s->a0), *tag_edge_node(grid, s->line, s->a1)};
    c->p = q[0], c->length = vec_length(q[1].x - q[0].x, q[1].y - q[0].y);
    if (!(c->length > 2)) return 0;
    const double inv_length = 1 / c->length;
    c->t = (vec2){(q[1].x - q[0].x) * inv_length, (q[1].y - q[0].y) * inv_length};
    const double settled = NAPA_EDGE_SETTLED_SD * sd + 0.5 * (fabs(c->t.x) + fabs(c->t.y)) + NAPA_EDGE_SETTLED_PX;
    const double end = settled + NAPA_EDGE_END_PX;
    if (!(c->length > 2 * end)) return 0;
    c->settled = settled, c->from = c->length, c->to = 0;
    for (int side = 0; side < 2; side++) {
        const int step = side ? -s->sigma : s->sigma, outside = at + step < 0 || at + step > 8;
        const double sign = side ? -1 : 1;
        double along[2], across[2]; /* to the nearest grid corner across the edge, from either end */
        for (int k = 0; k < 2; k++) {
            const vec2 g = *tag_edge_node(grid, s->line + (outside ? -step : step), k ? s->a1 : s->a0);
            const double dx = outside ? q[k].x - g.x : g.x - q[k].x, dy = outside ? q[k].y - g.y : g.y - q[k].y;
            if (!side && !k) {
                const double turn = dy * c->t.x - dx * c->t.y < 0 ? -1 : 1;
                c->n = (vec2){-turn * c->t.y, turn * c->t.x};
            }
            along[k] = dx * c->t.x + dy * c->t.y, across[k] = dx * c->n.x + dy * c->n.y;
            if (!(sign * across[k] > 0)) return 0;
        }
        const double inv = 1 / (across[0] * across[1]);
        const double lean0 = along[0] * across[1] * inv, lean1 = along[1] * across[0] * inv;
        const double end0 = end * sqrt(1 + lean0 * lean0), end1 = end * sqrt(1 + lean1 * lean1);
        const double run = c->length + along[1] - along[0]; /* the next parallel edge's length along the chord */
        if (!(run > 0)) return 0;
        const double tilt = sign * (across[1] - across[0]) / run;
        const double keep[3][3] = {{1, -lean0, -end0},
                                   {-1, lean1, c->length - end1},
                                   {tilt, -sign, sign * across[0] - tilt * along[0] - settled}};
        memcpy(c->keep[side], keep, sizeof keep);
        if (end0 < c->from) c->from = end0;
        if (c->length - end1 > c->to) c->to = c->length - end1;
    }
    c->bow = 0;
    if (f->lens == NULL) return 1;
    double x, y;
    vec2 middle;
    tag_edge_on_line(f->H, s->line, 0.5 * (s->a0 + s->a1), &x, &y);
    if (!tag_edge_pixel(f, x, y, &middle, NULL)) return 0;
    const double dx = middle.x - q[0].x, dy = middle.y - q[0].y, half = dx * c->t.x + dy * c->t.y;
    if (!(half > 0 && half < c->length)) return 0;
    c->bow = (dx * c->n.x + dy * c->n.y) / (half * (c->length - half));
    return 1;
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
    four_floats place, place_by, along, read, tilt, tilt_by, blur, blur_by, gain, gain_by;
    int level[2], count[2];
    int blocked, cluttered; /* rows that met the wrong colour past the response; with something in the white margin */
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

/* What the stations of a pass share: the edges' shift per tag axis (the px they lie toward their dark side), blur
 * variance per axis, the clipped light's gain, the least contrast, mid grey and the row spacing. */
typedef struct {
    double shift[2], blur[2], gain, min_delta, mid, clean;
    int every;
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

static void tag_edge_walk(const edge_chord *c, const edge_response *q, const edge_pass *pass, double shift, double dn,
                          double da, edge_walk *t) {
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
    for (int k = 0; k < m; k += 2) {
        /* A side's first pixel lies part, or 1 - part, from the crossing: rest is what that leaves of a pixel, so that
         * the side's pixels within x are the whole part of x + rest. */
        const float p0 = r->part[k], p1 = r->part[k + 1], q0 = 1 - p0, q1 = 1 - p1;
        const four_floats rest = t->back ? four_of(q0, p0, q1, p1) : four_of(p0, q0, p1, q1);
        const four_floats a = four_of(r->a[k], r->a[k], r->a[k + 1], r->a[k + 1]);
        const four_floats ends =
            four_least(four_add_mul(t->limit[0], t->slope[0], a), four_add_mul(t->limit[1], t->slope[1], a));
        const four_floats beside = four_add_mul(t->limit[2], t->slope[2], a);
        /* Not under -1, which is as good as none, nor NaN: neither converts to an integer. */
        const four_floats steps =
            four_most(four_least(four_all(t->farthest), four_least(ends, beside)), four_all(-1));
        four_ints(&r->kept[2 * k], four_add(steps, rest));
        four_ints(&r->flat[2 * k], four_add(four_all(t->settled), rest));
        four_ints(&r->in[2 * k], four_add(four_all(t->range), rest));
        four_store(&r->ends[2 * k], ends), four_store(&r->beside[2 * k], beside);
    }
}

/* Walks row k, its crossing's pixel at `middle`, outward on either side of the edge, to `farthest` at most, until a
 * pixel is not kept or, past the response, has the other side's colour: its levels there go to s, and in becomes the
 * pixels to sum. inside: every pixel it may look at is in the image. */
static NAPA_FORCE_INLINE void tag_edge_levels_into(const edge_walk *t, const uint8_t *middle, edge_reach *r, int k,
                                                   int inside, int level[2], int count[2], int *blocked,
                                                   int *cluttered) {
    const int below = r->below[k];
    for (int side = 0; side < 2; side++) {
        const int up = side == t->back; /* the side's pixels run up the row, from the one after the crossing's */
        const int room = up ? t->last - below : below + 1; /* pixels to the image's border */
        const uint8_t *p = middle + up;
        int n = r->kept[2 * k + side], from = r->flat[2 * k + side];
        if (!inside) n = n < room ? n : room, from = from < room ? from : room;
        if (side && t->outer) {
            const float part = up ? 1 - r->part[k] : r->part[k]; /* from the crossing to the first pixel */
            /* Whatever stands in the white margin darkens the pixels before it too: stop clear of it. */
            const float all = t->farthest + t->settled, near = r->beside[2 * k + 1] + t->clutter;
            const float scan = (all < near ? all : near) + (1 - part);
            int last = r->ends[2 * k + 1] >= part && scan > 0 ? (int)scan : 0;
            if (last > room) last = room;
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
}

static NAPA_FORCE_INLINE void tag_edge_levels(const edge_walk *t, const uint8_t *middle, edge_reach *r, int k,
                                              int inside, edge_sums *s) {
    tag_edge_levels_into(t, middle, r, k, inside, s->level, s->count, &s->blocked, &s->cluttered);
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
static void tag_edge_strip(const uint8_t *row, ptrdiff_t down, ptrdiff_t across, int m, int lo, int hi, int size,
                           int beside, uint8_t strip[EDGE_TOGETHER * EDGE_STRIP], const uint8_t *at[EDGE_TOGETHER]) {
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

/* The stations of segment s into out: each joins consecutive rows (or columns, the nearer across the edge), and its
 * point is the edge's predicted place moved by one matched-filter step. Levels are pooled over the neighbours
 * within NAPA_EDGE_LEVEL_ROWS. blur, when not NULL, receives the run's equations. Returns the stations measured. */
static int tag_edge_stations(const edge_frame *f, const edge_grid *grid, const image_view *im, const edge_segment *s,
                             const edge_pass *pass, edge_response *q, edge_blur *blur, edge_run *run, edge_row *out) {
    edge_sums sums[EDGE_LINE_STATIONS];
    const int axis = s->line >= 9, outer = tag_edge_outer(s->line);
    edge_chord c;
    run->line = s->line, run->seen = run->planned = run->cluttered = 0;
    if (!tag_edge_chord(f, grid, s, sqrt(pass->blur[axis]), &c)) return 0;
    const double settled = c.settled;
    const double skew = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.x) : fabs(c.n.y);
    const double pace = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.y) : fabs(c.n.x);
    const int sums_of = blur == NULL ? 0 : pass->gain > 1 ? 2 : 1;
    if (!(fabs(q->skew - skew) <= NAPA_RESPONSE_SAME && fabs(q->pace - pace) <= NAPA_RESPONSE_SAME_PACE))
        edge_response_make(q, c.n.x, c.n.y, pass->blur[axis], pass->gain, sums_of);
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
    const ptrdiff_t across = by_row ? 1 : (ptrdiff_t)im->stride, down = by_row ? (ptrdiff_t)im->stride : 1;
    edge_walk walk;
    walk.back = dn < 0, walk.last = size - 1, walk.outer = outer;
    tag_edge_walk(&c, q, pass, shift, pace, walk.back ? -da : da, &walk);
    memset(sums, 0, sizeof(edge_sums) * (size_t)count);
    /* A few rows at a time through each step in turn: one row's steps wait on each other, the next rows' do not. */
    const double inv_ra = 1 / ra, inv_dn = 1 / dn, inv_length = 1 / c.length;
    const int begin = first + (span - 1) % every / 2;
    uint8_t strip[EDGE_TOGETHER * EDGE_STRIP];
    const uint8_t *middle[EDGE_TOGETHER]; /* each row's crossing's pixel */
    for (int k0 = 0; k0 < taken; k0 += EDGE_TOGETHER) {
        edge_reach reach;
        const int m = taken - k0 < EDGE_TOGETHER ? taken - k0 : EDGE_TOGETHER, j0 = begin + k0 * every;
        int lo = size, hi = -1, seen = 0; /* seen: a bit for each row that the edge crosses in the image */
        for (int k = 0; k < m; k++) {
            const double off = j0 + k * every - r, at = off * inv_ra, y = shift + bow * at * (c.length - at);
            const double cross = p + (y - off * rn) * inv_dn;
            const int in = cross >= 0 && cross < size - 1, below = in ? (int)cross : 0;
            reach.below[k] = below, reach.part[k] = in ? (float)(cross - below) : 0;
            reach.a[k] = in ? (float)((cross - p) * da + off * ra) : 0, seen |= in << k;
            if (in) lo = below < lo ? below : lo, hi = below > hi ? below : hi;
        }
        if (!seen) continue;
        tag_edge_extents(&walk, &reach, m);
        lo -= walk.reach + 8, hi += walk.reach + 8; /* read eight at a time */
        if (hi - lo + 8 > EDGE_STRIP) return 0;
        const int inside = lo >= 0 && hi < size;
        tag_edge_strip(im->p + j0 * down, every * down, across, m, lo, hi, size, rows - j0, strip, middle);
        for (int k = 0; k < m; k++) {
            if (seen >> k & 1) {
                middle[k] += reach.below[k] - lo;
                tag_edge_levels(&walk, middle[k], &reach, k, inside, &sums[(k0 + k) / join]);
            } else middle[k] += 8, reach.in[2 * k] = reach.in[2 * k + 1] = 0;
        }
        if (sums_of == 0)
            for (int k = 0; k < m; k++) tag_edge_add(&walk, middle[k], &reach, k, 0, &sums[(k0 + k) / join]);
        else if (sums_of == 1)
            for (int k = 0; k < m; k++) tag_edge_add(&walk, middle[k], &reach, k, 1, &sums[(k0 + k) / join]);
        else
            for (int k = 0; k < m; k++) tag_edge_add(&walk, middle[k], &reach, k, 2, &sums[(k0 + k) / join]);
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
        edge_row *o = &out[n];
        if (!tag_edge_place(f, c.p.x + a * c.t.x + y * c.n.x, c.p.y + a * c.t.y + y * c.n.y, s->line, s->sigma, o))
            continue;
        o->root = delta * delta * slope, n++;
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
    for (int i = 0; i < n; i++) {
        double u[4];
        z[i] = tag_edge_terms(ls, inset, &rows[i], u) * rows[i].root;
    }
}

/* Normal equations of rows [0, nall), the stations [0, n) robustly weighted at scale sigma (w receives their final
 * weights) and the prior rows after them at root^2 alone; without the outer lines' rows unless outer. Each line's rows
 * share their derivative pattern, so they are summed as moments of u first: 14 products a row instead of 27. Upper
 * triangle mirrored. */
static void tag_edge_normal(const edge_lines *ls, const double inset[2], const edge_row *rows, int n, int nall,
                            double sigma, int tukey, int outer, double *w, double A[EDGE_PARAMS][EDGE_PARAMS + 1]) {
    static const int tri[4] = {0, 4, 7, 9}; /* upper-triangle row starts of a 4x4 */
    double M[EDGE_LINES][14] = {{0}};     /* sum w u u^T (upper), then sum w u r */
    const edge_cuts cuts = tag_edge_cuts(sigma);
    for (int i = 0, next; i < nall; i = next) {
        /* One line's rows, or a prior row, at a time: the sums stay in registers. */
        const int line = rows[i].line;
        double *m = M[line], s00 = 0, s01 = 0, s02 = 0, s03 = 0, s11 = 0, s12 = 0, s13 = 0, s22 = 0, s23 = 0, s33 = 0;
        double r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        for (next = i; next < nall && rows[next].line == line; next++) {
            if (!outer && tag_edge_outer(line)) continue;
            double u[4];
            const double r = tag_edge_terms(ls, inset, &rows[next], u), omega = rows[next].root * rows[next].root;
            const double wi = next < n ? omega * tag_edge_robust(fabs(r) * rows[next].root, &cuts, tukey) : omega;
            const double w0 = wi * u[0], w1 = wi * u[1], w2 = wi * u[2], w3 = wi * u[3];
            if (next < n) w[next] = wi;
            s00 += w0 * u[0], s01 += w0 * u[1], s02 += w0 * u[2], s03 += w0 * u[3], r0 += w0 * r;
            s11 += w1 * u[1], s12 += w1 * u[2], s13 += w1 * u[3], r1 += w1 * r;
            s22 += w2 * u[2], s23 += w2 * u[3], r2 += w2 * r, s33 += w3 * u[3], r3 += w3 * r;
        }
        const double sum[14] = {s00, s01, s02, s03, s11, s12, s13, s22, s23, s33, r0, r1, r2, r3};
        for (int k = 0; k < 14; k++) m[k] += sum[k];
    }
    memset(A, 0, sizeof(double) * EDGE_PARAMS * (EDGE_PARAMS + 1));
    for (int line = 0; line < EDGE_LINES; line++) {
        double coeff[6];
        int at[6];
        const double *m = M[line];
        tag_edge_pattern(line, coeff, at);
        for (int a = 0; a < 6; a++) {
            for (int b = a; b < 6; b++) {
                const int p = edge_pick[a] < edge_pick[b] ? edge_pick[a] : edge_pick[b];
                const int q = edge_pick[a] < edge_pick[b] ? edge_pick[b] : edge_pick[a];
                A[at[a]][at[b]] += coeff[a] * coeff[b] * m[tri[p] + q - p];
            }
            A[at[a]][EDGE_PARAMS] -= coeff[a] * m[10 + edge_pick[a]];
        }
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
    double A[EDGE_PARAMS][EDGE_PARAMS + 1], step[EDGE_PARAMS];
    edge_lines ls;
    for (int step_no = 0; step_no < 1 + last; step_no++) {
        const int tukey = last && step_no;
        tag_edge_lines(f->G, &ls);
        tag_edge_scaled_residuals(&ls, inset, rows, n, z);
        const double sigma_r = tag_edge_scale(z, n, NAPA_EDGE_SIGMA_FLOOR, w);
        tag_edge_normal(&ls, inset, rows, n, n + EDGE_PRIORS, sigma_r, tukey, 1, w, A);
        if (!tag_edge_step(A, step)) return 0;
        for (int p = 0; p < 8; p++) f->G[p] += step[p];
        inset[0] += step[8], inset[1] += step[9];
        if (!tag_edge_inverse(f->G, f->H) || !tag_edge_corners(f->G, f->H, corner)) return 0;
    }
    return 1;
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
    double L[EDGE_PARAMS][EDGE_PARAMS];
    for (int p = 0; p < EDGE_PARAMS; p++)
        for (int q = 0; q <= p; q++) {
            double v = A[p][q];
            for (int k = 0; k < q; k++) v -= L[p][k] * L[q][k];
            if (q < p) L[p][q] = v * L[q][q];
            else if (v > 0) L[p][p] = 1 / sqrt(v); /* the diagonal holds its inverse */
            else return HUGE_VAL;
        }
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
        for (int c = 0; c < 2; c++)
            for (int p = 0; p < EDGE_PARAMS; p++) {
                for (int q = 0; q < p; q++) g[c][p] -= L[p][q] * g[c][q];
                g[c][p] *= L[p][p], var += g[c][p] * g[c][p];
            }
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

/* Station sums for one trial of the clipped-light gain search (place and tilt only; levels are shared). */
typedef struct {
    float place[3], tilt[3];
    float place_by2, along2, tilt_by2, read0, read1;
} edge_gain_sums;

/* Evaluates ntrials gains sharing the same blur variance on one outer segment, accumulating each trial's scatter and
 * weight into scatter_acc[t] and weight_acc[t]. Bit-identical to calling tag_edge_stations once per trial. */
static NAPA_NOINLINE void tag_edge_gain_segment(const edge_frame *f, const edge_grid *grid, const image_view *im,
                                                const edge_segment *s, const edge_pass *pass, double blur_v,
                                                const double *gains, int ntrials, edge_response_base *base,
                                                edge_gain_resp *gr, double *scatter_acc, double *weight_acc) {
    edge_chord c;
    if (!tag_edge_chord(f, grid, s, sqrt(blur_v), &c)) return;
    const double settled = c.settled;
    const double skew = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.x) : fabs(c.n.y);
    const double pace = fabs(c.n.x) < fabs(c.n.y) ? fabs(c.n.y) : fabs(c.n.x);
    if (!(fabs(base->skew - skew) <= NAPA_RESPONSE_SAME && fabs(base->pace - pace) <= NAPA_RESPONSE_SAME_PACE)) {
        edge_response_base_make(base, c.n.x, c.n.y, blur_v);
        for (int t = 0; t < ntrials; t++) edge_gain_resp_make(&gr[t], base, gains[t]);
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
    const ptrdiff_t across = by_row ? 1 : (ptrdiff_t)im->stride, down = by_row ? (ptrdiff_t)im->stride : 1;
    edge_walk walk;
    walk.back = dn < 0, walk.last = size - 1, walk.outer = 1;
    tag_edge_walk_at(&c, NULL, base->pace, base->range, pass, 0, pace, walk.back ? -da : da, &walk);
    edge_level_sums lsums[NAPA_EDGE_OUTER_CAP];
    edge_gain_sums gsums[5][NAPA_EDGE_OUTER_CAP];
    memset(lsums, 0, (size_t)count * sizeof lsums[0]);
    for (int t = 0; t < ntrials; t++) memset(gsums[t], 0, (size_t)count * sizeof gsums[t][0]);
    const double inv_ra = 1 / ra, inv_dn = 1 / dn, inv_length = 1 / c.length;
    const int begin = first + (span - 1) % every / 2;
    const int back = walk.back, next = back ? -1 : 1;
    uint8_t strip[EDGE_TOGETHER * EDGE_STRIP];
    const uint8_t *middle[EDGE_TOGETHER];
    for (int k0 = 0; k0 < taken; k0 += EDGE_TOGETHER) {
        edge_reach reach;
        const int m = taken - k0 < EDGE_TOGETHER ? taken - k0 : EDGE_TOGETHER, j0 = begin + k0 * every;
        int lo = size, hi = -1, seen = 0;
        for (int k = 0; k < m; k++) {
            const double off = j0 + k * every - r, at = off * inv_ra, y = bow * at * (c.length - at);
            const double cross = p + (y - off * rn) * inv_dn;
            const int in = cross >= 0 && cross < size - 1, below = in ? (int)cross : 0;
            reach.below[k] = below, reach.part[k] = in ? (float)(cross - below) : 0;
            reach.a[k] = in ? (float)((cross - p) * da + off * ra) : 0, seen |= in << k;
            if (in) lo = below < lo ? below : lo, hi = below > hi ? below : hi;
        }
        if (!seen) continue;
        tag_edge_extents(&walk, &reach, m);
        lo -= walk.reach + 8, hi += walk.reach + 8;
        if (hi - lo + 8 > EDGE_STRIP) return;
        const int inside = lo >= 0 && hi < size;
        tag_edge_strip(im->p + j0 * down, every * down, across, m, lo, hi, size, rows - j0, strip, middle);
        int st = k0 / join, rem = k0 % join;
        for (int k = 0; k < m; k++) {
            if (seen >> k & 1) {
                middle[k] += reach.below[k] - lo;
                tag_edge_levels_into(&walk, middle[k], &reach, k, inside, lsums[st].level, lsums[st].count,
                                     &lsums[st].blocked, &lsums[st].cluttered);
                const int dark = reach.in[2 * k], light = reach.in[2 * k + 1], nr = dark + light;
                if (nr > 0) {
                    const float part = back ? 1 - reach.part[k] : reach.part[k], fine = part * NAPA_RESPONSE_STEPS;
                    const int phase = (int)fine < NAPA_RESPONSE_STEPS ? (int)fine : NAPA_RESPONSE_STEPS - 1;
                    const float by = (fine - (float)phase - 0.5f) * walk.by_step, ak = reach.a[k];
                    const int ph = (NAPA_RESPONSE_STEPS - 1) - phase;
                    const int slot0 = (RESPONSE_CENTRE / NAPA_RESPONSE_STEPS) - light;
                    const uint8_t *p0 = middle[k] + back - (light - 1) * next;
                    float pxf[RESPONSE_SLOTS];
                    if (next == 1) {
                        for (int i = 0; i < nr; i++) pxf[i] = (float)p0[i];
                    } else {
                        for (int i = 0; i < nr; i++) pxf[i] = (float)p0[-i];
                    }
                    for (int t = 0; t < ntrials; t++) {
                        edge_gain_resp *gt = &gr[t];
                        const float *w0 = gt->w0[ph] + slot0, *w1 = gt->w1[ph] + slot0;
                        float rd0 = 0, rd1 = 0;
                        for (int i = 0; i < nr; i++) rd0 += w0[i] * pxf[i], rd1 += w1[i] * pxf[i];
                        if (gt->c_light[ph] != light || gt->c_dark[ph] != dark) {
                            const float *lp = gt->lit[ph] + slot0;
                            four_floats pl = four_zero(), ti = pl;
                            for (int i = 0; i < nr; i++) {
                                const four_floats row = four_of(1, lp[i], w1[i], 0);
                                pl = four_add(pl, four_scaled(row, w0[i]));
                                ti = four_add(ti, four_scaled(row, w1[i]));
                            }
                            gt->c_place[ph] = pl, gt->c_tilt[ph] = ti;
                            gt->c_light[ph] = (int16_t)light, gt->c_dark[ph] = (int16_t)dark;
                        }
                        edge_gain_sums *gs = &gsums[t][st];
                        float plv[4], tiv[4];
                        four_store(plv, gt->c_place[ph]), four_store(tiv, gt->c_tilt[ph]);
                        gs->read0 += rd0, gs->read1 += rd1;
                        gs->place[0] += plv[0], gs->place[1] += plv[1], gs->place[2] += plv[2];
                        gs->place_by2 += plv[2] * by;
                        gs->along2 += plv[2] * ak;
                        gs->tilt[0] += tiv[0], gs->tilt[1] += tiv[1], gs->tilt[2] += tiv[2];
                        gs->tilt_by2 += tiv[2] * by;
                    }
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
    for (int t = 0; t < ntrials; t++) {
        const double least = (gr[t].clipped ? NAPA_EDGE_BLIND_CLIPPED : NAPA_EDGE_BLIND) * gr[t].info * scale_least;
        double e0 = 0, e1 = 0, e2 = 0, e10 = 0, e11 = 0, scatter = 0;
        int nt = 0;
        for (int k = 0; k < count; k++) {
            if (!valid_k[k]) continue;
            const edge_gain_sums *gs = &gsums[t][k];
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
            const double px = c.p.x + a * c.t.x + y * c.n.x, py = c.p.y + a * c.t.y + y * c.n.y;
            if (f->lens == NULL) {
                const double X = (px - f->c0x) * f->inv_s, Y = (py - f->c0y) * f->inv_s;
                if (f->G[6] * X + f->G[7] * Y + f->G[8] > 0) nt++;
            } else {
                edge_row dummy;
                if (tag_edge_place(f, px, py, s->line, s->sigma, &dummy)) nt++;
            }
        }
        const double det = e0 * e2 - e1 * e1;
        if (nt >= EDGE_MIN_PIECE && det > 1e-6 * e0 * e0) {
            const double left = (e10 * (e2 * e10 - e1 * e11) + e11 * (e0 * e11 - e1 * e10)) / det;
            scatter_acc[t] += scatter - left, weight_acc[t] += e0;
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
    edge_gain_resp gr[5];
    double s_acc[5][2] = {{0}}, w_acc[5][2] = {{0}};
    for (int g = 0; g < outer; g++) {
        const int axis = outer_seg[g].line >= 9;
        if (g == 0 || axis != (outer_seg[g - 1].line >= 9)) {
            base_start.skew = base_start.pace = -1;
            base_k0.skew = base_k0.pace = -1;
        }
        if (pass->blur[axis] == NAPA_EDGE_START_BLUR) {
            double sa[5] = {0}, wa[5] = {0};
            tag_edge_gain_segment(f, grid, im, &outer_seg[g], &trial, NAPA_EDGE_START_BLUR, gains, 5, &base_start, gr,
                                  sa, wa);
            for (int t = 0; t < 5; t++) s_acc[t][axis] += sa[t], w_acc[t][axis] += wa[t];
        } else {
            double sa0 = 0, wa0 = 0, sa[4] = {0}, wa[4] = {0};
            tag_edge_gain_segment(f, grid, im, &outer_seg[g], &trial, pass->blur[axis], gains, 1, &base_k0, &gr[0],
                                  &sa0, &wa0);
            s_acc[0][axis] += sa0, w_acc[0][axis] += wa0;
            tag_edge_gain_segment(f, grid, im, &outer_seg[g], &trial, NAPA_EDGE_START_BLUR, gains + 1, 4, &base_start,
                                  gr + 1, sa, wa);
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
    edge_response response; /* one table at a time: segments come axis by axis, and each axis has its own blur */
    int n = 0;
    if (blur != NULL) memset(blur, 0, 2 * sizeof *blur);
    for (int g = 0; g < nseg; g++) {
        const int axis = seg[g].line >= 9;
        if (g == 0 || axis != (seg[g - 1].line >= 9)) response.skew = response.pace = -1;
        n += tag_edge_stations(f, grid, im, &seg[g], pass, &response, blur ? &blur[axis] : NULL, &run[g], &rows[n]);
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

/* Fitted corners from the points on the tag's edges, or 0: a fit that runs off or misfits, is far moved,
 * shifts past half its axis' edge width, lost half the stations of an outer side or of an axis' interior lines, leaves
 * stations unexplained, puts a corner where the outer sides' own stations do not, or whose interior lines alone cannot
 * locate the corners or put them elsewhere, or a lens that cannot map the tag. */
static NAPA_NOINLINE int fit_tag_lines(const edge_frame *init, const vec2 norm[4], const image_view *im,
                                       const edge_segment *seg, int nseg, const napa_detection *d, double black,
                                       double white, const double axis[2], double min_delta, int *whole,
                                       vec2 fitted[4]) {
    edge_frame f = *init;
    edge_run run[EDGE_MAX_SEGMENTS];
    edge_row rows[EDGE_MAX_STATIONS + EDGE_PRIORS];
    double z[EDGE_MAX_STATIONS], w[EDGE_MAX_STATIONS];
    double A[EDGE_PARAMS][EDGE_PARAMS + 1], inset[2] = {0, 0};
    vec2 corner[4];
    edge_pass pass = {.gain = 1, .min_delta = min_delta, .mid = 0.5 * (black + white),
                      .clean = black + NAPA_EDGE_CLEAN * (white - black), .every = 1};
    for (int k = 0; k < 2; k++) {
        const double v = axis[k] * axis[k] / NAPA_EDGE_WIDTH_VARIANCE - NAPA_EDGE_PROBE_BLUR;
        pass.blur[k] = v > NAPA_EDGE_START_BLUR ? v : NAPA_EDGE_START_BLUR;
    }
    edge_blur blur[2];
    edge_segment some[EDGE_MAX_SEGMENTS]; /* those the passes before the last read */
    const int clipped = white >= NAPA_EDGE_CLIPPED;
    /* 2 s: the mean side, px. A lens' plane can stretch it without bound; a spacing past any image is one row. */
    const double spacing = 2 * f.s / (clipped ? NAPA_EDGE_COARSE_CLIPPED_ROWS : NAPA_EDGE_COARSE_ROWS);
    const int coarse = spacing < NAPA_MAX_SIDE ? (int)spacing : NAPA_MAX_SIDE;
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
        if (left == 1) {
            /* Sides bowed, or pieces off, well past the limits already on the coarse rows: refuse before the full pass.
             * Not sooner: under clipped light the early passes' gain can misplace pieces that later ones explain. */
            edge_lines ls;
            tag_edge_lines(f.G, &ls);
            tag_edge_scaled_residuals(&ls, inset, rows, n, z);
            const double sigma_r = tag_edge_scale(z, n, NAPA_EDGE_SIGMA_FLOOR, w);
            if (!tag_edge_straight(rows, n, z, sigma_r, NAPA_EDGE_EARLY_BOW)) return *whole = 0, 0;
            if (!tag_edge_explained(rows, n, z, sigma_r, NAPA_EDGE_EARLY_MISFIT)) return 0;
        }
    }
    if (!(fabs(inset[0]) <= NAPA_EDGE_MAX_INSET * axis[0]) || !(fabs(inset[1]) <= NAPA_EDGE_MAX_INSET * axis[1]))
        return 0;
    const double share = NAPA_EDGE_MOVE_WIDTHS * (axis[0] > axis[1] ? axis[0] : axis[1]);
    const double farthest = clipped || f.lens != NULL || share > NAPA_EDGE_MOVE_PX ? NAPA_EDGE_MOVE_PX : share;
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &fitted[k], NULL)) return 0;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= farthest)) return 0;
    }
    /* The final residuals and their robust scale, which the misfit and support tests and the interior lines' equations
     * (final Tukey weights, stations only) share. */
    edge_lines ls;
    tag_edge_lines(f.G, &ls);
    tag_edge_scaled_residuals(&ls, inset, rows, n, z);
    const double own = tag_edge_scale(z, n, NAPA_EDGE_BOW_FLOOR, w);
    const double sigma_r = own > NAPA_EDGE_SIGMA_FLOOR ? own : NAPA_EDGE_SIGMA_FLOOR;
    if (!tag_edge_covered(run, nseg, rows, n, z, sigma_r)) return 0;
    if (!tag_edge_straight(rows, n, z, own, 1)) return *whole = 0, 0;
    if (!tag_edge_explained(rows, n, z, sigma_r, 1)) return 0;
    if (!tag_edge_supported(rows, n, z, sigma_r, corner)) return 0;
    tag_edge_normal(&ls, inset, rows, n, n, sigma_r, 1, 0, w, A);
    const double error = tag_edge_located(&f, &ls, A, corner, sigma_r);
    if (!(error <= NAPA_EDGE_LOCATE_PX)) return 0;
    const double agree = NAPA_EDGE_AGREE_SE * error;
    return tag_edge_disagreement(&f, A, fitted) <= sqrt(NAPA_EDGE_AGREE_PX * NAPA_EDGE_AGREE_PX + agree * agree);
}
