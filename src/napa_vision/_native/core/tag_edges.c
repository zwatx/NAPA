/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* NAPA_OPTION_FIT_TAG_EDGES: one homography fitted to points on every outer and interior edge of a decoded tag36h11
 * tag, plus one shift of the edges of each tag axis toward their dark side: clipping and a camera's tone curve move a
 * blurred edge's apparent position by a fraction of its blur, and a tag's edges face only two directions, so one shift
 * per axis holds any blur, directional ones included, without modelling its width. With a camera lens that bends the
 * tag the homography lives in the lens' undistorted plane (lens_frame_build about the given corners) and profiles are
 * still measured in pixels, across each edge's image, then mapped back to the plane to first order. Unknowns:
 * G = H^-1 (g22 = 1) in a frame normalised by the plane corners' centre c0 and half mean side s, tag t = (u - 4) / 4
 * for cells u, v in 0..8, and the shifts b_u (lines u = c) and b_v (lines v = c), px. Residual of an edge point p on
 * tag line L: k * (l.p) / |(l0, l1)| - sigma * b with l = G^T L, k the pixels per frame unit across the line at p (s
 * without a lens) and sigma +1 when the dark cell lies at the larger tag coordinate. Scalar only, fixed counts and
 * order; stack only, about 65 KB at the station caps, which is less than the refinement before it takes; libm: sqrt,
 * fabs, floor and ceil, all exact or correctly rounded. */

#define NAPA_EDGE_MIN_CELL_PX 3.0
#define NAPA_EDGE_LENS_STRAIGHT_PX 0.001 /* lens_departure below which a tag is fitted in pixels: a pixel fit moves
                                          * corners by about the departure */
#define NAPA_EDGE_STEP 0.5          /* profile step, px */
#define NAPA_EDGE_TWIN_WIDTH_PX 2.5 /* stations on edges narrower than this (blur sd 1 px) average two profiles along
                                     * them (tag_edge_twin): wider ones have little phase error */
#define NAPA_EDGE_TWIN_SKEW 0.25    /* ... and more than 15 degrees off a pixel axis (|nx ny| = sin(2 angle) / 2):
                                     * the twins lie 0.25 / sin(angle) px either side, 0.97 at 15 degrees, inside a
                                     * segment's end margin (at least NAPA_EDGE_END_PX plus half the width); nearer an
                                     * axis they would reach its junctions */
#define NAPA_EDGE_PROBE_CELLS 0.9   /* width probe half-length, up to NAPA_EDGE_PROBE_PX */
#define NAPA_EDGE_PROBE_PX 16.0     /* holds edges blurred over 20 px; longer probes only cost */
#define NAPA_EDGE_MIN_PROBES 6      /* of the 16 width probes across each axis: fewer do not say how wide it is */
#define NAPA_EDGE_PROBE_WIDTHS 3    /* cap on a probe's width, in half-lengths: a near-flat profile gives a huge one */
#define NAPA_EDGE_WIDTH_FLOOR 0.01  /* px^2: floor of the squared widths' robust scale. Where one axis' probes agree
                                     * exactly, a smaller one weighs the other axis' below the ridge: width 0 */
#define NAPA_EDGE_MIN_WIDTH 0.5     /* floor of the predicted edge width, px */
#define NAPA_EDGE_SPACING_PX 1.0    /* station spacing along an edge: one per pixel of it */
#define NAPA_EDGE_OUTER_CAP 64      /* stations per outer side: corner precision goes as their root count; fewer
                                     * lean the fit toward the interior lines, which the agreement gate checks it by */
#define NAPA_EDGE_INNER_CAP 3       /* stations per cell of an interior segment; 4 cost a Pi 5 about 15 us more per
                                     * 1080p tag, past its 200 us budget */
#define NAPA_EDGE_END_CELLS 0.25    /* segment end margin: junction blur and corner rounding */
#define NAPA_EDGE_END_PX 1.0
#define NAPA_EDGE_INTERIOR_WIDTH 0.5 /* cells: wider interior edges reach their neighbours */
#define NAPA_EDGE_MIN_HALF_PX 3.0   /* profile half-length floor: a sharp edge's levels need samples past its reach */
#define NAPA_EDGE_MIN_DELTA 10.0    /* grey levels between a profile's light and dark levels, at least */
#define NAPA_EDGE_MAX_OFFSET_PX 1.0 /* farthest edge point from its station, beyond half the edge width */
#define NAPA_EDGE_WEIGHT_CAP 3.0    /* largest station weight, in median weights: a few steep profiles do not lead */
#define NAPA_EDGE_PRIOR_ROOT 0.5    /* prior rows' weight 0.25 */
#define NAPA_EDGE_SIGMA_FLOOR 0.03  /* px: robust scales under it are rendering noise, not the edge's */
#define NAPA_EDGE_HUBER 1.5         /* Huber and Tukey (95% efficient) cut-offs, in robust scales */
#define NAPA_EDGE_TUKEY 4.685
#define NAPA_EDGE_MOVE_PX 0.5       /* largest corner move kept */
#define NAPA_EDGE_LOCATE_PX 0.5     /* largest standard error of a corner the interior lines alone put there */
#define NAPA_EDGE_MAX_INSET 0.5     /* largest shift, in edge widths across that axis */
#define NAPA_EDGE_OUTER_MISFIT_PX 0.04 /* median residual of a quarter of an outer side, px */
#define NAPA_EDGE_INNER_MISFIT_PX 0.10 /* ... of an interior line's stations of one polarity */
#define NAPA_EDGE_MISFIT_SE 3.0        /* ... beyond this many standard errors of that median */
#define NAPA_EDGE_SUPPORT_SE 4.0    /* largest corner offset from an outer side's own line, in its standard errors */
#define NAPA_EDGE_AGREE_PX 0.14     /* largest corner distance from where the interior lines alone put it */
#define NAPA_EDGE_PRE_EVERY 8       /* screening fit: one planned station in this many */
#define NAPA_EDGE_PRE_MOVE_PX 1.0   /* twice the move cap: the full fit does not come back from it */

enum {
    EDGE_LINES = 18, /* u = 0..8, then v = 0..8 */
    EDGE_MAX_SEGMENTS = 144,
    EDGE_MAX_SAMPLES = 256, /* a multiple of 4: profile_fixed stores four at a time */
    EDGE_MAX_STATIONS = 4 * NAPA_EDGE_OUTER_CAP + 2 * 7 * 8 * NAPA_EDGE_INNER_CAP,
    EDGE_PROBES = 32,
    EDGE_MIN_PIECE = 4, /* stations of a piece judged by tag_edge_explained */
    EDGE_PRE_PIECE = 2, /* ... in the screening fit, which keeps one station in NAPA_EDGE_PRE_EVERY */
    EDGE_PARAMS = 10,
    EDGE_PRIORS = 8, /* two outer lines through each given corner */
    EDGE_PRE_ROWS = (EDGE_MAX_STATIONS + NAPA_EDGE_PRE_EVERY - 1) / NAPA_EDGE_PRE_EVERY,
    EDGE_PRE_MIN = 2 * EDGE_PARAMS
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
static int tag_edge_one_crossing(const int64_t *v, int K, double mid) {
    const int64_t level = (int64_t)ceil(mid); /* v >= mid */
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

/* Blur covariance (a, b, c) with width^2 = a nx^2 + 2 b nx ny + c ny^2, from 8 profiles per outer side, one cell
 * deep, width = tag contrast / steepest slope; 3 Huber-reweighted least-squares passes. Profiles that cross the
 * tag's mid level more than once (a narrow quiet zone, an occluder) are left out. Where opposite sides blur unlike, the
 * form can go negative in between the two side directions; it is only asked for directions near those. */
static int tag_edge_width_model(const edge_frame *f, const image_view *im, double black, double white, double cov[3]) {
    static const int outer[4] = {0, 8, 9, 17};
    double row[EDGE_PROBES][3], w2[EDGE_PROBES], wt[EDGE_PROBES], res[EDGE_PROBES], scratch[EDGE_PROBES];
    uint32_t prof[EDGE_MAX_SAMPLES];
    int64_t v[EDGE_MAX_SAMPLES];
    const double delta = white - black, mid = 0.5 * (white + black);
    int m = 0, across[2] = {0, 0};
    for (int i = 0; i < 4; i++) {
        const int line = outer[i], c = line % 9;
        const double sigma = c == 0 ? 1 : -1;
        double l[3], li[3];
        tag_edge_line(f->G, line, l);
        tag_edge_line(f->G, line + (c == 0 ? 1 : -1), li);
        const double N = vec_length(l[0], l[1]), Ni = vec_length(li[0], li[1]);
        for (int j = 0; j < 8; j++) {
            double x, y;
            edge_ray r;
            tag_edge_on_line(f->H, line, 0.5 + j, &x, &y);
            if (!tag_edge_ray(f, x, y, sigma * l[0] / N, sigma * l[1] / N, &r)) continue;
            double half = NAPA_EDGE_PROBE_CELLS * r.k * fabs(li[0] * x + li[1] * y + li[2]) / Ni;
            if (half > NAPA_EDGE_PROBE_PX) half = NAPA_EDGE_PROBE_PX;
            const int nh = (int)floor(half / NAPA_EDGE_STEP), K = 2 * nh + 1;
            const double back = nh * NAPA_EDGE_STEP;
            if (!tag_edge_samples(im, r.p.x - back * r.nx, r.p.y - back * r.ny, r.nx, r.ny, K, prof)) continue;
            for (int k = 0; k < K; k++) v[k] = prof[k];
            if (tag_edge_one_crossing(v, K, mid * 16777216.0) < 0) continue;
            int64_t g = 0;
            for (int k = 1; k + 1 < K; k++)
                if (v[k - 1] - v[k + 1] > g) g = v[k - 1] - v[k + 1];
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

/* Where a profile of width w has settled to its levels, px from the edge. */
static double tag_edge_reach(double w) { return 0.5 * w + 0.5; }

/* Room, px, along the frame ray T0 + lambda T1 (T0 = G (x, y, 1), T1 = G (ex, ey, 0) for a frame step (ex, ey) per
 * pixel), starting in cell (cu, cv), before the template stops being `colour`; cells outside -1..8 are unknown, so
 * they stop it too. Exact for the frame ray: it stays straight in tag space and each coordinate is monotone along it,
 * so it visits the grid crossings in order. Only the far side of each current cell is tested, so the station's own
 * edge never counts, and a boundary through the start (a station on a grid line of the other axis) is crossed at once
 * in the ray's direction. */
static double tag_edge_clearance(const edge_frame *f, const double T0[3], const double T1[3], int cu, int cv,
                                 int colour, double cap) {
    if (cu < -1 || cu > 8 || cv < -1 || cv > 8 || f->colour[cv + 1][cu + 1] != colour) return 0;
    const double du = T1[0] * T0[2] - T0[0] * T1[2], dv = T1[1] * T0[2] - T0[1] * T1[2];
    const int su = (du > 0) - (du < 0), sv = (dv > 0) - (dv < 0);
    for (;;) {
        double at[2] = {HUGE_VAL, HUGE_VAL};
        const int step[2] = {su, sv}, cell[2] = {cu, cv};
        for (int a = 0; a < 2; a++) {
            const double tau = (cell[a] + (step[a] > 0) - 4) * 0.25, den = T1[a] - tau * T1[2];
            if (!(step[a] * den > 0)) continue; /* the ray meets its horizon first */
            const double lambda = -(T0[a] - tau * T0[2]) / den;
            at[a] = lambda > 0 ? lambda : 0; /* negative when the boundary passes through the start to rounding */
        }
        const double next = at[0] < at[1] ? at[0] : at[1];
        if (!(next < cap)) return cap;
        if (at[0] < at[1]) cu += su;
        else cv += sv;
        if (cu < -1 || cu > 8 || cv < -1 || cv > 8 || f->colour[cv + 1][cu + 1] != colour) return next;
    }
}

/* Cycles per px, along an edge of unit normal (nx, ny), of its pixel phase: where the pixel centres lie across it. An
 * edge point errs with that phase, by 0.03 px sd on a sharp edge and 0.1 px on one whose light side clips. Points half
 * a cycle apart err oppositely; points near whole cycles apart err alike, which shifts or tilts their line. */
static double tag_edge_phase(double nx, double ny) { return fabs(nx) < fabs(ny) ? fabs(nx) : fabs(ny); }

/* How far, px, either side of its station along an edge of width w the two profiles averaged there lie, half a phase
 * cycle apart; 0 for one profile. */
static double tag_edge_twin(double w, double nx, double ny) {
    const int twin = w < NAPA_EDGE_TWIN_WIDTH_PX && fabs(nx * ny) >= NAPA_EDGE_TWIN_SKEW;
    return twin ? 0.25 / tag_edge_phase(nx, ny) : 0;
}

/* How far, px, along the edge either side of its station a profile needs the edge's two cells clear: its reach, or
 * where its twins lie when that is farther. */
static double tag_edge_aside(double w, double nx, double ny) {
    const double reach = tag_edge_reach(w), twin = tag_edge_twin(w, nx, ny);
    return reach > twin ? reach : twin;
}

/* One edge point on the profile through image point (px, py) along (dx, dy), light to dark, with jl and jd samples on
 * the light and dark sides: an area (first-moment) estimate over the samples spanning half the measured width plus
 * 0.5 px either side of the crossing, between levels from up to 4 samples at and beyond each end of that window. The
 * profile must cross its mid level exactly once: a second edge in reach (a narrow quiet zone, an occluder) would bias
 * both levels. The profile is the mean of the station's twins (tag_edge_twin), if any. offset receives the point's
 * distance along (dx, dy), weight the inverse of its variance under unit sample noise. */
static int tag_edge_measure(const image_view *im, double px, double py, double dx, double dy, int jl, int jd,
                            double wpred, double min_delta, double *offset, double *weight) {
    const int K = jl + jd + 1;
    const double step = NAPA_EDGE_STEP, t_first = -jl * step, plateau = tag_edge_reach(wpred), unit = 1.0 / 33554432.0;
    const double twin = tag_edge_twin(wpred, dx, dy), ax = -twin * dy, ay = twin * dx;
    int nl = 0, nd = 0;
    while (nl < K && t_first + nl * step <= -plateau) nl++;
    while (nd < K && t_first + (K - 1 - nd) * step >= plateau) nd++;
    if (nl < 2 || nd < 2) return 0;
    /* Samples in units of 2^-25 grey levels, below 2^33: twice the profile, or its twins' sum. Every sum below is
     * then an exact integer, under 2^49 with the positions' weights, which the doubles of the formulas hold exactly. */
    int64_t v[EDGE_MAX_SAMPLES];
    uint32_t p[EDGE_MAX_SAMPLES], p2[EDGE_MAX_SAMPLES];
    if (K > EDGE_MAX_SAMPLES || !tag_edge_samples(im, px + t_first * dx + ax, py + t_first * dy + ay, dx, dy, K, p))
        return 0;
    if (twin > 0) {
        if (!tag_edge_samples(im, px + t_first * dx - ax, py + t_first * dy - ay, dx, dy, K, p2)) return 0;
        for (int j = 0; j < K; j++) v[j] = (int64_t)p[j] + p2[j];
    } else {
        for (int j = 0; j < K; j++) v[j] = 2 * (int64_t)p[j];
    }
    int64_t sl = 0, sd = 0;
    for (int j = 0; j < nl; j++) sl += v[j];
    for (int j = K - nd; j < K; j++) sd += v[j];
    const double levels = 1.0 / (nl * nd);
    double light = sl * unit * (nd * levels), dark = sd * unit * (nl * levels);
    double delta = light - dark;
    const double mid = 0.5 * (light + dark);
    const int i0 = tag_edge_one_crossing(v, K, mid * 33554432.0);
    if (i0 < 0) return 0;
    /* Least-squares line through the contiguous samples between 15% and 85% of the step around the crossing. */
    const int64_t ylo = (int64_t)ceil((dark + 0.15 * delta) * 33554432.0);
    const int64_t yhi = (int64_t)floor((dark + 0.85 * delta) * 33554432.0);
    int lo = i0, hi = i0 + 1;
    while (lo > 0 && v[lo - 1] >= ylo && v[lo - 1] <= yhi) lo--;
    while (hi < K - 1 && v[hi + 1] >= ylo && v[hi + 1] <= yhi) hi++;
    int64_t cn = 0, ct = 0, ctt = 0, cv = 0, ctv = 0; /* positions as j - jl, NAPA_EDGE_STEP apart */
    for (int j = lo; j <= hi; j++) {
        if (v[j] < ylo || v[j] > yhi) continue;
        const int64_t t = j - jl;
        cn++, ct += t, ctt += t * t, cv += v[j], ctv += t * v[j];
    }
    /* The line through (st, sv) / n with slope rise / run; under two samples, the two about the crossing. */
    double n = (double)cn, st = ct * step, sv = cv * unit, rise, run = n * (ctt * (step * step)) - st * st;
    if (n >= 2) {
        rise = n * (ctv * (step * unit)) - st * sv;
    } else {
        n = 1, st = t_first + i0 * step, sv = v[i0] * unit, rise = (v[i0 + 1] - v[i0]) * unit, run = step;
    }
    if (!(rise < 0)) return 0;
    const double inv = 1 / (n * rise);
    const double crossing = (st * rise + (n * mid - sv) * run) * inv, hw = tag_edge_reach(-delta * run * n * inv);
    const double fa = (crossing - hw - t_first) / step, fb = (crossing + hw - t_first) / step;
    /* One crossing, light to dark, makes delta >= 0, so hw >= 0.5 and fa < fb: both ends lie in the profile. */
    if (!(fa >= 1 && fb <= K - 2)) return 0;
    const int ia = (int)floor(fa), ib = (int)ceil(fb), la = ia > 3 ? ia - 3 : 0, db = ib + 3 < K - 1 ? ib + 3 : K - 1;
    /* Levels and the trapezoid area over [ia, ib], scaled by nl * nd samples: one rounding each. */
    int64_t ca = v[ia] + v[ib];
    sl = sd = 0, nl = ia - la + 1, nd = db - ib + 1;
    for (int j = la; j <= ia; j++) sl += v[j];
    for (int j = ib; j <= db; j++) sd += v[j];
    for (int j = ia + 1; j < ib; j++) ca += 2 * v[j];
    light = sl * unit, dark = sd * unit;
    const double area = ca * (0.5 * unit), scaled = light * nd - dark * nl; /* delta * nl * nd */
    if (!(scaled >= min_delta * nl * nd)) return 0;
    const double e = t_first + ia * step + step * nl * (area * nd - (ib - ia) * dark) / scaled;
    if (!(fabs(e) <= NAPA_EDGE_MAX_OFFSET_PX + 0.5 * wpred)) return 0;
    *offset = e, *weight = scaled * scaled / (step * step * (ib - ia + 1) * nl * nl * nd * nd);
    return 1;
}

/* A segment's planned stations: its line and dark side, the unit frame normal m toward the dark side, the edge width,
 * its reach and the profile half-length cap; the cells across it, dark then light; whether every clearance ray of its
 * stations on that side is open (pixel fits only: meets no change before hmax + reach); and how many it has. */
typedef struct {
    double mx, my, w, reach, hmax;
    int line, sigma, outer, across[2], open[2], count;
} edge_run;

/* Whether frame points s0, s1 (on the edge line, beyond the outermost stations by tag_edge_aside) and their ends cap px
 * toward `side` all lie in front of the camera with the run's tag coordinates inside cells of colour `side`: in a
 * pixel fit the clearance rays of every station on that side lie in the quadrilateral of those four points, whose
 * tag-space image is the quadrilateral of their images, so none meets a change and each walk returns cap. The margins
 * (1e-9 of the terms) are far above rounding in the walk; the start points lie on the near cell boundary, which rays
 * leave. */
static int tag_edge_open(const edge_frame *f, const edge_run *r, const double s0[2], const double s1[2], int side,
                         double cap) {
    const int across = r->across[side], a = r->line < 9 ? 0 : 1; /* tag coordinate across the line */
    double lo = HUGE_VAL, hi = -HUGE_VAL;
    for (int k = 0; k < 4; k++) {
        const double *p = k & 1 ? s1 : s0, t = k & 2 ? (side ? -cap : cap) / f->s : 0;
        const double x = p[0] + t * r->mx, y = p[1] + t * r->my;
        double T[3], m = 0;
        for (int i = 0; i < 3; i++) T[i] = f->G[3 * i] * x + f->G[3 * i + 1] * y + f->G[3 * i + 2], m += fabs(T[i]);
        m *= 1e-9;
        const double tol = k & 2 ? -m : 1e-6 * T[2]; /* far ends strictly inside; starts on the boundary */
        if (!(T[2] > m) || !((across - 4) * 0.25 * T[2] - tol < T[a] && T[a] < (across - 3) * 0.25 * T[2] + tol))
            return 0;
        const double along = 4 + 4 * T[1 - a] / T[2];
        if (along < lo) lo = along;
        if (along > hi) hi = along;
    }
    if (!(lo > -1 + 1e-6 && hi < 9 - 1e-6)) return 0;
    for (int k = (int)floor(lo - 1e-6); k <= (int)floor(hi + 1e-6); k++)
        if (f->colour[a ? across + 1 : k + 1][a ? k + 1 : across + 1] != side) return 0;
    return 1;
}

/* Station positions along every segment, 1 px apart up to the caps, kept clear of junctions, in segment order (count
 * per run): evenly spread, except that where no twins cancel the phase error and a phase cycle has no four stations,
 * they lie in pairs an odd number of half cycles apart. Interior ones on edges wider than NAPA_EDGE_INTERIOR_WIDTH
 * cells are left out. A planned row holds the frame point and its tag coordinate along the line. interior receives
 * the interior stations per tag axis (lines u = c, then v = c). */
static void tag_edge_plan(const edge_frame *f, const edge_segment *seg, int nseg, const double cov[3], edge_run *run,
                         edge_row *plan, int interior[2]) {
    int n = 0;
    interior[0] = interior[1] = 0;
    for (int g = 0; g < nseg; g++) {
        edge_run *r = &run[g];
        const int line = seg[g].line, c = line % 9, sigma = seg[g].sigma, cells = seg[g].a1 - seg[g].a0;
        double l[3], ln[3], x0, y0, x1, y1, xm, ym;
        vec2 p0, p1;
        edge_ray mid;
        r->count = r->open[0] = r->open[1] = 0;
        tag_edge_line(f->G, line, l);
        tag_edge_line(f->G, line + (c < 8 ? 1 : -1), ln);
        const double N = vec_length(l[0], l[1]), Nn = vec_length(ln[0], ln[1]);
        r->line = line, r->sigma = sigma, r->outer = tag_edge_outer(line);
        r->mx = sigma * l[0] / N, r->my = sigma * l[1] / N;
        tag_edge_on_line(f->H, line, seg[g].a0, &x0, &y0), tag_edge_on_line(f->H, line, seg[g].a1, &x1, &y1);
        tag_edge_on_line(f->H, line, 0.5 * (seg[g].a0 + seg[g].a1), &xm, &ym);
        if (!tag_edge_pixel(f, x0, y0, &p0, NULL) || !tag_edge_pixel(f, x1, y1, &p1, NULL) ||
            !tag_edge_ray(f, xm, ym, r->mx, r->my, &mid))
            continue;
        r->w = tag_edge_width(cov, mid.nx, mid.ny), r->reach = tag_edge_reach(r->w);
        /* The farthest accepted edge point (NAPA_EDGE_MAX_OFFSET_PX + w / 2), its reach and two samples past it. */
        r->hmax = NAPA_EDGE_MIN_HALF_PX > r->w + 2 ? NAPA_EDGE_MIN_HALF_PX : r->w + 2;
        r->across[0] = sigma > 0 ? c : c - 1, r->across[1] = sigma > 0 ? c - 1 : c;
        const double seg_px = vec_length(p1.x - p0.x, p1.y - p0.y);
        double end = NAPA_EDGE_END_CELLS * seg_px / cells;
        if (end < 0.5 * r->w + NAPA_EDGE_END_PX) end = 0.5 * r->w + NAPA_EDGE_END_PX;
        const double usable = seg_px - 2 * end;
        if (!(usable >= 0)) continue;
        const int cap = r->outer ? NAPA_EDGE_OUTER_CAP : NAPA_EDGE_INNER_CAP * cells;
        const int k = usable < (cap - 1) * NAPA_EDGE_SPACING_PX ? (int)(usable / NAPA_EDGE_SPACING_PX) + 1 : cap;
        /* half: from a pair's centre to its stations, in station spacings; at most 1, so pairs do not cross. */
        const double cycles = usable / k * tag_edge_phase(mid.nx, mid.ny);
        const int paired = cycles >= 0.25 && !(tag_edge_twin(r->w, mid.nx, mid.ny) > 0);
        const double half = paired ? (floor(cycles) + 0.5) / (2 * cycles) : 0.5;
        double ends[2][2] = {{0}};
        for (int j = 0; j < k; j++) {
            const double at = j % 2 ? j + half : j + 1 < k ? j + 1 - half : j + 0.5;
            const double a = seg[g].a0 + (end + usable * at / k) / seg_px * cells;
            double x, y;
            edge_ray e;
            tag_edge_on_line(f->H, line, a, &x, &y);
            if (j == 0 || j == k - 1) ends[j > 0][0] = x, ends[j > 0][1] = y;
            if (!r->outer) {
                if (!tag_edge_ray(f, x, y, r->mx, r->my, &e) ||
                    r->w * Nn > NAPA_EDGE_INTERIOR_WIDTH * e.k * fabs(ln[0] * x + ln[1] * y + ln[2]))
                    continue;
                interior[line >= 9]++;
            }
            plan[n++] = (edge_row){x, y, 0, 0, (a - 4) * 0.25, line, sigma};
            r->count++;
        }
        if (f->lens == NULL) {
            if (k == 1) ends[1][0] = ends[0][0], ends[1][1] = ends[0][1];
            /* Beyond the outermost stations, along the edge: where the side rays start. */
            const double tx = -r->my / f->s, ty = r->mx / f->s;
            const double forward = (ends[1][0] - ends[0][0]) * tx + (ends[1][1] - ends[0][1]) * ty;
            const double aside = tag_edge_aside(r->w, mid.nx, mid.ny), sgn = forward < 0 ? -aside : aside;
            const double s0[2] = {ends[0][0] - sgn * tx, ends[0][1] - sgn * ty};
            const double s1[2] = {ends[1][0] + sgn * tx, ends[1][1] + sgn * ty};
            for (int side = 0; side < 2; side++) r->open[side] = tag_edge_open(f, r, s0, s1, side, r->hmax + r->reach);
        }
    }
}

/* Room for a profile either side of planned station p on run r, px (side 0 dark, 1 light), e its edge_ray: the least
 * clearance of three rays across the edge, through the station and tag_edge_aside either side of it along the edge's
 * image, less reach; at most hmax, where the rays stop. */
static void tag_edge_room(const edge_frame *f, const edge_run *r, const edge_row *p, const edge_ray *e,
                          double room[2]) {
    const double reach = r->reach, aside = tag_edge_aside(r->w, e->nx, e->ny);
    const int a = p->line < 9 ? 1 : 0; /* tag coordinate along the line */
    double T[3][3];
    int along[3];
    room[0] = room[1] = r->hmax + reach;
    for (int i = 0; i < 3 && !(r->open[0] && r->open[1]); i++) {
        const double sx = p->x + (i - 1) * aside * e->tx, sy = p->y + (i - 1) * aside * e->ty;
        for (int k = 0; k < 3; k++) T[i][k] = f->G[3 * k] * sx + f->G[3 * k + 1] * sy + f->G[3 * k + 2];
        /* Off the template, or behind the tag's horizon on a steep one: no cell (9), so no room. */
        const double at = i == 1 ? 4 + 4 * p->along : T[i][2] > 0 ? 4 + 4 * T[i][a] / T[i][2] : 9;
        along[i] = at >= -1 && at < 9 ? (int)floor(at) : 9;
    }
    for (int side = 0; side < 2; side++) {
        const double ex = side ? -e->ex : e->ex, ey = side ? -e->ey : e->ey;
        const int across = r->across[side];
        double T1[3];
        for (int k = 0; k < 3; k++) T1[k] = f->G[3 * k] * ex + f->G[3 * k + 1] * ey;
        for (int i = 0; i < 3 && !r->open[side]; i++) {
            const double clear = tag_edge_clearance(f, T[i], T1, a ? across : along[i], a ? along[i] : across, side,
                                                    room[side]);
            if (clear < room[side]) room[side] = clear;
        }
        room[side] -= reach;
    }
}

/* The edge point of planned station p on run r into out, carrying its weight in root; 0 when the profile does not
 * measure, which it cannot with under two plateau samples past reach on a side (room under reach + NAPA_EDGE_STEP,
 * none at all when negative). */
static int tag_edge_station(const edge_frame *f, const image_view *im, const edge_run *r, const edge_row *p,
                            double min_delta, edge_row *out) {
    edge_ray e;
    double room[2], off, weight;
    if (!tag_edge_ray(f, p->x, p->y, r->mx, r->my, &e)) return 0;
    tag_edge_room(f, r, p, &e, room);
    const int jl = (int)floor(room[1] / NAPA_EDGE_STEP), jd = (int)floor(room[0] / NAPA_EDGE_STEP);
    if (!tag_edge_measure(im, e.p.x, e.p.y, e.nx, e.ny, jl, jd, r->w, min_delta, &off, &weight)) return 0;
    *out = (edge_row){p->x + off * e.ex, p->y + off * e.ey, weight, e.k, p->along, p->line, p->sigma};
    return 1;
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
static double tag_edge_scale(const double *z, int n, double *absz) {
    for (int i = 0; i < n; i++) absz[i] = fabs(z[i]);
    const double sigma = 1.4826 * tag_edge_median(absz, n);
    return sigma > NAPA_EDGE_SIGMA_FLOOR ? sigma : NAPA_EDGE_SIGMA_FLOOR;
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
    for (int i = 0; i < nall; i++) {
        if (!outer && tag_edge_outer(rows[i].line)) continue;
        double u[4];
        const double r = tag_edge_terms(ls, inset, &rows[i], u), omega = rows[i].root * rows[i].root;
        const double wi = i < n ? omega * tag_edge_robust(fabs(r) * rows[i].root, &cuts, tukey) : omega;
        double *m = M[rows[i].line];
        if (i < n) w[i] = wi;
        for (int p = 0, k = 0; p < 4; p++) {
            const double wu = wi * u[p];
            for (int q = p; q < 4; q++) m[k++] += wu * u[q];
            m[10 + p] += wu * r;
        }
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

/* Whether the fit explains its stations piece by piece: each quarter of an outer side, and each interior line's
 * stations of one polarity, has a median residual within its tolerance plus NAPA_EDGE_MISFIT_SE standard errors of
 * zero (a median's, 1.2533 sigma / sqrt(count), at unit weight). Stations the robust weights dropped count: an occluder
 * drops a few of a piece, but cells of uneven width, a shift that varies over the tag, a crease, a lens or clutter
 * beside a side move whole pieces, which the weights would hide. Two stations have no majority to outvote a dropped
 * one, so a zero joins them: both must lie off to one side. z holds the stations' weighted residuals; pieces under
 * `least` stations are not judged. A line's rows are contiguous: stations are planned segment by segment, and
 * segments line by line. */
static int tag_edge_explained(const edge_row *rows, int n, const double *z, double sigma, int least) {
    double piece[4][NAPA_EDGE_OUTER_CAP]; /* no line has more stations of one polarity */
    for (int i0 = 0, i1 = 0; i0 < n; i0 = i1) {
        const int line = rows[i0].line, outer = tag_edge_outer(line);
        int count[4] = {0};
        for (; i1 < n && rows[i1].line == line; i1++) {
            const int quarter = outer ? (int)floor(2 * (rows[i1].along + 1)) : 0;
            const int p = outer ? (quarter < 3 ? quarter : 3) : rows[i1].sigma > 0;
            piece[p][count[p]++] = z[i1] / rows[i1].root;
        }
        for (int p = 0; p < (outer ? 4 : 2); p++) {
            int m = count[p];
            if (m < least) continue;
            const double tolerance = outer ? NAPA_EDGE_OUTER_MISFIT_PX : NAPA_EDGE_INNER_MISFIT_PX;
            const double bound = tolerance + NAPA_EDGE_MISFIT_SE * 1.2533 * sigma / sqrt(m);
            if (m == 2) piece[p][m++] = 0;
            if (!(fabs(tag_edge_median(piece[p], m)) <= bound)) return 0;
        }
    }
    return 1;
}

/* Whether more than half the stations planned on each outer side, and on each tag axis' interior lines, measured and
 * kept a Tukey weight at scale sigma. A side or axis hidden or cluttered away otherwise leaves its parameters to the
 * rest, and the tests below, judging only kept stations, agree with the fit by default. z holds the weighted
 * residuals. */
static int tag_edge_covered(const edge_run *run, int nseg, const edge_row *rows, int n, const double *z,
                            double sigma) {
    int balance[2][3] = {{0}}; /* [axis][interior, low side, high side]: twice the kept stations less the planned */
    for (int g = 0; g < nseg; g++) {
        const int c = run[g].line % 9;
        balance[run[g].line >= 9][c == 0 ? 1 : c == 8 ? 2 : 0] -= run[g].count;
    }
    for (int i = 0; i < n; i++) {
        const int c = rows[i].line % 9;
        if (fabs(z[i]) < NAPA_EDGE_TUKEY * sigma) balance[rows[i].line >= 9][c == 0 ? 1 : c == 8 ? 2 : 0] += 2;
    }
    for (int k = 0; k < 6; k++)
        if (balance[k / 3][k % 3] <= 0) return 0;
    return 1;
}

/* Whether the outer border alone supports the fitted corners (frame points): through each outer side's stations, the
 * weighted least-squares line of their residuals against position between the side's two corners, at final Tukey
 * weights, lies within NAPA_EDGE_SUPPORT_SE standard errors of zero at both corners, at the side's own robust scale
 * about that line. Interior lines off the border's homography (a warped plate, clipping that moves the cells' edges
 * unlike the border's) pull the corners off the border and leave its residuals running away toward a corner, which
 * the misfit test's quarter medians, judged against their tolerance, average out. Sides of fewer than EDGE_MIN_PIECE
 * kept stations are not judged; z holds the weighted residuals at scale sigma, and a line's rows are contiguous. */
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
        const double own = tag_edge_scale(off, m, off);
        const double bound = NAPA_EDGE_SUPPORT_SE * NAPA_EDGE_SUPPORT_SE * own * own / det;
        if (!(e0 * e0 <= bound * m11) || !(e1 * e1 <= bound * m00)) return 0;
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

/* Gauss-Newton from f on stations [0, n) and the prior rows after them: one Huber step, then one Tukey step, each at
 * the robust scale of its starting residuals. Moves f's maps and inset and sets the frame corners; 0 when a step cannot
 * be taken or puts a corner behind the camera. */
static int tag_edge_solve(edge_frame *f, const edge_row *rows, int n, double inset[2], vec2 corner[4], double *z,
                          double *w) {
    double A[EDGE_PARAMS][EDGE_PARAMS + 1], step[EDGE_PARAMS];
    edge_lines ls;
    for (int tukey = 0; tukey < 2; tukey++) {
        tag_edge_lines(f->G, &ls);
        tag_edge_scaled_residuals(&ls, inset, rows, n, z);
        tag_edge_normal(&ls, inset, rows, n, n + EDGE_PRIORS, tag_edge_scale(z, n, w), tukey, 1, w, A);
        if (!tag_edge_step(A, step)) return 0;
        for (int p = 0; p < 8; p++) f->G[p] += step[p];
        inset[0] += step[8], inset[1] += step[9];
        if (!tag_edge_inverse(f->G, f->H) || !tag_edge_corners(f->G, f->H, corner)) return 0;
    }
    return 1;
}

/* Whether the interior stations, with normal equations A at robust scale sigma, locate each fitted frame corner to a
 * standard error of NAPA_EDGE_LOCATE_PX, its root-mean-square distance in the image: sigma |L^-1 g| over both pixel
 * coordinates, with L the Cholesky factor of A and g a coordinate's derivatives. Along a direction the stations leave
 * free, such as a shift that edges of one polarity cannot tell from a translation, tag_edge_step's ridge makes the step
 * 0, which would read as agreement. */
static int tag_edge_located(const edge_frame *f, const edge_lines *ls, double A[EDGE_PARAMS][EDGE_PARAMS + 1],
                            const vec2 corner[4], double sigma) {
    const double none[2] = {0, 0}, limit = NAPA_EDGE_LOCATE_PX / sigma;
    double L[EDGE_PARAMS][EDGE_PARAMS];
    for (int p = 0; p < EDGE_PARAMS; p++)
        for (int q = 0; q <= p; q++) {
            double v = A[p][q];
            for (int k = 0; k < q; k++) v -= L[p][k] * L[q][k];
            if (q < p) L[p][q] = v * L[q][q];
            else if (v > 0) L[p][p] = 1 / sqrt(v); /* the diagonal holds its inverse */
            else return 0;
        }
    for (int k = 0; k < 4; k++) {
        const int lines[2] = {k == 1 || k == 2 ? 8 : 0, k >= 2 ? 17 : 9};
        const double *m = ls->n[lines[0]], *n = ls->n[lines[1]], cross = 1 / (m[0] * n[1] - m[1] * n[0]);
        /* The corner's step per unit distance from each of its outer lines, along the other one. */
        const double e[2][2] = {{n[1] * cross, -n[0] * cross}, {-m[1] * cross, m[0] * cross}};
        double J[4], g[2][EDGE_PARAMS] = {{0}}, var = 0;
        vec2 p0;
        if (!tag_edge_pixel(f, corner[k].x, corner[k].y, &p0, J)) return 0;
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
        if (!(var <= limit * limit)) return 0;
    }
    return 1;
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

/* Whether the screening fit, from f on stations pre[0, m) (weighed here; root restored from raw after), can be solved,
 * explains its stations and moves no corner more than NAPA_EDGE_PRE_MOVE_PX from the given ones. */
static int tag_edge_screened(const edge_frame *f, edge_row *pre, int m, const double *raw, const vec2 norm[4],
                             const napa_detection *d, double *z, double *w) {
    edge_frame pf = *f;
    double pin[2] = {0, 0};
    vec2 pc[4];
    tag_edge_weigh(pre, m, norm, f->s, z);
    int ok = tag_edge_solve(&pf, pre, m, pin, pc, z, w);
    if (ok) {
        edge_lines ls;
        tag_edge_lines(pf.G, &ls);
        tag_edge_scaled_residuals(&ls, pin, pre, m, z);
        ok = tag_edge_explained(pre, m, z, tag_edge_scale(z, m, w), EDGE_PRE_PIECE);
    }
    for (int k = 0; ok && k < 4; k++) {
        vec2 p;
        ok = tag_edge_pixel(&pf, pc[k].x, pc[k].y, &p, NULL) &&
             vec_length(p.x - d->corners[2 * k], p.y - d->corners[2 * k + 1]) <= NAPA_EDGE_PRE_MOVE_PX;
    }
    for (int i = 0; i < m; i++) pre[i].root = raw[i];
    return ok;
}

/* Fitted corners of a decoded tag36h11 tag in its own corner order, or 0 to keep the given ones: a tag axis without
 * interior stations, a fit that runs off or misfits (screened on a few stations first), is far moved, shifts past half
 * its axis' edge width, lost half the stations of an outer side or of an axis' interior lines, leaves stations
 * unexplained, puts a corner where the outer sides' own stations do not, or whose interior lines alone cannot locate
 * the corners or put them elsewhere, or a lens that cannot map the tag. */
static NAPA_NOINLINE int fit_tag_edges(const family_layout *L, const image_view *im, const napa_detection *d,
                                       double black, double white, int min_contrast, vec2 fitted[4]) {
    edge_frame f;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    edge_row rows[EDGE_MAX_STATIONS + EDGE_PRIORS], pre[EDGE_PRE_ROWS + EDGE_PRIORS];
    double z[EDGE_MAX_STATIONS], w[EDGE_MAX_STATIONS], raw[EDGE_PRE_ROWS];
    double cov[3], A[EDGE_PARAMS][EDGE_PARAMS + 1], q[8];
    unsigned char got[EDGE_PRE_ROWS];
    vec2 norm[4], corner[4];
    lens_frame lens;
    const double min_delta = 0.5 * min_contrast > NAPA_EDGE_MIN_DELTA ? 0.5 * min_contrast : NAPA_EDGE_MIN_DELTA;
    memcpy(q, d->corners, sizeof q);
    if (!tag_edge_frame(q, &f, norm) || !tag_edge_corners(f.G, f.H, corner)) return 0;
    f.lens = NULL;
    if (im->lens != NULL) {
        const vec2 in[4] = {{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}};
        edge_frame pf;
        vec2 plane[4], pn[4], pc[4];
        double Hp[9], Hq[9];
        if (!lens_frame_build(im->lens, in, &lens, plane)) return 0;
        for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
        if (!tag_edge_frame(q, &pf, pn) || !tag_edge_corners(pf.G, pf.H, pc)) return 0;
        square_to_quad(plane, Hp), square_to_quad(in, Hq);
        if (lens_departure(&lens, Hp, Hq) >= NAPA_EDGE_LENS_STRAIGHT_PX) {
            f = pf, f.lens = &lens;
            memcpy(norm, pn, sizeof norm), memcpy(corner, pc, sizeof corner);
        }
    }
    tag_edge_template(L, d->id, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    if (!tag_edge_width_model(&f, im, black, white, cov)) return 0;
    /* Edge widths across the centre lines u = 4 and v = 4, at the tag centre: they bound each shift. */
    double axis[2];
    for (int k = 0; k < 2; k++) {
        double l[3];
        edge_ray r;
        tag_edge_line(f.G, 4 + 9 * k, l);
        const double N = vec_length(l[0], l[1]);
        if (!tag_edge_ray(&f, f.H[2], f.H[5], l[0] / N, l[1] / N, &r)) return 0;
        axis[k] = tag_edge_width(cov, r.nx, r.ny);
    }
    int interior[2];
    tag_edge_plan(&f, seg, nseg, cov, run, rows, interior);
    /* A tag axis without interior stations leaves its shift confounded with the tag's scale along it, held by
     * perspective alone: tag_edge_covered would refuse the fit, after its cost. */
    if (!interior[0] || !interior[1]) return 0;
    /* Fits that run off (wide edges under a camera's tone curve) or leave stations unexplained (cells of uneven width)
     * show it on a few stations: screen on every NAPA_EDGE_PRE_EVERY-th planned station, measured first. */
    int m = 0;
    for (int g = 0, idx = 0; g < nseg; g++)
        for (int j = 0; j < run[g].count; j++, idx++)
            if (idx % NAPA_EDGE_PRE_EVERY == 0) {
                const int k = idx / NAPA_EDGE_PRE_EVERY;
                got[k] = (unsigned char)tag_edge_station(&f, im, &run[g], &rows[idx], min_delta, &pre[m]);
                if (got[k]) raw[m] = pre[m].root, m++;
            }
    if (m >= EDGE_PRE_MIN && !tag_edge_screened(&f, pre, m, raw, norm, d, z, w)) return 0;
    /* The rest, merged in planned order. */
    int n = 0;
    for (int g = 0, idx = 0, k = 0; g < nseg; g++)
        for (int j = 0; j < run[g].count; j++, idx++) {
            if (idx % NAPA_EDGE_PRE_EVERY == 0) {
                if (got[idx / NAPA_EDGE_PRE_EVERY]) rows[n++] = pre[k++];
            } else {
                const edge_row p = rows[idx];
                n += tag_edge_station(&f, im, &run[g], &p, min_delta, &rows[n]);
            }
        }
    if (!n) return 0; /* no station measured: min_contrast over the tag's contrast */
    tag_edge_weigh(rows, n, norm, f.s, z);
    double inset[2] = {0, 0};
    if (!tag_edge_solve(&f, rows, n, inset, corner, z, w)) return 0;
    if (!(fabs(inset[0]) <= NAPA_EDGE_MAX_INSET * axis[0]) || !(fabs(inset[1]) <= NAPA_EDGE_MAX_INSET * axis[1]))
        return 0;
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &fitted[k], NULL)) return 0;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= NAPA_EDGE_MOVE_PX))
            return 0;
    }
    /* The final residuals and their robust scale, which the misfit and support tests and the interior lines' equations
     * (final Tukey weights, stations only) share. */
    edge_lines ls;
    tag_edge_lines(f.G, &ls);
    tag_edge_scaled_residuals(&ls, inset, rows, n, z);
    const double sigma_r = tag_edge_scale(z, n, w);
    if (!tag_edge_covered(run, nseg, rows, n, z, sigma_r) ||
        !tag_edge_explained(rows, n, z, sigma_r, EDGE_MIN_PIECE) || !tag_edge_supported(rows, n, z, sigma_r, corner))
        return 0;
    tag_edge_normal(&ls, inset, rows, n, n, sigma_r, 1, 0, w, A);
    return tag_edge_located(&f, &ls, A, corner, sigma_r) &&
           tag_edge_disagreement(&f, A, fitted) <= NAPA_EDGE_AGREE_PX;
}
