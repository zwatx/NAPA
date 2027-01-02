/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* NAPA_OPTION_FIT_TAG_EDGES where single edges cannot be measured, because the blur spans much of a cell or something
 * stands in the white margin, or the cells are small: the whole picture of the decoded tag fitted to its pixels at
 * once by Gauss-Newton. Unknowns: G (tag_edges.c), the blur's covariance in the image, the light and dark levels, how
 * far the camera's tone curve bends between them, and how the light slopes over the tag: taken for even, a slope moves
 * every edge toward its darker side. Blur is a uniform streak, what motion during the exposure leaves, over a round
 * Gaussian: the covariance's long axis gives the streak. With a set lens the pixels are taken to its plane first, where
 * the tag's lines are straight, laid over the image by the tag's corners: one blur then holds across the tag, as it
 * does in the image. Callers leave out tags read as curved. The pixels' places, their light and the normal equations
 * run four floats at a time (lanes.c), the rest is scalar doubles; fixed counts and order; libm as tag_edges.c, and
 * portable_exp for exp. */

#define NAPA_BLUR_MIN_CELL_PX 1.5  /* smallest cell of a tag tried, px */
#define NAPA_BLUR_SMALL_CELL_PX 4  /* cells under this are small: too few pixels to sample along every edge */
#define NAPA_BLUR_MARGIN 0.25      /* small cells: how far past the outer edges pixels are read, cells, ... */
#define NAPA_BLUR_NEAR_PX 0.7      /* ... and how far from an edge, px. Flat light in between says little of where the
                                    * tag is, and glare there misleads */
#define NAPA_BLUR_OUTER 8          /* pixels per cell along an outer edge ... */
#define NAPA_BLUR_INNER 4          /* ... and an interior one, in turn on it and either side of it */
#define NAPA_BLUR_ASIDE_SD 0.8     /* how far aside, in blur sds across the edge */
#define NAPA_BLUR_ROUNDS 8         /* most Gauss-Newton steps ... */
#define NAPA_BLUR_EARLY 4          /* ... of which this many at most may be thin ones, reading one four of pixels in */
#define NAPA_BLUR_THIN 5           /* ... this many, ... */
#define NAPA_BLUR_THIN_SMALL 3     /* ... or of small cells' pixels, which are fewer, ... */
#define NAPA_BLUR_THIN_NODES 4     /* ... with at most this many streak nodes */
#define NAPA_BLUR_THIN_CLOSE_PX 0.1 /* a thin round that moves no corner further is the last if the fit holds: while it
                                    * does not, blur and light may have far to go though the corners hardly move */
#define NAPA_BLUR_CARRY_PX 0.1     /* under this move the last thin round's pixels serve the next round too, to first
                                    * order, ... */
#define NAPA_BLUR_CARRY_SPREAD 0.1 /* ... if the blur's covariance changes no more than this share of its trace */
#define NAPA_BLUR_THIN_OVER 1.1    /* rms over its limit that refuses the fit after the last thin round, ... */
#define NAPA_BLUR_THIN_NEAR_PX 0.3 /* ... if that moved no corner further: a fit still on its way reads worse */
#define NAPA_BLUR_THIN_FAR_PX 1.0  /* a move in the last thin round that refuses it too: two more will not settle it */
#define NAPA_BLUR_SETTLED_PX 0.2   /* a full round that moves no corner further ends the fit; a fit that never gets
                                    * there is refused */
#define NAPA_BLUR_RANGE_SETTLED 0.3 /* tone range step past which the tone curve is not settled */
#define NAPA_BLUR_STREAK 0.2       /* least streak variance, over the Gaussian's: less is no streak */
#define NAPA_BLUR_NODE_SD 6        /* streak length per node of its sum, in sds of the Gaussian */
#define NAPA_BLUR_GAMMA (1 / 2.2)  /* the camera's encoding power, sRGB-like */
#define NAPA_BLUR_REACH 2.6f       /* sds from a line past which it is all one side (0.5%) */
#define NAPA_BLUR_TONE 6           /* largest log ratio of light to dark taken from the tone curve */
#define NAPA_BLUR_RESIDUAL 0.085   /* largest rms residual, over the tag's contrast */
#define NAPA_BLUR_MOVE_PX 1.5      /* largest corner move kept */
#define NAPA_BLUR_FULL_OVER 1.3    /* rms over its limit that refuses the fit in any full round */
#define NAPA_BLUR_STRAY_PX 0.2     /* farthest the pixels near a line put its axis from its place, beyond their standard
                                    * errors (lines within the blur of it share the pull) */
#define NAPA_BLUR_STRAY_SD 0.02    /* ... or this share of the blur's rms radius, a pixel's included, if farther */
#define NAPA_BLUR_START_RANGE 2.0  /* tone range to start from: a camera's sRGB-like curve over a tag's levels */
#define NAPA_BLUR_RANGE_STEP 2.0   /* largest tone range step */
#define NAPA_BLUR_STRAIGHT 0.03    /* tone range under which the curve is its first-order bend */
#define NAPA_BLUR_LEAST 0.03       /* least variance, a pixel's width included, a step leaves the blur, px^2 */
#define NAPA_BLUR_PART 0.1         /* least part of a step taken before raising a direction instead */
#define NAPA_BLUR_PIXEL (1.0 / 12) /* variance of a pixel's width, px^2 */
#define NAPA_BLUR_FOLD 0.25        /* least of a lens' two stretches at a pixel read, over the other: near a fold it
                                    * falls to 0, and the slope no longer tells where a neighbouring pixel lies */

enum {
    BLUR_PARAMS = EDGE_MAX_PARAMS, /* G 8, covariance xx, xy, yy, dark level, contrast, tone range, light's slope */
    BLUR_NODES = 9,
    BLUR_TERMS = 5, /* of the series in a grid corner's correlation */
    BLUR_BATCH = 4, /* pixel fours per update of the normal equations */
    BLUR_SUMS = BLUR_PARAMS * (BLUR_PARAMS + 3) / 2, /* of those: the upper triangle and the residuals' column */
    BLUR_MAX_FOURS = (4 * 8 * NAPA_BLUR_OUTER + 2 * 7 * 8 * NAPA_BLUR_INNER + 64) / 4, /* small cells need fewer */
    BLUR_KEPT = (BLUR_MAX_FOURS + NAPA_BLUR_THIN_SMALL - 1) / NAPA_BLUR_THIN_SMALL, /* fours a thin round reads */
    BLUR_MIN_PIXELS = 150
};

/* Four pixels, neighbours along one edge where they can be: frame points and readings, and the tag lines they were
 * placed on, -1 for a cell's centre. counts: 0 for the places the last four has no pixel for. */
typedef struct {
    float x[4], y[4], v[4], counts[4];
    int line[4];
} blur_four;

/* Where a tag's picture steps, by line (tag_edges.c) and cell along it, and turns, by grid corner. */
typedef struct {
    float step[EDGE_LINES][10];    /* light past line l less light before it beside cell a, at [l][a + 1] */
    float turn[9][9];              /* the second difference of the colours about grid corner (i, j) */
    unsigned steps[EDGE_LINES], turns[9]; /* which are not 0: bit a + 1, and bit j of turns[i] */
} blur_picture;

/* A grid corner where the picture turns. */
typedef struct {
    float turn;               /* by how much, ... */
    float series[BLUR_TERMS]; /* ... that times rho^(n + 1) / (n + 1)!, rho the correlation of its lines' distances */
    float spread[3];          /* the light's derivatives in the covariance, per joint density and turn */
    float bend[3];            /* what a node's streak adds to the light, in p^2 - 1, p q and q^2 - 1, p and q the
                               * distances, per joint density */
} blur_corner;

/* The blur a step works with: every line's sd across it, every grid corner's correlation of the two, and the streak's
 * nodes: count, its length and unit direction; and what blur_light needs of them, made once per step. */
typedef struct {
    float z[EDGE_LINES][3];      /* a frame point's distance from the line in its sds: z . (x, y, 1) */
    float per_sd[EDGE_LINES];    /* 1 / sd */
    float along[EDGE_LINES];     /* the line's axis' move per px of the line, over its sd */
    float frame_sd[EDGE_LINES];  /* sd in frame units */
    float n[EDGE_LINES][2];      /* unit normal */
    float spread[EDGE_LINES][3]; /* a line's light derivative in the covariance, per z times density */
    float bend[EDGE_LINES][3];   /* what a node's streak adds to a line's light, per z times density, and ... */
    float bent[EDGE_LINES][4];   /* ... with the density, to its slope, per density: both in powers of z^2 */
    blur_corner corner[9][9];
    float t[BLUR_NODES], dx[BLUR_NODES], dy[BLUR_NODES]; /* nodes' place on the streak, offsets */
    double length, ex, ey;
    float reach[2]; /* NAPA_BLUR_REACH of the widest sds across each axis' lines, frame units */
    int nodes, terms, bends; /* terms: of the corners' series, as many as their correlations need; bends: a streak */
    float per_streak;        /* the bend's derivative in a node's streak variance, over the bend */
    const blur_picture *picture;
} blur_shape;

static void blur_picture_make(const edge_frame *f, blur_picture *p) {
    for (int l = 0; l < EDGE_LINES; l++) {
        p->steps[l] = 0;
        for (int a = 0; a < 10; a++) {
            const int by = l < 9 ? f->colour[a][l + 1] - f->colour[a][l] : f->colour[l - 8][a] - f->colour[l - 9][a];
            p->step[l][a] = (float)by, p->steps[l] |= (unsigned)(by != 0) << a;
        }
    }
    for (int i = 0; i < 9; i++) {
        p->turns[i] = 0;
        for (int j = 0; j < 9; j++) {
            p->turn[i][j] = p->step[i][j + 1] - p->step[i][j];
            p->turns[i] |= (unsigned)(p->turn[i][j] != 0) << j;
        }
    }
}

/* The shape of blur covariance V over lines ls, its streak of at most `most` nodes; 0 when it cannot be told apart from
 * a line. A node is a Gaussian as wide as its share of the streak is long, plus a correction for that share being
 * uniform: the light bends by the 4th and 6th derivatives of a step, times a uniform's cumulants over 4! and 6!, 1/20
 * and 1/105 of its variance squared and cubed, here fitted to make up for the terms left out. */
static int blur_shape_make(const double V[3], const edge_frame *f, const edge_lines *ls, const blur_picture *picture,
                           int most, blur_shape *b) {
    const double half = 0.5 * (V[0] + V[2]), diff = 0.5 * (V[0] - V[2]), R = vec_length(diff, V[1]);
    const double round = half - R > NAPA_EDGE_START_BLUR ? half - R : NAPA_EDGE_START_BLUR, streak = half + R - round;
    double W[3] = {V[0] + NAPA_BLUR_PIXEL, V[1], V[2] + NAPA_BLUR_PIXEL}, per_sd[EDGE_LINES];
    b->nodes = 1, b->length = 0, b->ex = 1, b->ey = 0, b->picture = picture;
    double four = 0, six = 0; /* of a node's share, px^4 and px^6 */
    b->bends = streak > NAPA_BLUR_STREAK * (round + NAPA_BLUR_PIXEL), b->per_streak = 0;
    if (b->bends) {
        const double c = sqrt(0.5 * (1 + diff / R)), s = sqrt(0.5 * (1 - diff / R));
        b->ex = c, b->ey = V[1] < 0 ? -s : s, b->length = sqrt(12 * streak);
        const double n = ceil(b->length / (NAPA_BLUR_NODE_SD * sqrt(round + NAPA_BLUR_PIXEL)));
        b->nodes = n < most ? n > 1 ? (int)n : 1 : most;
        const double share = streak / (b->nodes * b->nodes), part = share / (share + round + NAPA_BLUR_PIXEL);
        W[0] = round + NAPA_BLUR_PIXEL + share * b->ex * b->ex, W[1] = share * b->ex * b->ey;
        W[2] = round + NAPA_BLUR_PIXEL + share * b->ey * b->ey;
        four = (0.0565 - 0.0215 * part) * share * share, six = -(0.0090 + 0.0098 * part) * share * share * share;
        b->per_streak = (float)(2 / share);
    }
    double lean[EDGE_LINES];
    for (int l = 0; l < EDGE_LINES; l++) {
        const double *m = ls->n[l], var = W[0] * m[0] * m[0] + 2 * W[1] * m[0] * m[1] + W[2] * m[1] * m[1];
        if (!(var > 0.02)) return 0;
        const double sd = sqrt(var), per = 1 / sd, half_vv = -0.5 * per * per;
        per_sd[l] = per;
        const float reach = (float)(NAPA_BLUR_REACH * sd * f->inv_s);
        if (l % 9 == 0 || reach > b->reach[l / 9]) b->reach[l / 9] = reach;
        b->per_sd[l] = (float)per, b->frame_sd[l] = (float)(sd * f->inv_s);
        b->along[l] = (float)(ls->inv[l] * f->s * per);
        for (int k = 0; k < 3; k++) b->z[l][k] = (float)(m[k] * f->s * per);
        b->n[l][0] = (float)m[0], b->n[l][1] = (float)m[1];
        lean[l] = (m[0] * b->ex + m[1] * b->ey) * per;
        const double a2 = lean[l] * lean[l], k4 = four * a2 * a2, k6 = six * a2 * a2 * a2;
        b->bend[l][0] = (float)(15 * k6 - 3 * k4), b->bend[l][1] = (float)(k4 - 10 * k6), b->bend[l][2] = (float)k6;
        b->bent[l][0] = (float)(1 + 15 * k6 - 3 * k4), b->bent[l][1] = (float)(6 * k4 - 45 * k6);
        b->bent[l][2] = (float)(15 * k6 - k4), b->bent[l][3] = (float)-k6;
        b->spread[l][0] = (float)(half_vv * m[0] * m[0]), b->spread[l][1] = (float)(2 * half_vv * m[0] * m[1]);
        b->spread[l][2] = (float)(half_vv * m[1] * m[1]);
    }
    for (int k = 0; k < b->nodes; k++) {
        const double t = (k + 0.5) / b->nodes - 0.5, step = t * b->length * f->inv_s;
        b->t[k] = (float)t, b->dx[k] = (float)(step * b->ex), b->dy[k] = (float)(step * b->ey);
    }
    static const double per[BLUR_TERMS] = {1, 1.0 / 2, 1.0 / 3, 1.0 / 4, 1.0 / 5};
    double largest = 0; /* correlation */
    for (int i = 0; i < 9; i++)
        for (unsigned left = picture->turns[i]; left; left &= left - 1) {
            const int j = napa_ctz64(left);
            const double *m = ls->n[i], *n = ls->n[9 + j], pi = per_sd[i], pj = per_sd[9 + j];
            const double cov = W[0] * m[0] * n[0] + W[1] * (m[0] * n[1] + m[1] * n[0]) + W[2] * m[1] * n[1];
            double rho = cov * pi * pj;
            if (!(fabs(rho) < 0.95)) return 0;
            if (fabs(rho) < 1e-6) rho = 1e-6; /* the sums below are over it */
            largest = fmax(largest, fabs(rho));
            blur_corner *at = &b->corner[i][j];
            double power = at->turn = picture->turn[i][j];
            for (int k = 0; k < BLUR_TERMS; k++) power *= rho * per[k], at->series[k] = (float)power;
            const double P = lean[i], Q = lean[9 + j], bend = -four * picture->turn[i][j] * P * Q;
            at->bend[0] = (float)(4 * bend * P * P), at->bend[1] = (float)(6 * bend * P * Q);
            at->bend[2] = (float)(4 * bend * Q * Q);
            /* The derivative in a covariance is the joint density times half the second differences of position. */
            const double mn = pi * pj / rho, mm = -0.5 * pi * pi, nn = -0.5 * pj * pj;
            at->spread[0] = (float)(mn * m[0] * n[0] + mm * m[0] * m[0] + nn * n[0] * n[0]);
            at->spread[1] = (float)(mn * (m[0] * n[1] + m[1] * n[0]) + 2 * (mm * m[0] * m[1] + nn * n[0] * n[1]));
            at->spread[2] = (float)(mn * m[1] * n[1] + mm * m[1] * m[1] + nn * n[1] * n[1]);
        }
    b->terms = largest < 0.2 ? 2 : largest < 0.4 ? 3 : largest < 0.55 ? 4 : 5;
    return 1;
}

/* Frame points (x, y)'s distances from line l, in sds of the blur across it. */
static NAPA_FORCE_INLINE four_floats blur_distance(const blur_shape *b, int l, four_floats x, four_floats y) {
    return four_add(four_add_scaled(four_scaled(x, b->z[l][0]), y, b->z[l][1]), four_all(b->z[l][2]));
}

/* Where four pixels lie in the tag: per axis, the least and most of their cell coordinates, cells per frame unit in x
 * and in y at the first, and the shape's reach in cells there. */
typedef struct {
    float low[2], high[2], by[2][2], reach[2];
} blur_place;

static NAPA_FORCE_INLINE void blur_find(const edge_frame *f, const blur_shape *b, four_floats x, four_floats y,
                                        blur_place *at) {
    float g[9], first[4];
    for (int k = 0; k < 9; k++) g[k] = (float)f->G[k];
    const four_floats inv = four_div(four_all(1), four_add_scaled(four_add_scaled(four_all(g[8]), x, g[6]), y, g[7]));
    four_store(first, inv);
    const float scale = 4 * first[0];
    for (int axis = 0; axis < 2; axis++) {
        const float *m = g + 3 * axis;
        const four_floats t = four_mul(four_add_scaled(four_add_scaled(four_all(m[2]), x, m[0]), y, m[1]), inv);
        four_store(first, t);
        at->low[axis] = 4 * four_lowest(t) + 4, at->high[axis] = 4 * four_highest(t) + 4;
        at->by[axis][0] = (m[0] - first[0] * g[6]) * scale, at->by[axis][1] = (m[1] - first[0] * g[7]) * scale;
        at->reach[axis] = b->reach[axis] * (float)vec_length(at->by[axis][0], at->by[axis][1]);
    }
}

/* Light, 0 to 1, at frame points (x, y), which lie as `at` says moved by (dx, dy), under one node's Gaussian, added to
 * *light, with its derivatives: J[0, 8) in G and J[8, 11) in the Gaussian's covariance, and gx, gy in the point, per
 * px, where there are more nodes; what the node's streak bends the light by is added to *bent as well. Each axis' lines
 * within NAPA_BLUR_REACH sds of any of the points form a window; the picture is the colour before both windows, plus a
 * step per line, plus at every grid corner the second difference of the colours times the chance that correlated
 * normals pass both its lines. */
static NAPA_FORCE_INLINE void blur_light(const edge_frame *f, const blur_shape *b, const blur_place *at, four_floats x,
                                         four_floats y, float dx, float dy, four_floats *light, four_floats J[11],
                                         four_floats *gx, four_floats *gy, four_floats *bent, const int terms) {
    four_floats z[EDGE_LINES], area[EDGE_LINES], density[EDGE_LINES], g[EDGE_LINES]; /* g: the light's step across */
    four_floats h[EDGE_LINES][BLUR_TERMS - 1]; /* Hermite polynomials 1 to 4 of z */
    four_floats whole[9], dense[9]; /* the light per area and per density of a line of the first axis */
    int from[2], to[2], lines[EDGE_LINES], count[2] = {0, 0}; /* the windows' lines that the picture steps across */
    for (int axis = 0; axis < 2; axis++) {
        const float *by = at->by[axis], moved = by[0] * dx + by[1] * dy;
        const float low = at->low[axis] + moved - at->reach[axis], high = at->high[axis] + moved + at->reach[axis];
        /* Lines after `low` up to `high`. */
        from[axis] = low < 0 ? 0 : low < 9 ? (int)low + 1 : 9, to[axis] = high < 0 ? 0 : high < 8 ? (int)high + 1 : 9;
        if (from[axis] > to[axis]) from[axis] = to[axis];
    }
    const int u0 = from[0], v0 = from[1];
    const unsigned across = (1u << to[1]) - (1u << v0);
    const four_floats one = four_all(1);
    const blur_picture *picture = b->picture;
    int all = 0;
    for (int axis = 0; axis < 2; axis++) {
        const unsigned beside = ((2u << (to[!axis] - from[!axis])) - 1) << from[!axis];
        for (int l = 9 * axis + from[axis]; l < 9 * axis + to[axis]; l++)
            lines[all] = l, all += (picture->steps[l] & beside) != 0;
        if (!axis) count[0] = all;
    }
    count[1] = all;
    four_floats sum = four_all(f->colour[v0][u0]);
    for (int k = 0; k < all; k++) {
        const int l = lines[k];
        const float step = picture->step[l][l < 9 ? v0 : u0];
        const four_floats p = blur_distance(b, l, x, y), pp = four_mul(p, p);
        z[l] = p, area[l] = four_normal(p, &density[l]);
        g[l] = four_all(step), sum = four_add_scaled(sum, area[l], step);
        h[l][0] = p, h[l][1] = four_sub(pp, one);
        if (terms > 2) h[l][2] = four_mul(p, four_sub(pp, four_all(3)));
        if (terms > 3) h[l][3] = four_add_mul(four_all(3), pp, four_sub(pp, four_all(6)));
    }
    four_floats xx = J[8], xy = J[9], yy = J[10], bend = four_zero();
    unsigned char corners[81][2];
    int turns = 0;
    for (int k = 0; k < count[0]; k++) {
        const int i = lines[k];
        whole[i] = dense[i] = four_zero();
        for (unsigned left = picture->turns[i] & across; left; left &= left - 1)
            corners[turns][0] = (unsigned char)i, corners[turns++][1] = (unsigned char)napa_ctz64(left);
    }
    for (int k = 0; k < turns; k++) {
        /* Phi2(p, q; r) = Phi(p) Phi(q) + phi(p) phi(q) sum of r^(n + 1) / (n + 1)! He_n(p) He_n(q), and He_n phi
         * falls by He_(n + 1) phi. */
        const int i = corners[k][0], j = corners[k][1], l = j + 9;
        const four_floats *P = h[i], *Q = h[l];
        const blur_corner *at_ij = &b->corner[i][j];
        const float *c = at_ij->series;
        const int last = terms < BLUR_TERMS ? terms : BLUR_TERMS - 1;
        four_floats in_p = four_scaled(P[0], c[0]), in_q = four_scaled(Q[0], c[0]), part[BLUR_TERMS];
        part[0] = four_all(c[0]);
        for (int n = 1; n < terms; n++) {
            const four_floats q = four_scaled(Q[n - 1], c[n]);
            part[n] = four_mul(q, P[n - 1]);
            if (n < last)
                in_p = four_add_mul(in_p, q, P[n]), in_q = four_add_mul(in_q, four_scaled(P[n - 1], c[n]), Q[n]);
        }
        four_floats joint = part[terms - 1], peak = joint;
        /* peak: each term as often as its power of r, for the derivative in it. */
        for (int n = terms - 2; n >= 0; n--) joint = four_add(joint, part[n]), peak = four_add(peak, joint);
        if (b->bends) {
            const float *d = at_ij->bend;
            const four_floats even = four_add_scaled(four_scaled(P[1], d[0]), Q[1], d[2]);
            const four_floats cross = four_add_scaled(even, four_mul(P[0], Q[0]), d[1]);
            joint = four_add(joint, cross), bend = four_add_mul(bend, cross, four_mul(density[i], density[l]));
        }
        whole[i] = four_add_scaled(whole[i], area[l], at_ij->turn);
        dense[i] = four_add_mul(dense[i], joint, density[l]);
        g[i] = four_sub(g[i], four_mul(density[l], in_p));
        g[l] = four_add(g[l], four_sub(four_scaled(area[i], at_ij->turn), four_mul(density[i], in_q)));
        peak = four_mul(peak, four_mul(density[i], density[l]));
        xx = four_add_scaled(xx, peak, at_ij->spread[0]), xy = four_add_scaled(xy, peak, at_ij->spread[1]);
        yy = four_add_scaled(yy, peak, at_ij->spread[2]);
    }
    for (int k = 0; k < count[0]; k++) {
        const int i = lines[k];
        sum = four_add_mul(four_add_mul(sum, whole[i], area[i]), dense[i], density[i]);
        g[i] = four_add(g[i], whole[i]);
    }
    four_floats j6 = J[6], j7 = J[7], px = four_zero(), py = px;
    for (int axis = 0; axis < 2; axis++) {
        four_floats *to_axis = J + 3 * axis, j0 = to_axis[0], j1 = to_axis[1], j2 = to_axis[2];
        for (int n = axis ? count[0] : 0; n < count[axis]; n++) {
            const int l = lines[n];
            const float *m = b->n[l], tau = (float)(l - 9 * axis - 4) * 0.25f, *k = b->spread[l];
            four_floats by = four_mul(g[l], density[l]);
            if (b->bends) {
                const float *c = b->bend[l], *d = b->bent[l];
                const four_floats pp = four_mul(z[l], z[l]);
                const four_floats add = four_add_mul(four_all(c[0]), pp, four_add_scaled(four_all(c[1]), pp, c[2]));
                const four_floats more = four_mul(four_mul(by, z[l]), add);
                bend = four_add(bend, more), sum = four_add(sum, more);
                const four_floats top = four_add_mul(four_all(d[1]), pp, four_add_scaled(four_all(d[2]), pp, d[3]));
                by = four_mul(by, four_add_mul(four_all(d[0]), pp, top));
            }
            const four_floats along = four_scaled(by, b->along[l]), zg = four_mul(z[l], by);
            const four_floats dist = four_scaled(z[l], b->frame_sd[l]);
            const four_floats a0 = four_mul(four_sub(x, four_scaled(dist, m[0])), along);
            const four_floats a1 = four_mul(four_sub(y, four_scaled(dist, m[1])), along);
            j0 = four_add(j0, a0), j1 = four_add(j1, a1), j2 = four_add(j2, along);
            j6 = four_add_scaled(j6, a0, -tau), j7 = four_add_scaled(j7, a1, -tau);
            xx = four_add_scaled(xx, zg, k[0]), xy = four_add_scaled(xy, zg, k[1]), yy = four_add_scaled(yy, zg, k[2]);
            if (b->nodes == 1) continue;
            px = four_add_scaled(px, by, b->per_sd[l] * m[0]), py = four_add_scaled(py, by, b->per_sd[l] * m[1]);
        }
        to_axis[0] = j0, to_axis[1] = j1, to_axis[2] = j2;
    }
    J[6] = j6, J[7] = j7, J[8] = xx, J[9] = xy, J[10] = yy, *gx = px, *gy = py;
    *light = four_add(*light, sum), *bent = four_add(*bent, bend);
}

/* The light at four pixels, all nodes' mean, with its derivatives J[0, 11) as above, the covariance now the whole
 * blur's: turning or stretching the streak moves the nodes, and stretching it bends the light further. */
static NAPA_FORCE_INLINE four_floats blur_pixel_terms(const edge_frame *f, const blur_shape *b, const blur_four *p,
                                                      four_floats J[11], const int terms) {
    const four_floats x = four_load(p->x), y = four_load(p->y);
    four_floats light = four_zero(), stretch = light, turn = light, bent = light;
    const float ex = (float)b->ex, ey = (float)b->ey;
    for (int k = 0; k < 11; k++) J[k] = light;
    blur_place at;
    blur_find(f, b, x, y, &at);
    for (int k = 0; k < b->nodes; k++) {
        const float t = b->t[k], dx = b->dx[k], dy = b->dy[k];
        four_floats gx = light, gy = light;
        blur_light(f, b, &at, four_add(x, four_all(dx)), four_add(y, four_all(dy)), dx, dy, &light, J, &gx, &gy, &bent,
                   terms);
        stretch = four_add_scaled(four_add_scaled(stretch, gx, t * ex), gy, t * ey);
        turn = four_add_scaled(four_add_scaled(turn, gy, t * ex), gx, -t * ey);
    }
    if (b->nodes == 1) {
        if (!b->bends) return light;
        const four_floats by = four_scaled(bent, b->per_streak);
        J[8] = four_add_scaled(J[8], by, ex * ex - ey * ey), J[9] = four_add_scaled(J[9], by, 4 * ex * ey);
        J[10] = four_add_scaled(J[10], by, ey * ey - ex * ex);
        return light;
    }
    const float mean = 1.0f / (float)b->nodes, share = mean * mean;
    for (int k = 0; k < 11; k++) J[k] = four_scaled(J[k], mean);
    /* Variance along the streak, across it (which widens the Gaussian and shortens the streak), and covariance. Turning
     * the streak turns both the nodes' places and each node's share of its covariance. */
    const four_floats xx = J[8], xy = J[9], yy = J[10];
    const four_floats within = four_add_scaled(four_scaled(xx, ex * ex), xy, ex * ey);
    const four_floats shared = four_add_scaled(four_add_scaled(within, yy, ey * ey), bent, mean * b->per_streak);
    const four_floats along = four_add_scaled(four_scaled(shared, share), stretch, (float)(6 * mean / b->length));
    const four_floats across = four_sub(four_add(xx, yy), along);
    const four_floats turned = four_add_scaled(four_scaled(xy, ex * ex - ey * ey), four_sub(yy, xx), 2 * ex * ey);
    const four_floats both = four_add_scaled(four_scaled(turned, share), turn, (float)(12 * mean / b->length));
    J[8] = four_add_scaled(four_add_scaled(four_scaled(along, ex * ex), across, ey * ey), both, -ex * ey);
    J[9] = four_add_scaled(four_scaled(four_sub(along, across), 2 * ex * ey), both, ex * ex - ey * ey);
    J[10] = four_add_scaled(four_add_scaled(four_scaled(along, ey * ey), across, ex * ex), both, ex * ey);
    return four_scaled(light, mean);
}

/* blur_pixel_terms for as many terms as b needs. */
static NAPA_FORCE_INLINE four_floats blur_pixel_light(const edge_frame *f, const blur_shape *b, const blur_four *p,
                                                      four_floats J[11]) {
    return b->terms == 2 ? blur_pixel_terms(f, b, p, J, 2)
           : b->terms == 3 ? blur_pixel_terms(f, b, p, J, 3)
           : b->terms == 4 ? blur_pixel_terms(f, b, p, J, 4)
                           : blur_pixel_terms(f, b, p, J, BLUR_TERMS);
}

/* The reading, 0 at the tag's dark level to 1 at its light one, of light at t between them, through a camera that
 * encodes with a power of NAPA_BLUR_GAMMA and range the log of light over dark; 0 is a linear camera. Derivatives: in
 * t and in range. */
typedef struct {
    double range;
    float a, top, inv; /* a = e^range - 1, top = e^(g range), inv = 1 / (top - 1) */
} blur_curve;

static blur_curve blur_curve_make(double range) {
    blur_curve c = {range, 0, 0, 0};
    if (!(fabs(range) < NAPA_BLUR_STRAIGHT)) {
        const double top = portable_exp(NAPA_BLUR_GAMMA * range);
        c.a = (float)(portable_exp(range) - 1), c.top = (float)top, c.inv = (float)(1 / (top - 1));
    }
    return c;
}

/* base^NAPA_BLUR_GAMMA for base in [2^-10, 2^11): base = m 2^e with m in [1, 2), so base^g = 2^(g e) m^g, the last from
 * a polynomial in m - 1.5 (error < 4e-7). */
static NAPA_FORCE_INLINE four_floats blur_power(four_floats base) {
    static const float two[21] = {
        0.0428234683f, 0.0586831819f, 0.0804165561f, 0.110198907f, 0.151011181f, 0.20693832f, 0.283578131f,
        0.38860157f, 0.532520545f, 0.729740053f, 1.0f, 1.37035098f, 1.87786182f, 2.5733298f, 3.52636502f, 4.83235778f,
        6.62202624f, 9.07450018f, 12.4352503f, 17.0406574f, 23.3516817f}; /* 2^(g e), e = -10 .. 10 */
    int32_t e[4];
    const four_floats u = four_sub(four_split(base, e), four_all(1.5f));
    const float power[4] = {two[e[0] + 10], two[e[1] + 10], two[e[2] + 10], two[e[3] + 10]};
    four_floats s = four_add_scaled(four_all(0.00515290394f), u, -0.00267781803f);
    s = four_add_mul(four_all(-0.00959150434f), s, u);
    s = four_add_mul(four_all(0.0226751423f), s, u);
    s = four_add_mul(four_all(-0.0662498814f), s, u);
    s = four_add_mul(four_all(0.36435978f), s, u);
    s = four_add_mul(four_all(1.2023793f), s, u);
    return four_mul(s, four_load(power));
}

static NAPA_FORCE_INLINE four_floats blur_tone(four_floats t, const blur_curve *c, four_floats *slope,
                                               four_floats *change) {
    const float g = (float)NAPA_BLUR_GAMMA;
    const four_floats one = four_all(1);
    if (fabs(c->range) < NAPA_BLUR_STRAIGHT) {
        const float k = 0.5f * (1 - g), bend = k * (float)c->range;
        const four_floats curve = four_mul(t, four_sub(one, t));
        *slope = four_add_scaled(one, four_add_scaled(one, t, -2), bend), *change = four_scaled(curve, k);
        return four_add_scaled(t, curve, bend);
    }
    const float a = c->a, inv = c->inv;
    const four_floats base = four_add_scaled(one, four_least(four_most(t, four_zero()), one), a), up = blur_power(base);
    const four_floats rise = four_scaled(four_div(up, base), g * inv), out = four_scaled(four_sub(up, one), inv);
    *slope = four_scaled(rise, a);
    *change = four_add_scaled(four_scaled(four_mul(t, rise), a + 1), out, -g * c->top * inv);
    return out;
}

static void blur_put(blur_four *out, int n, double x, double y, double v, int line) {
    blur_four *to = &out[n / 4];
    to->x[n % 4] = (float)x, to->y[n % 4] = (float)y, to->v[n % 4] = (float)v;
    to->counts[n % 4] = 1, to->line[n % 4] = line;
}

/* The places the last four has no pixel for. */
static void blur_fill(blur_four *out, int n) {
    for (int k = n; k % 4; k++) {
        blur_put(out, k, out[k / 4].x[0], out[k / 4].y[0], 0, -1);
        out[k / 4].counts[k % 4] = 0;
    }
}

/* f's lens about its tag (f->cubic): how far its pixels lie from where the frame alone has them, px. */
typedef struct {
    float c[10][2], s;
} blur_lens;

static void blur_lens_make(const edge_frame *f, blur_lens *l) {
    l->s = (float)f->s;
    if (f->lens == NULL) return;
    for (int k = 0; k < 10; k++)
        for (int d = 0; d < 2; d++)
            l->c[k][d] = (float)(f->cubic[k][d] - (k == 0 ? d ? f->c0y : f->c0x : k == (d ? 4 : 1) ? f->s : 0));
}

/* The parts of those cubics, and of their slopes in y, that go by y alone, for the pixels' two coordinates: the terms
 * in 1, x and x^2, and in 1 and x. */
typedef struct {
    four_floats off[2][3], slope[2][2];
} blur_lens_row;

static NAPA_FORCE_INLINE void blur_lens_along(const blur_lens *l, four_floats y, blur_lens_row *row) {
    for (int d = 0; d < 2; d++) {
        float c[10];
        for (int k = 0; k < 10; k++) c[k] = l->c[k][d];
        const four_floats yy = four_add_scaled(four_all(c[7]), y, c[9]), xy = four_add_scaled(four_all(c[5]), y, c[8]);
        const four_floats y1 = four_add_mul(four_all(c[4]), yy, y);
        row->off[d][0] = four_add_mul(four_all(c[0]), y1, y), row->off[d][1] = four_add_mul(four_all(c[1]), xy, y);
        row->off[d][2] = four_add_scaled(four_all(c[2]), y, c[6]);
        row->slope[d][0] = four_add_mul(y1, four_add_scaled(yy, y, c[9]), y);
        row->slope[d][1] = four_add_scaled(xy, y, c[8]);
    }
}

/* How far the pixels of frame points (x, y), y as in `row`, lie off, and J, tag_edge_pixel's slopes there. Returns over
 * 0 where the lens maps them without nearly folding (NAPA_BLUR_FOLD). */
static NAPA_FORCE_INLINE four_floats blur_lens_at(const edge_frame *f, const blur_lens *l, const blur_lens_row *row,
                                                  four_floats x, four_floats y, four_floats off[2], four_floats J[4]) {
    if (four_highest(four_most(four_size(x), four_size(y))) <= (float)f->reach) {
        for (int d = 0; d < 2; d++) {
            const four_floats *a = row->off[d], *b = row->slope[d];
            const float c3 = l->c[3][d], c6 = l->c[6][d];
            const four_floats bend = four_add_scaled(a[2], x, c3), rise = four_add_mul(a[1], bend, x);
            off[d] = four_add_mul(a[0], rise, x);
            J[2 * d] = four_add_mul(rise, four_add_scaled(bend, x, c3), x);
            J[2 * d + 1] = four_add_mul(b[0], four_add_scaled(b[1], x, c6), x);
        }
        J[0] = four_add(J[0], four_all(l->s)), J[3] = four_add(J[3], four_all(l->s));
    } else {
        float at[2][4], to[2][4], by[4][4];
        four_store(at[0], x), four_store(at[1], y);
        for (int k = 0; k < 4; k++) {
            double slope[4] = {0};
            vec2 p = {0, 0};
            if (!tag_edge_pixel(f, at[0][k], at[1][k], &p, slope)) memset(slope, 0, sizeof slope);
            to[0][k] = (float)(p.x - f->c0x - f->s * at[0][k]), to[1][k] = (float)(p.y - f->c0y - f->s * at[1][k]);
            for (int c = 0; c < 4; c++) by[c][k] = (float)slope[c];
        }
        for (int d = 0; d < 2; d++) off[d] = four_load(to[d]);
        for (int c = 0; c < 4; c++) J[c] = four_load(by[c]);
    }
    /* Stretches a >= b: det = a b and squares = a^2 + b^2, so b / a >= r where det (1 + r^2) >= r squares. */
    const four_floats det = four_sub(four_mul(J[0], J[3]), four_mul(J[1], J[2]));
    const four_floats squares = four_add_mul(four_add_mul(four_mul(J[0], J[0]), J[1], J[1]), J[2], J[2]);
    return four_least(det, four_sub(four_scaled(det, 1 / (float)NAPA_BLUR_FOLD + (float)NAPA_BLUR_FOLD),
                                    four_add_mul(squares, J[3], J[3])));
}

/* Moves frame points (x, y) by (ex, ey) px, by the lens' slopes J there where fits is over 0. */
static NAPA_FORCE_INLINE void blur_lens_move(const four_floats J[4], four_floats fits, four_floats ex, four_floats ey,
                                             four_floats *x, four_floats *y) {
    const four_floats one = four_all(1), det = four_sub(four_mul(J[0], J[3]), four_mul(J[1], J[2]));
    const four_floats per = four_div(one, four_where(fits, det, one));
    *x = four_add(*x, four_mul(four_sub(four_mul(J[3], ex), four_mul(J[1], ey)), per));
    *y = four_add(*y, four_mul(four_sub(four_mul(J[0], ey), four_mul(J[2], ex)), per));
}

/* The pixels of a tag with small cells near its edges and at its cells' centres, each once: places along the edges, as
 * below, would share pixels, and the fit would think it knew more than it does. Two by two, so that the four blur_light
 * takes together lie close and share few lines. Each pixel's frame point is the one the frame alone gives it, moved by
 * the lens' slope there; past half a px or by a fold (NAPA_BLUR_FOLD) it is left out. 0 when they do not fit. */
static int blur_small_pixels(const edge_frame *f, const blur_picture *picture, const image_view *im, blur_four *out) {
    const double most = 1 + 0.25 * NAPA_BLUR_MARGIN;
    const float cell = (float)(0.25 * f->s), near_px = (float)NAPA_BLUR_NEAR_PX, off_centre = 0.5f * cell - 0.5f;
    const four_floats one = four_all(1), half = four_all(0.5f), edge = four_all(4 + (float)NAPA_BLUR_MARGIN);
    double side[4][3]; /* of the tag and its margin: a x + b y + c > 0 in it */
    double top = HUGE_VAL, bottom = -HUGE_VAL;
    blur_lens lens;
    float g[9];
    int n = 0;
    for (int k = 0; k < 9; k++) g[k] = (float)f->G[k];
    blur_lens_make(f, &lens);
    for (int k = 0; k < 4; k++) {
        const double low = -NAPA_BLUR_MARGIN, high = 8 + NAPA_BLUR_MARGIN;
        double x, y;
        tag_edge_point(f->H, k & 1 ? high : low, k & 2 ? high : low, &x, &y);
        y = f->c0y + f->s * y, top = fmin(top, y), bottom = fmax(bottom, y);
        for (int c = 0; c < 3; c++) side[k][c] = most * f->G[6 + c] + (k & 1 ? -1 : 1) * f->G[3 * (k / 2) + c];
        /* One pixel more: a lens moves them a little from where the frame has them. */
        side[k][2] += f->inv_s * vec_length(side[k][0], side[k][1]);
    }
    top = fmax(floor(top) - 1, 0), bottom = fmin(ceil(bottom) + 1, im->h - 1);
    for (int row = (int)top; row <= (int)bottom; row += 2) {
        const double y = (row - f->c0y) * f->inv_s, below = y + f->inv_s;
        double left = HUGE_VAL, right = -HUGE_VAL;
        for (int r = 0; r < 2; r++) {
            double from = -f->c0x * f->inv_s, to = (im->w - 1 - f->c0x) * f->inv_s;
            for (int k = 0; k < 4; k++) {
                const double a = side[k][0], rest = side[k][1] * (r ? below : y) + side[k][2];
                if (a > 0) from = fmax(from, -rest / a);
                else if (a < 0) to = fmin(to, -rest / a);
                else if (!(rest > 0)) to = -HUGE_VAL;
            }
            if (from <= to) left = fmin(left, from), right = fmax(right, to);
        }
        if (!(left <= right)) continue;
        const int first = (int)ceil(f->c0x + f->s * left - 1e-6), last = (int)floor(f->c0x + f->s * right + 1e-6);
        const uint8_t *from = im->p + (size_t)row * im->stride;
        const int rows = row < (int)bottom ? 2 : 1;
        const four_floats fy = four_of((float)y, (float)y, (float)below, (float)below);
        blur_lens_row along;
        memset(&along, 0, sizeof along);
        if (f->lens != NULL) blur_lens_along(&lens, fy, &along);
        for (int x0 = first; x0 <= last; x0 += 2) {
            const double fx0 = (x0 - f->c0x) * f->inv_s, fx1 = fx0 + f->inv_s;
            const four_floats fx = four_of((float)fx0, (float)fx1, (float)fx0, (float)fx1);
            four_floats x = fx, y4 = fy, in = one;
            if (f->lens != NULL) {
                four_floats e[2], J[4];
                in = blur_lens_at(f, &lens, &along, fx, fy, e, J);
                blur_lens_move(J, in, four_sub(four_zero(), e[0]), four_sub(four_zero(), e[1]), &x, &y4);
                in = four_least(in, four_sub(half, four_most(four_size(e[0]), four_size(e[1]))));
            }
            const four_floats tilt = four_add_scaled(four_add_scaled(four_all(g[8]), x, g[6]), y4, g[7]);
            const four_floats w = four_div(four_all(4), tilt);
            float fits[4], aside[2][4], at_x[4], at_y[4];
            int32_t cells[2][4], lines[2][4];
            for (int axis = 0; axis < 2; axis++) {
                const float *m = g + 3 * axis;
                const four_floats u = four_mul(four_add_scaled(four_add_scaled(four_all(m[2]), x, m[0]), y4, m[1]), w);
                const four_floats room = four_sub(edge, four_size(u));
                const four_floats at = four_add(four_where(room, u, four_zero()), four_all(5));
                const four_floats line = four_whole(four_add(at, half));
                in = four_least(in, room); /* room last: on the horizon it may be no number, which must win */
                four_ints(cells[axis], at), four_ints(lines[axis], line);
                four_store(aside[axis], four_scaled(four_size(four_sub(at, line)), cell));
            }
            four_store(fits, in), four_store(at_x, x), four_store(at_y, y4);
            for (int k = 0; k < 2 * rows; k++) {
                if (!(fits[k] > 0) || x0 + (k & 1) > last) continue;
                const float a = aside[0][k], c = aside[1][k];
                const int i = lines[0][k] - 1, l = lines[1][k] + 8;
                const int by_i = (a <= near_px) & picture->steps[i] >> cells[1][k] & 1;
                const int by_l = (c <= near_px) & picture->steps[l] >> cells[0][k] & 1;
                const int centre = (a >= off_centre) & (c >= off_centre);
                blur_four *to = &out[n / 4];
                to->x[n % 4] = at_x[k], to->y[n % 4] = at_y[k], to->counts[n % 4] = 1;
                to->v[n % 4] = from[(ptrdiff_t)(k >> 1) * im->stride + x0 + (k & 1)];
                to->line[n % 4] = by_l & (!by_i | (c <= a)) ? l : by_i ? i : -1;
                n += by_i | by_l | centre;
            }
            if (n > 4 * BLUR_MAX_FOURS) return 0;
        }
    }
    blur_fill(out, n);
    return n;
}

/* The whole number nearest a, no farther from 0 than NAPA_EDGE_FAR. */
static NAPA_FORCE_INLINE four_floats blur_nearest(four_floats a) {
    const float far = (float)NAPA_EDGE_FAR;
    const four_floats up = four_add(four_most(four_least(a, four_all(far)), four_all(-far)), four_all(0.5f));
    const four_floats k = four_whole(up);
    return four_where(four_sub(k, up), four_sub(k, four_all(1)), k);
}

/* Pixels along every edge, on it and NAPA_BLUR_ASIDE_SD blur sds either side in turn (outer edges: on and inside), and
 * at the cells' centres. */
static int blur_pixels(const edge_frame *f, const image_view *im, const edge_segment *seg, int nseg, const double V[3],
                       blur_four *out) {
    const float s = (float)f->s, inv_s = (float)f->inv_s;
    const double base_x = floor(f->c0x), base_y = floor(f->c0y);
    const four_floats part_x = four_all((float)(f->c0x - base_x)), part_y = four_all((float)(f->c0y - base_y));
    const four_floats one = four_all(1);
    blur_lens lens;
    int n = 0;
    blur_lens_make(f, &lens);
    for (int g = 0; g < nseg + 8; g++) { /* the segments, then the rows of cells */
        const int centre = g >= nseg, line = centre ? -1 : seg[g].line, outer = !centre && tag_edge_outer(line);
        const int start = centre ? 0 : seg[g].a0, cells = centre ? 8 : seg[g].a1 - start;
        const int count = centre ? 8 : cells * (outer ? NAPA_BLUR_OUTER : NAPA_BLUR_INNER);
        float nx = 0, ny = 0;
        if (!centre) {
            double l[3];
            tag_edge_line(f->G, line, l);
            const double inv = seg[g].sigma / vec_length(l[0], l[1]), mx = l[0] * inv, my = l[1] * inv;
            const double var = V[0] * mx * mx + 2 * V[1] * mx * my + V[2] * my * my;
            const double aside = NAPA_BLUR_ASIDE_SD * sqrt(var > 0.1 ? var : 0.1) * f->inv_s;
            nx = (float)(aside * mx), ny = (float)(aside * my);
        }
        /* The white margin may be narrow: outer edges are read on and inside them. */
        const float ways[6] = {outer ? 0 : -1, outer, !outer, outer ? 0 : -1, outer, !outer};
        /* The points' tag coordinates run along u, or v on a line u = c; x, y and w of their frame points with them. */
        const int run = !centre && line < 9;
        const double still = 0.25 * (centre ? g - nseg + 0.5 : line % 9) - 1, step = 0.25 * cells / count;
        float from[3], by[3];
        for (int c = 0; c < 3; c++) {
            const double *h = f->H + 3 * c;
            from[c] = (float)(h[!run] * still + h[2] + h[run] * (0.25 * start - 1 + 0.5 * step));
            by[c] = (float)(h[run] * step);
        }
        for (int k = 0; k < count; k += 4) {
            const four_floats at = four_of((float)k, (float)(k + 1), (float)(k + 2), (float)(k + 3));
            const four_floats per = four_div(one, four_add_scaled(four_all(from[2]), at, by[2]));
            const four_floats way = four_load(ways + k % 3);
            four_floats x = four_mul(four_add_scaled(four_all(from[0]), at, by[0]), per);
            four_floats y = four_mul(four_add_scaled(four_all(from[1]), at, by[1]), per);
            four_floats e[2] = {four_zero(), four_zero()}, J[4] = {one, four_zero(), four_zero(), one}, fits = one;
            x = four_add_scaled(x, way, nx), y = four_add_scaled(y, way, ny);
            if (f->lens != NULL) {
                blur_lens_row along;
                blur_lens_along(&lens, y, &along);
                fits = blur_lens_at(f, &lens, &along, x, y, e, J);
            }
            /* Pixels from (base_x, base_y), and those nearest. */
            const four_floats px = four_add(four_add_scaled(part_x, x, s), e[0]);
            const four_floats py = four_add(four_add_scaled(part_y, y, s), e[1]);
            const four_floats to_x = blur_nearest(px), to_y = blur_nearest(py);
            const four_floats ex = four_sub(to_x, px), ey = four_sub(to_y, py);
            if (f->lens != NULL) blur_lens_move(J, fits, ex, ey, &x, &y);
            else x = four_add_scaled(x, ex, inv_s), y = four_add_scaled(y, ey, inv_s);
            float fit[4], fx[4], fy[4], col[4], row[4];
            four_store(fit, fits), four_store(fx, x), four_store(fy, y), four_store(col, to_x), four_store(row, to_y);
            for (int i = 0; i < 4 && i < count - k; i++) {
                const double c = base_x + col[i], r = base_y + row[i];
                if (!(fit[i] > 0 && c >= 0 && r >= 0 && c < im->w && r < im->h)) continue;
                blur_put(out, n++, fx[i], fy[i], im->p[(size_t)r * im->stride + (size_t)c], line);
            }
        }
    }
    blur_fill(out, n);
    return n;
}

/* N += J J^T over `count` fours' rows J (BLUR_PARAMS derivatives and the residual), BLUR_BATCH at most: upper triangle
 * row by row. */
static void blur_accumulate(four_floats *NAPA_RESTRICT N, four_floats J[][BLUR_PARAMS + 1], int count) {
    if (count < BLUR_BATCH) {
        for (int p = 0; p < BLUR_PARAMS; p++)
            for (int q = p; q <= BLUR_PARAMS; q++, N++)
                for (int k = 0; k < count; k++) *N = four_add_mul(*N, J[k][p], J[k][q]);
        return;
    }
    for (int p = 0; p < BLUR_PARAMS; p++) {
        const four_floats a = J[0][p], b = J[1][p], c = J[2][p], d = J[3][p];
        for (int q = p; q <= BLUR_PARAMS; q++, N++) {
            const four_floats sum = four_add_mul(four_add_mul(*N, a, J[0][q]), b, J[1][q]);
            *N = four_add_mul(four_add_mul(sum, c, J[2][q]), d, J[3][q]);
        }
    }
}

/* The sums N of a round's fours' rows J once its unknowns have moved by `by`, to first order: their residuals, and so
 * N's last column. Returns the residuals' squares. */
static four_floats blur_carry(four_floats *N, four_floats J[][BLUR_PARAMS + 1], int count,
                              const double by[BLUR_PARAMS]) {
    four_floats squares = four_zero(), pull[BLUR_PARAMS];
    for (int p = 0; p < BLUR_PARAMS; p++) pull[p] = squares;
    for (int i = 0; i < count; i++) {
        four_floats left = J[i][BLUR_PARAMS];
        for (int p = 0; p < BLUR_PARAMS; p++) left = four_add_scaled(left, J[i][p], (float)-by[p]);
        for (int p = 0; p < BLUR_PARAMS; p++) pull[p] = four_add_mul(pull[p], J[i][p], left);
        J[i][BLUR_PARAMS] = left, squares = four_add_mul(squares, left, left);
    }
    for (int p = 0, at = -1; p < BLUR_PARAMS; p++) at += BLUR_PARAMS + 1 - p, N[at] = pull[p];
    return squares;
}

/* Adds a four's part, its row J, to every line's pull and hold: the residuals times, and the sum of squares of, the
 * readings' change per px that the line's axis moves toward its normal. */
static NAPA_FORCE_INLINE void blur_lean(const edge_lines *ls, double s, const blur_four *p, const four_floats *J,
                                        double pull[EDGE_LINES], double hold[EDGE_LINES]) {
    float across[2][4], left[4];
    four_store(across[0], J[2]), four_store(across[1], J[5]), four_store(left, J[BLUR_PARAMS]);
    for (int k = 0; k < 4; k++) {
        const int l = p->line[k];
        if (l < 0) continue;
        const double per_px = (double)across[l >= 9][k] / (ls->inv[l] * s);
        pull[l] += per_px * left[k], hold[l] += per_px * per_px;
    }
}

/* Adds step to the blur covariance V, leaving every direction NAPA_BLUR_LEAST or more: the whole step, or the first of
 * its half, quarter and eighth that does, else the whole step with the direction that falls short raised to it. A
 * shorter step keeps the blur's shape, but from a V already at the limit it may lead nowhere. */
static void blur_spread(double V[3], const double step[3]) {
    const double least = NAPA_BLUR_LEAST - NAPA_BLUR_PIXEL;
    for (double part = 1; part >= NAPA_BLUR_PART; part *= 0.5) {
        const double xx = V[0] + part * step[0], xy = V[1] + part * step[1], yy = V[2] + part * step[2];
        if (!(xx > least && yy > least && (xx - least) * (yy - least) > xy * xy)) continue;
        V[0] = xx, V[1] = xy, V[2] = yy;
        return;
    }
    const double xx = V[0] + step[0], xy = V[1] + step[1], yy = V[2] + step[2], half = 0.5 * (xx - yy);
    const double mean = 0.5 * (xx + yy), apart = sqrt(half * half + xy * xy);
    const double low = mean - apart > least ? mean - apart : least, high = mean + apart > least ? mean + apart : least;
    const double turn = apart > 0 ? 0.5 * (high - low) / apart : 0;
    V[0] = 0.5 * (high + low) + turn * half, V[1] = turn * xy, V[2] = 0.5 * (high + low) - turn * half;
}

/* How far a corner moved from frame point a to b, px; HUGE_VAL when the lens cannot map one. */
static double blur_moved(const edge_frame *f, vec2 a, vec2 b) {
    if (f->lens == NULL) return f->s * vec_length(b.x - a.x, b.y - a.y);
    vec2 p, q;
    if (!tag_edge_pixel(f, a.x, a.y, &p, NULL) || !tag_edge_pixel(f, b.x, b.y, &q, NULL)) return HUGE_VAL;
    return vec_length(q.x - p.x, q.y - p.y);
}

/* The contrast a picture shows of a tag's levels, less what clipping hides. */
static double blur_visible(double dark, double contrast) {
    return fmin(dark + contrast, 255) - fmax(dark, 0);
}

/* The farthest the pixels near a line may put it from its place under blur covariance V, px. */
static double blur_astray(const double V[3]) {
    return fmax(NAPA_BLUR_STRAY_PX, NAPA_BLUR_STRAY_SD * sqrt(V[0] + V[2] + 2 * NAPA_BLUR_PIXEL));
}

/* The homography taking the image over a tag to its lens' plane, corners onto corners: Hq and Hp take the unit square to
 * the tag there. */
static void blur_warp(const double Hq[9], const double Hp[9], double warp[9]) {
    double inverse[9];
    adjugate3(Hq, inverse);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            warp[3 * r + c] = Hp[3 * r] * inverse[c] + Hp[3 * r + 1] * inverse[3 + c] + Hp[3 * r + 2] * inverse[6 + c];
}

/* Fitted corners of a tag whose frame f starts at the given corners, V the blur covariance to start from (px^2), small
 * whether its cells are under NAPA_BLUR_SMALL_CELL_PX; 0 to keep the given ones: a step that cannot be taken, a picture
 * unlike the tag's, or a corner moved too far. */
static NAPA_NOINLINE int fit_tag_blur(const edge_frame *init, const image_view *im, const edge_segment *seg, int nseg,
                                      const napa_detection *d, double black, double white, const double start[3],
                                      int small, vec2 fitted[4], double *noise_px) {
    blur_four pixel[BLUR_MAX_FOURS + 1];
    blur_picture picture;
    blur_picture_make(init, &picture);
    edge_frame f = *init;
    double V[3] = {start[0], start[1], start[2]}, dark = black, contrast = white - black, range = NAPA_BLUR_START_RANGE,
           rms = 0, scale = contrast; /* scale: the contrast rms was measured at */
    double variance = 0; /* of a reading about the fit, with the unknowns fitted taken off the count */
    double slope_x = 0, slope_y = 0; /* the light's change per frame unit, over the light at the frame's centre */
    double uneven = 0; /* variance of the lines' places about the fit beyond what noise explains, px^2 */
    double L[BLUR_PARAMS * BLUR_PARAMS]; /* the last normal equations' Cholesky factor */
    vec2 corner[4];
    const int n = small ? blur_small_pixels(&f, &picture, im, pixel) : blur_pixels(&f, im, seg, nseg, V, pixel);
    const int fours = (n + 3) / 4;
    if (n < BLUR_MIN_PIXELS) return 0;
    double stray = 0; /* farthest a line lies from its place, px (through a lens, of the frame laid over the image),
                       * beyond its standard errors */
    if (!tag_edge_corners(f.G, f.H, corner)) return 0;
    int thin = 1, settled = 0; /* thin: still in the rounds on few pixels */
    four_floats N[BLUR_SUMS], read = four_zero(), kept[BLUR_KEPT][BLUR_PARAMS + 1];
    int carried = 0, nodes = 0; /* unless 0, one four in `carried` has its row in kept, by `nodes` nodes, and its part
                                 * in N and read */
    double taken[BLUR_PARAMS]; /* the last step as taken: blur and tone range may have stopped short */
    for (int round = 0; round < NAPA_BLUR_ROUNDS && !settled; round++) {
        double A[BLUR_PARAMS][BLUR_PARAMS + 1], step[BLUR_PARAMS], pull[EDGE_LINES] = {0}, hold[EDGE_LINES] = {0};
        thin = thin && round < NAPA_BLUR_EARLY;
        const int every = thin ? small ? NAPA_BLUR_THIN_SMALL : NAPA_BLUR_THIN : 1;
        edge_lines ls;
        blur_shape shape;
        tag_edge_lines(f.G, &ls);
        const blur_curve curve = blur_curve_make(range);
        if (!blur_shape_make(V, &f, &ls, &picture, every > 1 ? NAPA_BLUR_THIN_NODES : BLUR_NODES, &shape)) return 0;
        four_floats batch[BLUR_BATCH][BLUR_PARAMS + 1], squares = four_zero();
        int batched = 0, done = 0;
        if (carried && shape.nodes == nodes) {
            squares = blur_carry(N, kept, (fours + carried - 1) / carried, taken);
            for (int i = 0; i < fours; i += carried) blur_lean(&ls, f.s, &pixel[i], kept[i / carried], pull, hold);
        } else {
            carried = 0, read = four_zero();
            for (int k = 0; k < BLUR_SUMS; k++) N[k] = four_zero();
        }
        const int keep = every > 1 && (fours + every - 1) / every <= BLUR_KEPT;
        /* A full round refuses the fit by its residuals, the last one whatever its step, and their squares' sum only
         * grows: past this no pixel left can save it. The hair more covers the rounding of the float division below. */
        const double most = (round < NAPA_BLUR_ROUNDS - 1 ? NAPA_BLUR_FULL_OVER : 1) * NAPA_BLUR_RESIDUAL *
                            blur_visible(dark, contrast);
        const double enough = most * most * n * (1 + 1e-6);
        for (int i = 0; i < fours; i += every) {
            if (carried && i % carried == 0) continue;
            const blur_four *p = &pixel[i];
            four_floats(*rows)[BLUR_PARAMS + 1] = keep ? kept + done : batch, *J = rows[batched], slope, change;
            const four_floats light = blur_pixel_light(&f, &shape, p, J);
            const four_floats v = four_load(p->v);
            const four_floats tone = blur_tone(light, &curve, &slope, &change);
            const four_floats x = four_load(p->x), y = four_load(p->y);
            const four_floats lit = four_add_scaled(four_add_scaled(four_all(1), x, (float)slope_x), y, (float)slope_y);
            const four_floats level = four_add_scaled(four_all((float)dark), tone, (float)contrast);
            const four_floats predicted = four_mul(level, lit);
            /* A clipped pixel says only that its light is past the clip: nothing where the fit has it there already. */
            const four_floats clipped = four_sub(four_least(v, predicted), four_all(NAPA_EDGE_CLIPPED - 0.5f));
            const four_floats counts = four_where(clipped, four_zero(), four_load(p->counts));
            const four_floats gain = four_mul(lit, counts);
            const four_floats scaled = four_mul(four_scaled(slope, (float)contrast), gain);
            for (int k = 0; k < 11; k++) J[k] = four_mul(J[k], scaled);
            J[11] = gain, J[12] = four_mul(tone, gain), J[13] = four_mul(four_scaled(change, (float)contrast), gain);
            J[14] = four_mul(four_mul(level, x), counts), J[15] = four_mul(four_mul(level, y), counts);
            J[BLUR_PARAMS] = four_mul(four_sub(v, predicted), counts);
            squares = four_add_mul(squares, J[BLUR_PARAMS], J[BLUR_PARAMS]), read = four_add(read, counts);
            if (every == 1) blur_lean(&ls, f.s, p, J, pull, hold);
            if (++batched < BLUR_BATCH) continue;
            if (every == 1 && four_total(squares) > enough) return 0;
            blur_accumulate(N, rows, batched), done += batched, batched = 0;
        }
        if (every == 1 && four_total(squares) > enough) return 0;
        blur_accumulate(N, keep ? kept + done : batch, batched);
        const double seen = four_total(read); /* pixels neither clipped nor padding */
        scale = blur_visible(dark, contrast);
        if (!(seen > BLUR_PARAMS) || !(scale >= NAPA_EDGE_MIN_DELTA)) return 0;
        rms = sqrt(four_total(squares) / seen), variance = four_total(squares) / (seen - BLUR_PARAMS);
        const double over = rms / (NAPA_BLUR_RESIDUAL * scale);
        if (every == 1 && over > NAPA_BLUR_FULL_OVER) return 0;
        stray = 0, uneven = 0;
        int held = 0;
        for (int l = 0; l < EDGE_LINES; l++) {
            if (!(hold[l] > 0)) continue;
            const double off = fabs(pull[l]) / hold[l], se = rms / sqrt(hold[l]);
            if (off - NAPA_EDGE_MISFIT_SE * se > stray) stray = off - NAPA_EDGE_MISFIT_SE * se;
            uneven += off * off - se * se, held++;
        }
        uneven = uneven > 0 ? uneven / held : 0;
        for (int p = 0, at = 0; p < BLUR_PARAMS; p++) {
            for (int q = p; q < BLUR_PARAMS; q++) A[p][q] = four_total(N[at++]);
            step[p] = four_total(N[at++]), A[p][p] *= 1 + 1e-9;
        }
        if (!tag_edge_cholesky(&A[0][0], BLUR_PARAMS, L)) return 0;
        tag_edge_forward(L, BLUR_PARAMS, step), tag_edge_back(L, BLUR_PARAMS, step);
        memcpy(taken, step, sizeof taken);
        for (int k = 0; k < 3; k++) taken[8 + k] = -V[k];
        taken[13] = -range;
        for (int p = 0; p < 8; p++) f.G[p] += step[p];
        blur_spread(V, &step[8]);
        const double tone = step[13] < NAPA_BLUR_RANGE_STEP ? step[13] : NAPA_BLUR_RANGE_STEP;
        dark += step[11], contrast += step[12], slope_x += step[14], slope_y += step[15];
        range += tone > -NAPA_BLUR_RANGE_STEP ? tone : -NAPA_BLUR_RANGE_STEP;
        range = range < NAPA_BLUR_TONE ? range > -NAPA_BLUR_TONE ? range : -NAPA_BLUR_TONE : NAPA_BLUR_TONE;
        for (int k = 0; k < 3; k++) taken[8 + k] += V[k];
        taken[13] += range;
        const vec2 was[4] = {corner[0], corner[1], corner[2], corner[3]};
        if (!(contrast >= NAPA_EDGE_MIN_DELTA) || !tag_edge_inverse(f.G, f.H) || !tag_edge_corners(f.G, f.H, corner))
            return 0;
        double by_most = 0;
        for (int k = 0; k < 4; k++) {
            const double by = blur_moved(&f, was[k], corner[k]);
            if (by > by_most) by_most = by;
        }
        const int toned = fabs(taken[13]) <= NAPA_BLUR_RANGE_SETTLED;
        /* Lines may seem astray only because the tone curve is still on its way. */
        if (every == 1) settled = by_most <= NAPA_BLUR_SETTLED_PX && (toned || stray <= blur_astray(V));
        else if (by_most <= NAPA_BLUR_THIN_CLOSE_PX && over <= 1) thin = 0; /* on to every pixel */
        /* A step may move pixels into or out of the clip, which no first-order change tells: not where the tag's light
         * level clips. Elsewhere a few may still, under glare or a slope of the light. */
        const double spread = fmax(fabs(taken[8]), fmax(fabs(taken[9]), fabs(taken[10])));
        carried = keep && !thin && by_most <= NAPA_BLUR_CARRY_PX && toned && white < NAPA_EDGE_CLIPPED &&
                          spread <= NAPA_BLUR_CARRY_SPREAD * (V[0] + V[2] + 2 * NAPA_BLUR_PIXEL) ? every : 0;
        nodes = shape.nodes;
        /* Few pixels already tell most fits the checks below refuse, before the full rounds, which cost the most. */
        if (every > 1 && (!thin || round == NAPA_BLUR_EARLY - 1) &&
            (by_most > NAPA_BLUR_THIN_FAR_PX || (by_most <= NAPA_BLUR_THIN_NEAR_PX && over > NAPA_BLUR_THIN_OVER)))
            return 0;
    }
    /* rms, scale and stray describe the corners before the last full round's step, which moved none of them past
     * NAPA_BLUR_SETTLED_PX: one more pass over the pixels to measure them after it would cost about 40% more. */
    if (!settled || !(rms <= NAPA_BLUR_RESIDUAL * scale) || !(stray <= blur_astray(V))) return 0;
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &fitted[k], NULL)) return 0;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= NAPA_BLUR_MOVE_PX))
            return 0;
    }
    const double shared = small ? 1 : NAPA_NOISE_SHARED; /* small cells' pixels are read once */
    const double noise = tag_edge_noise(&f, L, BLUR_PARAMS, shared * variance);
    *noise_px = sqrt(noise * noise + uneven); /* a shadow or glare pulls lines apart that the residuals hardly show */
    return 1;
}

/* The whole-tag fit's starting blur covariance V, px^2, from the probes' edge-width covariance cov (zero when they
 * failed) and widest edge, and the ordinary sides' edge width, px. Probes along two side directions leave the
 * covariance's third direction loosely held: one far wider than the edges measured starts from the ordinary sides'
 * round blur instead, and the cross term is clamped to keep it positive definite (refusing those instead loses
 * near-diagonal streaks). */
static void blur_start(const double cov[3], double widest, double width, double V[3]) {
    for (int k = 0; k < 3; k++) V[k] = cov[k] / NAPA_EDGE_WIDTH_VARIANCE;
    const double most = 0.95 * sqrt(fabs(V[0] * V[2])), cap = 4 * widest * widest / NAPA_EDGE_WIDTH_VARIANCE;
    if (!(V[0] > 0.3 && V[2] > 0.3 && V[0] <= cap && V[2] <= cap && V[1] == V[1]))
        V[0] = V[2] = width * width / NAPA_EDGE_WIDTH_VARIANCE, V[1] = 0;
    else if (fabs(V[1]) > most) V[1] = V[1] < 0 ? -most : most;
}

/* Fitted corners of a decoded tag36h11 tag in its own corner order, or 0 to keep the given ones: from its edges one by
 * one, else, where the blur is wide against the cells or the cells are small, from its whole picture. width: the
 * ordinary sides' edge width, px, for tags whose outer edges are too cluttered to probe. curved: the tag was read as
 * bent paper, which the whole picture, flat by design and without a straightness check of its own, does not describe.
 * turned: scratch. noise_px: standard deviation of the fitted corners' coordinates. */
static NAPA_NOINLINE int fit_tag_edges(const family_layout *L, const image_view *im, const napa_detection *d,
                                       double black, double white, int min_contrast, double width, int curved,
                                       byte_buffer *turned, vec2 fitted[4], double *noise_px) {
    edge_frame f, over;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    double warp[9], q[8], cov[3], axis[2], widest = 0;
    vec2 norm[4], corner[4];
    lens_frame lens;
    const double min_delta = 0.5 * min_contrast > NAPA_EDGE_MIN_DELTA ? 0.5 * min_contrast : NAPA_EDGE_MIN_DELTA;
    memcpy(q, d->corners, sizeof q);
    if (!tag_edge_frame(q, &f, norm) || !tag_edge_corners(f.G, f.H, corner)) return 0;
    f.lens = NULL;
    if (im->lens != NULL) {
        const vec2 in[4] = {{q[0], q[1]}, {q[2], q[3]}, {q[4], q[5]}, {q[6], q[7]}};
        edge_frame pf;
        vec2 plane[4], pn[4];
        double Hp[9], Hq[9];
        if (!lens_frame_build(im->lens, in, &lens, plane)) return 0;
        for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
        if (!tag_edge_frame(q, &pf, pn) || !tag_edge_corners(pf.G, pf.H, corner)) return 0;
        square_to_quad(plane, Hp), square_to_quad(in, Hq);
        if (lens_departure(&lens, Hp, Hq) >= NAPA_EDGE_LENS_STRAIGHT_PX) {
            over = f;
            blur_warp(Hq, Hp, warp);
            f = pf;
            tag_edge_through(&f, &lens, NULL);
            memcpy(norm, pn, sizeof norm);
        }
    }
    tag_edge_template(L, d->id, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    const double cell = 0.25 * f.s; /* 2 s: the mean side, px (in the lens' plane with a lens, about px near the tag) */
    const int probed = tag_edge_width_model(&f, im, black, white, width, cov);
    if (probed) {
        /* Edge widths across the centre lines u = 4 and v = 4, at the tag centre. */
        for (int k = 0; k < 2; k++) {
            double l[3];
            edge_ray r;
            tag_edge_line(f.G, 4 + 9 * k, l);
            const double N = vec_length(l[0], l[1]);
            if (!tag_edge_ray(&f, f.H[2], f.H[5], l[0] / N, l[1] / N, &r)) return 0;
            axis[k] = tag_edge_width(cov, r.nx, r.ny);
            if (axis[k] > widest) widest = axis[k];
        }
    } else cov[0] = cov[1] = cov[2] = 0;
    const int small = cell < NAPA_BLUR_SMALL_CELL_PX;
    /* The whole picture may do where the edges do not. */
    int whole = small || !probed || widest > NAPA_EDGE_BLUR_CELLS * cell;
    if (cell >= NAPA_EDGE_MIN_CELL_PX && probed && widest <= NAPA_EDGE_LINES_CELLS * cell &&
        fit_tag_lines(&f, norm, im, seg, nseg, d, black, white, axis, min_delta, turned, &whole, fitted, noise_px))
        return 1;
    if (!whole || curved) return 0;
    if (f.lens != NULL) {
        memcpy(over.colour, f.colour, sizeof over.colour);
        f = over;
        tag_edge_through(&f, &lens, warp);
    }
    double V[3];
    blur_start(cov, widest, width, V);
    return fit_tag_blur(&f, im, seg, nseg, d, black, white, V, small, fitted, noise_px);
}
