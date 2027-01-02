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
 * does in the image. Callers leave out tags read as curved. Its light and the normal equations run four floats at a
 * time (lanes.c), the rest is scalar doubles; fixed counts and order; libm as tag_edges.c, and portable_exp for exp. */

#define NAPA_BLUR_MIN_CELL_PX 1.5  /* smallest cell of a tag tried, px */
#define NAPA_BLUR_SMALL_CELL_PX 4  /* cells under this are small: too few pixels to sample along every edge */
#define NAPA_BLUR_MARGIN 0.25      /* small cells: how far past the outer edges pixels are read, cells, ... */
#define NAPA_BLUR_NEAR_PX 0.7      /* ... and how far from an edge, px. Flat light in between says little of where the
                                    * tag is, and glare there misleads */
#define NAPA_BLUR_OUTER 8          /* pixels per cell along an outer edge ... */
#define NAPA_BLUR_INNER 4          /* ... and an interior one, in turn on it and either side of it */
#define NAPA_BLUR_ASIDE_SD 0.8     /* how far aside, in blur sds across the edge */
#define NAPA_BLUR_ROUNDS 6         /* most Gauss-Newton steps ... */
#define NAPA_BLUR_EARLY 4          /* ... of which this many at most may read one pixel in NAPA_BLUR_THIN */
#define NAPA_BLUR_NODE_SD 2.5      /* streak length per node of its sum, in sds of the Gaussian */
#define NAPA_BLUR_STREAK 1         /* least streak variance, over the Gaussian's: less is no streak */
#define NAPA_BLUR_GAMMA (1 / 2.2)  /* the camera's encoding power, sRGB-like */
#define NAPA_BLUR_REACH 2.6f       /* sds from a line past which it is all one side (0.5%) */
#define NAPA_BLUR_ROUND 0.15f      /* correlation under which a grid corner's chance takes the series' first terms */
#define NAPA_BLUR_TONE 6           /* largest log ratio of light to dark taken from the tone curve */
#define NAPA_BLUR_RESIDUAL 0.085   /* largest rms residual, over the tag's contrast */
#define NAPA_BLUR_MOVE_PX 1.5      /* largest corner move kept */
#define NAPA_BLUR_THIN 5           /* the first rounds read one pixel in this many ... */
#define NAPA_BLUR_THIN_NODES 4     /* ... with at most this many streak nodes ... */
#define NAPA_BLUR_THIN_SETTLED_PX 0.05 /* ... until a round moves no corner further */
#define NAPA_BLUR_SETTLED_PX 0.2   /* a full round that moves no corner further ends the fit; a fit that never gets
                                    * there is refused */
#define NAPA_BLUR_THIN_OVER 1.1    /* rms over its limit that refuses the fit after the last thin round, ... */
#define NAPA_BLUR_THIN_NEAR_PX 0.3 /* ... if that moved no corner further: a fit still on its way reads worse */
#define NAPA_BLUR_THIN_FAR_PX 1.0  /* a move in the last thin round that refuses it too: two more will not settle it */
#define NAPA_BLUR_FULL_OVER 1.3    /* rms over its limit that refuses the fit in any full round */
#define NAPA_BLUR_STRAY_PX 0.2     /* farthest the pixels near a line put its axis from its place, beyond their standard
                                    * errors (lines within the blur of it share the pull) */
#define NAPA_BLUR_STRAY_SD 0.02    /* ... or this share of the blur's rms radius, a pixel's included, if farther */
#define NAPA_BLUR_START_RANGE 2.0  /* tone range to start from: a camera's sRGB-like curve over a tag's levels */
#define NAPA_BLUR_RANGE_STEP 2.0   /* largest tone range step */
#define NAPA_BLUR_STRAIGHT 0.03    /* tone range under which the curve is its first-order bend */
#define NAPA_BLUR_LEAST 0.03       /* least variance, a pixel's width included, a step leaves the blur, px^2 */
#define NAPA_BLUR_PART 0.1        /* least part of a step taken before raising a direction instead */
#define NAPA_BLUR_PIXEL (1.0 / 12) /* variance of a pixel's width, px^2 */
#define NAPA_BLUR_FOLD 0.25        /* least of a lens' two stretches at a pixel read, over the other: near a fold it
                                    * falls to 0, and the slope no longer tells where a neighbouring pixel lies */

enum {
    BLUR_PARAMS = EDGE_MAX_PARAMS, /* G 8, covariance xx, xy, yy, dark level, contrast, tone range, light's slope */
    BLUR_NODES = 9,
    BLUR_BATCH = 4, /* pixel fours per update of the normal equations */
    BLUR_MAX_FOURS = (4 * 8 * NAPA_BLUR_OUTER + 2 * 7 * 8 * NAPA_BLUR_INNER + 64) / 4, /* small cells need fewer */
    BLUR_MIN_PIXELS = 150
};

/* Four pixels, neighbours along one edge where they can be: frame points and readings, and the tag lines they were
 * placed on, -1 for a cell's centre. counts: 0 for the places the last four has no pixel for. */
typedef struct {
    float x[4], y[4], v[4], counts[4];
    int line[4];
} blur_four;

/* The blur a step works with: every line's sd across it, every grid corner's correlation of the two, and the streak's
 * nodes: count, its length and unit direction; and what blur_light needs of them, made once per step. */
typedef struct {
    float z[EDGE_LINES][3];      /* a frame point's distance from the line in its sds: z . (x, y, 1) */
    float per_sd[EDGE_LINES];    /* 1 / sd */
    float along[EDGE_LINES];     /* the line's axis' move per px of the line, over its sd */
    float frame_sd[EDGE_LINES];  /* sd in frame units */
    float n[EDGE_LINES][2];      /* unit normal */
    float spread[EDGE_LINES][3]; /* a line's light derivative in the covariance, per z times density */
    float rho[9][9], rest[9][9]; /* rest = 1 / sqrt(1 - rho^2) */
    float corner[9][9][3];       /* a grid corner's derivative in the covariance, per joint density */
    float t[BLUR_NODES], dx[BLUR_NODES], dy[BLUR_NODES]; /* nodes' place on the streak, offsets */
    double length, ex, ey;
    float reach[2]; /* NAPA_BLUR_REACH of the widest sds across each axis' lines, frame units */
    unsigned steps[EDGE_LINES]; /* where the picture steps across a line: bit a + 1 for cell a, from -1, along it */
    int nodes;
} blur_shape;

/* What the picture steps by across line l beside cells a (along the line, from -1): light past it less light before. */
static int blur_step(const edge_frame *f, int l, int a) {
    return l < 9 ? f->colour[a + 1][l + 1] - f->colour[a + 1][l] : f->colour[l - 8][a + 1] - f->colour[l - 9][a + 1];
}

/* The second difference of the colours about grid corner (i, j). */
static int blur_turn(const edge_frame *f, int i, int j) { return blur_step(f, i, j) - blur_step(f, i, j - 1); }

static int blur_shape_make(const double V[3], const edge_frame *f, const edge_lines *ls, int most, blur_shape *b) {
    const double half = 0.5 * (V[0] + V[2]), diff = 0.5 * (V[0] - V[2]), R = vec_length(diff, V[1]);
    const double round = half - R > NAPA_EDGE_START_BLUR ? half - R : NAPA_EDGE_START_BLUR, streak = half + R - round;
    double W[3] = {V[0] + NAPA_BLUR_PIXEL, V[1], V[2] + NAPA_BLUR_PIXEL}, per_sd[EDGE_LINES];
    b->nodes = 1, b->length = 0, b->ex = 1, b->ey = 0;
    if (streak > NAPA_BLUR_STREAK * (round + NAPA_BLUR_PIXEL)) {
        const double c = sqrt(0.5 * (1 + diff / R)), s = sqrt(0.5 * (1 - diff / R));
        b->ex = c, b->ey = V[1] < 0 ? -s : s, b->length = sqrt(12 * streak);
        const double n = ceil(b->length / (NAPA_BLUR_NODE_SD * sqrt(round + NAPA_BLUR_PIXEL)));
        b->nodes = n < most ? n > 2 ? (int)n : 2 : most;
        /* Each node stands for its share of the streak's length. */
        const double share = streak / (b->nodes * b->nodes);
        W[0] = round + NAPA_BLUR_PIXEL + share * b->ex * b->ex, W[1] = share * b->ex * b->ey;
        W[2] = round + NAPA_BLUR_PIXEL + share * b->ey * b->ey;
    }
    for (int l = 0; l < EDGE_LINES; l++) {
        const double *m = ls->n[l], var = W[0] * m[0] * m[0] + 2 * W[1] * m[0] * m[1] + W[2] * m[1] * m[1];
        if (!(var > 0.02)) return 0;
        const double sd = sqrt(var), per = 1 / sd, half_vv = -0.5 * per * per;
        per_sd[l] = per;
        const float reach = (float)(NAPA_BLUR_REACH * sd * f->inv_s);
        if (l % 9 == 0 || reach > b->reach[l / 9]) b->reach[l / 9] = reach;
        b->steps[l] = 0;
        for (int a = -1; a <= 8; a++) b->steps[l] |= (unsigned)(blur_step(f, l, a) != 0) << (a + 1);
        b->per_sd[l] = (float)per, b->frame_sd[l] = (float)(sd * f->inv_s);
        b->along[l] = (float)(ls->inv[l] * f->s * per);
        for (int k = 0; k < 3; k++) b->z[l][k] = (float)(m[k] * f->s * per);
        b->n[l][0] = (float)m[0], b->n[l][1] = (float)m[1];
        b->spread[l][0] = (float)(half_vv * m[0] * m[0]), b->spread[l][1] = (float)(2 * half_vv * m[0] * m[1]);
        b->spread[l][2] = (float)(half_vv * m[1] * m[1]);
    }
    for (int k = 0; k < b->nodes; k++) {
        const double t = (k + 0.5) / b->nodes - 0.5, step = t * b->length * f->inv_s;
        b->t[k] = (float)t, b->dx[k] = (float)(step * b->ex), b->dy[k] = (float)(step * b->ey);
    }
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++) {
            if (!blur_turn(f, i, j)) continue;
            const double *m = ls->n[i], *n = ls->n[9 + j], pi = per_sd[i], pj = per_sd[9 + j];
            const double cov = W[0] * m[0] * n[0] + W[1] * (m[0] * n[1] + m[1] * n[0]) + W[2] * m[1] * n[1];
            const double rho = cov * pi * pj;
            if (!(fabs(rho) < 0.95)) return 0;
            b->rho[i][j] = (float)rho, b->rest[i][j] = (float)(1 / sqrt(1 - rho * rho));
            /* The derivative in a covariance is the joint density times half the second differences of position. */
            const double mn = pi * pj, mm = -0.5 * rho * pi * pi, nn = -0.5 * rho * pj * pj;
            b->corner[i][j][0] = (float)(mn * m[0] * n[0] + mm * m[0] * m[0] + nn * n[0] * n[0]);
            b->corner[i][j][1] =
                (float)(mn * (m[0] * n[1] + m[1] * n[0]) + 2 * (mm * m[0] * m[1] + nn * n[0] * n[1]));
            b->corner[i][j][2] = (float)(mn * m[1] * n[1] + mm * m[1] * m[1] + nn * n[1] * n[1]);
        }
    return 1;
}

/* Frame points (x, y)'s distances from line l, in sds of the blur across it. */
static NAPA_FORCE_INLINE four_floats blur_distance(const blur_shape *b, int l, four_floats x, four_floats y) {
    return four_add(four_add_scaled(four_scaled(x, b->z[l][0]), y, b->z[l][1]), four_all(b->z[l][2]));
}

/* Where four pixels lie in the tag: per axis, the least and most of their cell coordinates, and cells per frame unit in
 * x and in y at the first. */
typedef struct {
    float low[2], high[2], by[2][2];
} blur_place;

static NAPA_FORCE_INLINE void blur_find(const edge_frame *f, four_floats x, four_floats y, blur_place *at) {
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
    }
}

/* Light, 0 to 1, at frame points (x, y), which lie as `at` says moved by (dx, dy), under one node's Gaussian, added to
 * *light, with its derivatives: J[0, 8) in G and J[8, 11) in the Gaussian's covariance, and gx, gy in the point, per
 * px, where there are more nodes. Each axis' lines within NAPA_BLUR_REACH sds of any of the points form a window; the
 * picture is the colour before both windows, plus a step per line, plus at every grid corner the second difference of
 * the colours times the chance that correlated normals pass both its lines. */
static NAPA_FORCE_INLINE void blur_light(const edge_frame *f, const blur_shape *b, const blur_place *at, four_floats x,
                                         four_floats y, float dx, float dy, four_floats *light, four_floats J[11],
                                         four_floats *gx, four_floats *gy) {
    four_floats z[EDGE_LINES], area[EDGE_LINES], density[EDGE_LINES], g[EDGE_LINES];
    int from[2], to[2], lines[2][9], count[2] = {0, 0}; /* the lines of each window that the picture steps across */
    for (int axis = 0; axis < 2; axis++) {
        const float *by = at->by[axis], moved = by[0] * dx + by[1] * dy;
        const float reach = b->reach[axis] * (float)vec_length(by[0], by[1]);
        const float low = at->low[axis] + moved - reach, high = at->high[axis] + moved + reach;
        /* Lines after `low` up to `high`. */
        from[axis] = low < 0 ? 0 : low < 9 ? (int)low + 1 : 9, to[axis] = high < 0 ? 0 : high < 8 ? (int)high + 1 : 9;
        if (from[axis] > to[axis]) from[axis] = to[axis];
    }
    for (int axis = 0; axis < 2; axis++) {
        const unsigned beside = ((2u << (to[!axis] - from[!axis])) - 1) << from[!axis];
        for (int l = 9 * axis + from[axis]; l < 9 * axis + to[axis]; l++) {
            if (!(b->steps[l] & beside)) continue;
            z[l] = blur_distance(b, l, x, y), area[l] = four_normal(z[l], &density[l]);
            /* A window's line may lie far from three of its pixels, where powers of z outgrow any density but 0. */
            density[l] = four_where(four_sub(four_all(NAPA_NORMAL_FAR), four_size(z[l])), density[l], four_zero());
            lines[axis][count[axis]++] = l;
        }
    }
    const int u0 = from[0], v0 = from[1];
    four_floats xx = J[8], xy = J[9], yy = J[10], sum = four_all(f->colour[v0][u0]);
    for (int axis = 0; axis < 2; axis++)
        for (int k = 0; k < count[axis]; k++) {
            const int l = lines[axis][k];
            const float step = (float)blur_step(f, l, (axis ? u0 : v0) - 1);
            sum = four_add_scaled(sum, area[l], step), g[l] = four_scaled(density[l], step);
        }
    for (int ki = 0; ki < count[0]; ki++)
        for (int kl = 0; kl < count[1]; kl++) {
            const int i = lines[0][ki], l = lines[1][kl], j = l - 9, c = blur_turn(f, i, j);
            if (!c) continue;
            /* Phi2(p, q; r) = Phi(p) Phi(q) + phi(p) phi(q) (r + r^2 p q / 2 + r^3 (p^2 - 1) (q^2 - 1) / 6 + ...). */
            const four_floats p = z[i], q = z[l], pq = four_mul(p, q), both = four_mul(density[i], density[l]);
            const four_floats one = four_all(1);
            const float r = b->rho[i][j];
            four_floats series = four_scaled(four_add_scaled(one, pq, 0.5f * r), r), given_p, given_q, peak;
            if (r < NAPA_BLUR_ROUND && r > -NAPA_BLUR_ROUND) {
                given_p = four_sub(area[l], four_mul(four_scaled(p, r), density[l]));
                given_q = four_sub(area[i], four_mul(four_scaled(q, r), density[i]));
                peak = four_mul(both, four_add_scaled(one, pq, r));
            } else {
                const four_floats pp = four_mul(p, p), qq = four_mul(q, q);
                const four_floats third = four_mul(four_sub(pp, one), four_sub(qq, one));
                const four_floats fourth = four_mul(pq, four_mul(four_sub(pp, four_all(3)), four_sub(qq, four_all(3))));
                const four_floats fifth = four_mul(four_add(four_mul(four_sub(pp, four_all(6)), pp), four_all(3)),
                                                   four_add(four_mul(four_sub(qq, four_all(6)), qq), four_all(3)));
                const float r3 = r * r * r, rest = b->rest[i][j];
                four_floats dens, unused;
                series = four_add_scaled(series, third, r3 * (1.0f / 6));
                series = four_add_scaled(series, fourth, r3 * r * (1.0f / 24));
                series = four_add_scaled(series, fifth, r3 * r * r * (1.0f / 120));
                given_p = four_normal(four_scaled(four_sub(q, four_scaled(p, r)), rest), &dens);
                given_q = four_normal(four_scaled(four_sub(p, four_scaled(q, r)), rest), &unused);
                peak = four_scaled(four_mul(density[i], dens), rest);
            }
            const float turn = (float)c, *k = b->corner[i][j];
            sum = four_add_scaled(sum, four_add_mul(four_mul(area[i], area[l]), both, series), turn);
            g[i] = four_add_scaled(g[i], four_mul(density[i], given_p), turn);
            g[l] = four_add_scaled(g[l], four_mul(density[l], given_q), turn);
            xx = four_add_scaled(xx, peak, turn * k[0]), xy = four_add_scaled(xy, peak, turn * k[1]);
            yy = four_add_scaled(yy, peak, turn * k[2]);
        }
    *light = four_add(*light, sum);
    four_floats j6 = J[6], j7 = J[7], px = four_zero(), py = px;
    for (int axis = 0; axis < 2; axis++) {
        four_floats *to_axis = J + 3 * axis, j0 = to_axis[0], j1 = to_axis[1], j2 = to_axis[2];
        for (int n = 0; n < count[axis]; n++) {
            const int l = lines[axis][n];
            const float *m = b->n[l], tau = (float)(l - 9 * axis - 4) * 0.25f, *k = b->spread[l];
            const four_floats along = four_scaled(g[l], b->along[l]), zg = four_mul(z[l], g[l]);
            const four_floats dist = four_scaled(z[l], b->frame_sd[l]);
            const four_floats a0 = four_mul(four_sub(x, four_scaled(dist, m[0])), along);
            const four_floats a1 = four_mul(four_sub(y, four_scaled(dist, m[1])), along);
            j0 = four_add(j0, a0), j1 = four_add(j1, a1), j2 = four_add(j2, along);
            j6 = four_add_scaled(j6, a0, -tau), j7 = four_add_scaled(j7, a1, -tau);
            xx = four_add_scaled(xx, zg, k[0]), xy = four_add_scaled(xy, zg, k[1]), yy = four_add_scaled(yy, zg, k[2]);
            if (b->nodes == 1) continue;
            px = four_add_scaled(px, g[l], b->per_sd[l] * m[0]), py = four_add_scaled(py, g[l], b->per_sd[l] * m[1]);
        }
        to_axis[0] = j0, to_axis[1] = j1, to_axis[2] = j2;
    }
    J[6] = j6, J[7] = j7, J[8] = xx, J[9] = xy, J[10] = yy, *gx = px, *gy = py;
}

/* The light at four pixels, all nodes' mean, with its derivatives J[0, 11) as above, the covariance now the whole
 * blur's: turning or stretching the streak moves the nodes. */
static NAPA_FORCE_INLINE four_floats blur_pixel_light(const edge_frame *f, const blur_shape *b, const blur_four *p,
                                                      four_floats J[11]) {
    const four_floats x = four_load(p->x), y = four_load(p->y);
    four_floats light = four_zero(), stretch = light, turn = light;
    const float ex = (float)b->ex, ey = (float)b->ey;
    for (int k = 0; k < 11; k++) J[k] = light;
    blur_place at;
    blur_find(f, x, y, &at);
    for (int k = 0; k < b->nodes; k++) {
        const float t = b->t[k];
        four_floats gx, gy;
        blur_light(f, b, &at, four_add(x, four_all(b->dx[k])), four_add(y, four_all(b->dy[k])), b->dx[k], b->dy[k],
                   &light, J, &gx, &gy);
        stretch = four_add_scaled(four_add_scaled(stretch, gx, t * ex), gy, t * ey);
        turn = four_add_scaled(four_add_scaled(turn, gy, t * ex), gx, -t * ey);
    }
    if (b->nodes == 1) return light;
    const float mean = 1.0f / (float)b->nodes, share = mean * mean;
    for (int k = 0; k < 11; k++) J[k] = four_scaled(J[k], mean);
    /* Variance along the streak, across it (which widens the Gaussian and shortens the streak), and covariance. Turning
     * the streak turns both the nodes' places and each node's share of its covariance. */
    const four_floats xx = J[8], xy = J[9], yy = J[10];
    const four_floats shared = four_add_scaled(four_add_scaled(four_scaled(xx, ex * ex), xy, ex * ey), yy, ey * ey);
    const four_floats along = four_add_scaled(four_scaled(shared, share), stretch, (float)(6 * mean / b->length));
    const four_floats across = four_sub(four_add(xx, yy), along);
    const four_floats turned = four_add_scaled(four_scaled(xy, ex * ex - ey * ey), four_sub(yy, xx), 2 * ex * ey);
    const four_floats both = four_add_scaled(four_scaled(turned, share), turn, (float)(12 * mean / b->length));
    J[8] = four_add_scaled(four_add_scaled(four_scaled(along, ex * ex), across, ey * ey), both, -ex * ey);
    J[9] = four_add_scaled(four_scaled(four_sub(along, across), 2 * ex * ey), both, ex * ex - ey * ey);
    J[10] = four_add_scaled(four_add_scaled(four_scaled(along, ey * ey), across, ex * ex), both, ex * ey);
    return four_scaled(light, mean);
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

/* The pixel nearest frame point (x, y) moved (dx, dy) px, and that pixel's own frame point, by the lens' slope there:
 * a rounding is too short for its curve to matter, short of a fold. 0 when the lens cannot map it or nearly folds
 * there. */
static int blur_pixel_at(const edge_frame *f, double x, double y, double dx, double dy, double *px, double *py,
                         float *fx, float *fy) {
    if (f->lens == NULL) {
        *px = floor(f->c0x + f->s * x + dx + 0.5), *py = floor(f->c0y + f->s * y + dy + 0.5);
        *fx = (float)((*px - f->c0x) * f->inv_s), *fy = (float)((*py - f->c0y) * f->inv_s);
        return 1;
    }
    double J[4];
    vec2 p;
    x += dx * f->inv_s, y += dy * f->inv_s;
    if (!tag_edge_pixel(f, x, y, &p, J)) return 0;
    /* Stretches a >= b: det = a b and squares = a^2 + b^2, so b / a >= r where det (1 + r^2) >= r squares. */
    const double det = J[0] * J[3] - J[1] * J[2], squares = J[0] * J[0] + J[1] * J[1] + J[2] * J[2] + J[3] * J[3];
    if (!(det > 0 && det * (1 + NAPA_BLUR_FOLD * NAPA_BLUR_FOLD) >= NAPA_BLUR_FOLD * squares)) return 0;
    *px = floor(p.x + 0.5), *py = floor(p.y + 0.5);
    const double ex = *px - p.x, ey = *py - p.y;
    *fx = (float)(x + (J[3] * ex - J[1] * ey) / det), *fy = (float)(y + (J[0] * ey - J[2] * ex) / det);
    return 1;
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

/* The pixels of a tag with small cells near its edges and at its cells' centres, each once: places along the edges, as
 * below, would share pixels, and the fit would think it knew more than it does. 0 when they do not fit. */
static int blur_small_pixels(const edge_frame *f, const image_view *im, blur_four *out) {
    const double least = -NAPA_BLUR_MARGIN, most = 8 + NAPA_BLUR_MARGIN, cell = 0.25 * f->s;
    double left = HUGE_VAL, top = HUGE_VAL, right = -HUGE_VAL, bottom = -HUGE_VAL;
    int n = 0;
    for (int k = 0; k < 4; k++) {
        double x, y;
        tag_edge_point(f->H, k & 1 ? most : least, k & 2 ? most : least, &x, &y);
        x = f->c0x + f->s * x, y = f->c0y + f->s * y;
        left = fmin(left, x), right = fmax(right, x), top = fmin(top, y), bottom = fmax(bottom, y);
    }
    /* One pixel more: a lens moves them a little from where the frame has them. */
    left = fmax(floor(left) - 1, 0), right = fmin(ceil(right) + 1, im->w - 1);
    top = fmax(floor(top) - 1, 0), bottom = fmin(ceil(bottom) + 1, im->h - 1);
    for (double y = top; y <= bottom; y++)
        for (double x = left; x <= right; x++) {
            double px, py, at[2];
            float fx, fy;
            if (!blur_pixel_at(f, (x - f->c0x) * f->inv_s, (y - f->c0y) * f->inv_s, 0, 0, &px, &py, &fx, &fy) ||
                px != x || py != y) continue;
            const double w = 4 / (f->G[6] * fx + f->G[7] * fy + f->G[8]);
            at[0] = 4 + w * (f->G[0] * fx + f->G[1] * fy + f->G[2]);
            at[1] = 4 + w * (f->G[3] * fx + f->G[4] * fy + f->G[5]);
            if (!(at[0] > least && at[0] < most && at[1] > least && at[1] < most)) continue;
            double nearest = NAPA_BLUR_NEAR_PX;
            int line = -1, centre = 1;
            for (int axis = 0; axis < 2; axis++) {
                const double to = floor(at[axis] + 0.5), off = cell * fabs(at[axis] - to);
                const int l = 9 * axis + (int)to;
                if (off <= nearest && blur_step(f, l, (int)floor(at[!axis]))) nearest = off, line = l;
                centre &= 0.5 * cell - off <= 0.5;
            }
            if (line < 0 && !centre) continue;
            if (n == 4 * BLUR_MAX_FOURS) return 0;
            blur_put(out, n++, fx, fy, im->p[(size_t)y * im->stride + (size_t)x], line);
        }
    blur_fill(out, n);
    return n;
}

/* Pixels along every edge, on it and NAPA_BLUR_ASIDE_SD blur sds either side in turn (outer edges: on and inside), and
 * at the cells' centres. */
static int blur_pixels(const edge_frame *f, const image_view *im, const edge_segment *seg, int nseg, const double V[3],
                       blur_four *out) {
    int n = 0;
    for (int g = 0; g < nseg + 64; g++) {
        const int centre = g >= nseg, cell = g - nseg, outer = !centre && tag_edge_outer(seg[g].line);
        const int cells = centre ? 1 : seg[g].a1 - seg[g].a0;
        const int count = centre ? 1 : cells * (outer ? NAPA_BLUR_OUTER : NAPA_BLUR_INNER);
        double nx = 0, ny = 0, aside = 0;
        if (!centre) {
            double l[3];
            tag_edge_line(f->G, seg[g].line, l);
            const double inv = seg[g].sigma / vec_length(l[0], l[1]);
            nx = l[0] * inv, ny = l[1] * inv;
            const double var = V[0] * nx * nx + 2 * V[1] * nx * ny + V[2] * ny * ny;
            aside = NAPA_BLUR_ASIDE_SD * sqrt(var > 0.1 ? var : 0.1);
        }
        for (int k = 0; k < count; k++) {
            double x, y;
            if (centre) tag_edge_point(f->H, cell % 8 + 0.5, cell / 8 + 0.5, &x, &y);
            else tag_edge_on_line(f->H, seg[g].line, seg[g].a0 + cells * (k + 0.5) / count, &x, &y);
            /* The white margin may be narrow: outer edges are read on and inside them. */
            const double off = centre ? 0 : aside * (outer ? k % 3 == 1 : k % 3 - 1);
            double px, py;
            float fx, fy;
            if (!blur_pixel_at(f, x, y, off * nx, off * ny, &px, &py, &fx, &fy)) continue;
            if (!(px >= 0 && py >= 0 && px < im->w && py < im->h)) continue;
            blur_put(out, n++, fx, fy, im->p[(size_t)py * im->stride + (size_t)px], centre ? -1 : seg[g].line);
        }
    }
    blur_fill(out, n);
    return n;
}

/* N += J J^T over a batch of fours' rows J (BLUR_PARAMS derivatives and the residual), upper triangle row by row. */
static void blur_accumulate(four_floats *NAPA_RESTRICT N, four_floats J[BLUR_BATCH][BLUR_PARAMS + 1]) {
    for (int p = 0; p < BLUR_PARAMS; p++) {
        const four_floats a = J[0][p], b = J[1][p], c = J[2][p], d = J[3][p];
        for (int q = p; q <= BLUR_PARAMS; q++, N++) {
            const four_floats sum = four_add_mul(four_add_mul(*N, a, J[0][q]), b, J[1][q]);
            *N = four_add_mul(four_add_mul(sum, c, J[2][q]), d, J[3][q]);
        }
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
    blur_four pixel[BLUR_MAX_FOURS];
    edge_frame f = *init;
    double V[3] = {start[0], start[1], start[2]}, dark = black, contrast = white - black, range = NAPA_BLUR_START_RANGE,
           rms = 0, scale = contrast; /* scale: the contrast rms was measured at */
    double variance = 0; /* of a reading about the fit, with the unknowns fitted taken off the count */
    double slope_x = 0, slope_y = 0; /* the light's change per frame unit, over the light at the frame's centre */
    double uneven = 0; /* variance of the lines' places about the fit beyond what noise explains, px^2 */
    double kept[BLUR_PARAMS][BLUR_PARAMS + 1]; /* the last round's normal equations, for noise_px */
    vec2 corner[4];
    const int n = small ? blur_small_pixels(&f, im, pixel) : blur_pixels(&f, im, seg, nseg, V, pixel);
    const int fours = (n + 3) / 4;
    if (n < BLUR_MIN_PIXELS) return 0;
    double moved = HUGE_VAL, stray = 0; /* farthest a line lies from its place, px (through a lens, of the frame laid
                                         * over the image), beyond its standard errors */
    if (!tag_edge_corners(f.G, f.H, corner)) return 0;
    int thin = 1; /* still in the rounds on one four in NAPA_BLUR_THIN */
    for (int round = 0; round < NAPA_BLUR_ROUNDS && !(moved <= NAPA_BLUR_SETTLED_PX); round++) {
        double A[BLUR_PARAMS][BLUR_PARAMS + 1], step[BLUR_PARAMS], pull[EDGE_LINES] = {0}, hold[EDGE_LINES] = {0};
        thin = thin && round < NAPA_BLUR_EARLY;
        const int every = thin ? NAPA_BLUR_THIN : 1;
        edge_lines ls;
        blur_shape shape;
        tag_edge_lines(f.G, &ls);
        const blur_curve curve = blur_curve_make(range);
        if (!blur_shape_make(V, &f, &ls, every > 1 ? NAPA_BLUR_THIN_NODES : BLUR_NODES, &shape)) return 0;
        four_floats N[(BLUR_PARAMS * (BLUR_PARAMS + 3)) / 2], batch[BLUR_BATCH][BLUR_PARAMS + 1];
        four_floats squares = four_zero(), read = squares;
        for (int k = 0; k < (BLUR_PARAMS * (BLUR_PARAMS + 3)) / 2; k++) N[k] = squares;
        int batched = 0;
        /* A full round refuses the fit by its residuals, the last one whatever its step, and their squares' sum only
         * grows: past this no pixel left can save it. The hair more covers the rounding of the float division below. */
        const double most = (round < NAPA_BLUR_ROUNDS - 1 ? NAPA_BLUR_FULL_OVER : 1) * NAPA_BLUR_RESIDUAL *
                            blur_visible(dark, contrast);
        const double enough = most * most * n * (1 + 1e-6);
        for (int i = 0; i < fours; i += every) {
            const blur_four *p = &pixel[i];
            four_floats *J = batch[batched], slope, change;
            const four_floats light = blur_pixel_light(&f, &shape, p, J), v = four_load(p->v);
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
            if (every == 1) {
                /* The reading's change per px that each pixel's line's axis moves toward its normal. */
                float across[2][4], left[4];
                four_store(across[0], J[2]), four_store(across[1], J[5]), four_store(left, J[BLUR_PARAMS]);
                for (int k = 0; k < 4; k++) {
                    const int l = p->line[k];
                    if (l < 0) continue;
                    const double per_px = (double)across[l >= 9][k] / (ls.inv[l] * f.s);
                    pull[l] += per_px * left[k], hold[l] += per_px * per_px;
                }
            }
            if (++batched < BLUR_BATCH && i + every < fours) continue;
            if (every == 1 && four_total(squares) > enough) return 0;
            if (batched < BLUR_BATCH) memset(batch[batched], 0, sizeof batch[0] * (size_t)(BLUR_BATCH - batched));
            blur_accumulate(N, batch), batched = 0;
        }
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
            for (int q = p; q <= BLUR_PARAMS; q++, at++) {
                A[p][q] = four_total(N[at]);
                if (q < BLUR_PARAMS) A[q][p] = A[p][q];
            }
        }
        for (int p = 0; p < BLUR_PARAMS; p++) A[p][p] *= 1 + 1e-9;
        memcpy(kept, A, sizeof kept);
        if (!solve_linear(&A[0][0], BLUR_PARAMS, step)) return 0;
        for (int p = 0; p < 8; p++) f.G[p] += step[p];
        blur_spread(V, &step[8]);
        const double tone = step[13] < NAPA_BLUR_RANGE_STEP ? step[13] : NAPA_BLUR_RANGE_STEP;
        dark += step[11], contrast += step[12], slope_x += step[14], slope_y += step[15];
        range += tone > -NAPA_BLUR_RANGE_STEP ? tone : -NAPA_BLUR_RANGE_STEP;
        range = range < NAPA_BLUR_TONE ? range > -NAPA_BLUR_TONE ? range : -NAPA_BLUR_TONE : NAPA_BLUR_TONE;
        const vec2 was[4] = {corner[0], corner[1], corner[2], corner[3]};
        if (!(contrast >= NAPA_EDGE_MIN_DELTA) || !tag_edge_inverse(f.G, f.H) || !tag_edge_corners(f.G, f.H, corner))
            return 0;
        double by_most = 0;
        for (int k = 0; k < 4; k++) {
            const double by = blur_moved(&f, was[k], corner[k]);
            if (by > by_most) by_most = by;
        }
        if (every == 1) moved = by_most;
        else if (round && by_most <= NAPA_BLUR_THIN_SETTLED_PX) thin = 0; /* settled on few pixels: on to all of them */
        /* Few pixels already tell most fits the checks below refuse, before the full rounds, which cost the most. */
        if (every > 1 && (!thin || round == NAPA_BLUR_EARLY - 1) &&
            (by_most > NAPA_BLUR_THIN_FAR_PX || (by_most <= NAPA_BLUR_THIN_NEAR_PX && over > NAPA_BLUR_THIN_OVER)))
            return 0;
    }
    /* rms, scale and stray describe the corners before the last full round's step, which moved none of them past
     * NAPA_BLUR_SETTLED_PX: one more pass over the pixels to measure them after it would cost about 40% more. */
    const double wide = NAPA_BLUR_STRAY_SD * sqrt(V[0] + V[2] + 2 * NAPA_BLUR_PIXEL);
    const double astray = wide > NAPA_BLUR_STRAY_PX ? wide : NAPA_BLUR_STRAY_PX;
    if (!(moved <= NAPA_BLUR_SETTLED_PX) || !(rms <= NAPA_BLUR_RESIDUAL * scale) || !(stray <= astray))
        return 0;
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &fitted[k], NULL)) return 0;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= NAPA_BLUR_MOVE_PX))
            return 0;
    }
    const double shared = small ? 1 : NAPA_NOISE_SHARED; /* small cells' pixels are read once */
    double L[BLUR_PARAMS * BLUR_PARAMS];
    const double noise = tag_edge_cholesky(&kept[0][0], BLUR_PARAMS, L)
                             ? tag_edge_noise(&f, L, BLUR_PARAMS, shared * variance) : HUGE_VAL;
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
