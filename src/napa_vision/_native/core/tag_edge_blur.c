/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* NAPA_OPTION_FIT_TAG_EDGES where single edges cannot be measured, because the blur spans much of a cell or something
 * stands in the white margin: the whole picture of the decoded tag fitted to its pixels at once by Gauss-Newton.
 * Unknowns: G (tag_edges.c), the blur's covariance in the image, the light and dark levels, and how far the camera's
 * tone curve bends between them. Blur is a uniform streak, what motion during the exposure leaves, over a round
 * Gaussian: the covariance's long axis gives the streak. No lens: callers leave out tags bent by a set lens or read as
 * curved. Scalar only, fixed counts and order; libm as tag_edges.c plus frexp (exact), and portable_exp for exp. */

#define NAPA_BLUR_OUTER 8          /* pixels per cell along an outer edge ... */
#define NAPA_BLUR_INNER 4          /* ... and an interior one, in turn on it and either side of it */
#define NAPA_BLUR_ASIDE_SD 0.8     /* how far aside, in blur sds across the edge */
#define NAPA_BLUR_ROUNDS 6         /* most Gauss-Newton steps ... */
#define NAPA_BLUR_EARLY 4          /* ... of which this many at most may read one pixel in NAPA_BLUR_THIN */
#define NAPA_BLUR_NODE_SD 2.5      /* streak length per node of its sum, in sds of the Gaussian */
#define NAPA_BLUR_STREAK 1         /* least streak variance, over the Gaussian's: less is no streak */
#define NAPA_BLUR_GAMMA (1 / 2.2)  /* the camera's encoding power, sRGB-like */
#define NAPA_BLUR_REACH 3          /* sds from a line past which it is all one side (0.13%) */
#define NAPA_BLUR_ROUND 0.15       /* correlation under which a grid corner's chance takes the series' first terms */
#define NAPA_BLUR_TONE 6           /* largest log ratio of light to dark taken from the tone curve */
#define NAPA_BLUR_RESIDUAL 0.1     /* largest rms residual, over the tag's contrast */
#define NAPA_BLUR_MOVE_PX 1.5      /* largest corner move kept */
#define NAPA_BLUR_THIN 5           /* the first rounds read one pixel in this many ... */
#define NAPA_BLUR_THIN_NODES 4     /* ... with at most this many streak nodes ... */
#define NAPA_BLUR_THIN_SETTLED_PX 0.05 /* ... until a round moves no corner further */
#define NAPA_BLUR_SETTLED_PX 0.2   /* a full round that moves no corner further ends the fit; a fit that never gets
                                    * there is refused */
#define NAPA_BLUR_STRAY_PX 0.08    /* farthest the pixels near a line put its axis from its place, beyond their standard
                                    * errors (lines within the blur of it share the pull) */
#define NAPA_BLUR_START_RANGE 2.0  /* tone range to start from: a camera's sRGB-like curve over a tag's levels */
#define NAPA_BLUR_RANGE_STEP 2.0   /* largest tone range step */
#define NAPA_BLUR_PIXEL (1.0 / 12) /* variance of a pixel's width, px^2 */

enum {
    BLUR_PARAMS = 14, /* G 8, covariance xx, xy, yy, dark level, contrast, tone range */
    BLUR_NODES = 9,
    BLUR_BATCH = 8, /* pixels per update of the normal equations */
    BLUR_MAX_PIXELS = 4 * 8 * NAPA_BLUR_OUTER + 2 * 7 * 8 * NAPA_BLUR_INNER + 64,
    BLUR_MIN_PIXELS = 150
};

typedef struct {
    double x, y, v; /* frame point and reading */
    int line;       /* the tag line it was placed on, -1 for a cell's centre */
} blur_pixel;

/* The blur a step works with: every line's sd across it, every grid corner's correlation of the two, and the streak's
 * nodes: count, its length and unit direction; and what blur_light needs of them, made once per step. */
typedef struct {
    double sd[EDGE_LINES], rho[9][9], rest[9][9]; /* rest = 1 / sqrt(1 - rho^2) */
    double length, ex, ey, t[BLUR_NODES], dx[BLUR_NODES], dy[BLUR_NODES]; /* nodes' place on the streak, offsets */
    int nodes;
    double z[EDGE_LINES][3];      /* a frame point's distance from the line in its sds: z . (x, y, 1) */
    double per_sd[EDGE_LINES];    /* 1 / sd */
    double along[EDGE_LINES];     /* the line's axis' move per px of the line, over its sd */
    double frame_sd[EDGE_LINES];  /* sd in frame units */
    double spread[EDGE_LINES][3]; /* a line's light derivative in the covariance, per z times density */
    double corner[9][9][3];       /* a grid corner's, per joint density */
} blur_shape;

static int blur_shape_make(const double V[3], const edge_lines *ls, double s_px, double inv_s, int most,
                           blur_shape *b) {
    const double half = 0.5 * (V[0] + V[2]), diff = 0.5 * (V[0] - V[2]), R = vec_length(diff, V[1]);
    const double round = half - R > NAPA_EDGE_START_BLUR ? half - R : NAPA_EDGE_START_BLUR, streak = half + R - round;
    double W[3] = {V[0] + NAPA_BLUR_PIXEL, V[1], V[2] + NAPA_BLUR_PIXEL};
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
        b->sd[l] = sd, b->per_sd[l] = per, b->along[l] = ls->inv[l] * s_px * per, b->frame_sd[l] = sd * inv_s;
        for (int k = 0; k < 3; k++) b->z[l][k] = m[k] * s_px * per;
        b->spread[l][0] = half_vv * m[0] * m[0], b->spread[l][1] = 2 * half_vv * m[0] * m[1];
        b->spread[l][2] = half_vv * m[1] * m[1];
    }
    for (int k = 0; k < b->nodes; k++) {
        const double t = (k + 0.5) / b->nodes - 0.5, step = t * b->length * inv_s;
        b->t[k] = t, b->dx[k] = step * b->ex, b->dy[k] = step * b->ey;
    }
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++) {
            const double *m = ls->n[i], *n = ls->n[9 + j];
            const double cov = W[0] * m[0] * n[0] + W[1] * (m[0] * n[1] + m[1] * n[0]) + W[2] * m[1] * n[1];
            const double rho = cov / (b->sd[i] * b->sd[9 + j]);
            if (!(fabs(rho) < 0.95)) return 0;
            b->rho[i][j] = rho, b->rest[i][j] = 1 / sqrt(1 - rho * rho);
            /* The derivative in a covariance is the joint density times half the second differences of position. */
            const double mn = b->per_sd[i] * b->per_sd[9 + j], mm = -0.5 * rho * b->per_sd[i] * b->per_sd[i];
            const double nn = -0.5 * rho * b->per_sd[9 + j] * b->per_sd[9 + j];
            b->corner[i][j][0] = mn * m[0] * n[0] + mm * m[0] * m[0] + nn * n[0] * n[0];
            b->corner[i][j][1] = mn * (m[0] * n[1] + m[1] * n[0]) + 2 * (mm * m[0] * m[1] + nn * n[0] * n[1]);
            b->corner[i][j][2] = mn * m[1] * n[1] + mm * m[1] * m[1] + nn * n[1] * n[1];
        }
    return 1;
}

/* Frame point (x, y)'s distance from line l, in sds of the blur across it. */
static double blur_distance(const blur_shape *b, int l, double x, double y) {
    return b->z[l][0] * x + b->z[l][1] * y + b->z[l][2];
}

/* Light, 0 to 1, at frame point (x, y) under one node's Gaussian, added to *light, with its derivatives: J[0, 8) in G
 * and J[8, 11) in the Gaussian's covariance, and gx, gy in the point, per px. Each axis' lines within NAPA_BLUR_REACH
 * sds form a window; the picture is the colour before both windows, plus a step per line, plus at every grid corner
 * the second difference of the colours times the chance that correlated normals pass both its lines. from: each axis'
 * first line in its window, sought from the last point's, which is mostly the same. */
static void blur_light(const edge_frame *f, const edge_lines *ls, const blur_shape *b, double x, double y, int from[2],
                       double *light, double J[11], double *gx, double *gy) {
    double z[EDGE_LINES], area[EDGE_LINES], density[EDGE_LINES], g[EDGE_LINES];
    const double reach = NAPA_BLUR_REACH;
    int to[2];
    /* The window starts after the last line past +reach and ends at the first past -reach. In sds, neighbouring lines
     * of a steep tag can be out of order, so the scan goes on from where the search down stops. The result depends on
     * where the search starts only past the point where an axis' lines meet, where no window describes the tag. */
    for (int axis = 0; axis < 2; axis++) {
        const int first = 9 * axis, end = first + 9;
        int l = from[axis] < end ? from[axis] : end - 1;
        while (l > first && blur_distance(b, l - 1, x, y) < reach) l--;
        for (from[axis] = l; l < end; l++) {
            z[l] = blur_distance(b, l, x, y);
            if (z[l] >= reach) from[axis] = l + 1;
            else if (z[l] > -reach) area[l] = normal_area(z[l], &density[l]);
            else break;
        }
        to[axis] = l;
    }
    const int u0 = from[0], v0 = from[1] - 9;
    double sum = f->colour[v0][u0];
    for (int l = from[0]; l < to[0]; l++) {
        const double step = f->colour[v0][l + 1] - f->colour[v0][l];
        sum += step * area[l], g[l] = step * density[l];
    }
    for (int l = from[1]; l < to[1]; l++) {
        const double step = f->colour[l - 8][u0] - f->colour[l - 9][u0];
        sum += step * area[l], g[l] = step * density[l];
    }
    for (int i = from[0]; i < to[0]; i++)
        for (int l = from[1]; l < to[1]; l++) {
            const int j = l - 9,
                      c = f->colour[j + 1][i + 1] - f->colour[j + 1][i] - f->colour[j][i + 1] + f->colour[j][i];
            if (!c) continue;
            /* Phi2(p, q; r) = Phi(p) Phi(q) + phi(p) phi(q) (r + r^2 p q / 2 + r^3 (p^2 - 1) (q^2 - 1) / 6 + ...). */
            const double p = z[i], q = z[l], r = b->rho[i][j], pq = p * q, both = density[i] * density[l];
            double series = r * (1 + 0.5 * r * pq), given_p, given_q, peak;
            if (fabs(r) < NAPA_BLUR_ROUND) {
                given_p = area[l] - r * p * density[l], given_q = area[i] - r * q * density[i],
                peak = both * (1 + r * pq);
            } else {
                const double pp = p * p, qq = q * q, r3 = r * r * r;
                double dens, unused;
                series += r3 * ((pp - 1) * (qq - 1) / 6 + r * (pq * (pp - 3) * (qq - 3) / 24 +
                                r * ((pp - 6) * pp + 3) * ((qq - 6) * qq + 3) / 120));
                given_p = normal_area((q - r * p) * b->rest[i][j], &dens);
                given_q = normal_area((p - r * q) * b->rest[i][j], &unused);
                peak = density[i] * dens * b->rest[i][j];
            }
            sum += c * (area[i] * area[l] + both * series);
            g[i] += c * density[i] * given_p, g[l] += c * density[l] * given_q;
            const double joint = c * peak, *k = b->corner[i][j];
            J[8] += joint * k[0], J[9] += joint * k[1], J[10] += joint * k[2];
        }
    *light += sum, *gx = *gy = 0;
    for (int axis = 0; axis < 2; axis++)
        for (int l = from[axis]; l < to[axis]; l++) {
            if (g[l] == 0) continue;
            const double *m = ls->n[l], per_px = g[l] * b->per_sd[l], along = g[l] * b->along[l], zg = z[l] * g[l];
            const double tau = (l - 9 * axis - 4) * 0.25, dist = z[l] * b->frame_sd[l];
            const double a0 = (x - dist * m[0]) * along, a1 = (y - dist * m[1]) * along, *k = b->spread[l];
            double *at = J + 3 * axis;
            at[0] += a0, at[1] += a1, at[2] += along, J[6] -= tau * a0, J[7] -= tau * a1;
            J[8] += zg * k[0], J[9] += zg * k[1], J[10] += zg * k[2];
            *gx += per_px * m[0], *gy += per_px * m[1];
        }
}

/* The light at a pixel, all nodes' mean, with its derivatives J[0, 11) as above, the covariance now the whole blur's:
 * turning or stretching the streak moves the nodes. from: blur_light's. */
static double blur_pixel_light(const edge_frame *f, const edge_lines *ls, const blur_shape *b, const blur_pixel *p,
                               int from[2], double J[11]) {
    double light = 0, stretch = 0, turn = 0;
    memset(J, 0, 11 * sizeof *J);
    for (int k = 0; k < b->nodes; k++) {
        const double t = b->t[k];
        double gx, gy;
        blur_light(f, ls, b, p->x + b->dx[k], p->y + b->dy[k], from, &light, J, &gx, &gy);
        stretch += t * (b->ex * gx + b->ey * gy), turn += t * (b->ex * gy - b->ey * gx);
    }
    const double mean = 1.0 / b->nodes, ex = b->ex, ey = b->ey;
    for (int k = 0; k < 11; k++) J[k] *= mean;
    if (b->nodes > 1) {
        /* Variance along the streak, across it (which widens the Gaussian and shortens the streak), and covariance. */
        const double share = (ex * ex * J[8] + ex * ey * J[9] + ey * ey * J[10]) * mean * mean;
        const double along = share + 6 * mean * stretch / b->length, across = J[8] + J[10] - along;
        /* Turning the streak turns both the nodes' places and each node's share of its covariance. */
        const double both = 12 * mean * turn / b->length +
                            ((ex * ex - ey * ey) * J[9] + 2 * ex * ey * (J[10] - J[8])) * mean * mean;
        J[8] = along * ex * ex + across * ey * ey - both * ex * ey;
        J[9] = 2 * (along - across) * ex * ey + both * (ex * ex - ey * ey);
        J[10] = along * ey * ey + across * ex * ex + both * ex * ey;
    }
    return light * mean;
}

/* The reading, 0 at the tag's dark level to 1 at its light one, of light at t between them, through a camera that
 * encodes with a power of NAPA_BLUR_GAMMA and range the log of light over dark; 0 is a linear camera. Derivatives: in
 * t and in range. */
typedef struct {
    double range, a, top, inv; /* a = e^range - 1, top = e^(g range), inv = 1 / (top - 1) */
} blur_curve;

static blur_curve blur_curve_make(double range) {
    blur_curve c = {range, 0, 0, 0};
    if (!(fabs(range) < 1e-3)) {
        c.a = portable_exp(range) - 1, c.top = portable_exp(NAPA_BLUR_GAMMA * range), c.inv = 1 / (c.top - 1);
    }
    return c;
}

/* base^NAPA_BLUR_GAMMA for base in [2^-10, 2^10): base = m 2^e with m in [1/2, 1) split into 16 bins at centres mc,
 * so base^g = (2^g)^e mc^g (1 + u)^g, u = m / mc - 1, |u| < 1/31, the last from six Taylor terms (error < 1e-11). */
static double blur_power(double base) {
    static const double two[21] = {
        0.04282346827250386, 0.058683181916356644, 0.08041655612558948, 0.11019890687450265,
        0.1510111805505559, 0.20693831997120268, 0.28357813054886566, 0.3886015704427298,
        0.5325205447199813, 0.7297400528407231, 1.0, 1.3703509847201236,
        1.8778618213234126, 2.5733297960188635, 3.526365019984085, 4.832357777617789,
        6.622026239078486, 9.074500177563701, 12.435250254167354, 17.040657431039403,
        23.35168169090314}; /* 2^(g e), e = -10 .. 10 */
    static const double centre[16] = {
        0.7400187297148711, 0.7600780900988577, 0.7795214465899569, 0.7983995578087201,
        0.8167566402218457, 0.8346314863144993, 0.8520583489511501, 0.8690676489612487,
        0.8856865472521608, 0.9019394118198826, 0.9178482023026284, 0.9334327891779346,
        0.9487112206681907, 0.9636999474436658, 0.9784140129914488, 0.9928672158432672}; /* mc^g */
    static const double per[16] = {
        1.9393939393939394, 1.8285714285714285, 1.7297297297297298, 1.641025641025641,
        1.5609756097560976, 1.4883720930232558, 1.4222222222222223, 1.3617021276595744,
        1.3061224489795917, 1.2549019607843137, 1.2075471698113207, 1.1636363636363636,
        1.1228070175438596, 1.0847457627118644, 1.0491803278688525, 1.0158730158730158}; /* 1 / mc */
    int e;
    const double m = frexp(base, &e);
    const int k = (int)(32 * m) - 16;
    const double u = m * per[k] - 1;
    const double series =
        1 + u * (0.45454545454545453 +
                 u * (-0.12396694214876033 +
                      u * (0.0638617580766341 +
                           u * (-0.0406393005942217 + u * (0.02881695860317539 + u * -0.021831029244829842)))));
    return two[e + 10] * centre[k] * series;
}

static double blur_tone(double t, const blur_curve *c, double *slope, double *change) {
    const double g = NAPA_BLUR_GAMMA, range = c->range;
    if (fabs(range) < 1e-3) {
        const double k = 0.5 * (1 - g), curve = t * (1 - t);
        *slope = 1 + k * range * (1 - 2 * t), *change = k * curve;
        return t + k * range * curve;
    }
    const double a = c->a, base = 1 + a * (t > 0 ? t < 1 ? t : 1 : 0), top = c->top, inv = c->inv;
    const double up = blur_power(base), rise = g * up / base * inv, out = (up - 1) * inv;
    *slope = a * rise, *change = t * (a + 1) * rise - out * g * top * inv;
    return out;
}

/* Pixels along every edge, on it and NAPA_BLUR_ASIDE_SD blur sds either side in turn (outer edges: on and inside), and
 * at the cells' centres. */
static int blur_pixels(const edge_frame *f, const image_view *im, const edge_segment *seg, int nseg, const double V[3],
                       blur_pixel *out) {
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
            const double px = floor(f->c0x + f->s * x + off * nx + 0.5), py = floor(f->c0y + f->s * y + off * ny + 0.5);
            if (!(px >= 0 && py >= 0 && px < im->w && py < im->h)) continue;
            out[n++] = (blur_pixel){(px - f->c0x) * f->inv_s, (py - f->c0y) * f->inv_s,
                                    im->p[(size_t)py * im->stride + (size_t)px], centre ? -1 : seg[g].line};
        }
    }
    return n;
}

/* N += J J^T over a batch of pixels' rows J (14 derivatives, residual, 0), upper triangle in column pairs. Each sum
 * takes the pixels in their order, as one pixel at a time would, but stays in registers across the batch. */
static void blur_accumulate(double N[BLUR_PARAMS][BLUR_PARAMS + 2], double J[][BLUR_PARAMS + 2], int count) {
    for (int p = 0; p < BLUR_PARAMS; p++)
        for (int q = p / 2; q < BLUR_PARAMS / 2 + 1; q++) {
            double a = N[p][2 * q], b = N[p][2 * q + 1];
            for (int k = 0; k < count; k++) a += J[k][p] * J[k][2 * q], b += J[k][p] * J[k][2 * q + 1];
            N[p][2 * q] = a, N[p][2 * q + 1] = b;
        }
}

/* Fitted corners of a tag whose frame f starts at the given corners, V the blur covariance to start from (px^2); 0 to
 * keep the given ones: a step that cannot be taken, a picture unlike the tag's, or a corner moved too far. */
static NAPA_NOINLINE int fit_tag_blur(const edge_frame *init, const image_view *im, const edge_segment *seg, int nseg,
                                      const napa_detection *d, double black, double white, const double start[3],
                                      vec2 fitted[4]) {
    blur_pixel pixel[BLUR_MAX_PIXELS];
    edge_frame f = *init;
    double V[3] = {start[0], start[1], start[2]}, dark = black, contrast = white - black, range = NAPA_BLUR_START_RANGE,
           rms = 0, scale = contrast; /* scale: the contrast rms was measured at */
    vec2 corner[4];
    const int n = blur_pixels(&f, im, seg, nseg, V, pixel);
    if (n < BLUR_MIN_PIXELS) return 0;
    double moved = HUGE_VAL, stray = 0; /* farthest a line lies from its place, px, beyond its standard errors */
    if (!tag_edge_corners(f.G, f.H, corner)) return 0;
    int thin = 1; /* still in the rounds on one pixel in NAPA_BLUR_THIN */
    for (int round = 0; round < NAPA_BLUR_ROUNDS && !(moved <= NAPA_BLUR_SETTLED_PX); round++) {
        double N[BLUR_PARAMS][BLUR_PARAMS + 2] = {{0}}, A[BLUR_PARAMS][BLUR_PARAMS + 1], step[BLUR_PARAMS], sum = 0;
        double pull[EDGE_LINES] = {0}, hold[EDGE_LINES] = {0};
        thin = thin && round < NAPA_BLUR_EARLY;
        const int every = thin ? NAPA_BLUR_THIN : 1;
        edge_lines ls;
        blur_shape shape;
        tag_edge_lines(f.G, &ls);
        const blur_curve curve = blur_curve_make(range);
        if (!blur_shape_make(V, &ls, f.s, f.inv_s, every > 1 ? NAPA_BLUR_THIN_NODES : BLUR_NODES, &shape)) return 0;
        double batch[BLUR_BATCH][BLUR_PARAMS + 2];
        int batched = 0, from[2] = {0, 9};
        for (int i = 0; i < n; i += every) {
            double *J = batch[batched];
            const double light = blur_pixel_light(&f, &ls, &shape, &pixel[i], from, J);
            double slope, change;
            J[11] = 1, J[12] = blur_tone(light, &curve, &slope, &change), J[13] = contrast * change, slope *= contrast;
            for (int p = 0; p < 11; p++) J[p] *= slope;
            J[14] = pixel[i].v - dark - contrast * J[12], J[15] = 0, sum += J[14] * J[14];
            if (every == 1 && pixel[i].line >= 0) {
                /* The reading's change per px that the line's axis moves toward its normal. */
                const int l = pixel[i].line;
                const double per_px = J[l < 9 ? 2 : 5] * shape.per_sd[l] / shape.along[l];
                pull[l] += per_px * J[14], hold[l] += per_px * per_px;
            }
            if (++batched == BLUR_BATCH || i + every >= n) blur_accumulate(N, batch, batched), batched = 0;
        }
        rms = sqrt(sum * every / n), scale = contrast;
        stray = 0;
        for (int l = 0; l < EDGE_LINES; l++) {
            if (!(hold[l] > 0)) continue;
            const double off = fabs(pull[l]) / hold[l] - NAPA_EDGE_MISFIT_SE * rms / sqrt(hold[l]);
            if (off > stray) stray = off;
        }
        for (int p = 0; p < BLUR_PARAMS; p++) {
            for (int q = 0; q <= BLUR_PARAMS; q++) A[p][q] = q < p ? N[q][p] : N[p][q];
            A[p][p] *= 1 + 1e-9;
        }
        if (!solve_linear(&A[0][0], BLUR_PARAMS, step)) return 0;
        for (int p = 0; p < 8; p++) f.G[p] += step[p];
        /* As much of the covariance's step as leaves it positive. */
        for (double part = 1; part > 0.05; part *= 0.5) {
            const double xx = V[0] + part * step[8], xy = V[1] + part * step[9], yy = V[2] + part * step[10];
            if (!(xx > -0.07 && yy > -0.07 && (xx + NAPA_BLUR_PIXEL) * (yy + NAPA_BLUR_PIXEL) - xy * xy > 0.001))
                continue;
            V[0] = xx, V[1] = xy, V[2] = yy;
            break;
        }
        const double tone = step[13] < NAPA_BLUR_RANGE_STEP ? step[13] : NAPA_BLUR_RANGE_STEP;
        dark += step[11], contrast += step[12], range += tone > -NAPA_BLUR_RANGE_STEP ? tone : -NAPA_BLUR_RANGE_STEP;
        range = range < NAPA_BLUR_TONE ? range > -NAPA_BLUR_TONE ? range : -NAPA_BLUR_TONE : NAPA_BLUR_TONE;
        const vec2 was[4] = {corner[0], corner[1], corner[2], corner[3]};
        if (!(contrast >= NAPA_EDGE_MIN_DELTA) || !tag_edge_inverse(f.G, f.H) || !tag_edge_corners(f.G, f.H, corner))
            return 0;
        double by_most = 0;
        for (int k = 0; k < 4; k++) {
            const double by = f.s * vec_length(corner[k].x - was[k].x, corner[k].y - was[k].y);
            if (by > by_most) by_most = by;
        }
        if (every == 1) moved = by_most;
        else if (round && by_most <= NAPA_BLUR_THIN_SETTLED_PX) thin = 0; /* settled on few pixels: on to all of them */
    }
    /* rms, scale and stray describe the corners before the last full round's step, which moved none of them past
     * NAPA_BLUR_SETTLED_PX: one more pass over the pixels to measure them after it would cost about 40% more. */
    if (!(moved <= NAPA_BLUR_SETTLED_PX) || !(rms <= NAPA_BLUR_RESIDUAL * scale) || !(stray <= NAPA_BLUR_STRAY_PX))
        return 0;
    for (int k = 0; k < 4; k++) {
        fitted[k] = (vec2){f.c0x + f.s * corner[k].x, f.c0y + f.s * corner[k].y};
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= NAPA_BLUR_MOVE_PX))
            return 0;
    }
    return 1;
}

/* The whole-tag fit's starting blur covariance V, px^2, from the probes' edge-width covariance cov (zero when they
 * failed) and widest edge, and the ordinary sides' edge width, px. Probes along two side directions leave the
 * covariance's third direction loosely held: one far wider than the edges measured starts from the ordinary sides'
 * round blur instead, and the cross term is clamped to keep it positive definite (refusing those instead loses
 * near-diagonal streaks: motion-blur max 0.061 -> 0.068 px). */
static void blur_start(const double cov[3], double widest, double width, double V[3]) {
    for (int k = 0; k < 3; k++) V[k] = cov[k] / NAPA_EDGE_WIDTH_VARIANCE;
    const double most = 0.95 * sqrt(fabs(V[0] * V[2])), cap = 4 * widest * widest / NAPA_EDGE_WIDTH_VARIANCE;
    if (!(V[0] > 0.3 && V[2] > 0.3 && V[0] <= cap && V[2] <= cap && V[1] == V[1]))
        V[0] = V[2] = width * width / NAPA_EDGE_WIDTH_VARIANCE, V[1] = 0;
    else if (fabs(V[1]) > most) V[1] = V[1] < 0 ? -most : most;
}

/* Fitted corners of a decoded tag36h11 tag in its own corner order, or 0 to keep the given ones: from its edges one by
 * one, else, where the blur is wide against the cells, from its whole picture. width: the ordinary sides' edge width,
 * px, for tags whose outer edges are too cluttered to probe. curved: the tag was read as bent paper, which the whole
 * picture, flat by design and without a straightness check of its own, does not describe. */
static NAPA_NOINLINE int fit_tag_edges(const family_layout *L, const image_view *im, const napa_detection *d,
                                       double black, double white, int min_contrast, double width, int curved,
                                       vec2 fitted[4]) {
    edge_frame f;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    double q[8], cov[3], axis[2], widest = 0;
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
            f = pf, f.lens = &lens;
            memcpy(norm, pn, sizeof norm);
        }
    }
    tag_edge_template(L, d->id, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    const double cell = 0.25 * f.s; /* 2 s: the mean side, px (in the lens' plane with a lens, about px near the tag) */
    const int probed = tag_edge_width_model(&f, im, black, white, cov);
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
    int whole = !probed || widest > NAPA_EDGE_BLUR_CELLS * cell; /* the whole picture may do where the edges do not */
    if (probed && widest <= NAPA_EDGE_LINES_CELLS * cell &&
        fit_tag_lines(&f, norm, im, seg, nseg, d, black, white, axis, min_delta, &whole, fitted))
        return 1;
    if (!whole || f.lens != NULL || curved) return 0;
    double V[3];
    blur_start(cov, widest, width, V);
    return fit_tag_blur(&f, im, seg, nseg, d, black, white, V, fitted);
}
