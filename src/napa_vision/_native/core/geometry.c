/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * side-fitting primitives: line and curve fits, corner intersection and the linear solver. */

/* ---------------------------------------------------------------- geometry */

/* No edge along side a-b: if it lies on the frame edge, the black border runs to the edge of
 * the image (the camera cut off the white margin, or part of the border), so the dark region ends at the image
 * boundary. Take that boundary as the side for now (its line in *lx, *ly, *dx, *dy); napa_detect measures where
 * the cut-off corners really are (extend_cut_sides). A tilted side can show part of its edge to a later,
 * narrower pass, so fit_sides keeps the mark for the whole fit. Returns 0 if the side isn't on the frame edge.
 * Rare, so kept out of fit_sides' loop. */
static NAPA_NOINLINE int frame_side(const image_view *im, vec2 a, vec2 b, double r_out, double *lx, double *ly,
                                    double *dx, double *dy) {
    double tol = r_out + 1.0, right = im->w - 0.5, bottom = im->h - 0.5;
    if (fabs(b.x - a.x) < fabs(b.y - a.y)) { /* a vertical side: the left or right edge */
        if (fabs(a.x + 0.5) <= tol && fabs(b.x + 0.5) <= tol) *lx = -0.5;
        else if (fabs(a.x - right) <= tol && fabs(b.x - right) <= tol) *lx = right;
        else return 0;
        *ly = a.y, *dx = 0, *dy = 1;
    } else {
        if (fabs(a.y + 0.5) <= tol && fabs(b.y + 0.5) <= tol) *ly = -0.5;
        else if (fabs(a.y - bottom) <= tol && fabs(b.y - bottom) <= tol) *ly = bottom;
        else return 0;
        *lx = a.x, *dx = 1, *dy = 0;
    }
    return 1;
}

/* The native pixels that a compact rim selects on the sensor: the pixel of each expected transition, the samples along
 * both pairs of sides, the box around the print and the order in which the quad reads its cells. Quads that select the
 * same pixels measure the same rim and the same cells. */
typedef struct {
    const uint8_t *pixels;
    int width, height, stride, order, min_contrast, sharpening;
    int centre[4], first[2], last[2], box[4];
} compact_frame;

/* One measurement of that rim: its four transitions, the ink and paper levels, and the payload cells relative to the
 * decision threshold before and after the shared-mixture refinement, in the quad's reading order. */
typedef struct {
    compact_frame frame;
    double edge[4], upper_midpoint;
    float measured[36], refined[36];
    int ink, paper;
    uint8_t rim, cells, mixture;
} compact_cells;

/* Per-candidate light levels for the midpoint-crossing estimator (black >= white disables it), and the preliminary
 * read that the final decode reuses or checks. */
typedef struct {
    double black, white;
    double midpoint[3], independent_midpoint[3], cx, cy, scale;
    int has_model, model_pending;
    int compact_grid; /* preliminary compact read: shared pixel mixture or integer raster */
    int final_raster; /* the integer raster passed final validation on the native lattice */
    int supported_word; /* the early read independently supports the measured code */
    uint64_t sampled_word; /* preliminary payload before sharpening */
    uint64_t stable_cells; /* preliminary cell signs preserved by sharpening */
    uint64_t uncertain_cells; /* provisional compact measurements with unstable sign or low margin */
    uint64_t provisional_errors; /* corrections needed by the provisional measured word */
    unsigned all_border_dark : 1, weak_small_border : 1;
    const family_layout *model_family;
    compact_cells compact; /* the preliminary rim measurement, reused when the final quad selects the same pixels */
} edge_levels;

/* Not inlined: its sample arrays would enlarge every refinement's stack frame for a rarely taken path. */
static NAPA_NOINLINE void refresh_edge_light(const image_view *im, const vec2 q[4], edge_levels *levels, int visible_only);

enum { INITIAL_SIDE_POINTS = 6 };

/* The principal axis (*ct, *st) = (cos t, sin t) of weighted second moments about the mean, with
 * tan 2t = 2 sxy / (sxx - syy), from the half-angle identities instead of atan2, cos and sin: cos t sin t = sxy / r. */
static NAPA_FORCE_INLINE void tls_axis(double sxx, double syy, double sxy, double *ct, double *st) {
    const double spread = sxx - syy, r = sqrt(spread * spread + 4 * sxy * sxy);
    *ct = 1, *st = 0;
    if (r > 0) {
        if (spread >= 0) *ct = sqrt(0.5 * (1 + spread / r)), *st = sxy / (r * *ct);
        else *st = copysign(sqrt(0.5 * (1 - spread / r)), sxy), *ct = sxy / (r * *st);
    }
}

/* Weighted total-least-squares line, then one pass dropping outliers. */
static NAPA_FORCE_INLINE int fit_side_line(double px[], double py[], double wt[], int good, double reach,
                     double *lx, double *ly, double *dx, double *dy) {
    for (int pass = 0; pass < 2; pass++) {
        double sw = 0, mx = 0, my = 0;
        for (int i = 0; i < good; i++) {
            sw += wt[i];
            mx += wt[i] * px[i];
            my += wt[i] * py[i];
        }
        if (sw <= 0) return 0;
        mx /= sw;
        my /= sw;
        double sxx = 0, syy = 0, sxy = 0;
        for (int i = 0; i < good; i++) {
            double qx = px[i] - mx, qy = py[i] - my;
            sxx += wt[i] * qx * qx;
            syy += wt[i] * qy * qy;
            sxy += wt[i] * qx * qy;
        }
        double ct, st;
        tls_axis(sxx, syy, sxy, &ct, &st);
        *lx = mx, *ly = my, *dx = ct, *dy = st;
        if (pass == 0) {
            int kept = 0;
            for (int i = 0; i < good; i++) {
                double dist = fabs((px[i] - mx) * (-(*dy)) + (py[i] - my) * (*dx));
                if (dist <= 1.0 + 0.1 * reach) kept++;
            }
            /* Keep the original fit and samples unless enough inliers support a refit. */
            if (kept == good || kept < 3 || 2 * kept < good) break;
            kept = 0;
            for (int i = 0; i < good; i++) {
                double dist = fabs((px[i] - mx) * (-(*dy)) + (py[i] - my) * (*dx));
                if (dist <= 1.0 + 0.1 * reach) {
                    px[kept] = px[i];
                    py[kept] = py[i];
                    wt[kept] = wt[i];
                    kept++;
                }
            }
            good = kept;
        }
    }
    return 1;
}

/* When the window ends between the first and second cells, the falling edge beyond a white payload cell is only
 * partially observed. Profiles on that edge and on the confirmed rim can put the TLS line between them with neither
 * edge represented: on a compact side (six profiles) with equal support, or with the rim in the majority when the
 * payload profiles tilt the line enough for its outlier pass to reject a rim profile and keep a payload one. */
static NAPA_NOINLINE int fit_unresolved_side(double px[], double py[], double wt[], int good, double reach,
                                             vec2 a, vec2 b, double nx, double ny, double cell,
                                             double *lx, double *ly, double *dx, double *dy) {
    double x[NAPA_SIDE_SAMPLES], y[NAPA_SIDE_SAMPLES], w[NAPA_SIDE_SAMPLES];
    double ix[NAPA_SIDE_SAMPLES], iy[NAPA_SIDE_SAMPLES];
    int kept = 0, inward = 0;
    for (int i = 0; i < good; i++) {
        const double offset = (px[i] - a.x) * nx + (py[i] - a.y) * ny;
        if (fabs(offset) <= 0.5) {
            x[kept] = px[i], y[kept] = py[i], w[kept++] = wt[i];
        } else if (offset < cell) {
            kept = 0;
            break;
        } else {
            ix[inward] = px[i], iy[inward++] = py[i];
        }
    }
    if (!fit_side_line(px, py, wt, good, reach, lx, ly, dx, dy)) return 0;
    const double alignment = *dx * ny - *dy * nx;
    const double da = ((*lx - a.x) * -(*dy) + (*ly - a.y) * *dx) * alignment;
    const double db = ((*lx - b.x) * -(*dy) + (*ly - b.y) * *dx) * alignment;
    if (good == INITIAL_SIDE_POINTS && 2 * kept == good) {
        /* Only move a line that misses the seed inward along its entire length: one crossing it can be a real tilt. */
        if (da > 0.5 && db > 0.5) return fit_side_line(x, y, w, kept, reach, lx, ly, dx, dy);
    } else if (2 * kept > good && kept < good && (fabs(da) > 0.5 || fabs(db) > 0.5)) {
        /* A line that leaves the seed is a real correction unless it treats a rim profile as an outlier while still
         * passing through a payload one (fit_side_line's outlier distance). */
        const double limit = 1.0 + 0.1 * reach;
        int rim_out = 0, payload_in = 0;
        for (int i = 0; i < kept; i++) rim_out |= fabs((x[i] - *lx) * -(*dy) + (y[i] - *ly) * *dx) > limit;
        for (int i = 0; i < inward; i++) payload_in |= fabs((ix[i] - *lx) * -(*dy) + (iy[i] - *ly) * *dx) <= limit;
        if (rim_out && payload_in) return fit_side_line(x, y, w, kept, reach, lx, ly, dx, dy);
    }
    return 1;
}

/* Wide profiles can cross a nearby cell. Require a majority within half a native pixel of a line through two samples
 * before discarding a crossing. */
static int fit_profile_majority(const double px[], const double py[], const double wt[], int n, double reach,
                                double *lx, double *ly, double *dx, double *dy) {
    int mask = 0, count = n / 2;
    double score = 0;
    for (int a = 0; a < n - 2; a++) for (int b = a + 2; b < n; b++) {
        double ux = px[b] - px[a], uy = py[b] - py[a];
        double d2 = ux * ux + uy * uy;
        if (d2 < 4) continue;
        int inside = 0, support = 0;
        double weight = 0;
        for (int k = 0; k < n; k++) {
            double off = (px[k] - px[a]) * uy - (py[k] - py[a]) * ux;
            if (off * off > 0.25 * d2) continue;
            inside |= 1 << k;
            support++;
            weight += wt[k];
        }
        if (support > count || (support == count && weight > score)) {
            mask = inside;
            count = support;
            score = weight;
        }
    }
    if (count < 3 || 2 * count <= n || count == n) return 0;
    double x[INITIAL_SIDE_POINTS], y[INITIAL_SIDE_POINTS], weights[INITIAL_SIDE_POINTS];
    int kept = 0;
    for (int k = 0; k < n; k++) if ((mask >> k) & 1) {
        x[kept] = px[k];
        y[kept] = py[k];
        weights[kept] = wt[k] * wt[k];
        kept++;
    }
    return fit_side_line(x, y, weights, kept, reach, lx, ly, dx, dy);
}

/* Final edge samples can follow a lens-curved border rather than a straight line.
 * Fit normal displacement in pixels against tangent position / side length - 0.5.
 * The straight (total least squares) line stands unless the samples clearly favour a quadratic. */
typedef struct {
    vec2 a;
    double ex, ey, nx, ny, len, c[3];
    int qualified;
} curve_side;

static void fit_curve_side(curve_side *s, vec2 a, vec2 b, const double *px, const double *py,
                           const double *wt, int n) {
    memset(s, 0, sizeof *s);
    s->a = a;
    s->len = vec_length(b.x - a.x, b.y - a.y);
    if (n < 12 || n > NAPA_SIDE_SAMPLES || !(s->len >= 6)) return;
    s->ex = (b.x - a.x) / s->len;
    s->ey = (b.y - a.y) / s->len;
    s->nx = -s->ey;
    s->ny = s->ex;
    double m[5] = {0}, v[3] = {0}, half[2] = {0};
    double us[NAPA_SIDE_SAMPLES], ys[NAPA_SIDE_SAMPLES]; /* each sample's tangent and normal position, for the residuals */
    for (int i = 0; i < n; i++) {
        double u = ((px[i] - a.x) * s->ex + (py[i] - a.y) * s->ey) / s->len - 0.5;
        double y = (px[i] - a.x) * s->nx + (py[i] - a.y) * s->ny;
        if (!isfinite(u) || !isfinite(y) || !(wt[i] > 0) || !isfinite(wt[i])) return;
        us[i] = u, ys[i] = y;
        half[u >= 0] += wt[i];
        const double w = wt[i], wy = w * y, u2 = u * u, u3 = u2 * u, u4 = u3 * u;
        m[0] += w, m[1] += w * u, m[2] += w * u2, m[3] += w * u3, m[4] += w * u4;
        v[0] += wy, v[1] += wy * u, v[2] += wy * u2;
    }
    /* Each half of the side needs 15% of the weight, and the samples need some spread along it, for a stable curve. */
    if (!(m[0] > 0) || half[0] < 0.15 * m[0] || half[1] < 0.15 * m[0]) return;
    double variance = m[2] / m[0] - (m[1] / m[0]) * (m[1] / m[0]);
    if (!(variance >= 0.02)) return;
    double det = m[0] * m[2] - m[1] * m[1];
    double line[2] = {(v[0] * m[2] - v[1] * m[1]) / det,
                      (v[1] * m[0] - v[0] * m[1]) / det};
    /* Reject the common nearly straight side before solving the larger system. */
    double sse1 = 0;
    for (int i = 0; i < n; i++) {
        const double u = us[i], y = ys[i];
        const double r1 = y - line[0] - line[1] * u;
        sse1 += wt[i] * r1 * r1;
    }
    if (!isfinite(sse1) || sse1 < 0.01 * m[0]) return;

    double A[3][4];
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) A[j][k] = m[j + k] / m[0];
        A[j][3] = v[j] / m[0];
    }
    for (int j = 0; j < 3; j++) {
        int pivot = j;
        for (int k = j + 1; k < 3; k++)
            if (fabs(A[k][j]) > fabs(A[pivot][j])) pivot = k;
        if (!(fabs(A[pivot][j]) > 1e-7)) return;
        for (int k = j; k < 4; k++) {
            double tmp = A[pivot][k];
            A[pivot][k] = A[j][k];
            A[j][k] = tmp;
        }
        double p = A[j][j];
        for (int k = j; k < 4; k++) A[j][k] /= p;
        for (int k = 0; k < 3; k++) {
            if (k == j) continue;
            double f = A[k][j];
            for (int z = j; z < 4; z++) A[k][z] -= f * A[j][z];
        }
    }
    for (int j = 0; j < 3; j++) {
        s->c[j] = A[j][3];
        if (!isfinite(s->c[j])) return;
    }
    double sse2 = 0;
    for (int i = 0; i < n; i++) {
        const double u = us[i], y = ys[i];
        const double r2 = y - s->c[0] - u * (s->c[1] + u * s->c[2]);
        sse2 += wt[i] * r2 * r2;
    }
    /* Require 75% less residual energy. */
    s->qualified = isfinite(sse2) && sse2 <= 0.25 * sse1;
}

static void curve_value(const curve_side *s, double lx, double ly, double dx, double dy,
                        vec2 p, double *value, double *gx, double *gy) {
    if (!s->qualified) {
        *value = (p.x - lx) * (-dy) + (p.y - ly) * dx;
        *gx = -dy;
        *gy = dx;
        return;
    }
    double u = ((p.x - s->a.x) * s->ex + (p.y - s->a.y) * s->ey) / s->len - 0.5;
    *value = (p.x - s->a.x) * s->nx + (p.y - s->a.y) * s->ny - s->c[0] - u * (s->c[1] + u * s->c[2]);
    double slope = (s->c[1] + 2 * u * s->c[2]) / s->len;
    *gx = s->nx - slope * s->ex;
    *gy = s->ny - slope * s->ey;
}

/* How far a fitted corner may move from its seed (pixels, |dx| + |dy|), given the side-sampling reach in pixels. */
static inline double corner_reach(double reach) { return 4.0 * reach + 2.0; }
/* Adjacent sides meeting at a smaller sine (about 11.5 degrees) give no stable corner. */
#define NAPA_CORNER_MIN_SIN 0.2
#define NAPA_CORNER_MIN_SIN2 0.04 /* NAPA_CORNER_MIN_SIN squared, written out: 0.2 * 0.2 is not exactly 0.04 */

/* Corner k of a quad whose side k passes (lx[k], ly[k]) along the unit direction (dx[k], dy[k]): where sides k - 1
 * and k meet. side_cross is the sine of the angle between them; side_corner divides by it, so a caller that can be
 * handed nearly parallel sides checks it against NAPA_CORNER_MIN_SIN first. */
static NAPA_FORCE_INLINE double side_cross(const double dx[4], const double dy[4], int k) {
    const int p = (k + 3) & 3;
    return dx[p] * dy[k] - dy[p] * dx[k];
}

static NAPA_FORCE_INLINE vec2 side_corner(const double lx[4], const double ly[4], const double dx[4],
                                          const double dy[4], int k, double cross) {
    const int p = (k + 3) & 3;
    const double t = ((lx[k] - lx[p]) * dy[k] - (ly[k] - ly[p]) * dx[k]) / cross;
    return (vec2){lx[p] + t * dx[p], ly[p] + t * dy[p]};
}

static int intersect_curves(const curve_side sides[4], const vec2 in[4], const vec2 tls[4],
                            const double lx[4], const double ly[4], const double dx[4], const double dy[4],
                            double reach, vec2 result[4]) {
    int qualified = 0;
    for (int k = 0; k < 4; k++) qualified += sides[k].qualified;
    if (!qualified) return 0;
    for (int k = 0; k < 4; k++) {
        int p = (k + 3) & 3, settled = 0;
        vec2 x = tls[k];
        for (int iter = 0; iter < 8; iter++) {
            double f[2], gx[2], gy[2];
            int z[2] = {p, k};
            for (int j = 0; j < 2; j++)
                curve_value(&sides[z[j]], lx[z[j]], ly[z[j]], dx[z[j]], dy[z[j]], x, &f[j], &gx[j], &gy[j]);
            if (!isfinite(f[0]) || !isfinite(f[1]) || !isfinite(gx[0]) || !isfinite(gx[1]) ||
                !isfinite(gy[0]) || !isfinite(gy[1])) return 0;
            double cross = gx[0] * gy[1] - gy[0] * gx[1];
            double norms = (gx[0] * gx[0] + gy[0] * gy[0]) * (gx[1] * gx[1] + gy[1] * gy[1]);
            if (!(norms > 0) || !isfinite(norms) || cross * cross < NAPA_CORNER_MIN_SIN2 * norms) return 0;
            if (fabs(f[0]) <= 1e-5 && fabs(f[1]) <= 1e-5) {
                settled = 1;
                break;
            }
            x.x -= (f[0] * gy[1] - f[1] * gy[0]) / cross;
            x.y -= (gx[0] * f[1] - gx[1] * f[0]) / cross;
            if (!isfinite(x.x) || !isfinite(x.y) ||
                fabs(x.x - in[k].x) + fabs(x.y - in[k].y) > corner_reach(reach)) return 0;
        }
        if (!settled || fabs(x.x - in[k].x) + fabs(x.y - in[k].y) > corner_reach(reach)) return 0;
        result[k] = x;
    }
    double sign = 0;
    for (int k = 0; k < 4; k++) {
        vec2 a = result[k], b = result[(k + 1) & 3], c = result[(k + 2) & 3];
        double cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        double original = (in[(k + 1) & 3].x - in[k].x) * (in[(k + 2) & 3].y - in[(k + 1) & 3].y) -
                          (in[(k + 1) & 3].y - in[k].y) * (in[(k + 2) & 3].x - in[(k + 1) & 3].x);
        if (!(vec_length(b.x - a.x, b.y - a.y) >= 6) || !isfinite(cross) || cross * original <= 0 ||
            (k && cross * sign <= 0)) return 0;
        sign = cross;
    }
    return 1;
}

static inline int inside_frame(const image_view *view, vec2 p) {
    return p.x >= 1.0 && p.y >= 1.0 && p.x <= view->w - 2.0 && p.y <= view->h - 2.0;
}

/* Whether (x, y) lies within the image's pixel centres, where samples are real rather than clamped. */
static inline int sample_is_observed(const image_view *im, double x, double y) {
    return x >= 0 && y >= 0 && x <= im->w - 1 && y <= im->h - 1;
}

static int compare_doubles(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Gauss-Jordan with partial pivoting on an augmented n x (n + 1) matrix, row-major, in place. */
static int solve_linear(double *a, int n, double *x) {
    const int m = n + 1;
    for (int p = 0; p < n; p++) {
        int pivot = p;
        for (int r = p + 1; r < n; r++) if (fabs(a[r * m + p]) > fabs(a[pivot * m + p])) pivot = r;
        if (fabs(a[pivot * m + p]) < 1e-12) return 0;
        if (pivot != p) for (int q = 0; q < m; q++) { double w = a[p * m + q]; a[p * m + q] = a[pivot * m + q]; a[pivot * m + q] = w; }
        for (int r = 0; r < n; r++) {
            if (r == p) continue;
            const double f = a[r * m + p] / a[p * m + p];
            for (int q = p; q < m; q++) a[r * m + q] -= f * a[p * m + q];
        }
    }
    for (int r = 0; r < n; r++) x[r] = a[r * m + n] / a[r * m + r];
    return 1;
}

/* Every side's final edge samples, kept for fits that need all four sides at once. */
typedef struct {
    int n[4];
    double x[4][NAPA_SIDE_SAMPLES], y[4][NAPA_SIDE_SAMPLES], w[4][NAPA_SIDE_SAMPLES];
} side_samples;

/* Weighted total-least-squares line through one side's samples moved by the radial map o (1 + kappa |o|^2 / scale^2)
 * about (cx, cy); returns the weighted squared residual in pixels. The map stretches a sample's offset from the line by
 * |J n|, its Jacobian along the line's normal, so with kappa a second pass divides each weight by that squared, using
 * the first pass's normal. Only a first-order measure: kappa must keep the map well clear of folding at the samples. */
static double side_line(const double *x, const double *y, const double *w, int n, double kappa, double cx, double cy,
                        double scale, double *mx, double *my, double *dx, double *dy) {
    double ax = 0, ay = 0, angle = 0, least = 0;
    for (int pass = 0; pass < (kappa != 0 ? 2 : 1); pass++) {
        const double nx = -sin(angle), ny = cos(angle);
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        for (int i = 0; i < n; i++) {
            const double ox = x[i] - cx, oy = y[i] - cy, grow = 1 + kappa * (ox * ox + oy * oy) / (scale * scale);
            const double px = ox * grow, py = oy * grow, along = 2 * kappa * (ox * nx + oy * ny) / (scale * scale);
            const double jx = grow * nx + along * ox, jy = grow * ny + along * oy, v = pass ? w[i] / (jx * jx + jy * jy) : w[i];
            sw += v, sx += v * px, sy += v * py;
            sxx += v * px * px, sxy += v * px * py, syy += v * py * py;
        }
        ax = sx / sw, ay = sy / sw;
        const double cxx = sxx - sw * ax * ax, cxy = sxy - sw * ax * ay, cyy = syy - sw * ay * ay;
        const double spread = sqrt((cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy);
        least = 0.5 * (cxx + cyy - spread), angle = 0.5 * atan2(2 * cxy, cxx - cyy);
    }
    if (mx != NULL) *mx = ax + cx, *my = ay + cy, *dx = cos(angle), *dy = sin(angle);
    return least > 0 ? least : 0;
}

/* One side's samples fitted by a quadratic about their own line; adds its weighted squared residual to *sse. Summed
 * over the sides, the best fit without a shared lens. */
static int side_quadratic_residual(const double *x, const double *y, const double *w, int n, double *sse) {
    double mx, my, dx, dy, lo = HUGE_VAL, hi = -HUGE_VAL, a[3][4] = {{0}}, c[3];
    side_line(x, y, w, n, 0, 0, 0, 1, &mx, &my, &dx, &dy);
    for (int i = 0; i < n; i++) {
        const double u = (x[i] - mx) * dx + (y[i] - my) * dy;
        if (u < lo) lo = u;
        if (u > hi) hi = u;
    }
    const double span = hi > lo ? hi - lo : 1;
    for (int i = 0; i < n; i++) {
        const double u = ((x[i] - mx) * dx + (y[i] - my) * dy) / span, v = (y[i] - my) * dx - (x[i] - mx) * dy;
        const double b[3] = {1, u, u * u};
        for (int r = 0; r < 3; r++) {
            for (int q = 0; q < 3; q++) a[r][q] += w[i] * b[r] * b[q];
            a[r][3] += w[i] * b[r] * v;
        }
    }
    if (!solve_linear((double *)a, 3, c)) return 0;
    for (int i = 0; i < n; i++) {
        const double u = ((x[i] - mx) * dx + (y[i] - my) * dy) / span, v = (y[i] - my) * dx - (x[i] - mx) * dy;
        const double e = v - c[0] - u * (c[1] + u * c[2]);
        *sse += w[i] * e * e;
    }
    return 1;
}

/* A side cut by the frame can't show its own bow near the cut, but a lens bends all four sides the same way. Find the
 * one radial term that straightens them together, about the image centre, and intersect the straightened sides. */
static int shared_lens_quad(const image_view *im, side_samples *s, const int side_clear[4], const vec2 in[4], double reach,
                            vec2 out[4]) {
    const double cx = 0.5 * im->w, cy = 0.5 * im->h, scale = 0.5 * (im->w > im->h ? im->w : im->h);
    double sse_quadratic = 0;
    for (int k = 0; k < 4; k++) {
        double mx, my, dx, dy, e[NAPA_SIDE_SAMPLES], sorted[NAPA_SIDE_SAMPLES];
        int kept = 0;
        for (int i = 0; i < s->n[k]; i++)
            if (s->w[k][i] > 0) s->x[k][kept] = s->x[k][i], s->y[k][kept] = s->y[k][i], s->w[k][kept] = s->w[k][i], kept++;
        if (kept < NAPA_LENS_MIN_SIDE_POINTS) return 0;
        side_line(s->x[k], s->y[k], s->w[k], kept, 0, 0, 0, 1, &mx, &my, &dx, &dy);
        for (int i = 0; i < kept; i++) sorted[i] = e[i] = (s->y[k][i] - my) * dx - (s->x[k][i] - mx) * dy;
        qsort(sorted, (size_t)kept, sizeof *sorted, compare_doubles);
        const double median = sorted[kept / 2];
        for (int i = 0; i < kept; i++) sorted[i] = fabs(e[i] - median);
        qsort(sorted, (size_t)kept, sizeof *sorted, compare_doubles);
        /* 3 sigma, from the MAD (1.4826 MAD estimates a Gaussian sigma) */
        double limit = 3 * 1.4826 * sorted[kept / 2];
        if (limit < 0.35) limit = 0.35;
        int n = 0;
        for (int i = 0; i < kept; i++)
            if (fabs(e[i]) <= limit) s->x[k][n] = s->x[k][i], s->y[k][n] = s->y[k][i], s->w[k][n] = s->w[k][i], n++;
        if (n < NAPA_LENS_MIN_SIDE_POINTS || !side_quadratic_residual(s->x[k], s->y[k], s->w[k], n, &sse_quadratic)) return 0;
        s->n[k] = n;
    }
    /* A lens maps the whole frame one to one, so 1 + 3 kappa r^2 > 0 out to its corners. */
    /* kappa on a grid from kappa_min in kappa_step steps; grid point STRAIGHT is kappa 0. */
    enum { STEPS = 41, STRAIGHT = 20 };
    static const double kappa_min = -0.4, kappa_step = 0.02;
    const double corner2 = (cx * cx + cy * cy) / (scale * scale);
    double cost[STEPS];
    int best = 0;
    for (int g = 0; g < STEPS; g++) {
        const double kappa = kappa_min + kappa_step * g;
        cost[g] = HUGE_VAL;
        if (!(1 + 3 * kappa * corner2 > 0)) continue;
        cost[g] = 0;
        for (int k = 0; k < 4; k++) cost[g] += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, NULL, NULL, NULL, NULL);
        if (cost[g] < cost[best]) best = g;
    }
    /* A least cost at the end of the range, or at the fold, locates no lens: it may lie beyond. */
    if (best == 0 || best == STEPS - 1 || !(cost[best - 1] < HUGE_VAL)) return 0;
    const double curve = cost[best - 1] - 2 * cost[best] + cost[best + 1];
    double kappa = kappa_min + kappa_step * best;
    if (curve > 0) kappa += 0.5 * (cost[best - 1] - cost[best + 1]) / curve * kappa_step;
    double mx[4], my[4], dx[4], dy[4], sse = 0;
    for (int k = 0; k < 4; k++) sse += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, &mx[k], &my[k], &dx[k], &dy[k]);
    /* Straight sides have nothing to gain, and a lens this model can't describe leaves the shared fit well behind. The
     * sides the frame didn't cut must gain too: a cut side's own bend can't vouch for itself. */
    double clear_straight = 0, clear_bent = 0;
    for (int k = 0; k < 4; k++) {
        if (!side_clear[k]) continue;
        clear_straight += side_line(s->x[k], s->y[k], s->w[k], s->n[k], 0, cx, cy, scale, NULL, NULL, NULL, NULL);
        clear_bent += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, NULL, NULL, NULL, NULL);
    }
    const int samples = s->n[0] + s->n[1] + s->n[2] + s->n[3];
    /* F-test: samples minus 9 parameters (two per line, one kappa). */
    if (!(fabs(kappa) >= NAPA_LENS_MIN_KAPPA) || !(sse <= (1 - NAPA_LENS_MIN_GAIN) * cost[STRAIGHT]) ||
        !(sse <= NAPA_LENS_MAX_EXCESS * sse_quadratic) ||
        !((cost[STRAIGHT] - sse) * (samples - 9) >= NAPA_LENS_MIN_F * sse) || !(clear_straight > 0) ||
        !(clear_bent <= (1 - NAPA_LENS_MIN_GAIN) * clear_straight)) return 0;
    for (int k = 0; k < 4; k++) {
        const double cross = side_cross(dx, dy, k);
        if (fabs(cross) < NAPA_CORNER_MIN_SIN) return 0;
        const vec2 corner = side_corner(mx, my, dx, dy, k, cross);
        /* Back through the lens: Newton on r (1 + kappa r^2 / scale^2) = |q| from r = |q| approaches the root from one
         * side while the map stays one to one; a corner past the fold has no preimage. */
        const double qx = corner.x - cx, qy = corner.y - cy, rq = vec_length(qx, qy);
        double r = rq, step = HUGE_VAL;
        for (int iter = 0; iter < 30 && !(fabs(step) <= 1e-9 * (1 + rq)); iter++) {
            const double slope = 1 + 3 * kappa * r * r / (scale * scale);
            if (!(slope > 0)) return 0;
            step = (r * (1 + kappa * r * r / (scale * scale)) - rq) / slope, r -= step;
        }
        if (!(fabs(step) <= 1e-9 * (1 + rq)) || !(1 + 3 * kappa * r * r / (scale * scale) > 0)) return 0;
        const double ratio = rq > 0 ? r / rq : 1;
        out[k].x = cx + qx * ratio, out[k].y = cy + qy * ratio;
        if (!(fabs(out[k].x - in[k].x) + fabs(out[k].y - in[k].y) <= corner_reach(reach))) return 0;
    }
    return 1;
}

/* Where the profile's area either side of the half level balances over one pixel each way. A level crossing read off
 * bilinear samples moves with a sharp edge's pixel phase, which on a side along the pixel grid doesn't average out. */
static double balanced_crossing(const uint32_t *prof, int K, double step, double c, double mid) {
    const double h = 1.0 / step, start = c;
    for (int it = 0; it < 3; it++) {
        const double a = c - h, b = c + h;
        if (!(a >= 0) || !(b <= K - 1)) return start;
        const int ja = (int)a, jb = (int)b;
        const double fa = a - ja, fb = b - jb;
        const double pa = (double)prof[ja] + ((double)prof[ja + (ja < K - 1)] - (double)prof[ja]) * fa;
        const double pb = (double)prof[jb] + ((double)prof[jb + (jb < K - 1)] - (double)prof[jb]) * fb;
        double area = 0, x0 = a, v0 = pa;
        for (int j = ja + 1; j <= jb; j++) {
            area += 0.5 * (v0 + (double)prof[j] - 2 * mid) * (j - x0);
            x0 = j, v0 = (double)prof[j];
        }
        area += 0.5 * (v0 + pb - 2 * mid) * (b - x0);
        if (!(pa - pb > 0)) return start;
        const double move = area / (pa - pb);
        c += move;
        if (fabs(move) < 1e-3) break;
    }
    return fabs(c - start) < NAPA_BALANCE_MAX_MOVE * h ? c : start;
}

/* The same line fit with outliers faded out instead of dropped at a limit, so a point near the limit can't flip the fit. */
static int fit_side_line_soft(const double px[], const double py[], const double wt[], int good, double reach,
                              double *lx, double *ly, double *dx, double *dy) {
    const double limit = NAPA_SOFT_LINE_SCALE * (1.0 + 0.1 * reach);
    double ct = 1, st = 0, mx = 0, my = 0;
    for (int pass = 0; pass < NAPA_SOFT_LINE_PASSES; pass++) {
        double sw = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        double w[NAPA_SIDE_SAMPLES];
        for (int i = 0; i < good; i++) {
            double fall = 1;
            if (pass > 0) {
                const double dist = ((px[i] - mx) * (-st) + (py[i] - my) * ct) / limit;
                fall = 1 / (1 + dist * dist * dist * dist);
            }
            w[i] = wt[i] * fall;
            sw += w[i], sx += w[i] * px[i], sy += w[i] * py[i];
        }
        if (sw <= 0) return 0;
        mx = sx / sw, my = sy / sw;
        for (int i = 0; i < good; i++) {
            const double qx = px[i] - mx, qy = py[i] - my;
            sxx += w[i] * qx * qx, syy += w[i] * qy * qy, sxy += w[i] * qx * qy;
        }
        tls_axis(sxx, syy, sxy, &ct, &st);
    }
    *lx = mx, *ly = my, *dx = ct, *dy = st;
    return 1;
}
