/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

static NAPA_NOINLINE int frame_side(const image_view *im, vec2 a, vec2 b, double r_out, double *lx, double *ly,
                                    double *dx, double *dy) {
    double tol = r_out + 1.0, right = im->w - 0.5, bottom = im->h - 0.5;
    if (fabs(b.x - a.x) < fabs(b.y - a.y)) {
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

typedef struct {
    const uint8_t *pixels;
    int width, height, stride, order, min_contrast, sharpening;
    int centre[4], first[2], last[2], box[4];
} compact_frame;

typedef struct {
    compact_frame frame;
    double edge[4], upper_midpoint;
    float measured[36], refined[36];
    int ink, paper;
    uint8_t rim, cells, mixture;
} compact_cells;

typedef struct {
    double black, white;
    double midpoint[3], independent_midpoint[3], cx, cy, scale;
    int has_model, model_pending;
    int compact_grid;
    int final_raster;
    int supported_word;
    uint64_t sampled_word;
    uint64_t stable_cells;
    uint64_t uncertain_cells;
    uint64_t provisional_errors;
    unsigned all_border_dark : 1, weak_small_border : 1, defer_alt : 1, alt_deferred : 1;
    const family_layout *model_family;
    compact_cells compact;
} edge_levels;

static NAPA_NOINLINE void refresh_edge_light(const image_view *im, const vec2 q[4], edge_levels *levels, int visible_only);

enum { INITIAL_SIDE_POINTS = 6 };

static NAPA_FORCE_INLINE void tls_axis(double sxx, double syy, double sxy, double *ct, double *st) {
    const double spread = sxx - syy, r = sqrt(spread * spread + 4 * sxy * sxy);
    *ct = 1, *st = 0;
    if (r > 0) {
        if (spread >= 0) *ct = sqrt(0.5 * (1 + spread / r)), *st = sxy / (r * *ct);
        else *st = copysign(sqrt(0.5 * (1 - spread / r)), sxy), *ct = sxy / (r * *st);
    }
}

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
            unsigned char keep[NAPA_SIDE_SAMPLES];
            const double limit = 1.0 + 0.1 * reach;
            int kept = 0;
            for (int i = 0; i < good; i++) {
                const double dist = fabs((px[i] - mx) * (-(*dy)) + (py[i] - my) * (*dx));
                keep[i] = (unsigned char)(dist <= limit);
                kept += keep[i];
            }
            if (kept == good || kept < 3 || 2 * kept < good) break;
            kept = 0;
            for (int i = 0; i < good; i++) {
                if (keep[i]) {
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
        if (da > 0.5 && db > 0.5) return fit_side_line(x, y, w, kept, reach, lx, ly, dx, dy);
    } else if (2 * kept > good && kept < good && (fabs(da) > 0.5 || fabs(db) > 0.5)) {
        const double limit = 1.0 + 0.1 * reach;
        int rim_out = 0, payload_in = 0;
        for (int i = 0; i < kept; i++) rim_out |= fabs((x[i] - *lx) * -(*dy) + (y[i] - *ly) * *dx) > limit;
        for (int i = 0; i < inward; i++) payload_in |= fabs((ix[i] - *lx) * -(*dy) + (iy[i] - *ly) * *dx) <= limit;
        if (rim_out && payload_in) return fit_side_line(x, y, w, kept, reach, lx, ly, dx, dy);
    }
    return 1;
}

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
    const double inv_len = 1.0 / s->len;
    s->ex = (b.x - a.x) * inv_len;
    s->ey = (b.y - a.y) * inv_len;
    s->nx = -s->ey;
    s->ny = s->ex;
    const double uex = s->ex * inv_len, uey = s->ey * inv_len;
    const double ax = a.x, ay = a.y, snx = s->nx, sny = s->ny;
    double m[5] = {0}, v[3] = {0}, half[2] = {0}, syy = 0;
    int bad = 0;
    for (int i = 0; i < n; i++) {
        const double dx = px[i] - ax, dy = py[i] - ay;
        const double u = dx * uex + dy * uey - 0.5;
        const double y = dx * snx + dy * sny;
        const double w = wt[i];
        bad |= !(w > 0);
        half[u >= 0] += w;
        const double wu = w * u, wy = w * y;
        m[0] += w, m[1] += wu, m[2] += w * (u * u);
        v[0] += wy, v[1] += wy * u;
        syy += wy * y;
    }
    if (bad || !isfinite(m[0]) || !isfinite(m[2]) || !isfinite(syy)) return;
    if (!(m[0] > 0) || half[0] < 0.15 * m[0] || half[1] < 0.15 * m[0]) return;
    double variance = m[2] / m[0] - (m[1] / m[0]) * (m[1] / m[0]);
    if (!(variance >= 0.02)) return;
    double det = m[0] * m[2] - m[1] * m[1];
    double line[2] = {(v[0] * m[2] - v[1] * m[1]) / det,
                      (v[1] * m[0] - v[0] * m[1]) / det};
    double sse1_fast = syy - line[0] * v[0] - line[1] * v[1];
    if (isfinite(sse1_fast) && sse1_fast < 0.005 * m[0]) return;
    double us[NAPA_SIDE_SAMPLES], ys[NAPA_SIDE_SAMPLES];
    double sse1 = 0;
    for (int i = 0; i < n; i++) {
        const double dx = px[i] - ax, dy = py[i] - ay;
        const double u = dx * uex + dy * uey - 0.5;
        const double y = dx * snx + dy * sny;
        us[i] = u, ys[i] = y;
        const double w = wt[i], u2 = u * u, u3 = u2 * u, u4 = u3 * u;
        m[3] += w * u3, m[4] += w * u4, v[2] += (w * y) * u2;
        const double r1 = y - line[0] - line[1] * u;
        sse1 += w * r1 * r1;
    }
    if (!isfinite(sse1) || !isfinite(m[4]) || sse1 < 0.01 * m[0]) return;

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

static inline double corner_reach(double reach) { return 4.0 * reach + 2.0; }
#define NAPA_CORNER_MIN_SIN 0.2
#define NAPA_CORNER_MIN_SIN2 0.04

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

static inline int sample_is_observed(const image_view *im, double x, double y) {
    return x >= 0 && y >= 0 && x <= im->w - 1 && y <= im->h - 1;
}

static int compare_doubles(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int solve_linear(double *a, int n, double *x) {
    const int m = n + 1;
    for (int p = 0; p < n; p++) {
        int pivot = p;
        for (int r = p + 1; r < n; r++) if (fabs(a[r * m + p]) > fabs(a[pivot * m + p])) pivot = r;
        if (!(fabs(a[pivot * m + p]) >= 1e-12)) return 0;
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

typedef struct {
    int n[4];
    double x[4][NAPA_SIDE_SAMPLES], y[4][NAPA_SIDE_SAMPLES], w[4][NAPA_SIDE_SAMPLES];
} side_samples;

static double side_line(const double *x, const double *y, const double *w, int n, double kappa, double cx, double cy,
                        double scale, double *mx, double *my, double *dx, double *dy) {
    double ax = 0, ay = 0, ct = 1, st = 0, least = 0;
    for (int pass = 0; pass < (kappa != 0 ? 2 : 1); pass++) {
        const double nx = -st, ny = ct;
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
        least = 0.5 * (cxx + cyy - spread);
        tls_axis(cxx, cyy, cxy, &ct, &st);
    }
    if (mx != NULL) *mx = ax + cx, *my = ay + cy, *dx = ct, *dy = st;
    return least > 0 ? least : 0;
}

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

static int shared_lens_quad(const image_view *im, side_samples *s, const int side_clear[4], const vec2 in[4], double reach,
                            vec2 out[4]) {
    const int fw = im->frame_w ? im->frame_w : im->w, fh = im->frame_h ? im->frame_h : im->h;
    const double cx = 0.5 * fw - im->frame_x, cy = 0.5 * fh - im->frame_y;
    const double scale = 0.5 * (fw > fh ? fw : fh);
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
        double limit = 3 * 1.4826 * sorted[kept / 2];
        if (limit < 0.35) limit = 0.35;
        int n = 0;
        for (int i = 0; i < kept; i++)
            if (fabs(e[i]) <= limit) s->x[k][n] = s->x[k][i], s->y[k][n] = s->y[k][i], s->w[k][n] = s->w[k][i], n++;
        if (n < NAPA_LENS_MIN_SIDE_POINTS || !side_quadratic_residual(s->x[k], s->y[k], s->w[k], n, &sse_quadratic)) return 0;
        s->n[k] = n;
    }
    enum { STEPS = 41, STRAIGHT = 20 };
    static const double kappa_min = -0.4, kappa_step = 0.02;
    const double corner2 = (0.25 * fw * fw + 0.25 * fh * fh) / (scale * scale);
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
    if (best == 0 || best == STEPS - 1 || !(cost[best - 1] < HUGE_VAL)) return 0;
    const double curve = cost[best - 1] - 2 * cost[best] + cost[best + 1];
    double kappa = kappa_min + kappa_step * best;
    if (curve > 0) kappa += 0.5 * (cost[best - 1] - cost[best + 1]) / curve * kappa_step;
    double mx[4], my[4], dx[4], dy[4], sse = 0;
    for (int k = 0; k < 4; k++) sse += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, &mx[k], &my[k], &dx[k], &dy[k]);
    double clear_straight = 0, clear_bent = 0;
    for (int k = 0; k < 4; k++) {
        if (!side_clear[k]) continue;
        clear_straight += side_line(s->x[k], s->y[k], s->w[k], s->n[k], 0, cx, cy, scale, NULL, NULL, NULL, NULL);
        clear_bent += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, NULL, NULL, NULL, NULL);
    }
    const int samples = s->n[0] + s->n[1] + s->n[2] + s->n[3];
    if (!(fabs(kappa) >= NAPA_LENS_MIN_KAPPA) || !(sse <= (1 - NAPA_LENS_MIN_GAIN) * cost[STRAIGHT]) ||
        !(sse <= NAPA_LENS_MAX_EXCESS * sse_quadratic) ||
        !((cost[STRAIGHT] - sse) * (samples - 9) >= NAPA_LENS_MIN_F * sse) || !(clear_straight > 0) ||
        !(clear_bent <= (1 - NAPA_LENS_MIN_GAIN) * clear_straight)) return 0;
    for (int k = 0; k < 4; k++) {
        const double cross = side_cross(dx, dy, k);
        if (fabs(cross) < NAPA_CORNER_MIN_SIN) return 0;
        const vec2 corner = side_corner(mx, my, dx, dy, k, cross);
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

static NAPA_FORCE_INLINE int balance_step_parts(const uint32_t *prof, int K, double h, double c, double mid,
                                                double *area_out, double *den_out) {
    const double a = c - h, b = c + h;
    if (!(a >= 0) || !(b <= K - 1)) return 0;
    const int ja = (int)a, jb = (int)b;
    const double fa = a - ja, fb = b - jb;
    const double pja = (double)prof[ja], pjb = (double)prof[jb];
    const double pa = pja + ((double)prof[ja + (ja < K - 1)] - pja) * fa;
    const double pb = pjb + ((double)prof[jb + (jb < K - 1)] - pjb) * fb;
    const double den = pa - pb;
    if (!(den > 0)) return 0;
    const double two_mid = 2 * mid;
    double area = 0;
    if (ja < jb) {
        double v0 = (double)prof[ja + 1];
        area += 0.5 * (pa + v0 - two_mid) * ((ja + 1) - a);
        for (int j = ja + 2; j <= jb; j++) {
            const double v1 = (double)prof[j];
            area += 0.5 * (v0 + v1 - two_mid);
            v0 = v1;
        }
        area += 0.5 * (v0 + pb - two_mid) * fb;
    } else {
        area += 0.5 * (pa + pb - two_mid) * (b - a);
    }
    *area_out = area, *den_out = den;
    return 1;
}

static NAPA_FORCE_INLINE int balance_step(const uint32_t *prof, int K, double h, double c, double mid, double *move) {
    double area, den;
    if (!balance_step_parts(prof, K, h, c, mid, &area, &den)) return 0;
    *move = area / den;
    return 1;
}

static double balanced_crossing(const uint32_t *prof, int K, double h, double c, double mid) {
    const double start = c;
    for (int it = 0; it < 3; it++) {
        double move;
        if (!balance_step(prof, K, h, c, mid, &move)) return start;
        c += move;
        if (fabs(move) < 1e-3) break;
    }
    return fabs(c - start) < NAPA_BALANCE_MAX_MOVE * h ? c : start;
}

enum { PROFILE_STRIDE = (REFINEMENT_PROFILE_POINTS + 3) & ~3 };

static void balanced_crossings(const uint32_t (*prof)[PROFILE_STRIDE], int K, double h, const int *pick, int n,
                               const double *mid, double *c) {
    double start[NAPA_SIDE_SAMPLES];
    int active[NAPA_SIDE_SAMPLES], na = n;
    for (int j = 0; j < n; j++) start[pick[j]] = c[pick[j]], active[j] = pick[j];
    for (int it = 0; it < 3 && na > 0; it++) {
        int still = 0, j = 0;
#ifdef NAPA_NEON64
        for (; j + 1 < na; j += 2) {
            const int m0 = active[j], m1 = active[j + 1];
            double a0 = 0, d0 = 1, a1 = 0, d1 = 1;
            const int ok0 = balance_step_parts(prof[m0], K, h, c[m0], mid[m0], &a0, &d0);
            const int ok1 = balance_step_parts(prof[m1], K, h, c[m1], mid[m1], &a1, &d1);
            if (ok0 && ok1) {
                const float64x2_t vm = vdivq_f64(vcombine_f64(vdup_n_f64(a0), vdup_n_f64(a1)),
                                                 vcombine_f64(vdup_n_f64(d0), vdup_n_f64(d1)));
                const double mv0 = vgetq_lane_f64(vm, 0), mv1 = vgetq_lane_f64(vm, 1);
                c[m0] += mv0, c[m1] += mv1;
                active[still] = m0, still += !(fabs(mv0) < 1e-3);
                active[still] = m1, still += !(fabs(mv1) < 1e-3);
            } else {
                if (ok0) {
                    const double mv0 = a0 / d0;
                    c[m0] += mv0, active[still] = m0, still += !(fabs(mv0) < 1e-3);
                } else c[m0] = start[m0];
                if (ok1) {
                    const double mv1 = a1 / d1;
                    c[m1] += mv1, active[still] = m1, still += !(fabs(mv1) < 1e-3);
                } else c[m1] = start[m1];
            }
        }
#endif
        for (; j < na; j++) {
            const int m = active[j];
            double move;
            if (!balance_step(prof[m], K, h, c[m], mid[m], &move)) {
                c[m] = start[m];
                continue;
            }
            c[m] += move;
            active[still] = m;
            still += !(fabs(move) < 1e-3);
        }
        na = still;
    }
    for (int j = 0; j < n; j++) {
        const int m = pick[j];
        if (!(fabs(c[m] - start[m]) < NAPA_BALANCE_MAX_MOVE * h)) c[m] = start[m];
    }
}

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
