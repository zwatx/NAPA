/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

#define NAPA_EDGE_MIN_CELL_PX 3.0
#define NAPA_EDGE_LENS_STRAIGHT_PX 0.001
#define NAPA_EDGE_STEP 0.5 /* px */
#define NAPA_EDGE_TWIN_WIDTH_PX 2.5
#define NAPA_EDGE_TWIN_SKEW 0.25
#define NAPA_EDGE_PROBE_CELLS 0.9
#define NAPA_EDGE_PROBE_PX 16.0
#define NAPA_EDGE_MIN_PROBES 6
#define NAPA_EDGE_PROBE_WIDTHS 3 /* probe half-lengths */
#define NAPA_EDGE_WIDTH_FLOOR 0.01 /* px^2 */
#define NAPA_EDGE_MIN_WIDTH 0.5 /* px */
#define NAPA_EDGE_SPACING_PX 1.0
#define NAPA_EDGE_OUTER_CAP 64
#define NAPA_EDGE_INNER_CAP 3
#define NAPA_EDGE_END_CELLS 0.25
#define NAPA_EDGE_END_PX 1.0
#define NAPA_EDGE_INTERIOR_WIDTH 0.5 /* cells */
#define NAPA_EDGE_MIN_HALF_PX 3.0
#define NAPA_EDGE_MIN_DELTA 10.0 /* grey levels */
#define NAPA_EDGE_MAX_OFFSET_PX 1.0
#define NAPA_EDGE_WEIGHT_CAP 3.0 /* median weights */
#define NAPA_EDGE_PRIOR_ROOT 0.5
#define NAPA_EDGE_SIGMA_FLOOR 0.03
#define NAPA_EDGE_HUBER 1.5 /* robust scales */
#define NAPA_EDGE_TUKEY 4.685 /* robust scales */
#define NAPA_EDGE_MOVE_PX 0.5
#define NAPA_EDGE_LOCATE_PX 0.5
#define NAPA_EDGE_MAX_INSET 0.5 /* edge widths */
#define NAPA_EDGE_OUTER_MISFIT_PX 0.04
#define NAPA_EDGE_INNER_MISFIT_PX 0.10
#define NAPA_EDGE_MISFIT_SE 3.0
#define NAPA_EDGE_SUPPORT_SE 4.0
#define NAPA_EDGE_AGREE_PX 0.14
#define NAPA_EDGE_PRE_EVERY 8
#define NAPA_EDGE_PRE_MOVE_PX 1.0

enum {
    EDGE_LINES = 18,
    EDGE_MAX_SEGMENTS = 144,
    EDGE_MAX_SAMPLES = 256, /* a multiple of 4: profile_fixed stores four at a time */
    EDGE_MAX_STATIONS = 4 * NAPA_EDGE_OUTER_CAP + 2 * 7 * 8 * NAPA_EDGE_INNER_CAP,
    EDGE_PROBES = 32,
    EDGE_MIN_PIECE = 4,
    EDGE_PRE_PIECE = 2,
    EDGE_PARAMS = 10,
    EDGE_PRIORS = 8,
    EDGE_PRE_ROWS = (EDGE_MAX_STATIONS + NAPA_EDGE_PRE_EVERY - 1) / NAPA_EDGE_PRE_EVERY,
    EDGE_PRE_MIN = 2 * EDGE_PARAMS
};

typedef struct {
    signed char line, a0, a1, sigma; /* cells [a0, a1] along line; sigma +1: dark at the larger coordinate */
} edge_segment;

typedef struct {
    double x, y, root, k, along;
    int line, sigma;
} edge_row;

typedef struct {
    double c0x, c0y, s, inv_s, G[9], H[9];
    signed char colour[10][10]; /* [v + 1][u + 1] for cells -1..8: 1 light, 0 dark */
    const lens_frame *lens;
} edge_frame;

typedef struct {
    vec2 p;
    double nx, ny, ex, ey, tx, ty, k;
} edge_ray;

static void tag_edge_template(const family_layout *L, int id, signed char colour[10][10]) {
    const uint64_t code = L->codes[id];
    for (int v = -1; v <= 8; v++)
        for (int u = -1; u <= 8; u++) colour[v + 1][u + 1] = (signed char)(u < 0 || v < 0 || u > 7 || v > 7);
    for (int k = 0; k < L->nbits; k++) {
        const int u = L->cell[k] % L->grid - L->outer, v = L->cell[k] / L->grid - L->outer;
        colour[v + 1][u + 1] = (signed char)((code >> (L->nbits - 1 - k)) & 1);
    }
}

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

static int tag_edge_outer(int line) { return line % 9 == 0 || line % 9 == 8; }

static void tag_edge_line(const double G[9], int line, double l[3]) {
    const int m = line < 9 ? 0 : 3;
    const double tau = (line % 9 - 4) * 0.25;
    for (int j = 0; j < 3; j++) l[j] = G[m + j] - tau * G[6 + j];
}

static void tag_edge_point(const double H[9], double u, double v, double *x, double *y) {
    const double tu = (u - 4) * 0.25, tv = (v - 4) * 0.25, inv = 1 / (H[6] * tu + H[7] * tv + H[8]);
    *x = (H[0] * tu + H[1] * tv + H[2]) * inv, *y = (H[3] * tu + H[4] * tv + H[5]) * inv;
}

static void tag_edge_on_line(const double H[9], int line, double along, double *x, double *y) {
    const double c = line % 9;
    if (line < 9) tag_edge_point(H, c, along, x, y);
    else tag_edge_point(H, along, c, x, y);
}

static int tag_edge_inverse(const double G[9], double H[9]) {
    adjugate3(G, H);
    if (!(H[8] > 0)) return 0;
    const double inv = 1 / H[8];
    for (int k = 0; k < 9; k++) H[k] *= inv;
    return 1;
}

static int tag_edge_corners(const double G[9], const double H[9], vec2 corner[4]) {
    static const double cu[4] = {0, 8, 8, 0}, cv[4] = {0, 0, 8, 8};
    for (int k = 0; k < 4; k++) {
        if (!(H[6] * (cu[k] - 4) * 0.25 + H[7] * (cv[k] - 4) * 0.25 + H[8] > 0)) return 0;
        tag_edge_point(H, cu[k], cv[k], &corner[k].x, &corner[k].y);
        if (!(G[6] * corner[k].x + G[7] * corner[k].y + G[8] > 0)) return 0;
    }
    return 1;
}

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

static int tag_edge_ray(const edge_frame *f, double x, double y, double mx, double my, edge_ray *r) {
    double J[4];
    if (f->lens == NULL) {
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

static int tag_edge_one_crossing(const int64_t *v, int K, double mid) {
    const int64_t level = (int64_t)ceil(mid);
    int n = 0, at = 0, above = v[0] >= level;
    for (int j = 0; j + 1 < K; j++) {
        const int next = v[j + 1] >= level, cross = above != next;
        n += cross, at = cross ? j : at, above = next;
    }
    return n == 1 && v[at] >= level ? at : -1;
}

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
            double w = delta / (g * (1.0 / 16777216.0) / (2 * NAPA_EDGE_STEP));
            if (w > NAPA_EDGE_PROBE_WIDTHS * half) w = NAPA_EDGE_PROBE_WIDTHS * half;
            row[m][0] = r.nx * r.nx, row[m][1] = 2 * r.nx * r.ny, row[m][2] = r.ny * r.ny;
            w2[m] = w * w, wt[m] = 1, m++, across[i / 2]++;
        }
    }
    if (across[0] < NAPA_EDGE_MIN_PROBES || across[1] < NAPA_EDGE_MIN_PROBES) return 0;
    for (int it = 0; it < 3; it++) {
        double a[12] = {0};
        for (int i = 0; i < m; i++)
            for (int p = 0; p < 3; p++) {
                for (int q = 0; q < 3; q++) a[p * 4 + q] += wt[i] * row[i][p] * row[i][q];
                a[p * 4 + 3] += wt[i] * row[i][p] * w2[i];
            }
        const double ridge = 1e-9 * (a[0] + a[5] + a[10]);
        for (int p = 0; p < 3; p++) a[p * 4 + p] += ridge;
        if (!solve_linear(a, 3, cov)) return 0;
        for (int i = 0; i < m; i++)
            res[i] = fabs(w2[i] - (row[i][0] * cov[0] + row[i][1] * cov[1] + row[i][2] * cov[2]));
        memcpy(scratch, res, sizeof(double) * (size_t)m);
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

static double tag_edge_reach(double w) { return 0.5 * w + 0.5; }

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
            if (!(step[a] * den > 0)) continue;
            const double lambda = -(T0[a] - tau * T0[2]) / den;
            at[a] = lambda > 0 ? lambda : 0;
        }
        const double next = at[0] < at[1] ? at[0] : at[1];
        if (!(next < cap)) return cap;
        if (at[0] < at[1]) cu += su;
        else cv += sv;
        if (cu < -1 || cu > 8 || cv < -1 || cv > 8 || f->colour[cv + 1][cu + 1] != colour) return next;
    }
}

static double tag_edge_phase(double nx, double ny) { return fabs(nx) < fabs(ny) ? fabs(nx) : fabs(ny); }

static double tag_edge_twin(double w, double nx, double ny) {
    const int twin = w < NAPA_EDGE_TWIN_WIDTH_PX && fabs(nx * ny) >= NAPA_EDGE_TWIN_SKEW;
    return twin ? 0.25 / tag_edge_phase(nx, ny) : 0;
}

static double tag_edge_aside(double w, double nx, double ny) {
    const double reach = tag_edge_reach(w), twin = tag_edge_twin(w, nx, ny);
    return reach > twin ? reach : twin;
}

static int tag_edge_measure(const image_view *im, double px, double py, double dx, double dy, int jl, int jd,
                            double wpred, double min_delta, double *offset, double *weight) {
    const int K = jl + jd + 1;
    const double step = NAPA_EDGE_STEP, t_first = -jl * step, plateau = tag_edge_reach(wpred), unit = 1.0 / 33554432.0;
    const double twin = tag_edge_twin(wpred, dx, dy), ax = -twin * dy, ay = twin * dx;
    int nl = 0, nd = 0;
    while (nl < K && t_first + nl * step <= -plateau) nl++;
    while (nd < K && t_first + (K - 1 - nd) * step >= plateau) nd++;
    if (nl < 2 || nd < 2) return 0;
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
    const int64_t ylo = (int64_t)ceil((dark + 0.15 * delta) * 33554432.0);
    const int64_t yhi = (int64_t)floor((dark + 0.85 * delta) * 33554432.0);
    int lo = i0, hi = i0 + 1;
    while (lo > 0 && v[lo - 1] >= ylo && v[lo - 1] <= yhi) lo--;
    while (hi < K - 1 && v[hi + 1] >= ylo && v[hi + 1] <= yhi) hi++;
    int64_t cn = 0, ct = 0, ctt = 0, cv = 0, ctv = 0;
    for (int j = lo; j <= hi; j++) {
        if (v[j] < ylo || v[j] > yhi) continue;
        const int64_t t = j - jl;
        cn++, ct += t, ctt += t * t, cv += v[j], ctv += t * v[j];
    }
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
    if (!(fa >= 1 && fb <= K - 2)) return 0;
    const int ia = (int)floor(fa), ib = (int)ceil(fb), la = ia > 3 ? ia - 3 : 0, db = ib + 3 < K - 1 ? ib + 3 : K - 1;
    int64_t ca = v[ia] + v[ib];
    sl = sd = 0, nl = ia - la + 1, nd = db - ib + 1;
    for (int j = la; j <= ia; j++) sl += v[j];
    for (int j = ib; j <= db; j++) sd += v[j];
    for (int j = ia + 1; j < ib; j++) ca += 2 * v[j];
    light = sl * unit, dark = sd * unit;
    const double area = ca * (0.5 * unit), scaled = light * nd - dark * nl;
    if (!(scaled >= min_delta * nl * nd)) return 0;
    const double e = t_first + ia * step + step * nl * (area * nd - (ib - ia) * dark) / scaled;
    if (!(fabs(e) <= NAPA_EDGE_MAX_OFFSET_PX + 0.5 * wpred)) return 0;
    *offset = e, *weight = scaled * scaled / (step * step * (ib - ia + 1) * nl * nl * nd * nd);
    return 1;
}

typedef struct {
    double mx, my, w, reach, hmax;
    int line, sigma, outer, across[2], open[2], count;
} edge_run;

static int tag_edge_open(const edge_frame *f, const edge_run *r, const double s0[2], const double s1[2], int side,
                         double cap) {
    const int across = r->across[side], a = r->line < 9 ? 0 : 1;
    double lo = HUGE_VAL, hi = -HUGE_VAL;
    for (int k = 0; k < 4; k++) {
        const double *p = k & 1 ? s1 : s0, t = k & 2 ? (side ? -cap : cap) / f->s : 0;
        const double x = p[0] + t * r->mx, y = p[1] + t * r->my;
        double T[3], m = 0;
        for (int i = 0; i < 3; i++) T[i] = f->G[3 * i] * x + f->G[3 * i + 1] * y + f->G[3 * i + 2], m += fabs(T[i]);
        m *= 1e-9;
        const double tol = k & 2 ? -m : 1e-6 * T[2];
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
        r->hmax = NAPA_EDGE_MIN_HALF_PX > r->w + 2 ? NAPA_EDGE_MIN_HALF_PX : r->w + 2;
        r->across[0] = sigma > 0 ? c : c - 1, r->across[1] = sigma > 0 ? c - 1 : c;
        const double seg_px = vec_length(p1.x - p0.x, p1.y - p0.y);
        double end = NAPA_EDGE_END_CELLS * seg_px / cells;
        if (end < 0.5 * r->w + NAPA_EDGE_END_PX) end = 0.5 * r->w + NAPA_EDGE_END_PX;
        const double usable = seg_px - 2 * end;
        if (!(usable >= 0)) continue;
        const int cap = r->outer ? NAPA_EDGE_OUTER_CAP : NAPA_EDGE_INNER_CAP * cells;
        const int k = usable < (cap - 1) * NAPA_EDGE_SPACING_PX ? (int)(usable / NAPA_EDGE_SPACING_PX) + 1 : cap;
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
            const double tx = -r->my / f->s, ty = r->mx / f->s;
            const double forward = (ends[1][0] - ends[0][0]) * tx + (ends[1][1] - ends[0][1]) * ty;
            const double aside = tag_edge_aside(r->w, mid.nx, mid.ny), sgn = forward < 0 ? -aside : aside;
            const double s0[2] = {ends[0][0] - sgn * tx, ends[0][1] - sgn * ty};
            const double s1[2] = {ends[1][0] + sgn * tx, ends[1][1] + sgn * ty};
            for (int side = 0; side < 2; side++) r->open[side] = tag_edge_open(f, r, s0, s1, side, r->hmax + r->reach);
        }
    }
}

static void tag_edge_room(const edge_frame *f, const edge_run *r, const edge_row *p, const edge_ray *e,
                          double room[2]) {
    const double reach = r->reach, aside = tag_edge_aside(r->w, e->nx, e->ny);
    const int a = p->line < 9 ? 1 : 0;
    double T[3][3];
    int along[3];
    room[0] = room[1] = r->hmax + reach;
    for (int i = 0; i < 3 && !(r->open[0] && r->open[1]); i++) {
        const double sx = p->x + (i - 1) * aside * e->tx, sy = p->y + (i - 1) * aside * e->ty;
        for (int k = 0; k < 3; k++) T[i][k] = f->G[3 * k] * sx + f->G[3 * k + 1] * sy + f->G[3 * k + 2];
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
    double n[EDGE_LINES][3], inv[EDGE_LINES];
} edge_lines;

static void tag_edge_lines(const double G[9], edge_lines *ls) {
    for (int line = 0; line < EDGE_LINES; line++) {
        double l[3];
        tag_edge_line(G, line, l);
        ls->inv[line] = 1 / vec_length(l[0], l[1]);
        for (int k = 0; k < 3; k++) ls->n[line][k] = l[k] * ls->inv[line];
    }
}

static double tag_edge_terms(const edge_lines *ls, const double inset[2], const edge_row *r, double u[4]) {
    const double *l = ls->n[r->line], inv = ls->inv[r->line] * r->k;
    const double d = l[0] * r->x + l[1] * r->y + l[2];
    u[0] = (r->x - d * l[0]) * inv, u[1] = (r->y - d * l[1]) * inv, u[2] = inv, u[3] = r->sigma;
    return r->k * d - u[3] * inset[r->line >= 9];
}

static const int edge_pick[6] = {0, 1, 2, 0, 1, 3};

static void tag_edge_pattern(int line, double coeff[6], int at[6]) {
    const double tau = (line % 9 - 4) * 0.25;
    const int m = line < 9 ? 0 : 3;
    coeff[0] = coeff[1] = coeff[2] = 1, coeff[3] = coeff[4] = -tau, coeff[5] = -1;
    at[0] = m, at[1] = m + 1, at[2] = m + 2, at[3] = 6, at[4] = 7, at[5] = 8 + (line >= 9);
}

static double tag_edge_scale(const double *z, int n, double *absz) {
    for (int i = 0; i < n; i++) absz[i] = fabs(z[i]);
    const double sigma = 1.4826 * tag_edge_median(absz, n);
    return sigma > NAPA_EDGE_SIGMA_FLOOR ? sigma : NAPA_EDGE_SIGMA_FLOOR;
}

typedef struct {
    double huber, tukey, inv_tukey;
} edge_cuts;

static edge_cuts tag_edge_cuts(double sigma) {
    return (edge_cuts){NAPA_EDGE_HUBER * sigma, NAPA_EDGE_TUKEY * sigma, 1 / (NAPA_EDGE_TUKEY * sigma)};
}

static double tag_edge_robust(double a, const edge_cuts *c, int tukey) {
    if (tukey) {
        if (!(a < c->tukey)) return 0;
        const double u = a * c->inv_tukey;
        return (1 - u * u) * (1 - u * u);
    }
    return a <= c->huber ? 1 : c->huber / a;
}

static void tag_edge_scaled_residuals(const edge_lines *ls, const double inset[2], const edge_row *rows, int n,
                                      double *z) {
    for (int i = 0; i < n; i++) {
        double u[4];
        z[i] = tag_edge_terms(ls, inset, &rows[i], u) * rows[i].root;
    }
}

static void tag_edge_normal(const edge_lines *ls, const double inset[2], const edge_row *rows, int n, int nall,
                            double sigma, int tukey, int outer, double *w, double A[EDGE_PARAMS][EDGE_PARAMS + 1]) {
    static const int tri[4] = {0, 4, 7, 9};
    double M[EDGE_LINES][14] = {{0}};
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

static int tag_edge_explained(const edge_row *rows, int n, const double *z, double sigma, int least) {
    double piece[4][NAPA_EDGE_OUTER_CAP];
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

static int tag_edge_covered(const edge_run *run, int nseg, const edge_row *rows, int n, const double *z,
                            double sigma) {
    int balance[2][3] = {{0}};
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

static int tag_edge_supported(const edge_row *rows, int n, const double *z, double sigma, const vec2 corner[4]) {
    double at[NAPA_EDGE_OUTER_CAP], off[NAPA_EDGE_OUTER_CAP];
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

static int tag_edge_step(double A[EDGE_PARAMS][EDGE_PARAMS + 1], double step[EDGE_PARAMS]) {
    double trace = 0;
    for (int p = 0; p < EDGE_PARAMS; p++) trace += A[p][p];
    for (int p = 0; p < EDGE_PARAMS; p++) A[p][p] += 1e-9 * trace / EDGE_PARAMS;
    return solve_linear(&A[0][0], EDGE_PARAMS, step);
}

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

static int tag_edge_located(const edge_frame *f, const edge_lines *ls, double A[EDGE_PARAMS][EDGE_PARAMS + 1],
                            const vec2 corner[4], double sigma) {
    const double none[2] = {0, 0}, limit = NAPA_EDGE_LOCATE_PX / sigma;
    double L[EDGE_PARAMS][EDGE_PARAMS];
    for (int p = 0; p < EDGE_PARAMS; p++)
        for (int q = 0; q <= p; q++) {
            double v = A[p][q];
            for (int k = 0; k < q; k++) v -= L[p][k] * L[q][k];
            if (q < p) L[p][q] = v * L[q][q];
            else if (v > 0) L[p][p] = 1 / sqrt(v);
            else return 0;
        }
    for (int k = 0; k < 4; k++) {
        const int lines[2] = {k == 1 || k == 2 ? 8 : 0, k >= 2 ? 17 : 9};
        const double *m = ls->n[lines[0]], *n = ls->n[lines[1]], cross = 1 / (m[0] * n[1] - m[1] * n[0]);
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
    if (!interior[0] || !interior[1]) return 0;
    int m = 0;
    for (int g = 0, idx = 0; g < nseg; g++)
        for (int j = 0; j < run[g].count; j++, idx++)
            if (idx % NAPA_EDGE_PRE_EVERY == 0) {
                const int k = idx / NAPA_EDGE_PRE_EVERY;
                got[k] = (unsigned char)tag_edge_station(&f, im, &run[g], &rows[idx], min_delta, &pre[m]);
                if (got[k]) raw[m] = pre[m].root, m++;
            }
    if (m >= EDGE_PRE_MIN && !tag_edge_screened(&f, pre, m, raw, norm, d, z, w)) return 0;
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
    if (!n) return 0;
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
