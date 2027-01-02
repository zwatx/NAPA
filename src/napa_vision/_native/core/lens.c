/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

static NAPA_FORCE_INLINE int bc_distort(const napa_lens *L, double a, double b, double *x, double *y, double J[2][2]) {
    const double *k = L->k, r2 = a * a + b * b;
    double num = 1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4])), den = 1, radial = num;
    if (L->rational) den = 1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])), radial = num / den;
    *x = a * radial + 2 * k[2] * a * b + k[3] * (r2 + 2 * a * a);
    *y = b * radial + k[2] * (r2 + 2 * b * b) + 2 * k[3] * a * b;
    if (L->prism) *x += r2 * (k[8] + r2 * k[9]), *y += r2 * (k[10] + r2 * k[11]);
    if (J != NULL) {
        const double dnum = k[0] + r2 * (2 * k[1] + 3 * r2 * k[4]), dden = k[5] + r2 * (2 * k[6] + 3 * r2 * k[7]);
        const double dR = L->rational ? (dnum * den - num * dden) / (den * den) : dnum;
        const double dsu = k[8] + 2 * r2 * k[9], dsv = k[10] + 2 * r2 * k[11];
        J[0][0] = radial + 2 * a * a * dR + 2 * k[2] * b + 6 * k[3] * a + 2 * a * dsu;
        J[0][1] = 2 * a * b * dR + 2 * k[2] * a + 2 * k[3] * b + 2 * b * dsu;
        J[1][0] = 2 * a * b * dR + 2 * k[2] * a + 2 * k[3] * b + 2 * a * dsv;
        J[1][1] = radial + 2 * b * b * dR + 6 * k[2] * b + 2 * k[3] * a + 2 * b * dsv;
    }
    return den > 0;
}

static NAPA_FORCE_INLINE int lens_project_d(const napa_lens *L, const double r[3], vec2 *p, double D[2][3]) {
    const double *k = L->k;
    double x = 0, y = 0;
    if (L->model == NAPA_LENS_FISHEYE) {
        const double rho = sqrt(r[0] * r[0] + r[1] * r[1]);
        double g, dg[3];
        if (D != NULL && r[2] > 0 && rho < 1e-4 * r[2]) {
            const double iz = 1 / r[2], c1 = k[0] - 1.0 / 3, u = rho * rho * iz * iz;
            g = iz * (1 + c1 * u);
            dg[0] = 2 * c1 * r[0] * iz * iz * iz, dg[1] = 2 * c1 * r[1] * iz * iz * iz, dg[2] = -iz * iz * (1 + 3 * c1 * u);
        } else if (rho > 0) {
            const double t = portable_atan2(rho, r[2]), t2 = t * t;
            const double td = t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
            g = td / rho;
            if (D != NULL) {
                const double dtd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
                const double n2 = rho * rho + r[2] * r[2], a = dtd / (rho * rho * n2), c = td / (rho * rho * rho);
                dg[0] = r[0] * (a * r[2] - c), dg[1] = r[1] * (a * r[2] - c), dg[2] = -a * rho * rho;
            }
        } else if (!(r[2] > 0) || D != NULL) {
            return 0;
        } else {
            g = 0;
        }
        x = g * r[0], y = g * r[1];
        if (D != NULL)
            for (int j = 0; j < 3; j++) {
                const double dx = r[0] * dg[j] + (j == 0 ? g : 0), dy = r[1] * dg[j] + (j == 1 ? g : 0);
                D[0][j] = L->fx * dx + L->skew * dy, D[1][j] = L->fy * dy;
            }
    } else {
        if (!(r[2] > 0)) return 0;
        const double iz = 1 / r[2], a = r[0] * iz, b = r[1] * iz;
        if (!(a * a + b * b < 1e12)) return 0;
        double J[2][2];
        /* Match OpenCV forward projection even when den <= 0; only lens_ray rejects it. */
        (void)bc_distort(L, a, b, &x, &y, D != NULL ? J : NULL);
        if (D != NULL) {
            const double px_a = L->fx * J[0][0] + L->skew * J[1][0], px_b = L->fx * J[0][1] + L->skew * J[1][1];
            const double py_a = L->fy * J[1][0], py_b = L->fy * J[1][1];
            D[0][0] = px_a * iz, D[0][1] = px_b * iz, D[0][2] = -(px_a * a + px_b * b) * iz;
            D[1][0] = py_a * iz, D[1][1] = py_b * iz, D[1][2] = -(py_a * a + py_b * b) * iz;
        }
    }
    const double px = L->fx * x + L->skew * y + L->cx, py = L->fy * y + L->cy;
    if (!(isfinite(px) && isfinite(py))) return 0;
    if (D != NULL) {
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 3; j++)
                if (!isfinite(D[i][j])) return 0;
    }
    p->x = px, p->y = py;
    return 1;
}

static double fisheye_bend(const double *k, double t) {
    const double t2 = t * t;
    return t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
}

static double fisheye_slope(const double *k, double t) {
    const double t2 = t * t;
    return 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
}

/* The angle where the polynomial first turns back, or pi. Past it one pixel has two directions, and no calibration has
 * measured it there. The slope is a quartic of u = t^2. Between the places where its derivatives are 0, each found from the
 * next one's, it only rises or only falls, so that halving finds its first root however narrow the dip. */
static double fisheye_widest(const double *k) {
    const double pi = 3.141592653589793, slope[5] = {1, 3 * k[0], 5 * k[1], 7 * k[2], 9 * k[3]};
    double at[6] = {0, pi * pi};
    int cuts = 2;
    for (int degree = 1; degree <= 4; degree++) {
        double c[5] = {0}, next[6] = {0};
        int found = 1;
        for (int i = 0; i <= degree; i++) {
            c[i] = slope[i + 4 - degree];
            for (int j = 1; j <= 4 - degree; j++) c[i] *= i + j;
        }
        for (int i = 0; i + 1 < cuts; i++) {
            double u = at[i], low = u, high = at[i + 1];
            const int over = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * c[4]))) > 0;
            u = high;
            if ((c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * c[4]))) > 0) == over) continue;
            for (int half = 0; half < 56; half++) {
                u = (low + high) / 2;
                if ((c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * c[4]))) > 0) == over) low = u;
                else high = u;
            }
            if (degree == 4) return sqrt(low);
            next[found++] = low;
        }
        next[found++] = pi * pi, cuts = found;
        memcpy(at, next, sizeof at);
    }
    return pi;
}

static int lens_ray(const napa_lens *L, vec2 p, double r[3]) {
    const double *k = L->k, yd = (p.y - L->cy) / L->fy, xd = (p.x - L->cx - L->skew * yd) / L->fx;
    if (L->model == NAPA_LENS_FISHEYE) {
        const double td = vec_length(xd, yd);
        if (!(td > 1e-12)) {
            r[0] = 0, r[1] = 0, r[2] = 1;
            return td >= 0;
        }
        double low = 0, high = L->widest > 0 ? L->widest : fisheye_widest(k), t = td < 3.0 ? td : 3.0;
        if (!(td <= fisheye_bend(k, high))) return 0;
        if (!(t < high)) t = high / 2;
        for (int i = 0; i < 100; i++) { /* Newton's steps, or halving where they leave the rising part */
            const double f = fisheye_bend(k, t) - td, g = fisheye_slope(k, t), step = f / g;
            double next = t - step;
            if (f > 0) high = t;
            else low = t;
            if (!(g > 0 && ((next > low && next < high) || fabs(step) < 1e-14))) next = (low + high) / 2;
            const double moved = fabs(next - t);
            t = next;
            if (moved < 1e-14) break;
        }
        double s, c;
        portable_sincos(t, &s, &c);
        s /= td;
        r[0] = xd * s, r[1] = yd * s, r[2] = c;
        return 1;
    }
    double x = xd, y = yd;
    for (int i = 0; i < 30; i++) {
        double u, v, J[2][2];
        if (!bc_distort(L, x, y, &u, &v, J)) return 0;
        u -= xd, v -= yd;
        const double ux = J[0][0], uy = J[0][1], vx = J[1][0], vy = J[1][1], det = ux * vy - uy * vx;
        if (!(det > 0)) return 0;
        const double sx = (u * vy - v * uy) / det, sy = (v * ux - u * vx) / det;
        x -= sx, y -= sy;
        if (!isfinite(x) || !isfinite(y)) return 0;
        if (fabs(sx) + fabs(sy) < 1e-14) break;
        if (i == 29 && !(fabs(u) + fabs(v) < 1e-9)) return 0;
    }
    r[0] = x, r[1] = y, r[2] = 1;
    return 1;
}

static int lens_to_plane(const lens_frame *f, const double r[3], vec2 *q) {
    const double z = r[0] * f->e[2][0] + r[1] * f->e[2][1] + r[2] * f->e[2][2];
    if (!(z > 0.05 * sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))) return 0;
    q->x = f->scale * (r[0] * f->e[0][0] + r[1] * f->e[0][1] + r[2] * f->e[0][2]) / z;
    q->y = f->scale * (r[0] * f->e[1][0] + r[1] * f->e[1][1] + r[2] * f->e[1][2]) / z;
    return 1;
}

static int lens_from_plane(const lens_frame *f, double x, double y, vec2 *p) {
    double r[3];
    for (int i = 0; i < 3; i++) r[i] = f->e[2][i] + (x * f->e[0][i] + y * f->e[1][i]) * f->inv_scale;
    return lens_project_d(f->L, r, p, NULL);
}

static int lens_from_plane_d(const lens_frame *f, double x, double y, vec2 *p, double J[4]) {
    double r[3], D[2][3];
    for (int i = 0; i < 3; i++) r[i] = f->e[2][i] + (x * f->e[0][i] + y * f->e[1][i]) * f->inv_scale;
    if (!lens_project_d(f->L, r, p, D)) return 0;
    for (int i = 0; i < 2; i++) {
        J[2 * i] = (D[i][0] * f->e[0][0] + D[i][1] * f->e[0][1] + D[i][2] * f->e[0][2]) * f->inv_scale;
        J[2 * i + 1] = (D[i][0] * f->e[1][0] + D[i][1] * f->e[1][1] + D[i][2] * f->e[1][2]) * f->inv_scale;
    }
    return 1;
}

static int lens_frame_build(const napa_lens *L, const vec2 in[4], lens_frame *f, vec2 plane[4]) {
    double ray[4][3], m[3] = {0, 0, 0};
    for (int k = 0; k < 4; k++) {
        if (!lens_ray(L, in[k], ray[k])) return 0;
        const double n = sqrt(ray[k][0] * ray[k][0] + ray[k][1] * ray[k][1] + ray[k][2] * ray[k][2]);
        for (int i = 0; i < 3; i++) m[i] += ray[k][i] / n;
    }
    double n = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    if (!(n > 0)) return 0;
    for (int i = 0; i < 3; i++) f->e[2][i] = m[i] / n;
    const double *z = f->e[2];
    double x[3] = {1 - z[0] * z[0], -z[0] * z[1], -z[0] * z[2]};
    n = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (!(n > 0.1)) {
        x[0] = -z[1] * z[0], x[1] = 1 - z[1] * z[1], x[2] = -z[1] * z[2];
        n = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    }
    if (!(n > 0.1)) return 0;
    for (int i = 0; i < 3; i++) f->e[0][i] = x[i] / n;
    f->e[1][0] = z[1] * f->e[0][2] - z[2] * f->e[0][1];
    f->e[1][1] = z[2] * f->e[0][0] - z[0] * f->e[0][2];
    f->e[1][2] = z[0] * f->e[0][1] - z[1] * f->e[0][0];
    f->L = L, f->scale = 1, f->inv_scale = 1;
    vec2 c;
    double J[4];
    if (!lens_from_plane_d(f, 0, 0, &c, J)) return 0;
    const double area = J[0] * J[3] - J[1] * J[2];
    if (!(area > 0)) return 0;
    f->scale = sqrt(area), f->inv_scale = 1 / f->scale;
    for (int k = 0; k < 4; k++)
        if (!lens_to_plane(f, ray[k], &plane[k])) return 0;
    return 1;
}

static double lens_bow(const lens_frame *f, const vec2 in[4], const vec2 plane[4]) {
    double bow = 0;
    for (int k = 0; k < 4; k++) {
        const vec2 a = plane[k], b = plane[(k + 1) & 3];
        vec2 m;
        if (!lens_from_plane(f, 0.5 * (a.x + b.x), 0.5 * (a.y + b.y), &m)) return -1;
        const double d = vec_length(m.x - 0.5 * (in[k].x + in[(k + 1) & 3].x), m.y - 0.5 * (in[k].y + in[(k + 1) & 3].y));
        if (d > bow) bow = d;
    }
    return bow;
}

static int same_corners(const vec2 a[4], const vec2 b[4]) { return memcmp(a, b, 4 * sizeof(vec2)) == 0; }

static int lens_memo_near(const lens_memo *m, const vec2 in[4], double straight) {
    if (!(m->bow < 0.5 * straight)) return 0;
    double moved = 0;
    for (int k = 0; k < 4; k++) moved = fmax(moved, fabs(in[k].x - m->key[k].x) + fabs(in[k].y - m->key[k].y));
    return moved < NAPA_LENS_MEMO_NEAR_PX;
}

static int lens_frame_init(const napa_lens *L, const vec2 in[4], lens_frame *f, vec2 plane[4], double straight) {
    lens_query *replay = L->replay;
    if (replay != NULL && !replay->queried) {
        memcpy(replay->first, in, sizeof replay->first);
        replay->straight = straight;
        replay->queried = 1;
    }
    lens_memo *m = L->memo;
    if (m != NULL && m->valid) {
        if (m->chained && !same_corners(in, m->key) && same_corners(in, m->next)) {
            const double bow = lens_bow(&m->f, in, m->next_plane);
            if (bow < 0) {
                m->valid = 0;
                return 0;
            }
            memcpy(m->key, in, sizeof m->key);
            memcpy(m->plane, m->next_plane, sizeof m->plane);
            m->bow = bow;
            m->chained = 0;
            m->departure = -1;
        }
        if (same_corners(in, m->key)) {
            if (!(m->bow >= straight)) return 0;
            *f = m->f;
            memcpy(plane, m->plane, sizeof m->plane);
            return 1;
        }
        if (lens_memo_near(m, in, straight)) return 0;
    }
    lens_frame g;
    vec2 q[4];
    const int built = lens_frame_build(L, in, &g, q);
    const double bow = built ? lens_bow(&g, in, q) : -1;
    if (m != NULL) {
        m->valid = bow >= 0;
        m->chained = 0;
        if (m->valid) {
            memcpy(m->key, in, sizeof m->key);
            memcpy(m->plane, q, sizeof q);
            m->bow = bow;
            m->f = g;
            m->departure = -1;
        }
    }
    if (!(bow >= straight)) return 0;
    *f = g;
    memcpy(plane, q, sizeof q);
    return 1;
}

static void lens_memo_chain(const lens_frame *f, const vec2 in[4], const vec2 out[4], const vec2 plane_out[4]) {
    lens_memo *m = f->L->memo;
    if (m == NULL || !m->valid || !same_corners(in, m->key)) return;
    memcpy(m->next, out, sizeof m->next);
    memcpy(m->next_plane, plane_out, sizeof m->next_plane);
    m->chained = 1;
}
