/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * the lens model: distortion, rays, and the tag-plane frame and its memo. */

/* ---------------------------------------------------------------- lens */

/* Brown-Conrady distortion of the normalized point (a, b): the distorted point (x, y) and, with J, its derivatives
 * (J[0]: dx/da, dx/db; J[1]: dy/da, dy/db). Returns 0 where the rational terms' denominator isn't positive.
 * The flags only skip work: napa_set_lens sets rational or prism whenever those coefficients aren't all zero,
 * so the Jacobian's prism terms, left ungated, are zero without them. */
static NAPA_FORCE_INLINE int bc_distort(const napa_lens *L, double a, double b, double *x, double *y, double J[2][2]) {
    const double *k = L->k, r2 = a * a + b * b;
    double num = 1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4])), den = 1, radial = num;
    if (L->rational) den = 1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])), radial = num / den;
    *x = a * radial + 2 * k[2] * a * b + k[3] * (r2 + 2 * a * a);
    *y = b * radial + k[2] * (r2 + 2 * b * b) + 2 * k[3] * a * b;
    if (L->prism) *x += r2 * (k[8] + r2 * k[9]), *y += r2 * (k[10] + r2 * k[11]);
    if (J != NULL) {
        const double dnum = k[0] + r2 * (2 * k[1] + 3 * r2 * k[4]), dden = k[5] + r2 * (2 * k[6] + 3 * r2 * k[7]);
        const double dR = L->rational ? (dnum * den - num * dden) / (den * den) : dnum; /* d radial / d r2 */
        const double dsu = k[8] + 2 * r2 * k[9], dsv = k[10] + 2 * r2 * k[11];
        J[0][0] = radial + 2 * a * a * dR + 2 * k[2] * b + 6 * k[3] * a + 2 * a * dsu;
        J[0][1] = 2 * a * b * dR + 2 * k[2] * a + 2 * k[3] * b + 2 * b * dsu;
        J[1][0] = 2 * a * b * dR + 2 * k[2] * a + 2 * k[3] * b + 2 * a * dsv;
        J[1][1] = radial + 2 * b * b * dR + 6 * k[2] * b + 2 * k[3] * a + 2 * b * dsv;
    }
    return den > 0;
}

/* The pixel where the lens images a camera ray (any length, pointing into the scene); 0 if it can't. With D, also the
 * pixel's derivatives by the ray (d pixel x / d r, then d pixel y / d r). */
static NAPA_FORCE_INLINE int lens_project_d(const napa_lens *L, const double r[3], vec2 *p, double D[2][3]) {
    const double *k = L->k;
    double x = 0, y = 0;
    if (L->model == NAPA_LENS_FISHEYE) {
        const double rho = sqrt(r[0] * r[0] + r[1] * r[1]);
        double g, dg[3];
        if (D != NULL && r[2] > 0 && rho < 1e-4 * r[2]) {
            /* Near the axis, g = td / rho = (1 + (k1 - 1/3) rho^2 / z^2) / z to within (rho / z)^4. */
            const double iz = 1 / r[2], c1 = k[0] - 1.0 / 3, u = rho * rho * iz * iz;
            g = iz * (1 + c1 * u);
            dg[0] = 2 * c1 * r[0] * iz * iz * iz, dg[1] = 2 * c1 * r[1] * iz * iz * iz, dg[2] = -iz * iz * (1 + 3 * c1 * u);
        } else if (rho > 0) {
            const double t = atan2(rho, r[2]), t2 = t * t;
            const double td = t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
            g = td / rho;
            if (D != NULL) {
                /* theta = atan2(rho, z): d theta = (z d rho - rho dz) / (rho^2 + z^2) */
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
        if (!(a * a + b * b < 1e12)) return 0; /* rays within 1e-6 rad of the image plane are not imaged */
        double J[2][2];
        /* Projection keeps OpenCV's value even where the rational terms' denominator isn't positive; only lens_ray,
         * inverting the lens, rejects such points. */
        (void)bc_distort(L, a, b, &x, &y, D != NULL ? J : NULL);
        if (D != NULL) {
            /* The derivatives by (a, b), then (a, b) by the ray. */
            const double px_a = L->fx * J[0][0] + L->skew * J[1][0], px_b = L->fx * J[0][1] + L->skew * J[1][1];
            const double py_a = L->fy * J[1][0], py_b = L->fy * J[1][1];
            D[0][0] = px_a * iz, D[0][1] = px_b * iz, D[0][2] = -(px_a * a + px_b * b) * iz;
            D[1][0] = py_a * iz, D[1][1] = py_b * iz, D[1][2] = -(py_a * a + py_b * b) * iz;
        }
    }
    const double px = L->fx * x + L->skew * y + L->cx, py = L->fy * y + L->cy;
    if (!(isfinite(px) && isfinite(py))) return 0;
    p->x = px, p->y = py;
    return 1;
}

/* The camera ray a pixel sees, by Newton's method from the distorted point; 0 if it doesn't settle or the lens folds there. */
static int lens_ray(const napa_lens *L, vec2 p, double r[3]) {
    const double *k = L->k, yd = (p.y - L->cy) / L->fy, xd = (p.x - L->cx - L->skew * yd) / L->fx;
    if (L->model == NAPA_LENS_FISHEYE) {
        const double td = vec_length(xd, yd);
        double t = td < 3.0 ? td : 3.0, f = 0;
        if (!(td > 1e-12)) {
            r[0] = 0, r[1] = 0, r[2] = 1;
            return td >= 0;
        }
        for (int i = 0; i < 30; i++) {
            const double t2 = t * t;
            f = t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - td;
            const double g = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
            if (!(g > 0)) return 0;
            const double step = f / g;
            t -= step;
            if (!(t > 0 && t < 3.14159265358979)) return 0;
            if (fabs(step) < 1e-14) break;
        }
        if (!(fabs(f) < 1e-9)) return 0;
        const double s = sin(t) / td;
        r[0] = xd * s, r[1] = yd * s, r[2] = cos(t);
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

/* Where the ray meets the tag view's plane; 0 for a ray more than acos(0.05), about 87 degrees, off the view axis. */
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

/* The same with the pixel's derivatives by the plane: x by x, x by y, y by x, y by y. */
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

/* How far the lens bows the sides between the corners `in` (pixels, at the middle of the side); -1 if it can't image one. */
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

/* Whether corners close to the memo's key share its "straight enough" verdict: only when its sides bowed less than half
 * the asked limit. */
static int lens_memo_near(const lens_memo *m, const vec2 in[4], double straight) {
    if (!(m->bow < 0.5 * straight)) return 0;
    double moved = 0;
    for (int k = 0; k < 4; k++) moved = fmax(moved, fabs(in[k].x - m->key[k].x) + fabs(in[k].y - m->key[k].y));
    return moved < NAPA_LENS_MEMO_NEAR_PX;
}

/* The tag view for corners `in`, with their places in its plane. Returns 0 where the lens leaves every side straight to
 * within `straight` pixels: pixels serve as well there and cost less. The detector's memo answers the questions a
 * candidate's steps ask in turn: the same corners again, the corners the last lens fit returned (already in its plane),
 * and nearly the same corners where the sides were far straighter than this asks. */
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
            /* The fit's result becomes the memo's key, in the same view; quad_map_init's departure is redone. */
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

/* After a lens fit from corners `in` in view f: its result, already in f's plane, for the next step to start from. */
static void lens_memo_chain(const lens_frame *f, const vec2 in[4], const vec2 out[4], const vec2 plane_out[4]) {
    lens_memo *m = f->L->memo;
    if (m == NULL || !m->valid || !same_corners(in, m->key)) return;
    memcpy(m->next, out, sizeof m->next);
    memcpy(m->next_plane, plane_out, sizeof m->next_plane);
    m->chained = 1;
}
