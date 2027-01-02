/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* The camera's pose from several tags, and the tags' viewing angles.
 *
 * The pose is the one SQPnP finds (Terzakis and Lourakis, "A Consistently Fast and Globally Optimal Solution to the
 * Perspective-n-Point Problem", ECCV 2020): least is the sum of (u z - x)^2 + (v z - y)^2 over the points (x, y, z) in the
 * camera's frame, seen at (u, v). With the best translation for each rotation that is r'Ar, for r the rotation's 9 numbers.
 * There can be several lowest points, as for a wall seen from afar. SQPnP starts from A's eigenvectors. Here each tag's own
 * two poses are cheaper starts, and Newton's method on the rotation does the rest. Through a fisheye, which has points at
 * and past z = 0, least is instead the sum of their squared distances from the lines they were seen along, and pose_polish
 * goes on from there. */

#define SEVERAL_ROUNDS 30
#define SEVERAL_TAGS 16 /* as many tags give a start */
#define SEVERAL_TRIES 5 /* starts to solve from: with two tags, every one */
#define SEVERAL_MOST 8 /* while no pose has every corner in front */

typedef struct {
    double A[81], shift[27], middle[3]; /* the best translation is -shift r - R middle */
    double rays[3], toward[9]; /* fisheye: the sums of the rays d, and of d X' over the points X from their middle */
} several_terms;

/* 0 when the points do not fix a translation. */
static int several_init(several_terms *s, const pose_camera *lens, const double *points, const double *pixels, size_t count) {
    /* Sums over the points of 1, u, v and u^2 + v^2 times: one, the point, the point's square. A fisheye's have the six
     * parts of I - d d' instead. */
    const int sums = lens->fisheye ? 6 : 4;
    double w[6] = {0}, m[6][3] = {{0}}, M[6][9] = {{0}};
    memset(s, 0, sizeof *s);
    for (size_t i = 0; i < count; i++)
        for (int r = 0; r < 3; r++) s->middle[r] += points[3 * i + r] / (double)count;
    for (size_t i = 0; i < count; i++) {
        const double X[3] = {points[3 * i] - s->middle[0], points[3 * i + 1] - s->middle[1], points[3 * i + 2] - s->middle[2]};
        double by[6] = {1};
        if (lens->fisheye) {
            double d[3];
            pose_ray(lens, pixels + 2 * i, d);
            by[0] = 1 - d[0] * d[0], by[1] = -d[0] * d[1], by[2] = -d[0] * d[2];
            by[3] = 1 - d[1] * d[1], by[4] = -d[1] * d[2], by[5] = 1 - d[2] * d[2];
            for (int k = 0; k < 9; k++) s->toward[k] += d[k / 3] * X[k % 3];
            for (int r = 0; r < 3; r++) s->rays[r] += d[r];
        } else {
            double q[2];
            pose_undistort(lens, pixels + 2 * i, q);
            by[1] = q[0], by[2] = q[1], by[3] = q[0] * q[0] + q[1] * q[1];
        }
        for (int k = 0; k < sums; k++) {
            w[k] += by[k];
            for (int r = 0; r < 3; r++) {
                m[k][r] += by[k] * X[r];
                for (int c = r; c < 3; c++) M[k][3 * r + c] += by[k] * X[r] * X[c];
            }
        }
    }
    for (int k = 0; k < sums; k++) M[k][3] = M[k][1], M[k][6] = M[k][2], M[k][7] = M[k][5];
    /* Each point's weight [1, 0, -u; 0, 1, -v; -u, -v, u^2 + v^2], by which of the four sums and its sign. */
    static const int plane_sum[9] = {0, -1, 1, -1, 0, 2, 1, 2, 3}, ray_sum[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
    static const double plane_sign[9] = {1, 0, -1, 0, 1, -1, -1, -1, 1}, ray_sign[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int *sum = lens->fisheye ? ray_sum : plane_sum;
    const double *sign = lens->fisheye ? ray_sign : plane_sign, points_seen = (double)count;
    double Q[9], inverse[9], of[27] = {0};
    for (int k = 0; k < 9; k++) Q[k] = sum[k] < 0 ? 0 : sign[k] * w[sum[k]];
    cross3(Q + 3, Q + 6, inverse), cross3(Q + 6, Q, inverse + 3), cross3(Q, Q + 3, inverse + 6);
    const double det = dot3(Q, inverse);
    if (!(det > 1e-14 * points_seen * points_seen * points_seen)) return 0;
    for (int k = 0; k < 9; k++) inverse[k] /= det; /* of a symmetric matrix */
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            for (int d = 0; d < 3 && sum[3 * a + b] >= 0; d++) of[9 * a + 3 * b + d] = sign[3 * a + b] * m[sum[3 * a + b]][d];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 9; c++)
            for (int k = 0; k < 3; k++) s->shift[9 * r + c] += inverse[3 * r + k] * of[9 * k + c];
    for (int r = 0; r < 9; r++)
        for (int c = 0; c < 9; c++) {
            const int block = 3 * (r / 3) + c / 3;
            double v = sum[block] < 0 ? 0 : sign[block] * M[sum[block]][3 * (r % 3) + c % 3];
            for (int k = 0; k < 3; k++) v -= of[9 * k + r] * s->shift[9 * k + c];
            s->A[9 * r + c] = v;
        }
    return all_finite(s->A, 81);
}

static double several_cost(const several_terms *s, const double R[9], double Ar[9]) {
    double cost = 0;
    for (int r = 0; r < 9; r++) {
        Ar[r] = 0;
        for (int c = 0; c < 9; c++) Ar[r] += s->A[9 * r + c] * R[c];
        cost += R[r] * Ar[r];
    }
    return cost;
}

/* Solves H x = -g for a positive definite H, or returns 0. */
static int descent3(const double H[9], const double g[3], double x[3]) {
    const double a = H[0], b = H[1] / a, c = H[2] / a, d = H[4] - b * H[1], e = (H[5] - b * H[2]) / d;
    const double f = H[8] - c * H[2] - e * e * d;
    if (!(a > 0 && d > 0 && f > 0)) return 0;
    const double y = -g[1] + b * g[0], z = -g[2] + c * g[0] - e * y;
    x[2] = z / f, x[1] = y / d - e * x[2], x[0] = -g[0] / a - b * x[1] - c * x[2];
    return all_finite(x, 3);
}

/* Newton's method from R to the nearest least cost, which it returns. */
static double several_refine(const several_terms *s, double R[9]) {
    double Ar[9], cost = several_cost(s, R, Ar);
    for (int round = 0; round < SEVERAL_ROUNDS; round++) {
        /* A turn d on R's left changes r by J d + (d d' - |d|^2) R / 2. */
        double J[3][9] = {{0}}, g[3], H[9], N[9], x[3], E[9], next[9], after[9];
        for (int c = 0; c < 3; c++) {
            J[0][3 + c] = -R[6 + c], J[0][6 + c] = R[3 + c], J[1][c] = R[6 + c], J[1][6 + c] = -R[c];
            J[2][c] = -R[3 + c], J[2][3 + c] = R[c];
        }
        for (int a = 0; a < 3; a++) {
            double AJ[9];
            g[a] = 0;
            for (int r = 0; r < 9; r++) {
                AJ[r] = 0, g[a] += J[a][r] * Ar[r];
                for (int c = 0; c < 9; c++) AJ[r] += s->A[9 * r + c] * J[a][c];
            }
            for (int b = 0; b < 3; b++) {
                H[3 * b + a] = 0;
                for (int r = 0; r < 9; r++) H[3 * b + a] += J[b][r] * AJ[r];
            }
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                N[3 * a + b] = H[3 * a + b] - (a == b ? cost : 0)
                               + (dot3(R + 3 * a, Ar + 3 * b) + dot3(R + 3 * b, Ar + 3 * a)) / 2;
        /* N only leads down where the cost curves up every way, as near a least one. */
        if (!descent3(N, g, x) && !descent3(H, g, x)) break;
        const double step = sqrt(dot3(x, x));
        double lower = cost;
        if (step < 1e-6) { /* the last: what is left is its square, less than the cost can tell */
            rotation_from_vector(x, E);
            product3(E, R, next);
            memcpy(R, next, sizeof next);
            break;
        }
        if (step > 1)
            for (int r = 0; r < 3; r++) x[r] /= step;
        for (int half = 0; half < 12; half++) {
            rotation_from_vector(x, E);
            product3(E, R, next);
            lower = several_cost(s, next, after);
            if (lower < cost) break;
            for (int r = 0; r < 3; r++) x[r] /= 2;
        }
        if (!(lower < cost)) break;
        memcpy(R, next, sizeof next), memcpy(Ar, after, sizeof after), cost = lower;
    }
    return cost;
}

/* Where the points' middle is in the camera. */
static void several_shift(const several_terms *s, const double R[9], double t[3]) {
    for (int r = 0; r < 3; r++) {
        t[r] = 0;
        for (int c = 0; c < 9; c++) t[r] -= s->shift[9 * r + c] * R[c];
    }
}

/* How far ahead of the camera the points lie, summed up: along z, or through a fisheye along their rays. */
static double several_depth(const several_terms *s, const pose_camera *lens, const double R[9], const double t[3]) {
    if (!lens->fisheye) return t[2];
    return dot3(s->rays, t) + dot3(s->toward, R) + dot3(s->toward + 3, R + 3) + dot3(s->toward + 6, R + 6);
}

/* Whether a point in the camera's frame is ahead of it, and for a fisheye on the side its pixel was seen. */
static int several_ahead(const pose_camera *lens, const double p[3], const double pixel[2]) {
    double ray[3];
    if (!lens->fisheye) return p[2] > 0;
    pose_ray(lens, pixel, ray);
    return dot3(ray, p) > 0 && pose_ahead(lens, p);
}

/* The direction the points spread least in. */
static void several_normal(const double *points, const double middle[3], size_t count, double normal[3]) {
    double scatter[9] = {0}, V[9];
    for (size_t i = 0; i < count; i++)
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) scatter[3 * r + c] += (points[3 * i + r] - middle[r]) * (points[3 * i + c] - middle[c]);
    eigenvalues(scatter, V, 3);
    const double a = scatter[0], b = scatter[4], c = scatter[8]; /* the eigenvalues, now */
    const int least = a < b ? a < c ? 0 : 2 : b < c ? 1 : 2;
    memcpy(normal, V + 3 * least, 3 * sizeof *normal);
}

/* Half a turn about v. */
static void half_turn(const double v[3], double R[9]) {
    for (int k = 0; k < 9; k++) R[k] = 2 * v[k / 3] * v[k % 3] / dot3(v, v) - (k % 4 == 0);
}

/* The pose, in OpenCV's axes on both sides, that puts points where they were seen best. 0 when no pose has them in front. */
static int several_pose(pose_camera *lens, const double *points, const double *pixels, int tags, double *pose) {
    several_terms s;
    double start[2 * SEVERAL_TAGS][9], cost[2 * SEVERAL_TAGS], Ar[9], least = HUGE_VAL;
    int starts = 0, used[2 * SEVERAL_TAGS] = {0};
    if (!several_init(&s, lens, points, pixels, 4 * (size_t)tags)) return 0;
    double normal[3], facing[9];
    several_normal(points, s.middle, 4 * (size_t)tags, normal), half_turn(normal, facing);
    for (int i = 0; i < tags && starts < 2 * SEVERAL_TAGS; i++) {
        const double *corner = points + 12 * i;
        double q[4][2], R[2][9], t[2][3], axes[9];
        pose_aim(lens, pixels + 8 * i, 4);
        for (int k = 0; k < 4; k++) pose_undistort(lens, pixels + 8 * i + 2 * k, q[k]);
        for (int r = 0; r < 3; r++) axes[r] = corner[3 + r] - corner[r], axes[3 + r] = corner[r] - corner[9 + r];
        /* Right angles to the last digit, whatever the corners': each start's are kept to the end. */
        cross3(axes, axes + 3, axes + 6), cross3(axes + 6, axes, axes + 3);
        const double side = sqrt(dot3(axes, axes));
        for (int a = 0; a < 3; a++) {
            const double length = sqrt(dot3(axes + 3 * a, axes + 3 * a));
            for (int r = 0; r < 3; r++) axes[3 * a + r] /= length;
        }
        if (!square_poses((const double (*)[2])q, side / 2, R, t)) continue;
        for (int k = 0; k < 2; k++) {
            if (lens->fisheye) pose_unturn_rotation(lens, R[k]);
            product3(R[k], axes, start[starts + k]);
            cost[starts + k] = several_cost(&s, start[starts + k], Ar);
        }
        if (cost[starts] < HUGE_VAL && cost[starts + 1] < HUGE_VAL) starts += 2;
    }
    /* From the cheapest start, its tag's other pose, the first result's mirror through the line of sight, which a wall has
     * too, and then each time the start turned farthest from every result. */
    double found[SEVERAL_MOST][9];
    for (int try = 0, next = -1; try < SEVERAL_TRIES || (least == HUGE_VAL && try < SEVERAL_MOST); try++) {
        double *R = found[try], t[3];
        if (try == 2) {
            double sight[3], ahead[9], half[9];
            several_shift(&s, found[0], sight);
            half_turn(sight, ahead);
            product3(found[0], facing, half), product3(ahead, half, R);
        } else {
            double best = HUGE_VAL;
            next = try == 1 ? next ^ 1 : -1;
            for (int i = 0; i < starts && try != 1; i++) {
                double value = try == 0 ? cost[i] : -1; /* or the trace of the turn from the nearest result */
                for (int k = 0; k < try; k++) {
                    const double *f = found[k], *g = start[i], trace = dot3(f, g) + dot3(f + 3, g + 3) + dot3(f + 6, g + 6);
                    if (trace > value) value = trace;
                }
                if (!used[i] && value < best) best = value, next = i;
            }
            if (next < 0) break;
            used[next] = 1;
            memcpy(R, start[next], sizeof found[try]);
        }
        double reached = several_refine(&s, R);
        several_shift(&s, R, t);
        if (several_depth(&s, lens, R, t) < 0) { /* settled behind the camera: on from its twin in front, a flat target's points through the lens */
            double twin[9];
            product3(R, facing, twin), memcpy(R, twin, sizeof twin);
            reached = several_refine(&s, R);
            several_shift(&s, R, t);
        }
        if (!(reached < least)) continue;
        double own[16] = {0};
        int ahead = 1;
        for (int r = 0; r < 3; r++) {
            memcpy(own + 4 * r, R + 3 * r, 3 * sizeof *R);
            own[4 * r + 3] = t[r] - dot3(R + 3 * r, s.middle);
        }
        own[15] = 1;
        for (size_t i = 0; i < 4 * (size_t)tags && ahead; i++) {
            double p[3];
            for (int r = 0; r < 3; r++) p[r] = dot3(own + 4 * r, points + 3 * i) + own[4 * r + 3];
            ahead = several_ahead(lens, p, pixels + 2 * i);
        }
        if (ahead && all_finite(own, 16)) least = reached, memcpy(pose, own, sizeof own);
    }
    if (least < HUGE_VAL && lens->fisheye) (void)pose_polish(lens, points, pixels, 4 * tags, pose);
    return least < HUGE_VAL;
}

int napa_pose_camera(const double *points, const double *pixels, int tags, const double *camera, int solve, double *out) {
    if (points == NULL || pixels == NULL || camera == NULL || out == NULL || tags < 1) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    double *pose = out, *back = out + 16, *distance = out + 32, *errors = out + 33, turned[16];
    if (solve ? !several_pose(&lens, points, pixels, tags, pose) : !all_finite(pose, 16)) return 0;
    rebase_to_wpilib(pose, turned);
    pose_inverse(turned, back);
    *distance = 0;
    for (size_t i = 0; i < (size_t)tags; i++) {
        double sum = 0, from[3] = {0, 0, 0};
        if (!(all_finite(points + 12 * i, 12) && all_finite(pixels + 8 * i, 8))) return 0;
        for (size_t k = 4 * i; k < 4 * i + 4; k++) {
            double p[3], at[2];
            for (int r = 0; r < 3; r++) p[r] = dot3(pose + 4 * r, points + 3 * k) + pose[4 * r + 3], from[r] += p[r] / 4;
            pose_project(&lens, p, at, NULL);
            const double x = at[0] - pixels[2 * k], y = at[1] - pixels[2 * k + 1];
            sum += pose_ahead(&lens, p) ? x * x + y * y : HUGE_VAL;
        }
        errors[i] = sum / 4, *distance += sqrt(dot3(from, from)) / tags;
    }
    return 1;
}

int napa_tag_angles(const double *pixels, int count, const double *camera, double *out) {
    if (count < 0 || camera == NULL || (count > 0 && (pixels == NULL || out == NULL))) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    for (size_t i = 0; i < (size_t)count; i++, out += 10) {
        out[8] = out[9] = 0;
        for (int k = 0; k < 8; k++) {
            if (k % 2 == 0 && lens.fisheye) { /* a corner at 90 degrees, give or take rounding, or past it has no such angles */
                double ray[3];
                pose_ray(&lens, pixels + 8 * i + k, ray);
                for (int j = 0; j < 2; j++) out[k + j] = ray[2] > 1e-9 ? ray[j] / ray[2] : NAN;
            } else if (k % 2 == 0) {
                pose_undistort(&lens, pixels + 8 * i + k, out + k);
            }
            out[8 + k % 2] += (out[k] = portable_atan2(out[k], 1)) / 4;
        }
    }
    return 0;
}

int napa_tag_angle_covariances(const double *angles, int count, const double *camera, double noise, double *out) {
    if (count < 0 || camera == NULL || (count > 0 && (angles == NULL || out == NULL))) return -1;
    if (!(noise > 0 && isfinite(noise))) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    for (size_t i = 0; i < (size_t)count; i++, out += 4) {
        int valid = 1;
        memset(out, 0, 4 * sizeof *out);
        for (int k = 0; k < 4; k++) {
            double p[3] = {0, 0, 1}, at[2], D[2][3], slope[2];
            for (int j = 0; j < 2; j++) {
                double sine, cosine;
                angle_sincos(angles[8 * i + 2 * k + j], &sine, &cosine);
                p[j] = sine / cosine, slope[j] = noise / (4 * (1 + p[j] * p[j]));
            }
            pose_project(&lens, p, at, D);
            const double det = D[0][0] * D[1][1] - D[0][1] * D[1][0];
            valid = valid && all_finite(p, 2) && all_finite(D[0], 2) && all_finite(D[1], 2) && fabs(det) > 1e-12;
            /* This corner's share of the mean angles' change with its two pixel coordinates. */
            const double x[2] = {slope[0] * D[1][1] / det, -slope[0] * D[0][1] / det};
            const double y[2] = {-slope[1] * D[1][0] / det, slope[1] * D[0][0] / det};
            out[0] += x[0] * x[0] + x[1] * x[1], out[1] += x[0] * y[0] + x[1] * y[1], out[3] += y[0] * y[0] + y[1] * y[1];
        }
        out[2] = out[1];
        valid = valid && all_finite(out, 4);
        for (int k = 0; k < 4 && !valid; k++) out[k] = NAN;
    }
    return 0;
}
