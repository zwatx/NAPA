/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* The arithmetic of solvers.py and covariance.py. Transforms are row-major 4x4, covariances row-major 6x6 in the order
 * and convention covariance.py describes, and a camera is fx, fy, cx, cy, OpenCV's 14 distortion coefficients and whether
 * the first four are cv::fisheye's instead. A fisheye sees past 90 degrees, where points have no place on the plane z = 1.
 * Each target is solved on the plane of a view turned toward it, and turned back. */

#define POSE_MIN_DEPTH 1e-3      /* a point nearer than this ends a step along the mirror path */
#define POSE_MIN_EIGENVALUE 1e-12 /* of the information, over the largest: less leaves a direction unconstrained */
#define POSE_MAX_STEPS 16
#define POSE_POLISH_ROUNDS 12
#define POSE_FLAT 0.25 /* points whose depth over their width is less lie near enough one plane to have a mirrored pose */

typedef struct {
    napa_lens lens;
    double tilt[9], untilt[9];
    int tilted, fisheye;
    double reach;   /* fisheye: the cosine of the widest angle it sees, where its polynomial first turns back */
    double turn[9]; /* fisheye: the axes of the view turned toward the target, as rows */
} pose_camera;

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void cross3(const double *a, const double *b, double *out) {
    out[0] = a[1] * b[2] - a[2] * b[1], out[1] = a[2] * b[0] - a[0] * b[2], out[2] = a[0] * b[1] - a[1] * b[0];
}

static void product3(const double *a, const double *b, double *out) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) out[3 * r + c] = a[3 * r] * b[c] + a[3 * r + 1] * b[3 + c] + a[3 * r + 2] * b[6 + c];
}

static int all_finite(const double *v, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

/* portable_sincos, for an angle that may be anything. */
static void angle_sincos(double x, double *sine, double *cosine) {
    if (!(fabs(x) < 1e6)) x = fmod(x, 6.283185307179586);
    if (isfinite(x)) portable_sincos(x, sine, cosine);
    else *sine = *cosine = NAN;
}

static void pose_camera_init(pose_camera *c, const double *camera) {
    const double *k = camera + 4;
    memset(c, 0, sizeof *c);
    c->lens.fx = camera[0], c->lens.fy = camera[1], c->lens.cx = camera[2], c->lens.cy = camera[3];
    c->fisheye = camera[18] != 0;
    if (c->fisheye) {
        c->lens.model = NAPA_LENS_FISHEYE;
        memcpy(c->lens.k, k, 4 * sizeof *k);
        double sine;
        c->lens.widest = fisheye_widest(c->lens.k);
        portable_sincos(c->lens.widest, &sine, &c->reach);
        return;
    }
    memcpy(c->lens.k, k, sizeof c->lens.k);
    c->lens.rational = k[5] != 0 || k[6] != 0 || k[7] != 0;
    c->lens.prism = k[8] != 0 || k[9] != 0 || k[10] != 0 || k[11] != 0;
    c->tilted = k[12] != 0 || k[13] != 0;
    if (!c->tilted) return;
    /* OpenCV's tilted sensor: R turns the sensor, and its plane is projected back along the optical axis. */
    double sx, cx, sy, cy;
    angle_sincos(k[12], &sx, &cx), angle_sincos(k[13], &sy, &cy);
    const double R[9] = {cy, sy * sx, -sy * cx, 0, cx, sx, sy, -cy * sx, cy * cx};
    const double P[9] = {R[8], 0, -R[2], 0, R[8], -R[5], 0, 0, 1};
    const double Q[9] = {1 / R[8], 0, R[2] / R[8], 0, 1 / R[8], R[5] / R[8], 0, 0, 1};
    const double Rt[9] = {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]};
    product3(P, R, c->tilt), product3(Rt, Q, c->untilt);
}

/* Whether a point in the camera's frame is where the camera can see it. */
static int pose_ahead(const pose_camera *c, const double p[3]) {
    return c->fisheye ? p[2] > c->reach * sqrt(dot3(p, p)) : p[2] > 0;
}

/* cv::projectPoints for a point in the camera's frame, and its derivative D by the point. Through a fisheye NaN for a
 * point it cannot see. */
static void pose_project(const pose_camera *c, const double p[3], double at[2], double D[2][3]) {
    if (c->fisheye) {
        vec2 pixel = {NAN, NAN};
        const int seen = pose_ahead(c, p) && lens_project_d(&c->lens, p, &pixel, D);
        at[0] = seen ? pixel.x : NAN, at[1] = seen ? pixel.y : NAN;
        for (int k = 0; k < 6 && D != NULL && !seen; k++) D[k / 3][k % 3] = NAN;
        return;
    }
    const double iz = p[2] != 0 ? 1 / p[2] : 1, a = p[0] * iz, b = p[1] * iz, f[2] = {c->lens.fx, c->lens.fy};
    double d[2], J[2][2];
    (void)bc_distort(&c->lens, a, b, &d[0], &d[1], D != NULL ? J : NULL);
    if (c->tilted) {
        const double v[3] = {d[0], d[1], 1}, z = dot3(c->tilt + 6, v), by = z != 0 ? 1 / z : 1;
        for (int i = 0; i < 2; i++) d[i] = by * dot3(c->tilt + 3 * i, v);
        for (int j = 0; j < 2 && D != NULL; j++) {
            const double u = J[0][j], w = J[1][j], dz = c->tilt[6] * u + c->tilt[7] * w;
            for (int i = 0; i < 2; i++) J[i][j] = by * (c->tilt[3 * i] * u + c->tilt[3 * i + 1] * w - d[i] * dz);
        }
    }
    at[0] = f[0] * d[0] + c->lens.cx, at[1] = f[1] * d[1] + c->lens.cy;
    for (int i = 0; i < 2 && D != NULL; i++) {
        D[i][0] = f[i] * J[i][0] * iz, D[i][1] = f[i] * J[i][1] * iz;
        D[i][2] = -f[i] * (J[i][0] * a + J[i][1] * b) * iz;
    }
}

/* A fisheye pixel's direction, of length 1, or NaN where the lens has none. */
static void pose_ray(const pose_camera *c, const double pixel[2], double ray[3]) {
    if (!lens_ray(&c->lens, (vec2){pixel[0], pixel[1]}, ray)) ray[0] = ray[1] = ray[2] = NAN;
}

/* Turns a fisheye's view toward the mean direction of count pixels. */
static void pose_aim(pose_camera *c, const double *pixels, size_t count) {
    double *x = c->turn, *y = c->turn + 3, *z = c->turn + 6, ray[3], sum[3] = {0, 0, 0};
    if (!c->fisheye) return;
    for (size_t i = 0; i < count; i++) {
        pose_ray(c, pixels + 2 * i, ray);
        for (int r = 0; r < 3; r++) sum[r] += ray[r];
    }
    const double length = sqrt(dot3(sum, sum));
    for (int r = 0; r < 3; r++) z[r] = sum[r] / length;
    const int least = fabs(z[0]) < 0.6 ? 0 : 1; /* an axis well off z */
    for (int r = 0; r < 3; r++) x[r] = (r == least) - z[least] * z[r];
    const double across = sqrt(dot3(x, x));
    for (int r = 0; r < 3; r++) x[r] /= across;
    cross3(z, x, y);
}

/* A direction or point from the turned view's axes to a fisheye camera's. */
static void pose_unturn(const pose_camera *c, double v[3]) {
    const double x = v[0], y = v[1], z = v[2];
    for (int r = 0; r < 3; r++) v[r] = c->turn[r] * x + c->turn[3 + r] * y + c->turn[6 + r] * z;
}

static void pose_unturn_rotation(const pose_camera *c, double R[9]) {
    double turned[9];
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < 3; k++) turned[3 * r + k] = c->turn[r] * R[k] + c->turn[3 + r] * R[3 + k] + c->turn[6 + r] * R[6 + k];
    memcpy(R, turned, sizeof turned);
}

/* cv::undistortPoints with its default five rounds. More would be more exact through a strong lens, but would give other
 * poses than OpenCV's solvers, which the several-tag pose still comes from. Through a fisheye, the place on the turned
 * view's plane, or NaN within 3 degrees of that plane's horizon. */
static void pose_undistort(const pose_camera *c, const double pixel[2], double out[2]) {
    if (c->fisheye) {
        double ray[3];
        pose_ray(c, pixel, ray);
        const double z = dot3(c->turn + 6, ray);
        for (int j = 0; j < 2; j++) out[j] = z > 0.05 ? dot3(c->turn + 3 * j, ray) / z : NAN;
        return;
    }
    const double *k = c->lens.k, u = (pixel[0] - c->lens.cx) / c->lens.fx, v = (pixel[1] - c->lens.cy) / c->lens.fy;
    double x0 = u, y0 = v;
    if (c->tilted) {
        const double p[3] = {u, v, 1}, z = dot3(c->untilt + 6, p), by = z != 0 ? 1 / z : 1;
        x0 = by * dot3(c->untilt, p), y0 = by * dot3(c->untilt + 3, p);
    }
    double x = x0, y = y0;
    for (int i = 0; i < 5; i++) {
        const double r2 = x * x + y * y;
        const double by = (1 + ((k[7] * r2 + k[6]) * r2 + k[5]) * r2) / (1 + ((k[4] * r2 + k[1]) * r2 + k[0]) * r2);
        if (by < 0) {
            x = u, y = v;
            break;
        }
        const double dx = 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x) + k[8] * r2 + k[9] * r2 * r2;
        const double dy = k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y + k[10] * r2 + k[11] * r2 * r2;
        x = (x0 - dx) * by, y = (y0 - dy) * by;
    }
    out[0] = x, out[1] = y;
}

/* exp([r]x). */
static void rotation_from_vector(const double r[3], double R[9]) {
    const double t = sqrt(dot3(r, r));
    double s, c, a = 1 - t * t / 6, b = 0.5 - t * t / 24;
    if (!(t < 1e-4)) angle_sincos(t, &s, &c), a = s / t, b = (1 - c) / (t * t);
    const double K[9] = {0, -r[2], r[1], r[2], 0, -r[0], -r[1], r[0], 0};
    product3(K, K, R);
    for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0) + a * K[i] + b * R[i];
}

/* The rotation vector of R, at most half a turn, from the largest part of its quaternion. */
static void rotation_to_vector(const double R[9], double r[3]) {
    const double w[3] = {R[7] - R[5], R[2] - R[6], R[3] - R[1]};
    const double sum[4] = {R[0] + R[4] + R[8], R[0] - R[4] - R[8], R[4] - R[0] - R[8], R[8] - R[0] - R[4]};
    int big = 0;
    for (int i = 1; i < 4; i++)
        if (sum[i] > sum[big]) big = i;
    double q[3], scalar = 1 + sum[0];
    memcpy(q, w, sizeof q);
    if (big > 0) {
        const int i = big - 1, j = (i + 1) % 3, k = (i + 2) % 3;
        q[i] = 1 + sum[big], q[j] = R[3 * i + j] + R[3 * j + i], q[k] = R[3 * i + k] + R[3 * k + i], scalar = w[i];
    }
    const double length = sqrt(dot3(q, q));
    const double by = length > 0 ? 2 * portable_atan2(length, fabs(scalar)) / length : length;
    for (int i = 0; i < 3; i++) r[i] = (scalar < 0 ? -by : by) * q[i];
}

/* other's offset from pose: [dt, r] with R_other = exp(r) R. */
static void pose_offset(const double *pose, const double *other, double d[6]) {
    double R[9];
    for (int r = 0; r < 3; r++) {
        d[r] = other[4 * r + 3] - pose[4 * r + 3];
        for (int c = 0; c < 3; c++) R[3 * r + c] = dot3(other + 4 * r, pose + 4 * c);
    }
    rotation_to_vector(R, d + 3);
}

static void pose_moved(const double *pose, const double d[6], double *out) {
    double R[9];
    rotation_from_vector(d + 3, R);
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) out[4 * r + c] = R[3 * r] * pose[c] + R[3 * r + 1] * pose[4 + c] + R[3 * r + 2] * pose[8 + c];
        out[4 * r + 3] = pose[4 * r + 3] + d[r];
    }
    out[12] = out[13] = out[14] = 0, out[15] = 1;
}

static void pose_inverse(const double *pose, double *out) {
    double T[16] = {0};
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) T[4 * r + c] = pose[4 * c + r];
        T[4 * r + 3] = -(pose[r] * pose[3] + pose[4 + r] * pose[7] + pose[8 + r] * pose[11]);
    }
    T[15] = 1;
    memcpy(out, T, sizeof T);
}

/* The same transform with both sides' axes turned from OpenCV's (x right, y down, z ahead) to WPILib's (x ahead, y left,
 * z up). */
static void rebase_to_wpilib(const double *pose, double *out) {
    static const int axis[3] = {2, 0, 1};
    static const double sign[3] = {1, -1, -1};
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) out[4 * r + c] = sign[r] * sign[c] * pose[4 * axis[r] + axis[c]] + 0.0; /* no -0 */
        out[4 * r + 3] = sign[r] * pose[4 * axis[r] + 3] + 0.0;
    }
    out[12] = out[13] = out[14] = 0, out[15] = 1;
}

/* A pose's squared residual in px^2, the information of its error for 1 px of noise (N) and its pull (g). axes, unless
 * NULL, turns the camera's axes into OpenCV's. HUGE_VAL when a point is nearer than depth, which may be -HUGE_VAL, or is
 * not finite. */
static double pose_normal(const pose_camera *c, const double *axes, const double *pose, const double *points,
                          const double *pixels, int count, double depth, double N[36], double g[6]) {
    double cost = 0;
    memset(N, 0, 36 * sizeof *N), memset(g, 0, 6 * sizeof *g);
    for (size_t i = 0; i < (size_t)count; i++) {
        double turned[3], p[3], q[3], at[2], D[2][3];
        for (int r = 0; r < 3; r++) turned[r] = dot3(pose + 4 * r, points + 3 * i), p[r] = turned[r] + pose[4 * r + 3];
        memcpy(q, p, sizeof q);
        for (int r = 0; r < 3 && axes != NULL; r++) q[r] = dot3(axes + 3 * r, p);
        if (depth > -HUGE_VAL && !((c->fisheye ? sqrt(dot3(q, q)) : q[2]) > depth && all_finite(q, 3))) return HUGE_VAL;
        pose_project(c, q, at, D);
        for (int s = 0; s < 2; s++) {
            double J[6];
            memcpy(J, D[s], 3 * sizeof *J);
            for (int r = 0; r < 3 && axes != NULL; r++) J[r] = D[s][0] * axes[r] + D[s][1] * axes[3 + r] + D[s][2] * axes[6 + r];
            cross3(turned, J, J + 3);
            const double e = pixels != NULL ? pixels[2 * i + s] - at[s] : 0;
            cost += e * e;
            for (int a = 0; a < 6; a++) {
                g[a] += J[a] * e;
                for (int b = a; b < 6; b++) N[6 * a + b] += J[a] * J[b];
            }
        }
    }
    for (int a = 1; a < 6; a++)
        for (int b = 0; b < a; b++) N[6 * a + b] = N[6 * b + a];
    return cost;
}

/* Leaves the eigenvalues of the symmetric n x n A on its diagonal, by Jacobi's rotations. V's rows, unless it is NULL,
 * receive the eigenvectors. */
static void eigenvalues(double *A, double *V, int n) {
    for (int i = 0; i < n * n && V != NULL; i++) V[i] = i % (n + 1) == 0;
    for (int round = 0, turned = 1; round < 30 && turned; round++) {
        turned = 0;
        for (int p = 0; p < n - 1; p++)
            for (int q = p + 1; q < n; q++) {
                const double App = A[n * p + p], Aqq = A[n * q + q], Apq = A[n * p + q], h = 0.5 * (Aqq - App);
                if (!(fabs(Apq) > 1e-17 * sqrt(fabs(App)) * sqrt(fabs(Aqq)))) continue;
                const double by = h / Apq, t = 1 / (by + copysign(sqrt(by * by + 1), by)), c = 1 / sqrt(1 + t * t), s = t * c;
                turned = 1;
                for (int k = 0; k < n; k++) {
                    const double x = A[n * k + p], y = A[n * k + q];
                    A[n * k + p] = c * x - s * y, A[n * k + q] = s * x + c * y;
                }
                for (int k = 0; k < n; k++) {
                    const double x = A[n * p + k], y = A[n * q + k];
                    A[n * p + k] = c * x - s * y, A[n * q + k] = s * x + c * y;
                }
                for (int k = 0; k < n && V != NULL; k++) {
                    const double x = V[n * p + k], y = V[n * q + k];
                    V[n * p + k] = c * x - s * y, V[n * q + k] = s * x + c * y;
                }
                A[n * p + q] = A[n * q + p] = 0;
            }
    }
}

/* noise^2 N^-1, by Cholesky's factor L; 0 when N leaves a direction unconstrained. */
static int pose_covariance(const double N[36], double noise, double *C) {
    double L[36] = {0}, K[36] = {0}, size = 0, inverse_size = 0;
    if (!all_finite(N, 36)) return 0;
    for (int c = 0; c < 6; c++)
        for (int r = c; r < 6; r++) {
            double v = N[6 * r + c];
            for (int k = 0; k < c; k++) v -= L[6 * r + k] * L[6 * c + k];
            if (r == c && !(v > 0)) return 0;
            L[6 * r + c] = r == c ? sqrt(v) : v / L[7 * c];
        }
    for (int c = 0; c < 6; c++) /* K = L^-1 */
        for (int r = c; r < 6; r++) {
            double v = r == c;
            for (int k = c; k < r; k++) v -= L[6 * r + k] * K[6 * k + c];
            K[6 * r + c] = v / L[7 * r];
        }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c <= r; c++) {
            double v = 0;
            for (int k = r; k < 6; k++) v += K[6 * k + r] * K[6 * k + c];
            if (r == c) size += N[7 * r], inverse_size += v;
            C[6 * r + c] = C[6 * c + r] = noise * noise * v;
        }
    /* The traces bound the eigenvalues' range, and rarely leave it open. */
    if (size * inverse_size * POSE_MIN_EIGENVALUE < 1) return 1;
    double A[36], least = HUGE_VAL, most = 0;
    memcpy(A, N, sizeof A);
    eigenvalues(A, NULL, 6);
    for (int i = 0; i < 6; i++) {
        if (!isfinite(A[7 * i])) return 0;
        least = fmin(least, A[7 * i]), most = fmax(most, A[7 * i]);
    }
    return least > POSE_MIN_EIGENVALUE * most;
}

/* The covariance of pose^-1's error from that of pose's: J C J^T with J = -[R^T, R^T [t]x; 0, R^T]. */
static void covariance_of_inverse(const double *pose, double *C) {
    double J[36] = {0}, M[36];
    const double t[3] = {pose[3], pose[7], pose[11]};
    for (int r = 0; r < 3; r++) {
        const double column[3] = {pose[r], pose[4 + r], pose[8 + r]};
        double turned[3];
        cross3(column, t, turned);
        for (int c = 0; c < 3; c++) J[6 * r + c] = J[6 * (3 + r) + 3 + c] = -column[c], J[6 * r + 3 + c] = -turned[c];
    }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            M[6 * r + c] = 0;
            for (int k = 0; k < 6; k++) M[6 * r + c] += J[6 * r + k] * C[6 * k + c];
        }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c <= r; c++) {
            double v = 0;
            for (int k = 0; k < 6; k++) v += M[6 * r + k] * J[6 * c + k];
            C[6 * r + c] = C[6 * c + r] = v;
        }
}

/* The weighted poses' second moment about the one at first, each variance raised by slack. 0 when it is not finite. */
static int pose_mixture(const double *poses, const double *covariances, const double *weights, int count, int first,
                        double slack, double *out) {
    memset(out, 0, 36 * sizeof *out);
    for (int i = 0; i < count; i++) {
        double d[6] = {0};
        if (i != first) pose_offset(poses + 16 * first, poses + 16 * i, d);
        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 6; c++) out[6 * r + c] += weights[i] * (covariances[36 * i + 6 * r + c] + d[r] * d[c]);
    }
    for (int r = 0; r < 6; r++) out[7 * r] *= 1 + slack;
    return all_finite(out, 36) && all_finite(poses, 16 * count);
}

/* exp(-cost / (2 tempering noise^2)) of each cost over the least, to add up to 1. */
static void pose_weights(const double *costs, int count, double noise, double tempering, double *weights) {
    double least = costs[0], sum = 0;
    for (int i = 1; i < count; i++) least = fmin(least, costs[i]);
    for (int i = 0; i < count; i++) weights[i] = portable_exp(-(costs[i] - least) / (2 * tempering * noise * noise)), sum += weights[i];
    for (int i = 0; i < count; i++) weights[i] /= sum;
}

/* Both rotations of a plane from the image p of a point of it and the image's slope there along the plane's axes, as IPPE
 * finds them (Collins and Bartoli, "Infinitesimal Plane-Based Pose Estimation", IJCV 2014). 0 when there are none. */
static int plane_rotations(const double p[2], const double slope[2][2], double R[2][9]) {
    /* toward turns the optical axis to the point's ray, and A is the slope seen along that ray: the top left of the
     * rotation that is left over, over the point's depth. */
    const double n = sqrt(1 + p[0] * p[0] + p[1] * p[1]), x = p[0] / n, y = p[1] / n, z = 1 / n, k = 1 / (1 + z);
    const double toward[9] = {1 - k * x * x, -k * x * y, x, -k * x * y, 1 - k * y * y, y, -x, -y, z};
    double B[2][2], A[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) B[i][j] = toward[3 * i + j] - p[i] * toward[6 + j];
    const double det = B[0][0] * B[1][1] - B[0][1] * B[1][0];
    for (int j = 0; j < 2; j++) {
        A[0][j] = (B[1][1] * slope[0][j] - B[0][1] * slope[1][j]) / det;
        A[1][j] = (B[0][0] * slope[1][j] - B[1][0] * slope[0][j]) / det;
    }
    const double a = A[0][0] * A[0][0] + A[0][1] * A[0][1], b = A[0][0] * A[1][0] + A[0][1] * A[1][1];
    const double c = A[1][0] * A[1][0] + A[1][1] * A[1][1];
    const double scale = sqrt(0.5 * (a + c + sqrt((a - c) * (a - c) + 4 * b * b)));
    if (!(scale >= 1.1920928955078125e-07 && scale < HUGE_VAL)) return 0; /* the lower is OpenCV's limit */
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) A[i][j] /= scale;
    /* The columns' third parts make them unit and square to each other; their common sign is free: two poses. */
    double b0 = 1 - A[0][0] * A[0][0] - A[1][0] * A[1][0], b1 = 1 - A[0][1] * A[0][1] - A[1][1] * A[1][1];
    b0 = b0 > 0 ? sqrt(b0) : 0, b1 = b1 > 0 ? sqrt(b1) : 0;
    if (-A[0][0] * A[0][1] - A[1][0] * A[1][1] < 0) b1 = -b1;
    for (int s = 0; s < 2; s++) {
        const double first[3] = {A[0][0], A[1][0], s ? -b0 : b0}, second[3] = {A[0][1], A[1][1], s ? -b1 : b1};
        double third[3];
        cross3(first, second, third);
        for (int r = 0; r < 3; r++) {
            R[s][3 * r] = dot3(toward + 3 * r, first), R[s][3 * r + 1] = dot3(toward + 3 * r, second);
            R[s][3 * r + 2] = dot3(toward + 3 * r, third);
        }
    }
    return 1;
}

/* The translation of a plane's points X, Y seen at q, whose mean is given, by least squares: t = q t_z + bend at each. */
typedef struct {
    double bend[2], over, under;
} plane_shift;

static void plane_shift_add(plane_shift *s, const double R[9], double X, double Y, const double q[2], const double mean[2]) {
    const double depth = R[6] * X + R[7] * Y;
    for (int j = 0; j < 2; j++) {
        const double bend = q[j] * depth - (R[3 * j] * X + R[3 * j + 1] * Y), from = q[j] - mean[j];
        s->bend[j] += bend, s->over -= from * bend, s->under += from * from;
    }
}

static void plane_shift_solve(const plane_shift *s, const double mean[2], int count, double t[3]) {
    t[2] = s->over / s->under;
    for (int j = 0; j < 2; j++) t[j] = mean[j] * t[2] + s->bend[j] / count;
}

/* A tag's corner k from its centre, in half sides, in the order of SOLVEPNP_IPPE_SQUARE. */
static const double TAG_CORNER[4][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, -1}};

/* Both poses of a square of side 2 half seen at four undistorted points. 0 when it has none. */
static int square_poses(const double q[4][2], double half, double R[2][9], double t[2][3]) {
    const double d0[2] = {q[2][0] - q[0][0], q[2][1] - q[0][1]}, d1[2] = {q[3][0] - q[1][0], q[3][1] - q[1][1]};
    const double e[2] = {q[1][0] - q[0][0], q[1][1] - q[0][1]}, area = d0[0] * d1[1] - d0[1] * d1[0];
    if (!(fabs(half * area) >= 1e-9)) return 0; /* OpenCV's limit */
    /* The diagonals cross at the centre, a share u along one and v along the other, which gives the corners' depths
     * over the centre's. */
    const double u = (e[0] * d1[1] - e[1] * d1[0]) / area, v = (e[0] * d0[1] - e[1] * d0[0]) / area;
    const double w[4] = {2 * (1 - u), 2 * (1 - v), 2 * u, 2 * v};
    const double p[2] = {q[0][0] + u * d0[0], q[0][1] + u * d0[1]};
    const double wx = (w[1] - w[0]) / 2, wy = (w[1] - w[2]) / 2;
    double slope[2][2], mean[2];
    for (int i = 0; i < 2; i++) {
        slope[i][0] = ((w[1] * q[1][i] - w[0] * q[0][i]) / 2 - p[i] * wx) / half;
        slope[i][1] = ((w[1] * q[1][i] - w[2] * q[2][i]) / 2 - p[i] * wy) / half;
        mean[i] = (q[0][i] + q[1][i] + q[2][i] + q[3][i]) / 4;
    }
    if (!plane_rotations(p, (const double (*)[2])slope, R)) return 0;
    for (int s = 0; s < 2; s++) {
        plane_shift shift = {{0, 0}, 0, 0};
        for (int k = 0; k < 4; k++) plane_shift_add(&shift, R[s], half * TAG_CORNER[k][0], half * TAG_CORNER[k][1], q[k], mean);
        plane_shift_solve(&shift, mean, 4, t[s]);
    }
    return 1;
}

/* Takes a fisheye's pose to the nearest least error in pixels, whose square sum it returns. The poses above have the least
 * error between directions, and toward the rim the same noise in pixels is ever more of that outward than around. The
 * covariances are of this one's. */
static double pose_polish(const pose_camera *c, const double *points, const double *pixels, int count, double *pose) {
    double N[36], g[6], M[36], h[6], damping = 0;
    double at = pose_normal(c, NULL, pose, points, pixels, count, POSE_MIN_DEPTH, N, g);
    for (int round = 0; round < POSE_POLISH_ROUNDS && at < HUGE_VAL; round++) {
        double system[6 * 7], step[6], next[16], gain = 0;
        for (int r = 0; r < 6; r++) {
            memcpy(system + 7 * r, N + 6 * r, 6 * sizeof *N), system[7 * r + 6] = g[r];
            system[8 * r] *= 1 + damping;
        }
        if (!solve_linear(system, 6, step)) break;
        for (int r = 0; r < 6; r++) gain += g[r] * step[r];
        if (!(gain > 1e-9)) break; /* px^2 */
        pose_moved(pose, step, next);
        const double lower = pose_normal(c, NULL, next, points, pixels, count, POSE_MIN_DEPTH, M, h);
        if (lower < at) {
            at = lower, damping = damping < 1e-3 ? 0 : damping / 10;
            memcpy(pose, next, sizeof next), memcpy(N, M, sizeof N), memcpy(g, h, sizeof g);
        } else {
            damping = damping < 1e-3 ? 1e-2 : 10 * damping;
        }
    }
    return at;
}

/* The angle between two poses' rotations. */
static double pose_turn(const double *a, const double *b) {
    double d[6];
    pose_offset(a, b, d);
    return sqrt(dot3(d + 3, d + 3));
}

/* Polishes both poses of a tag. Where the second has no least error of its own and runs into the first, as it can for a
 * tag nearly facing the camera, it stays where it was. */
static void polish_square(const pose_camera *c, const double *seen, double half, const int ahead[2], double R[2][9],
                          double t[2][3], double errors[2]) {
    double points[12], from[2][16], to[2][16];
    for (int k = 0; k < 4; k++) points[3 * k] = half * TAG_CORNER[k][0], points[3 * k + 1] = half * TAG_CORNER[k][1], points[3 * k + 2] = 0;
    int keep[2] = {!ahead[0], !ahead[1]};
    double squares[2] = {HUGE_VAL, HUGE_VAL};
    for (int s = 0; s < 2; s++) {
        if (keep[s]) continue;
        for (int r = 0; r < 3; r++) memcpy(from[s] + 4 * r, R[s] + 3 * r, 3 * sizeof *R[s]), from[s][4 * r + 3] = t[s][r];
        memcpy(to[s], from[s], sizeof to[s]);
        squares[s] = pose_polish(c, points, seen, 4, to[s]);
    }
    if (ahead[0] && ahead[1] && pose_turn(to[0], to[1]) < 0.1 * pose_turn(from[0], from[1])) keep[errors[1] >= errors[0]] = 1;
    for (int s = 0; s < 2; s++) {
        if (keep[s] || !(squares[s] < HUGE_VAL)) continue;
        const double centre[3] = {to[s][3], to[s][7], to[s][11]};
        if (!pose_ahead(c, centre)) continue;
        for (int r = 0; r < 3; r++) memcpy(R[s] + 3 * r, to[s] + 4 * r, 3 * sizeof *R[s]), t[s][r] = to[s][4 * r + 3];
        errors[s] = sqrt(squares[s] / 4);
    }
}

int napa_pose_squares(const double *pixels, int count, double size, const double *camera, double max_error, double *out) {
    if (count < 0 || camera == NULL || (count > 0 && (pixels == NULL || out == NULL))) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    const double half = size / 2;
    for (size_t i = 0; i < (size_t)count; i++, out += NAPA_POSE_SQUARE) {
        const double *seen = pixels + 8 * i;
        double q[4][2], R[2][9], t[2][3], vectors[2][6], errors[2];
        int kept = 0, from[2] = {0, 1}, ahead[2];
        memset(out, 0, NAPA_POSE_SQUARE * sizeof *out);
        if (!all_finite(seen, 8)) continue;
        pose_aim(&lens, seen, 4);
        for (int k = 0; k < 4; k++) pose_undistort(&lens, seen + 2 * k, q[k]);
        if (!square_poses((const double (*)[2])q, half, R, t)) continue;
        for (int s = 0; s < 2; s++) {
            double sum = 0;
            ahead[s] = t[s][2] > 0;
            for (int k = 0; k < 4; k++) {
                const double X = half * TAG_CORNER[k][0], Y = half * TAG_CORNER[k][1];
                double p[3], at[2];
                for (int r = 0; r < 3; r++) p[r] = R[s][3 * r] * X + R[s][3 * r + 1] * Y + t[s][r];
                ahead[s] = ahead[s] && p[2] > 0;
                if (lens.fisheye) pose_unturn(&lens, p);
                pose_project(&lens, p, at, NULL);
                sum += (at[0] - seen[2 * k]) * (at[0] - seen[2 * k]) + (at[1] - seen[2 * k + 1]) * (at[1] - seen[2 * k + 1]);
            }
            errors[s] = sqrt(sum / 4);
            if (!lens.fisheye) continue;
            pose_unturn_rotation(&lens, R[s]), pose_unturn(&lens, t[s]);
            /* Its corners can be in sight all around its centre behind the camera. */
            ahead[s] = ahead[s] && isfinite(errors[s]) && pose_ahead(&lens, t[s]);
        }
        if (lens.fisheye) polish_square(&lens, seen, half, ahead, R, t, errors);
        for (int s = 0; s < 2; s++) {
            rotation_to_vector(R[s], vectors[s]);
            memcpy(vectors[s] + 3, t[s], sizeof t[s]);
            if (ahead[s] && all_finite(vectors[s], 6) && isfinite(errors[s])) from[kept++] = s;
        }
        if (kept == 2 && errors[1] < errors[0]) from[0] = 1, from[1] = 0;
        if (kept == 0 || errors[from[0]] > max_error) continue;
        for (int s = 0; s < kept; s++) {
            double *pose = out + 16 + 16 * s;
            memcpy(out + 6 * s, vectors[from[s]], sizeof vectors[0]), out[12 + s] = errors[from[s]];
            for (int r = 0; r < 3; r++) memcpy(pose + 4 * r, R[from[s]] + 3 * r, 3 * sizeof *pose), pose[4 * r + 3] = t[from[s]][r];
            pose[15] = 1;
        }
        out[14] = kept, out[15] = sqrt(dot3(out + 3, out + 3));
    }
    return 0;
}

int napa_camera_from_tag(const double *vectors, double size, const double *camera, const double *field_from_tag,
                         double *field_from_camera) {
    if (vectors == NULL || field_from_tag == NULL || field_from_camera == NULL) return -1;
    if (!all_finite(vectors, 12)) return 0;
    pose_camera lens = {0}; /* unless it is a fisheye, all that is asked of it is that z > 0 */
    if (camera != NULL && camera[18] != 0) pose_camera_init(&lens, camera);
    for (int s = 0; s < 2; s++) {
        const double *t = vectors + 6 * s + 3;
        double R[9], W[16] = {0}, back[16], *out = field_from_camera + 16 * s;
        rotation_from_vector(vectors + 6 * s, R);
        int ahead = pose_ahead(&lens, t);
        for (int k = 0; k < 4; k++) {
            double p[3];
            for (int r = 0; r < 3; r++) p[r] = size / 2 * (R[3 * r] * TAG_CORNER[k][0] + R[3 * r + 1] * TAG_CORNER[k][1]) + t[r];
            ahead = ahead && pose_ahead(&lens, p);
        }
        if (!ahead) return 0;
        for (int r = 0; r < 3; r++) memcpy(W + 4 * r, R + 3 * r, 3 * sizeof *W), W[4 * r + 3] = t[r];
        rebase_to_wpilib(W, back);
        pose_inverse(back, back);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 4; c++) {
                out[4 * r + c] = c == 3 ? field_from_tag[4 * r + 3] : 0;
                for (int k = 0; k < 3; k++) out[4 * r + c] += field_from_tag[4 * r + k] * back[4 * k + c];
            }
        out[12] = out[13] = out[14] = 0, out[15] = 1;
    }
    return all_finite(field_from_camera, 32) ? 1 : -2;
}

int napa_pose_pairs(const double *poses, int *solutions, int count, int inverse, const double *axes, const double *points,
                    const double *pixels, int point_count, const double *camera, double noise, double tempering, double slack,
                    double *covariances, double *weights, double *summaries) {
    if (count < 0 || point_count < 0 || camera == NULL) return -1;
    if (count > 0 && point_count > 0 && (points == NULL || pixels == NULL)) return -1;
    if (count > 0 && (poses == NULL || solutions == NULL || covariances == NULL || weights == NULL || summaries == NULL)) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    for (size_t i = 0; i < (size_t)count; i++) {
        const double *pair = poses + 32 * i;
        double *own = covariances + 72 * i, *weight = weights + 2 * i, costs[2], N[36], g[6];
        int valid = 0;
        for (int s = 0; s < solutions[i] && s < 2 && valid == s; s++) {
            double seen[16];
            if (inverse) pose_inverse(pair + 16 * s, seen);
            else memcpy(seen, pair + 16 * s, sizeof seen);
            costs[s] = pose_normal(&lens, axes, seen, points, pixels + 2 * i * (size_t)point_count, point_count, -HUGE_VAL, N, g);
            if (!pose_covariance(N, noise, own + 36 * s)) break;
            if (inverse) covariance_of_inverse(seen, own + 36 * s);
            valid++;
        }
        solutions[i] = valid;
        if (valid == 1) weight[0] = 1;
        if (valid == 2) pose_weights(costs, 2, noise, tempering, weight);
        for (int s = 0; s < valid; s++)
            if (!pose_mixture(pair, own, weight, valid, s, slack, summaries + 36 * (2 * i + s))) return -2;
    }
    return 0;
}

int napa_pose_path(const double *start, const double *mirror, int inverse, const double *axes, const double *points,
                   const double *pixels, int point_count, const double *camera, double noise, double tempering, double slack,
                   double skip_sigmas, double skip_cost, const double *steps, int step_count, int rounds, double *poses,
                   double *covariances, double *weights, double *summary) {
    if (start == NULL || point_count < 0 || (point_count > 0 && points == NULL) || camera == NULL || poses == NULL ||
        covariances == NULL || weights == NULL || summary == NULL || step_count < 1 || step_count > POSE_MAX_STEPS) return -1;
    if (mirror != NULL && (pixels == NULL || steps == NULL || steps[0] != 0)) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    double N[36], g[6], costs[POSE_MAX_STEPS], d[6];
    int count = 1;
    const double cost = pose_normal(&lens, axes, start, points, pixels, point_count, -HUGE_VAL, N, g);
    memcpy(poses, start, 16 * sizeof *poses);
    if (!pose_covariance(N, noise, covariances)) return 0;
    weights[0] = 1;
    double angle = 0;
    if (mirror != NULL) pose_offset(start, mirror, d), angle = sqrt(dot3(d + 3, d + 3));
    if (!(angle < 1e-9) && mirror != NULL) {
        double along = 0, axis[3], across[2][3];
        for (int r = 0; r < 3; r++) along += d[3 + r] * dot3(covariances + 6 * (3 + r) + 3, d + 3);
        const double far = pose_normal(&lens, axes, mirror, points, pixels, point_count, -HUGE_VAL, N, g);
        const int skip = angle > skip_sigmas * sqrt(along / (angle * angle)) && far - cost > skip_cost * noise * noise;
        for (int r = 0; r < 3; r++) axis[r] = d[3 + r] / angle;
        const int small = fabs(axis[0]) < 0.6 ? 0 : 1;
        const double other[3] = {small == 0, small == 1, 0};
        cross3(axis, other, across[0]);
        const double length = sqrt(dot3(across[0], across[0]));
        for (int r = 0; r < 3; r++) across[0][r] /= length;
        cross3(axis, across[0], across[1]);
        for (int s = 0; s < step_count && !skip; s++) {
            /* Turned a share of the way to the mirror, then the other five degrees of freedom solved again. */
            double *pose = poses + 16 * count, step[6];
            for (int r = 0; r < 6; r++) step[r] = steps[s] * d[r];
            if (s == 0) pose = poses;
            else pose_moved(start, step, pose);
            double at = pose_normal(&lens, axes, pose, points, pixels, point_count, POSE_MIN_DEPTH, N, g);
            if (!isfinite(at)) {
                if (s == 0) break;
                continue;
            }
            for (int round = 0; round < rounds && s > 0; round++) {
                double F[6][5] = {{0}}, NF[6][5], system[5 * 6], x[5], trace = 0, next[16], M[36], h[6], better = HUGE_VAL;
                for (int r = 0; r < 3; r++) F[r][r] = 1, F[3 + r][3] = across[0][r], F[3 + r][4] = across[1][r];
                for (int r = 0; r < 6; r++)
                    for (int c = 0; c < 5; c++) {
                        NF[r][c] = 0;
                        for (int k = 0; k < 6; k++) NF[r][c] += N[6 * r + k] * F[k][c];
                    }
                for (int r = 0; r < 5; r++)
                    for (int c = 0; c < 6; c++) {
                        system[6 * r + c] = 0;
                        for (int k = 0; k < 6; k++) system[6 * r + c] += F[k][r] * (c < 5 ? NF[k][c] : g[k]);
                    }
                for (int r = 0; r < 5; r++) trace += system[7 * r];
                for (int r = 0; r < 5; r++) system[7 * r] += 1e-9 * trace / 5 + 1e-12;
                if (!solve_linear(system, 5, x)) break;
                for (int half = 0; half < 3; half++) {
                    const double by = half == 0 ? 1 : half == 1 ? 0.5 : 0.25;
                    for (int r = 0; r < 6; r++) {
                        step[r] = 0;
                        for (int c = 0; c < 5; c++) step[r] += by * F[r][c] * x[c];
                    }
                    pose_moved(pose, step, next);
                    better = pose_normal(&lens, axes, next, points, pixels, point_count, POSE_MIN_DEPTH, M, h);
                    if (better < at) break;
                }
                if (!(better < at)) break;
                at = better;
                memcpy(pose, next, sizeof next), memcpy(N, M, sizeof N), memcpy(g, h, sizeof g);
            }
            if (s == 0) {
                costs[0] = at;
            } else if (pose_covariance(N, noise, covariances + 36 * count)) {
                costs[count++] = at;
            }
        }
        if (count > 1) pose_weights(costs, count, noise, tempering, weights);
    }
    for (int i = 0; i < count && inverse; i++) {
        covariance_of_inverse(poses + 16 * i, covariances + 36 * i);
        pose_inverse(poses + 16 * i, poses + 16 * i);
    }
    return pose_mixture(poses, covariances, weights, count, 0, slack, summary) ? count : -2;
}

static void flattened(const double *point, const double *centroid, const double *axes, double X[2]) {
    const double from[3] = {point[0] - centroid[0], point[1] - centroid[1], point[2] - centroid[2]};
    X[0] = dot3(axes, from), X[1] = dot3(axes + 3, from);
}

int napa_pose_mirror(const double *pose, const double *points, const double *pixels, int count, const double *camera,
                     double *mirror) {
    if (pose == NULL || points == NULL || pixels == NULL || camera == NULL || mirror == NULL || count < 4) return -1;
    pose_camera lens;
    pose_camera_init(&lens, camera);
    pose_aim(&lens, pixels, (size_t)count);
    double from[12]; /* pose's rotation, in the turned view */
    memcpy(from, pose, sizeof from);
    for (int r = 0; r < 3 && lens.fisheye; r++)
        for (int c = 0; c < 3; c++) from[4 * r + c] = lens.turn[3 * r] * pose[c] + lens.turn[3 * r + 1] * pose[4 + c] + lens.turn[3 * r + 2] * pose[8 + c];
    /* The plane: its axes, the normal last, are the eigenvectors of the points' scatter about their centroid. */
    double centroid[3] = {0, 0, 0}, scatter[9] = {0}, turned[9], plane_axes[9];
    for (size_t i = 0; i < (size_t)count; i++)
        for (int r = 0; r < 3; r++) centroid[r] += points[3 * i + r] / count;
    for (size_t i = 0; i < (size_t)count; i++)
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                scatter[3 * r + c] += (points[3 * i + r] - centroid[r]) * (points[3 * i + c] - centroid[c]);
    if (!all_finite(scatter, 9)) return 0;
    eigenvalues(scatter, turned, 3);
    int normal = 0, widest = 0;
    for (int i = 1; i < 3; i++) {
        if (scatter[4 * i] < scatter[4 * normal]) normal = i;
        if (scatter[4 * i] > scatter[4 * widest]) widest = i;
    }
    if (!(scatter[4 * normal] <= POSE_FLAT * POSE_FLAT * scatter[4 * widest])) return 0;
    for (int k = 0; k < 2; k++) memcpy(plane_axes + 3 * k, turned + 3 * ((normal + 1 + k) % 3), 3 * sizeof *turned);
    cross3(plane_axes, plane_axes + 3, plane_axes + 6);
    double q[2], mean[2] = {0, 0}, shape[2] = {0, 0}, moment[3] = {0, 0, 0}, across[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < (size_t)count; i++) {
        pose_undistort(&lens, pixels + 2 * i, q);
        for (int j = 0; j < 2; j++) mean[j] += q[j] / count;
    }
    for (size_t i = 0; i < (size_t)count; i++) {
        double X[2];
        flattened(points + 3 * i, centroid, plane_axes, X);
        pose_undistort(&lens, pixels + 2 * i, q);
        for (int j = 0; j < 2; j++) {
            shape[0] += X[j] * X[j], shape[1] += (q[j] - mean[j]) * (q[j] - mean[j]);
            for (int k = 0; k < 2; k++) across[2 * j + k] -= (q[j] - mean[j]) * X[k] / count;
        }
    }
    /* The homography from the plane to the image (Harker and O'Leary, "Computation of Homographies", BMVC 2005), as in
     * OpenCV's IPPE, with both sides scaled: its last row is the eigenvector of S, and the others follow from it. */
    const double a = sqrt(2.0 * count / shape[0]), b = sqrt(2.0 * count / shape[1]);
    double S[9] = {0}, V[9], G[2][2][3] = {{{0}}}, F[2][2][3];
    for (size_t i = 0; i < (size_t)count; i++) {
        double A[2];
        flattened(points + 3 * i, centroid, plane_axes, A);
        A[0] *= a, A[1] *= a;
        pose_undistort(&lens, pixels + 2 * i, q);
        moment[0] += A[0] * A[0], moment[1] += A[0] * A[1], moment[2] += A[1] * A[1];
        for (int j = 0; j < 2; j++) {
            const double to = b * (q[j] - mean[j]);
            const double m[3] = {-to * A[0] - a * b * across[2 * j], -to * A[1] - a * b * across[2 * j + 1], -to};
            for (int k = 0; k < 3; k++) {
                G[j][0][k] += A[0] * m[k], G[j][1][k] += A[1] * m[k];
                for (int l = 0; l < 3; l++) S[3 * k + l] += m[k] * m[l];
            }
        }
    }
    const double det = moment[0] * moment[2] - moment[1] * moment[1];
    for (int j = 0; j < 2; j++)
        for (int k = 0; k < 3; k++) {
            F[j][0][k] = (moment[2] * G[j][0][k] - moment[1] * G[j][1][k]) / det;
            F[j][1][k] = (moment[0] * G[j][1][k] - moment[1] * G[j][0][k]) / det;
        }
    for (int j = 0; j < 2; j++)
        for (int k = 0; k < 3; k++)
            for (int l = 0; l < 3; l++) S[3 * k + l] -= G[j][0][k] * F[j][0][l] + G[j][1][k] * F[j][1][l];
    if (!all_finite(S, 9)) return 0;
    eigenvalues(S, V, 3);
    int least = 0;
    for (int i = 1; i < 3; i++)
        if (S[4 * i] < S[4 * least]) least = i;
    const double *h = V + 3 * least;
    double p[2], slope[2][2], R[2][9], far = HUGE_VAL;
    for (int j = 0; j < 2; j++) {
        const double at = -a * b * (across[2 * j] * h[0] + across[2 * j + 1] * h[1]) / h[2];
        p[j] = mean[j] + at / b;
        for (int k = 0; k < 2; k++) slope[j][k] = a / b * (-dot3(F[j][k], h) - at * h[k]) / h[2];
    }
    if (!plane_rotations(p, (const double (*)[2])slope, R)) return 0;
    for (int s = 0; s < 2; s++) {
        plane_shift shift = {{0, 0}, 0, 0};
        double found[16] = {0}, t[3], own = 0;
        for (size_t i = 0; i < (size_t)count; i++) {
            double X[2];
            flattened(points + 3 * i, centroid, plane_axes, X);
            pose_undistort(&lens, pixels + 2 * i, q);
            plane_shift_add(&shift, R[s], X[0], X[1], q, mean);
        }
        plane_shift_solve(&shift, mean, count, t);
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                found[4 * r + c] = R[s][3 * r] * plane_axes[c] + R[s][3 * r + 1] * plane_axes[3 + c] + R[s][3 * r + 2] * plane_axes[6 + c];
                own += found[4 * r + c] * from[4 * r + c];
            }
            found[4 * r + 3] = t[r] - dot3(found + 4 * r, centroid);
        }
        found[15] = 1;
        int ahead = all_finite(found, 16);
        for (size_t i = 0; i < (size_t)count; i++) ahead = ahead && dot3(found + 8, points + 3 * i) + found[11] > 0;
        /* own is the trace of the turn from pose: the less, the farther. */
        if (ahead && own < far) far = own, memcpy(mirror, found, sizeof found);
    }
    for (int c = 0; c < 4 && lens.fisheye && far < HUGE_VAL; c++) {
        double column[3] = {mirror[c], mirror[4 + c], mirror[8 + c]};
        pose_unturn(&lens, column);
        for (int r = 0; r < 3; r++) mirror[4 * r + c] = column[r];
    }
    return far < HUGE_VAL;
}
