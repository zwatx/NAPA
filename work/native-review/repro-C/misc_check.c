/* Review repro (part C): median_even, square_to_quad, the TLS fits, profile_fixed, the kappa grid. Prints results;
 * profile output is also dumped so the SIMD and NAPA_NO_SIMD builds can be diffed. */
#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>

static uint64_t rng = 88172645463325252ull;
static double uni(void) {
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return (rng >> 11) * (1.0 / 9007199254740992.0);
}

int main(int argc, char **argv) {
    /* median_even against qsort, with many ties */
    int bad = 0;
    for (int trial = 0; trial < 200000; trial++) {
        int n = 2 + 2 * (int)(uni() * 34); /* 2..68 even */
        double v[68], s[68];
        int levels = 1 + (int)(uni() * 6);
        for (int i = 0; i < n; i++) v[i] = s[i] = trial & 1 ? (int)(uni() * levels) : uni() * 255;
        qsort(s, (size_t)n, sizeof *s, compare_doubles);
        double want = 0.5 * (s[n / 2 - 1] + s[n / 2]), got = median_even(v, n);
        if (got != want) bad++;
    }
    printf("median_even mismatches: %d / 200000\n", bad);

    /* square_to_quad maps the unit square's corners to q0..q3 */
    double worst = 0;
    for (int trial = 0; trial < 100000; trial++) {
        vec2 q[4];
        for (int k = 0; k < 4; k++) q[k].x = uni() * 1000, q[k].y = uni() * 1000;
        if (signed_area(q) < 100) continue;
        double H[9];
        square_to_quad(q, H);
        const double uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int k = 0; k < 4; k++) {
            vec2 p = project(H, uv[k][0], uv[k][1]);
            worst = fmax(worst, hypot(p.x - q[k].x, p.y - q[k].y));
        }
    }
    printf("square_to_quad worst corner error (non-degenerate): %.3g px\n", worst);
    {
        vec2 q[4] = {{0, 0}, {10, 0}, {5, 5}, {0, 10}}; /* q2 on the line q1-q3: den == 0 */
        double H[9];
        square_to_quad(q, H);
        vec2 p = project(H, 1, 1);
        printf("square_to_quad collinear q1 q2 q3: (1,1) -> (%g, %g), q2 is (5, 5); H[6..7] = %g %g\n", p.x, p.y, H[6], H[7]);
    }

    /* fit_side_line_impl direction against atan2 of the covariance */
    double worst_angle = 0;
    for (int trial = 0; trial < 100000; trial++) {
        double px[12], py[12], wt[12], ang = uni() * 3.14159265358979323846, lx, ly, dx, dy;
        if (trial % 4 == 0) ang = 3.14159265358979323846 / 2; /* vertical */
        if (trial % 4 == 1) ang = 0;
        for (int i = 0; i < 12; i++) {
            const double t = uni() * 40 - 20, e = (uni() - 0.5) * 0.2;
            px[i] = 100 + t * cos(ang) - e * sin(ang), py[i] = 50 + t * sin(ang) + e * cos(ang), wt[i] = 0.5 + uni();
        }
        if (!fit_side_line(px, py, wt, 12, 2.0, &lx, &ly, &dx, &dy)) { printf("fit failed\n"); continue; }
        double d = fabs(sin(atan2(dy, dx) - ang));
        if (!(d <= worst_angle)) worst_angle = d;
        if (fabs(hypot(dx, dy) - 1) > 1e-12) printf("direction not unit: %g\n", hypot(dx, dy));
    }
    printf("fit_side_line worst |sin(angle error)|: %.3g\n", worst_angle);

    /* kappa grid: is cost[20] really kappa 0? */
    printf("kappa at g = 20: %.3g (exactly zero: %d)\n", -0.4 + 0.02 * 20, -0.4 + 0.02 * 20 == 0.0);

    /* profile_fixed against sample_bilinear on a random image */
    enum { W = 200, Hh = 150 };
    static uint8_t img[W * Hh];
    for (int i = 0; i < W * Hh; i++) img[i] = (uint8_t)(uni() * 256);
    image_view im = {img, W, Hh, W, 0, NULL};
    double worst_profile = 0;
    FILE *dump = argc > 1 ? fopen(argv[1], "w") : NULL;
    for (int trial = 0; trial < 20000; trial++) {
        const int K = 11 + 4 * (int)(uni() * 2);
        const double step = 0.2 + uni() * 3, ang = uni() * 2 * 3.14159265358979323846, nx = cos(ang), ny = sin(ang);
        const double x0 = 50 + uni() * 100, y0 = 40 + uni() * 70;
        int32_t fxp = (int32_t)(x0 * 65536.0), fyp = (int32_t)(y0 * 65536.0);
        double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
        int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
        int64_t endx = fxp + (int64_t)(K - 1) * ixp, endy = fyp + (int64_t)(K - 1) * iyp;
        if (endx < 0 || endy < 0 || endx >= ((int64_t)(W - 1) << 16) || endy >= ((int64_t)(Hh - 1) << 16)) continue;
        int64_t prof[16];
        profile_fixed(img, W, fxp, fyp, ixp, iyp, K, prof);
        for (int j = 0; j < K; j++) {
            const double ref = sample_bilinear(&im, (fxp + (double)j * ixp) / 65536.0, (fyp + (double)j * iyp) / 65536.0);
            worst_profile = fmax(worst_profile, fabs(prof[j] / 16777216.0 - ref));
            if (dump) fprintf(dump, "%lld\n", (long long)prof[j]);
        }
    }
    if (dump) fclose(dump);
    printf("profile_fixed worst |fixed - float bilinear|: %.4f grey\n", worst_profile);
    return 0;
}
