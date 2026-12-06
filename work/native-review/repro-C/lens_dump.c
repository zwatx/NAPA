/* Review repro (part C): dump NAPA's lens model so Python can compare it with OpenCV.
 * usage: lens_dump MODE MODEL fx fy cx cy skew count k...
 *   MODE proj: stdin "X Y Z" -> "ok px py"
 *   MODE ray:  stdin "u v"   -> "ok rx ry rz"
 *   MODE jac:  stdin "X Y Z" -> "ok maxerr" (analytic D vs central differences, relative to |D|) */
#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc < 9) return 2;
    const char *mode = argv[1];
    int model = atoi(argv[2]);
    double in[5], co[14] = {0};
    for (int i = 0; i < 5; i++) in[i] = atof(argv[3 + i]);
    int count = atoi(argv[8]);
    for (int i = 0; i < count; i++) co[i] = atof(argv[9 + i]);
    napa_detector *det = napa_create();
    if (napa_set_lens(det, model, in, co, count) != 0) { fprintf(stderr, "set_lens failed\n"); return 3; }
    const napa_lens *L = &det->lens;
    if (!strcmp(mode, "proj")) {
        double r[3];
        while (scanf("%lf %lf %lf", &r[0], &r[1], &r[2]) == 3) {
            vec2 p = {NAN, NAN};
            int ok = lens_project(L, r, &p);
            printf("%d %.17g %.17g\n", ok, p.x, p.y);
        }
    } else if (!strcmp(mode, "ray")) {
        vec2 p;
        while (scanf("%lf %lf", &p.x, &p.y) == 2) {
            double r[3] = {NAN, NAN, NAN};
            int ok = lens_ray(L, p, r);
            printf("%d %.17g %.17g %.17g\n", ok, r[0], r[1], r[2]);
        }
    } else if (!strcmp(mode, "jac")) {
        double r[3];
        while (scanf("%lf %lf %lf", &r[0], &r[1], &r[2]) == 3) {
            vec2 p;
            double D[2][3];
            int ok = lens_project_d(L, r, &p, D);
            double err = 0, mag = 0;
            for (int j = 0; j < 3 && ok; j++) {
                double h = 1e-6 * (fabs(r[j]) + 1e-3), rp[3] = {r[0], r[1], r[2]}, rm[3] = {r[0], r[1], r[2]};
                rp[j] += h, rm[j] -= h;
                vec2 a, b;
                if (!lens_project(L, rp, &a) || !lens_project(L, rm, &b)) { ok = 0; break; }
                double nx = (a.x - b.x) / (2 * h), ny = (a.y - b.y) / (2 * h);
                err = fmax(err, fmax(fabs(nx - D[0][j]), fabs(ny - D[1][j])));
                mag = fmax(mag, fmax(fabs(D[0][j]), fabs(D[1][j])));
            }
            printf("%d %.3g\n", ok, mag > 0 ? err / mag : err);
        }
    }
    napa_destroy(det);
    return 0;
}
