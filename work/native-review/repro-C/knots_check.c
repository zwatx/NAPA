/* Review repro (part C): lens_profile's Hermite interpolation against exact projection, for short and long sides.
 * The comment at lens_side says "exact to well under a thousandth of a pixel". */
#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>

static void run(const char *name, int model, const double intr[5], const double *k, int count, vec2 c0, double side) {
    napa_detector *det = napa_create();
    if (napa_set_lens(det, model, intr, k, count) != 0) { printf("set_lens failed\n"); return; }
    vec2 in[4] = {{c0.x, c0.y}, {c0.x + side, c0.y + 0.1 * side}, {c0.x + 1.05 * side, c0.y + 1.1 * side}, {c0.x - 0.05 * side, c0.y + side}};
    lens_frame f;
    vec2 plane[4];
    if (!lens_frame_build(&det->lens, in, &f, plane)) { printf("%s: frame failed\n", name); napa_destroy(det); return; }
    double worst = 0, worst_n = 0;
    for (int s = 0; s < 4; s++) {
        vec2 a = plane[s], b = plane[(s + 1) & 3];
        double len = hypot(in[(s + 1) & 3].x - in[s].x, in[(s + 1) & 3].y - in[s].y);
        lens_side ls;
        vec2 A = in[s], B = in[(s + 1) & 3], cen = {0.25 * (in[0].x + in[1].x + in[2].x + in[3].x), 0.25 * (in[0].y + in[1].y + in[2].y + in[3].y)};
        double nx0 = -(B.y - A.y) / len, ny0 = (B.x - A.x) / len;
        if ((cen.x - A.x) * nx0 + (cen.y - A.y) * ny0 < 0) nx0 = -nx0, ny0 = -ny0;
        if (!lens_side_init(&f, a, b, len, nx0, ny0, &ls)) { printf("side init failed\n"); continue; }
        for (int i = 0; i <= 2000; i++) {
            double t = i / 2000.0, nx, ny, bx, by;
            vec2 p, e;
            if (!lens_profile(&ls, t, &p, &nx, &ny, &bx, &by)) continue;
            if (!lens_from_plane(&f, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, &e)) continue;
            worst = fmax(worst, hypot(p.x - e.x, p.y - e.y));
            worst_n = fmax(worst_n, fabs(hypot(nx, ny) - 1));
        }
    }
    printf("%-28s side %6.0f px: knots %d, worst position error %.2e px, worst |normal|-1 %.1e\n", name, side,
           (int)(side / NAPA_LENS_KNOT_PX) + 2 > NAPA_LENS_KNOTS ? NAPA_LENS_KNOTS : (int)(side / NAPA_LENS_KNOT_PX) + 2, worst, worst_n);
    napa_destroy(det);
}

int main(void) {
    const double fe[4] = {-0.05, 0.01, -0.002, 0.0003};
    const double bc[5] = {-0.32, 0.12, 0.0005, -0.0003, -0.02};
    const double i4k[5] = {1000, 1000, 1919.5, 1079.5, 0}, ivga[5] = {420, 420, 319.5, 239.5, 0};
    run("fisheye 4K, near edge", 2, i4k, fe, 4, (vec2){300, 200}, 100);
    run("fisheye 4K, near edge", 2, i4k, fe, 4, (vec2){300, 200}, 600);
    run("fisheye 4K, near edge", 2, i4k, fe, 4, (vec2){200, 100}, 1500);
    run("BC VGA, near corner", 1, ivga, bc, 5, (vec2){20, 20}, 100);
    run("BC VGA, near corner", 1, ivga, bc, 5, (vec2){20, 20}, 400);
    return 0;
}
