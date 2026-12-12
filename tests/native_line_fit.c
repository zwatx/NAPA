/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Independent atan2 TLS oracle; rejected fits must not duplicate or lose samples. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

static void check(const int *order, int n, const double *x, const double *y, const double *w) {
    double px[12], py[12], wt[12], sw = 0, mx = 0, my = 0;
    for (int i = 0; i < n; i++) {
        px[i] = x[order[i]]; py[i] = y[order[i]]; wt[i] = w[order[i]];
        sw += wt[i]; mx += wt[i]*px[i]; my += wt[i]*py[i];
    }
    mx /= sw; my /= sw;
    double xx = 0, yy = 0, xy = 0;
    for (int i = 0; i < n; i++) {
        xx += wt[i]*(px[i]-mx)*(px[i]-mx);
        yy += wt[i]*(py[i]-my)*(py[i]-my);
        xy += wt[i]*(px[i]-mx)*(py[i]-my);
    }
    double angle = .5 * atan2(2*xy, xx-yy), dx = cos(angle), dy = sin(angle);
    int kept = 0;
    for (int i = 0; i < n; i++) kept += fabs(-(px[i]-mx)*dy + (py[i]-my)*dx) <= 1;
    assert(kept == (n == 6 ? 2 : 3));
    double lx, ly, ux, uy;
    assert(fit_side_line(px, py, wt, n, 0, &lx, &ly, &ux, &uy));
    assert(fabs(lx-mx) < 1e-12 && fabs(ly-my) < 1e-12);
    assert(fabs(ux*dy-uy*dx) < 1e-12);
    for (int i = 0; i < n; i++) {
        assert(px[i] == x[order[i]] && py[i] == y[order[i]] && wt[i] == w[order[i]]);
    }
}
static void permute(int *p, int at) {
    const double x[] = {-30,-20,-10,10,20,30}, y[] = {3,-3,0,0,-3,3}, w[] = {1,1,1,1,1,1};
    if (at == 6) { check(p, 6, x, y, w); return; }
    for (int i = at; i < 6; i++) {
        int t=p[at]; p[at]=p[i]; p[i]=t;
        permute(p, at+1);
        t=p[at]; p[at]=p[i]; p[i]=t;
    }
}
/* Distance of (x, y) from the line through (lx, ly) along the unit vector (dx, dy). */
static double off_line(double x, double y, double lx, double ly, double dx, double dy) {
    return fabs((x - lx) * -dy + (y - ly) * dx);
}

/* fit_unresolved_side against a plain TLS fit of the same profiles. */
static void unresolved(const double *x, const double *y, const double *w, int n, vec2 a, vec2 b, double nx, double ny,
                       double cell, double reach, double out[4], double plain[4]) {
    double px[16], py[16], wt[16];
    memcpy(px, x, sizeof(double) * n), memcpy(py, y, sizeof(double) * n), memcpy(wt, w, sizeof(double) * n);
    assert(fit_unresolved_side(px, py, wt, n, reach, a, b, nx, ny, cell, &out[0], &out[1], &out[2], &out[3]));
    memcpy(px, x, sizeof(double) * n), memcpy(py, y, sizeof(double) * n), memcpy(wt, w, sizeof(double) * n);
    assert(fit_side_line(px, py, wt, n, reach, &plain[0], &plain[1], &plain[2], &plain[3]));
}

static void check_unresolved_sides(void) {
    double line[4], plain[4];
    /* A vertical seed side whose inside is -x; one cell is 1.5 px. */
    const vec2 a = {0, 0}, b = {0, 12};
    const double one[] = {1, 1, 1, 1, 1, 1};
    /* Equal support with a line inward along the whole side: refit on the rim. */
    const double ex[] = {0, -3, 0, -3, 0, -3}, ey[] = {1, 2, 6, 6, 11, 10};
    unresolved(ex, ey, one, 6, a, b, -1, 0, 1.5, 2.5, line, plain);
    assert(off_line(0, 0, plain[0], plain[1], plain[2], plain[3]) > 1);
    assert(off_line(0, 0, line[0], line[1], line[2], line[3]) < 1e-12);
    assert(off_line(0, 12, line[0], line[1], line[2], line[3]) < 1e-12);
    /* Equal support crossing the seed may be a real tilt: keep the plain fit. */
    const double cx[] = {0, 0, 0, -3, -3, -3}, cy[] = {1, 2, 3, 9, 10, 11};
    unresolved(cx, cy, one, 6, a, b, -1, 0, 1.5, 2.5, line, plain);
    assert(memcmp(line, plain, sizeof line) == 0);
    /* A rim majority already fitted by the outlier pass is left bit-identical. */
    const double fx[] = {0, 0, 0, 0, 0, -3}, fy[] = {1, 3, 5, 7, 9, 11};
    unresolved(fx, fy, one, 6, a, b, -1, 0, 1.5, 2.5, line, plain);
    assert(memcmp(line, plain, sizeof line) == 0);
    /* A profile between the rim and the payload edge rules the split out. */
    const double mx[] = {0, -1, 0, 0, -3, 0}, my[] = {1, 3, 5, 7, 9, 11};
    unresolved(mx, my, one, 6, a, b, -1, 0, 1.5, 2.5, line, plain);
    assert(memcmp(line, plain, sizeof line) == 0);
    /* ICRA frame 00017 tag 36, right side, first refinement pass: four profiles on the rim and two on the
     * payload edge 2.6 px in. The plain fit tilts across the seed and its outlier pass keeps the payload. */
    const vec2 sa = {29.96, 18.46}, sb = {30.63, 30.90};
    const double len = hypot(sb.x - sa.x, sb.y - sa.y), snx = -(sb.y - sa.y) / len, sny = (sb.x - sa.x) / len;
    const double rx[] = {30.492, 27.612, 27.679, 30.363, 30.508, 30.458};
    const double ry[] = {20.723, 22.457, 24.034, 25.470, 27.042, 28.625};
    const double rw[] = {110.8, 142.6, 127.9, 107.4, 107.8, 111.5};
    unresolved(rx, ry, rw, 6, sa, sb, snx, sny, 1.557, 3.094, line, plain);
    assert(off_line(sa.x, sa.y, plain[0], plain[1], plain[2], plain[3]) > 0.5);
    for (int i = 0; i < 6; i++) {
        const double d = off_line(rx[i], ry[i], line[0], line[1], line[2], line[3]);
        assert(i == 1 || i == 2 ? d > 2 : d < 0.2);
    }
    /* A dense board's tag 2, bottom side, first refinement pass: five profiles on the rim and one on the
     * payload edge. The plain fit leaves the seed but keeps every rim profile, so it stands. */
    const vec2 ba = {181.63, 40.98}, bb = {171.43, 41.15};
    const double blen = hypot(bb.x - ba.x, bb.y - ba.y), bnx = -(bb.y - ba.y) / blen, bny = (bb.x - ba.x) / blen;
    const double bx[] = {179.726, 178.469, 177.170, 175.886, 174.593, 173.297};
    const double by[] = {38.852, 40.935, 40.585, 41.108, 41.118, 40.939};
    const double bw[] = {58.0, 59.7, 93.4, 51.1, 51.1, 63.1};
    unresolved(bx, by, bw, 6, ba, bb, bnx, bny, 1.276, 2.521, line, plain);
    assert(off_line(ba.x, ba.y, plain[0], plain[1], plain[2], plain[3]) > 0.5);
    assert(memcmp(line, plain, sizeof line) == 0);
}

int main(void) {
    int p[] = {0,1,2,3,4,5,6,7,8};
    permute(p, 0);
    /* Rigid transforms preserve the fallback, including a nearly vertical principal axis. */
    for (int turn = 0; turn < 4; turn++) {
        const double sx[] = {-30,-20,-10,10,20,30}, sy[] = {3,-3,0,0,-3,3};
        const double weights[] = {1,1,1,1,1,1};
        double tx[6], ty[6], angle = 0.51 * turn;
        for (int i = 0; i < 6; i++) {
            tx[i] = 100 + cos(angle) * sx[i] - sin(angle) * sy[i];
            ty[i] = -40 + sin(angle) * sx[i] + cos(angle) * sy[i];
        }
        check(p, 6, tx, ty, weights);
    }
    const double x[] = {-40,-30,-20,-10,0,10,20,30,40};
    const double y[] = {3,-3,0,3,0,3,0,-3,3};
    const double w[] = {1,1,2,1,2,1,2,1,1};
    check(p, 9, x, y, w);
    /* A supported inlier set still refits to its own exact horizontal line. */
    double xx[] = {-30,-20,-10,10,20,30}, yy[] = {0,0,0,0,0,5}, ww[] = {1,1,1,1,1,1};
    double lx,ly,dx,dy;
    assert(fit_side_line(xx,yy,ww,6,0,&lx,&ly,&dx,&dy));
    assert(fabs(ly)<1e-12 && fabs(dy)<1e-12);
    check_unresolved_sides();
    puts("TLS independent fallback, permutation, weighted and refit cases passed");
    return 0;
}
