/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Oracles for the NAPA_OPTION_FIT_TAG_EDGES kernels: the template against the public code tables; what a pixel near a
 * blurred edge reads, normal_area against erfc and exp and edge_response_make against a box pixel under Gaussian blur
 * integrated by brute force; for the whole-tag fit, blur_power against pow, blur_tone against the exact tone curve and
 * its central differences, the near-linear branch included, blur_pixel_light's derivatives against central differences
 * for round blur and turned and stretched streaks, and blur_accumulate against a plain sum, bit for bit; for the
 * edge-line fit, tag_edge_sharpen against the joint Gauss-Newton step of the blur and the gain, the Jacobian against
 * central differences, the per-line moment form of the normal equations against the explicit sum of J^T J, the misfit
 * test against its piece bounds, the pixel-row sums against their definition pixel by pixel, the support test against
 * the outer sides' corner standard errors, the interior lines' corners against a known homography and their standard
 * errors against an explicit inverse, and the lens frame's rays against central differences of the lens; the guards and
 * constants a mutation run found untested: station weights, the step's ridge, prior rows, Tukey weights on the last
 * pass only, mirrored frames, a solve heading behind the camera, a folding lens, crossing direction, width floor, probe
 * bounds, the covered and eligibility tests; and on exactly rendered tags: the pixels a segment's stations read (every
 * other one changed, nothing else changes), the chords refused and the stations a pass may measure, the blur and gain
 * passes settle on, degenerate quads, the width probes and their scale, a lens that leaves the tag straight,
 * min_contrast, what a lens cannot map, a replacement table that starts empty each frame, the soft pass's candidates, a
 * bowed tag fitted through its lens and refused without it, and the whole fit's recovery and gates: the edge-line fit
 * on sharp, blurred, clipped and misplaced tags, the whole-tag fit on wide blur and motion streaks, and refusals of a
 * covered payload, corners 1.3 px off, heavy noise and a warped plate. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#ifdef __clang__ /* else clang may divide ahead of a guard, which sets the flags the assertions read */
#pragma STDC FENV_ACCESS ON
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <fenv.h>
#include <stdio.h>

static uint64_t state = 0x9e3779b97f4a7c15ull;
static double uniform(double lo, double hi) {
    state ^= state << 13, state ^= state >> 7, state ^= state << 17;
    return lo + (hi - lo) * (double)(state >> 11) / 9007199254740992.0;
}

/* The standard normal distribution and density, from libm. */
static double cdf(double z) { return 0.5 * erfc(-z * 0.7071067811865476); }
static double pdf(double z) { return exp(-0.5 * z * z) * 0.3989422804014327; }

static int check_templates(const family_layout *L) {
    napa_family_layout info;
    assert(napa_family_info("tag36h11", &info) == 0);
    for (int id = 0; id < info.ncodes; id++) {
        uint64_t code;
        signed char colour[10][10];
        edge_segment seg[EDGE_MAX_SEGMENTS];
        assert(napa_family_code("tag36h11", id, &code) == 0);
        tag_edge_template(L, id, colour);
        for (int v = -1; v <= 8; v++)
            for (int u = -1; u <= 8; u++) {
                int want = u < 0 || v < 0 || u > 7 || v > 7;
                for (int k = 0; k < info.nbits; k++)
                    if (info.x[k] == u && info.y[k] == v) want = (int)((code >> (info.nbits - 1 - k)) & 1);
                assert(colour[v + 1][u + 1] == want);
            }
        /* Every unit edge between unlike cells lies in exactly one segment, with the dark side's polarity. */
        const int n = tag_edge_segments(colour, seg);
        assert(n <= EDGE_MAX_SEGMENTS);
        int covered[EDGE_LINES][8] = {{0}};
        for (int g = 0; g < n; g++) {
            assert(seg[g].a0 < seg[g].a1 && (g == 0 || seg[g - 1].line <= seg[g].line));
            if (g && seg[g - 1].line == seg[g].line && seg[g - 1].a1 == seg[g].a0) assert(seg[g - 1].sigma != seg[g].sigma);
            for (int r = seg[g].a0; r < seg[g].a1; r++) covered[seg[g].line][r] = seg[g].sigma;
        }
        for (int line = 0; line < EDGE_LINES; line++)
            for (int r = 0; r < 8; r++) {
                const int c = line % 9;
                const int lo = line < 9 ? colour[r + 1][c] : colour[c][r + 1];
                const int hi = line < 9 ? colour[r + 1][c + 1] : colour[c + 1][r + 1];
                assert(covered[line][r] == (lo == hi ? 0 : hi == 0 ? 1 : -1));
            }
    }
    return info.ncodes;
}

static void random_frame(edge_frame *f, double skew) {
    double q[8];
    vec2 norm[4];
    for (;;) {
        const double cx = uniform(100, 300), cy = uniform(100, 300), side = uniform(40, 200), turn = uniform(-3.2, 3.2);
        const double c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-skew, skew)), y = 0.5 * side * (uy[k] + uniform(-skew, skew));
            q[2 * k] = cx + c * x - s * y, q[2 * k + 1] = cy + s * x + c * y;
        }
        if (tag_edge_frame(q, f, norm)) break;
    }
    f->lens = NULL;
}

static edge_row random_row(const edge_frame *f, int line, int sigma) {
    return (edge_row){uniform(-1.5, 1.5), uniform(-1.5, 1.5), sqrt(uniform(0.2, 3)), f->s * uniform(0.7, 1.4),
                      uniform(-1, 1), line, sigma};
}

/* ---- What a pixel near a blurred edge reads (edge_response.c) ---- */

/* normal_area against erfc and exp. Inside |z| < 5 its distribution is within 3e-8 (its claim; measured 1.19e-8),
 * but its density, the fifth-order steps' derivative, only within 5.7e-7, and it jumps by up to that where the steps
 * meet. Exact at its table points to the table's rounding (3.1e-15 relative), symmetric, and past |z| = 5 exactly 0 or
 * 1 with density 0, which costs at most the tail there, 2.87e-7. worst: the distribution's and the density's largest
 * error inside |z| < 5. */
static int check_normal_area(void) {
    double worst[2] = {0, 0};
    int cases = 0;
    for (int i = -70000; i <= 70000; i++, cases++) {
        const double z = i * 1e-4;
        double density, mirror;
        const double area = normal_area(z, &density), back = normal_area(-z, &mirror);
        assert(density == mirror && fabs(area + back - 1) <= 1.2e-16);
        if (fabs(z) >= 5) {
            assert(area == (z > 0) && density == 0 && fabs(area - cdf(z)) < 2.87e-7);
            continue;
        }
        worst[0] = fmax(worst[0], fabs(area - cdf(z))), worst[1] = fmax(worst[1], fabs(density - pdf(z)));
    }
    assert(worst[0] < 1.2e-8 && worst[1] < 5.7e-7);
    for (int i = 0; i < 20; i++, cases++) {
        double density;
        const double z = -0.25 * i, area = normal_area(z, &density);
        assert(fabs(area - cdf(z)) <= 4e-15 * cdf(z) && fabs(density - pdf(z)) <= 4e-15 * pdf(z));
    }
    return cases;
}

/* G1(w) = integral of the distribution up to w. */
static double integral_cdf(double w) { return w * cdf(w) + pdf(w); }

typedef struct {
    double light, slope, spread;
} brute_at;

/* A unit square pixel whose centre lies d px into the dark side of a straight edge with unit normal components
 * p >= q >= 0, under Gaussian blur of sd: the light it reads (1 light, 0 dark), minus its derivative in d, and its
 * derivative in the blur variance. The integral across the square's p side is closed-form; along its q side, Simpson's
 * rule on 400 intervals. */
static brute_at brute_response(double d, double p, double q, double sd) {
    enum { N = 400 };
    brute_at out = {0, 0, 0};
    for (int k = 0; k <= N; k++) {
        const double b = -0.5 + (double)k / N, weight = (k == 0 || k == N ? 1 : k & 1 ? 4 : 2) / (3.0 * N);
        const double c = d + q * b, lo = (c - 0.5 * p) / sd, hi = (c + 0.5 * p) / sd;
        out.light += weight * sd / p * (integral_cdf(-lo) - integral_cdf(-hi));
        out.slope += weight / p * (cdf(hi) - cdf(lo));
        out.spread += weight * (pdf(lo) - pdf(hi)) / (2 * sd * p);
    }
    return out;
}

/* edge_response_make against brute force over every table entry it fills, for edges from on a pixel axis to the
 * diagonal (below NAPA_RESPONSE_SKEW the table is made for that skew, which the brute force follows), blur variances
 * 0.0025-9 px^2 and gains 1 (unclipped) to 2.5: light, slope and spread, the filter as the slope smoothed by
 * [1 2 1] / 4 over SMOOTH steps, info, range and skew, and with gain the clipped readings and their unclipped light.
 * The response settles within 0.07% of its plateau at the range, where the range is not capped. The table's errors
 * come from normal_area's density, multiplied by the 1 / (|nx| |ny|) of the square's corners and by the blur sd: up to
 * 1.8e-4 of the light at skew 0.02 and sd 3, 5e-7 at skew 0.45 and sd 0.4. Times the skew over 1 + sd, the light,
 * slope, spread and filter are within 1.56e-6, 1.30e-6, 2.88e-7 and 6.12e-7 (measured), info within 1.41e-5 relative;
 * the skew floor itself moves the light by up to 6.1e-5 at skews 0 and 0.01. */
static int check_edge_response(void) {
    double worst[6];
    enum { CENTRE = NAPA_RESPONSE_HALF_PX * NAPA_RESPONSE_STEPS, SMOOTH = 13, ALL = CENTRE };
    static const double skews[7] = {0, 0.01, 0.02, 0.05, 0.2, 0.45, 0.7071067811865476};
    static const double blurs[6] = {0.0025, 0.02, 0.15, 0.6, 2.5, 9};
    static const double gains[3] = {1, 1.4, 2.5};
    static edge_response r;
    static brute_at brute[2 * ALL + 1];
    int cases = 0;
    for (int k = 0; k < 6; k++) worst[k] = 0;
    for (int a = 0; a < 7; a++)
        for (int b = 0; b < 6; b++) {
            const double q0 = skews[a], q = q0 > NAPA_RESPONSE_SKEW ? q0 : NAPA_RESPONSE_SKEW, p = sqrt(1 - q0 * q0);
            const double blur = blurs[b], sd = sqrt(blur), step = 1.0 / NAPA_RESPONSE_STEPS, scale = q / (1 + sd);
            double range = 0.5 * (p + q) + NAPA_RESPONSE_TAILS * sd;
            const int capped = range > NAPA_RESPONSE_HALF_PX - (SMOOTH + 2) * step;
            if (capped) range = NAPA_RESPONSE_HALF_PX - (SMOOTH + 2) * step;
            const int n = (int)(range * NAPA_RESPONSE_STEPS) + 1, all = n + SMOOTH + 1;
            assert(all <= ALL);
            for (int i = -all; i <= all; i++) brute[ALL + i] = brute_response(i * step, p, q, sd);
            if (q0 < NAPA_RESPONSE_SKEW)
                for (int i = -all; i <= all; i += 4)
                    worst[5] = fmax(worst[5], fabs(brute_response(i * step, p, q0, sd).light - brute[ALL + i].light));
            if (!capped) assert(brute[ALL + n].light < 7e-4 && brute[ALL - n].light > 1 - 7e-4);
            for (int g = 0; g < 3; g++) {
                const double gain = gains[g], turn = uniform(0, 4);
                /* Either sign of either component, the larger one along x or y. */
                const double sx = turn < 2 ? 1 : -1, sy = (int)turn & 1 ? 1 : -1, big = p * sx, small = q0 * sy;
                if (uniform(0, 1) < 0.5) edge_response_make(&r, big, small, blur, gain);
                else edge_response_make(&r, small, big, blur, gain);
                assert(r.range == n * step && r.skew == fmin(p, q0));
                double info = 0;
                for (int i = -all; i <= all; i++, cases++) {
                    const brute_at *e = &brute[ALL + i];
                    const response_at *t = &r.at[CENTRE + i];
                    const int inner = i >= -n - 1 && i <= n + 1;
                    double filter = 0, unit = 1;
                    if (inner) {
                        filter = 0.25 * (brute[ALL + i - SMOOTH].slope + 2 * e->slope + brute[ALL + i + SMOOTH].slope);
                        info += filter * e->slope;
                    }
                    if (gain > 1 && inner) {
                        /* Readings scale by the gain up to the clip, past which they are all 1 and flat. */
                        const double lit = e->light > 0 ? e->light : 0;
                        if (gain * lit > 1 + 1e-6) {
                            assert(t->light == 1 && t->slope == 0 && t->filter == 0 && t->spread == 0 && t->lift == 0);
                            continue;
                        }
                        if (!(gain * lit < 1 - 1e-6)) continue;
                        unit = gain;
                        worst[0] = fmax(worst[0], fabs(t->lift - lit) * scale);
                    } else assert(t->lift == 0);
                    worst[0] = fmax(worst[0], fabs(t->light / unit - e->light) * scale);
                    worst[1] = fmax(worst[1], fabs(t->slope / unit - e->slope) * scale);
                    worst[2] = fmax(worst[2], fabs(t->spread / unit - e->spread) * scale);
                    if (inner) worst[3] = fmax(worst[3], fabs(t->filter / unit - filter) * scale);
                }
                info *= step * gain * gain;
                worst[4] = fmax(worst[4], fabs(r.info / info - 1));
            }
        }
    assert(worst[0] < 1.6e-6 && worst[1] < 1.4e-6 && worst[2] < 3e-7 && worst[3] < 6.5e-7);
    assert(worst[4] < 1.5e-5 && worst[5] < 6.5e-5);
    return cases;
}

/* ---- The whole-tag fit's kernels (tag_edge_blur.c) ---- */

/* blur_power against pow(base, 1 / 2.2) over [2^-10, 2^10), at random and at its bins' edges: within 5e-13 of the
 * value (measured 4.22e-13; it claims 1e-11). blur_tone only asks for bases within [e^-6, e^6]. */
static int check_blur_power(void) {
    double worst = 0;
    int cases = 0;
    for (int i = 0; i < 200000; i++, cases++) {
        const double base = exp2(uniform(-10, 10)), want = pow(base, NAPA_BLUR_GAMMA);
        worst = fmax(worst, fabs(blur_power(base) - want) / want);
    }
    for (int e = -10; e < 10; e++)
        for (int k = 16; k <= 32; k++, cases++) {
            const double edge = ldexp(k / 32.0, e + 1);
            for (int side = -1; side <= 1; side++) {
                const double base = side < 0 ? nextafter(edge, 0) : side > 0 ? nextafter(edge, 2048) : edge;
                if (!(base >= ldexp(1, -10) && base < ldexp(1, 10))) continue;
                const double want = pow(base, NAPA_BLUR_GAMMA);
                worst = fmax(worst, fabs(blur_power(base) - want) / want);
            }
        }
    assert(worst < 5e-13);
    assert(exp(-NAPA_BLUR_TONE) > ldexp(1, -10) && exp(NAPA_BLUR_TONE) < ldexp(1, 10));
    return cases;
}

/* The reading of light t through the tone curve of range r, ((1 + (e^r - 1) t)^g - 1) / (e^(g r) - 1), and its slope
 * in t, in long double through expm1 and log1p: near range 0 neither loses digits, so the check holds where long double
 * is double (Apple arm64, MSVC). */
static long double exact_tone(long double t, long double r, long double *slope) {
    const long double g = 1 / 2.2L, a = expm1l(r), d = expm1l(g * r), u = log1pl(a * t);
    *slope = g * a * expl((g - 1) * u) / d;
    return expm1l(g * u) / d;
}

/* blur_tone against the exact curve, its exact slope in t and its derivative in the range (central differences), ranges
 * -6..6, and the near-linear branch |range| < 1e-3, whose value and slope are first order in the range: off by
 * O(range^2), and its change, the derivative at range 0, by O(range). Measured on the full curve: value 3.12e-10, slope
 * 4.1e-13 and change 1.18e-7 (the derivatives relative to 1 + |range|); on the branch: value 6.65e-9, slope 6.57e-8,
 * change 1.34e-5. The central differences step 3e-7 on the curve, whose third derivative near t = 0 at range -6 puts
 * 1e-7 of error in a 1e-5 step, and 1e-5 on the branch. */
static int check_blur_tone(void) {
    double worst[6];
    int cases = 0;
    for (int k = 0; k < 6; k++) worst[k] = 0;
    for (int trial = 0; trial < 4000; trial++, cases++) {
        const int near = trial & 1;
        const double r = near ? (trial & 2 ? 1 : -1) * (trial % 50 == 1 ? 0 : uniform(0, 0.999e-3))
                              : (trial & 2 ? 1 : -1) * uniform(1.001e-3, NAPA_BLUR_TONE);
        const double t = trial % 40 == 0 ? 0 : trial % 40 == 2 ? 1 : uniform(0, 1);
        const blur_curve c = blur_curve_make(r);
        double slope, change;
        const double value = blur_tone(t, &c, &slope, &change);
        const long double h = near ? 1e-5L : 3e-7L, lr = r, lt = t;
        long double dt = 1, unused;
        const long double want = r == 0 ? lt : exact_tone(lt, lr, &dt);
        const long double dr = (exact_tone(lt, lr + h, &unused) - exact_tone(lt, lr - h, &unused)) / (2 * h);
        const double scale = near ? 1 : fabs(r) + 1;
        worst[3 * near] = fmax(worst[3 * near], (double)fabsl(value - want));
        worst[3 * near + 1] = fmax(worst[3 * near + 1], (double)fabsl(slope - dt) / scale);
        worst[3 * near + 2] = fmax(worst[3 * near + 2], (double)fabsl(change - dr) / (near ? 1 : scale));
    }
    assert(worst[0] < 3.5e-10 && worst[1] < 1e-12 && worst[2] < 1.3e-7);
    assert(worst[3] < 7e-9 && worst[4] < 7e-8 && worst[5] < 1.4e-5);
    return cases;
}

/* ---- Edge-line fit kernels (tag_edges.c) ---- */

/* Pixel residual of row r and its non-zero derivatives J at parameters at, from the moment form's terms and
 * pattern. */
static double tag_edge_residual(const edge_lines *ls, const double inset[2], const edge_row *r, double J[6],
                                int at[6]) {
    double u[4], coeff[6];
    const double res = tag_edge_terms(ls, inset, r, u);
    tag_edge_pattern(r->line, coeff, at);
    for (int k = 0; k < 6; k++) J[k] = coeff[k] * u[edge_pick[k]];
    return res;
}

static int check_jacobian(void) {
    int cases = 0;
    for (int trial = 0; trial < 400; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        const edge_row r = random_row(&f, (int)uniform(0, EDGE_LINES), trial & 1 ? 1 : -1);
        const double inset[2] = {uniform(-1, 1), uniform(-1, 1)};
        edge_lines ls;
        double J[6], Jd[EDGE_PARAMS] = {0};
        int at[6];
        tag_edge_lines(f.G, &ls);
        tag_edge_residual(&ls, inset, &r, J, at);
        for (int p = 0; p < 6; p++) Jd[at[p]] += J[p];
        for (int p = 0; p < EDGE_PARAMS; p++) {
            const double h = 1e-6 * (p < 8 ? 1 + fabs(f.G[p]) : 1);
            double value[2];
            for (int side = 0; side < 2; side++) {
                double G[9], shifted[2] = {inset[0], inset[1]};
                memcpy(G, f.G, sizeof G);
                if (p < 8) G[p] += side ? h : -h;
                else shifted[p - 8] += side ? h : -h;
                tag_edge_lines(G, &ls);
                value[side] = tag_edge_residual(&ls, shifted, &r, J, at);
            }
            const double numeric = (value[1] - value[0]) / (2 * h);
            assert(fabs(numeric - Jd[p]) <= 1e-6 * (1 + fabs(Jd[p])));
            cases++;
        }
    }
    return cases;
}

/* The light blur_pixel_light gives at frame point (x, y) of f's tag, the lines from G, and its J: under blur V, its
 * shape from blur_shape_make; or, when held is not NULL, under held's shape, the lines' places moved to G's but their
 * sds and correlations kept. HUGE_VAL when blur_shape_make refuses V. */
static double light_at(const edge_frame *f, const double G[9], const double V[3], const blur_shape *held, double x,
                       double y, double J[11], int *nodes) {
    edge_lines ls;
    blur_shape b;
    double scratch[11];
    tag_edge_lines(G, &ls);
    if (held != NULL) {
        b = *held;
        for (int l = 0; l < EDGE_LINES; l++)
            for (int k = 0; k < 3; k++) b.z[l][k] = ls.n[l][k] * f->s * b.per_sd[l];
    } else if (!blur_shape_make(V, &ls, f->s, f->inv_s, BLUR_NODES, &b))
        return HUGE_VAL;
    if (nodes != NULL) *nodes = b.nodes;
    const blur_pixel p = {x, y, 0, -1};
    int from[2] = {0, 9};
    return blur_pixel_light(f, &ls, &b, &p, from, J != NULL ? J : scratch);
}

/* blur_light's window is the one a scan of all nine lines finds, whichever line the search starts from: light and J are
 * the same bits at points in and around tags seen from the side, and at every pixel around one whose lines, in sds of a
 * 14 px blur, are out of order at the window's start. */
static int check_blur_window(const family_layout *L) {
    static const double steep[8] = {100, 164, 140, 120, 140, 280, 100, 236};
    const uint64_t saved = state;
    int cases = 0, disordered = 0;
    for (int trial = 0; trial < 601; trial++) {
        const int last = trial == 600; /* the steep tag */
        /* The far edge down to a third of the near one. */
        const double turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn), near = uniform(40, 90);
        const double far = near * uniform(0.3, 1), deep = uniform(20, 60);
        const double side[8] = {-deep, -near, deep, -far, deep, far, -deep, near};
        const double r = uniform(0.1, 4), xx = uniform(0, 30), yy = uniform(0, 30);
        double V[3] = {r + xx, uniform(-0.9, 0.9) * sqrt(xx * yy), r + yy}, q[8];
        for (int k = 0; k < 4; k++) {
            q[2 * k] = 200 + c * side[2 * k] - s * side[2 * k + 1];
            q[2 * k + 1] = 200 + s * side[2 * k] + c * side[2 * k + 1];
        }
        if (last) V[0] = 196, V[1] = 0, V[2] = 64;
        edge_frame f;
        edge_lines ls;
        blur_shape b;
        vec2 norm[4];
        assert(tag_edge_frame(last ? steep : q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, last ? 0 : (int)uniform(0, L->ncodes), f.colour);
        tag_edge_lines(f.G, &ls);
        if (!blur_shape_make(V, &ls, f.s, f.inv_s, BLUR_NODES, &b)) continue;
        for (int k = 0; k < (last ? 80 * 200 : 40); k++, cases++) {
            blur_pixel p = {uniform(-1.2, 1.2), uniform(-1.2, 1.2), 0, -1};
            if (last) p.x = (80 + k % 80 - f.c0x) * f.inv_s, p.y = (100 + k / 80 - f.c0y) * f.inv_s;
            int from[2] = {(int)uniform(0, 10), 9 + (int)uniform(0, 10)}, start[2] = {0, 9};
            double J[2][11];
            const double light = blur_pixel_light(&f, &ls, &b, &p, from, J[0]);
            const double want = blur_pixel_light(&f, &ls, &b, &p, start, J[1]);
            assert(!memcmp(&light, &want, sizeof light) && !memcmp(J[0], J[1], sizeof J[0]));
            for (int l = 9; last && l < 17; l++) {
                const double x = p.x + b.dx[0], y = p.y + b.dy[0], z = blur_distance(&b, l, x, y);
                disordered += z < NAPA_BLUR_REACH && blur_distance(&b, l + 1, x, y) >= NAPA_BLUR_REACH;
            }
        }
    }
    assert(disordered > 20);
    state = saved;
    return cases;
}

/* blur_pixel_light's J against central differences, at random points in and around random tags: round blur (one
 * node), blur stretched too little for a streak (one node), and streaks of 2 to 9 nodes in every direction, whose
 * covariance derivatives turn and stretch the streak. J[0, 8) is the derivative in G with every line's sd and every
 * grid corner's correlation held, as the fit recomputes them each round. Away from the grid corners (where lines of
 * only one axis lie within NAPA_BLUR_REACH sds of every node) both J[0, 8) and J[8, 11) match to rounding, and for
 * round blur J[0, 8) is the full derivative too. At a grid corner whose lines' correlation is not 0 they do not quite:
 * the light takes the corner's chance from a series in the correlation, J takes its slopes in the lines' places from
 * that series' first term (correlation under NAPA_BLUR_ROUND) or from the exact distribution, and its slope in the
 * correlation likewise, so J departs from the light's own derivatives near skewed or anisotropically blurred corners;
 * where the correlation is 0 (round blur on an unskewed tag) they match there too. Errors are relative to the natural
 * scales s / sd (in G) and 1 / sd^2 (in the covariance), sd the narrowest line's. Measured away from corners: J[0, 8)
 * 8.53e-10, J[8, 11) 7.54e-9 for one node and 1.45e-9 for streaks; at correlated corners 7.16e-4 and 4.69e-4; and for
 * stretched blur J[0, 8) departs from the full derivative by up to 7.27e-3. */
static int check_blur_light(const family_layout *L) {
    double worst[6];
    int cases = 0, kinds[3] = {0, 0, 0}, streak_nodes[BLUR_NODES + 1] = {0}, square = 0, cornered = 0;
    for (int k = 0; k < 6; k++) worst[k] = 0;
    for (int trial = 0; trial < 1200; trial++) {
        edge_frame f;
        const int kind = trial % 3, flat = trial % 6 == 0; /* round blur on an unskewed tag: correlations 0 */
        random_frame(&f, flat ? 0 : 0.3);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const double r0 = uniform(0.1, 2), turn = uniform(-3.2, 3.2), ex = cos(turn), ey = sin(turn);
        const double st = kind == 0 ? 0 : kind == 1 ? uniform(0, 0.9) * (r0 + NAPA_BLUR_PIXEL)
                                                    : uniform(2, 40) * (r0 + NAPA_BLUR_PIXEL);
        const double V[3] = {r0 + st * ex * ex, st * ex * ey, r0 + st * ey * ey};
        /* Points near the tag's corners half the time, where both axes' lines are in reach. */
        const int near = trial & 8, at = (int)uniform(0, 4);
        const double x = near ? (at & 1 ? 1 : -1) * uniform(0.6, 1.2) : uniform(-1.4, 1.4);
        const double y = near ? (at & 2 ? 1 : -1) * uniform(0.6, 1.2) : uniform(-1.4, 1.4);
        double J[11], narrow = HUGE_VAL;
        int nodes;
        edge_lines ls;
        blur_shape held;
        tag_edge_lines(f.G, &ls);
        if (!blur_shape_make(V, &ls, f.s, f.inv_s, BLUR_NODES, &held)) continue;
        /* Lines past NAPA_BLUR_REACH sds are all one side: the light jumps by up to 0.13% there, which central
         * differences across it would read as a derivative. Corner terms are live where lines of both axes lie within
         * reach of a node. */
        int reach[2] = {0, 0}, edge = 0;
        for (int k = 0; k < held.nodes; k++)
            for (int l = 0; l < EDGE_LINES; l++) {
                const double z = held.z[l][0] * (x + held.dx[k]) + held.z[l][1] * (y + held.dy[k]) + held.z[l][2];
                reach[l >= 9] |= fabs(z) < NAPA_BLUR_REACH, edge |= fabs(fabs(z) - NAPA_BLUR_REACH) < 1e-3;
            }
        if (edge) continue;
        for (int l = 0; l < EDGE_LINES; l++) narrow = fmin(narrow, held.sd[l]);
        const int corner = reach[0] && reach[1], exact = !corner || (flat && kind == 0);
        const double light = light_at(&f, f.G, V, NULL, x, y, J, &nodes);
        assert(light >= -1e-9 && light <= 1 + 1e-9 && (nodes == 1) == (kind < 2));
        if (kind == 2) streak_nodes[nodes]++;
        kinds[kind]++, square += flat && kind == 0 && corner, cornered += corner && !exact;
        const double gscale = f.s / narrow, vscale = 1 / (narrow * narrow);
        for (int p = 0; p < 8; p++, cases++) {
            const double h = 1e-7;
            double G[9], held_diff[2], full[2];
            for (int side = 0; side < 2; side++) {
                memcpy(G, f.G, sizeof G);
                G[p] += side ? h : -h;
                held_diff[side] = light_at(&f, G, V, &held, x, y, NULL, NULL);
                full[side] = light_at(&f, G, V, NULL, x, y, NULL, NULL);
            }
            const double numeric = (held_diff[1] - held_diff[0]) / (2 * h), whole = (full[1] - full[0]) / (2 * h);
            const double e = fabs(J[p] - numeric) / gscale, departure = fabs(J[p] - whole) / gscale;
            if (exact) worst[0] = fmax(worst[0], e);
            else worst[3] = fmax(worst[3], e);
            if (kind == 0 && !corner) assert(departure <= 1e-6);
            else if (kind > 0) worst[5] = fmax(worst[5], departure);
        }
        for (int k = 0; k < 3; k++, cases++) {
            const double h = 1e-6;
            double W[3], value[2];
            int count[2];
            for (int side = 0; side < 2; side++) {
                memcpy(W, V, sizeof W);
                W[k] += side ? h : -h;
                value[side] = light_at(&f, f.G, W, NULL, x, y, NULL, &count[side]);
            }
            assert(count[0] == nodes && count[1] == nodes); /* no streak's node count changes this near */
            const double e = fabs(J[8 + k] - (value[1] - value[0]) / (2 * h)) / vscale;
            const int slot = !exact ? 4 : kind == 2 ? 2 : 1;
            worst[slot] = fmax(worst[slot], e);
        }
    }
    int spread = 0;
    for (int k = 2; k <= BLUR_NODES; k++) spread += streak_nodes[k] > 0;
    assert(kinds[0] > 300 && kinds[1] > 300 && kinds[2] > 300 && spread >= 6 && square > 20 && cornered > 200);
    assert(worst[0] < 1e-9 && worst[1] < 8e-9 && worst[2] < 1.6e-9 && worst[3] < 7.5e-4 && worst[4] < 5e-4);
    assert(worst[5] < 7.5e-3);
    return cases;
}

/* blur_accumulate against a plain sum, pixel after pixel, of J J^T over the entries it keeps: bit-identical,
 * untouched entries included. */
static int check_blur_accumulate(void) {
    int cases = 0;
    for (int trial = 0; trial < 500; trial++, cases++) {
        double N[BLUR_PARAMS][BLUR_PARAMS + 2], M[BLUR_PARAMS][BLUR_PARAMS + 2], J[BLUR_BATCH][BLUR_PARAMS + 2];
        const int count = 1 + trial % BLUR_BATCH;
        for (int p = 0; p < BLUR_PARAMS; p++)
            for (int q = 0; q < BLUR_PARAMS + 2; q++) N[p][q] = M[p][q] = uniform(-1e3, 1e3);
        for (int k = 0; k < count; k++)
            for (int q = 0; q < BLUR_PARAMS + 2; q++) J[k][q] = q == BLUR_PARAMS + 1 ? 0 : uniform(-30, 30);
        blur_accumulate(N, J, count);
        for (int k = 0; k < count; k++)
            for (int p = 0; p < BLUR_PARAMS; p++)
                for (int q = p & ~1; q < BLUR_PARAMS + 2; q++) M[p][q] += J[k][p] * J[k][q];
        assert(!memcmp(N, M, sizeof N));
    }
    return cases;
}

/* tag_edge_sharpen against the joint Gauss-Newton step of both blur variances and the gain (a 3x3 solve), then its
 * limits: a gain step of at most 0.3 and no gain under 1, each variance within 0.4 and 3 times itself plus
 * NAPA_EDGE_BLUR_GROWTH and over NAPA_EDGE_MIN_BLUR; an axis without equations (ss 0) keeps its variance, and
 * unclipped light (gain 1) takes no gain step whatever its equations. Small when the gain step and both variance steps
 * are within their settled tolerances. */
static int check_sharpen(void) {
    int cases = 0, small = 0, clamped = 0;
    for (int trial = 0; trial < 4000; trial++, cases++) {
        edge_blur b[2];
        edge_pass pass = {{0, 0}, {uniform(0.002, 3), uniform(0.002, 3)}, trial & 1 ? uniform(1, 2.5) : 1, 10, 128,
                          150, 1};
        const edge_pass was = pass;
        const double size = trial % 5 == 0 ? 1e-3 : 1;
        for (int k = 0; k < 2; k++) {
            const double ss = uniform(0.5, 4), gg = uniform(0.5, 4), sg = uniform(-0.8, 0.8) * sqrt(ss * gg);
            b[k] = (edge_blur){size * uniform(-3, 3), size * uniform(-3, 3), ss, gg, sg, 1, 1};
        }
        const int none = trial % 7 == 3 ? (int)uniform(0, 2) : -1;
        if (none >= 0) b[none].ss = 0;
        double step = 0;
        if (was.gain > 1) {
            /* Unknowns: the two variance steps, the gain step. */
            double A[3][4] = {{b[0].ss, 0, b[0].sg, b[0].s}, {0, b[1].ss, b[1].sg, b[1].s},
                              {b[0].sg, b[1].sg, b[0].gg + b[1].gg, b[0].g + b[1].g}}, x[3];
            if (none >= 0) {
                /* That axis drops out: its row and column. */
                for (int q = 0; q < 4; q++) A[none][q] = q == none;
                A[2][none] = 0, A[2][2] -= b[none].gg, A[2][3] -= b[none].g;
            }
            assert(solve_linear(&A[0][0], 3, x));
            step = x[2] > 0.3 ? 0.3 : x[2] < -0.3 ? -0.3 : x[2];
        }
        const int settled = tag_edge_sharpen(&pass, b);
        assert(fabs(pass.gain - (was.gain + step > 1 ? was.gain + step : 1)) <= 1e-12);
        int want = fabs(step) <= NAPA_EDGE_GAIN_SETTLED;
        for (int k = 0; k < 2; k++) {
            const double v = was.blur[k];
            if (k == none) {
                assert(pass.blur[k] == v);
                continue;
            }
            double to = v + (b[k].s - b[k].sg * step) / b[k].ss;
            const double most = 3 * v + NAPA_EDGE_BLUR_GROWTH, least = fmax(0.4 * v, NAPA_EDGE_MIN_BLUR);
            clamped += to > most || to < least;
            to = to > most ? most : to < least ? least : to;
            assert(fabs(pass.blur[k] - to) <= 1e-12 * (1 + to));
            want &= fabs(to - v) <= NAPA_EDGE_BLUR_SETTLED * v + NAPA_EDGE_BLUR_SETTLED_PX2;
        }
        assert(settled == want);
        small += settled;
        assert(pass.shift[0] == 0 && pass.every == 1 && pass.min_delta == 10); /* nothing else moves */
    }
    assert(small > 100 && small < cases - 100 && clamped > 100);
    return cases;
}
/* The moment form against sum_i w_i J_i^T J_i and -sum_i w_i J_i r_i, with Huber and Tukey weights and prior rows, of
 * every line or the interior ones alone. */
static int check_normal(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        edge_row rows[60];
        const int n = 52;
        for (int i = 0; i < 60; i++) rows[i] = random_row(&f, (int)uniform(0, EDGE_LINES), i >= n ? 0 : i & 1 ? 1 : -1);
        const double inset[2] = {uniform(-0.5, 0.5), uniform(-0.5, 0.5)}, sigma = uniform(0.03, 0.3);
        const int tukey = trial & 1, outer = trial & 2;
        const edge_cuts cuts = tag_edge_cuts(sigma);
        edge_lines ls;
        double A[EDGE_PARAMS][EDGE_PARAMS + 1], B[EDGE_PARAMS][EDGE_PARAMS + 1] = {{0}}, w[60];
        tag_edge_lines(f.G, &ls);
        tag_edge_normal(&ls, inset, rows, n, 60, sigma, tukey, outer, w, A);
        for (int i = 0; i < 60; i++) {
            if (!outer && rows[i].line % 9 % 8 == 0) continue;
            double J[6], Jd[EDGE_PARAMS] = {0};
            int at[6];
            const double r = tag_edge_residual(&ls, inset, &rows[i], J, at), omega = rows[i].root * rows[i].root;
            const double wi = i < n ? omega * tag_edge_robust(fabs(r) * rows[i].root, &cuts, tukey) : omega;
            if (i < n) assert(w[i] == wi);
            for (int p = 0; p < 6; p++) Jd[at[p]] += J[p];
            for (int p = 0; p < EDGE_PARAMS; p++) {
                for (int q = 0; q < EDGE_PARAMS; q++) B[p][q] += wi * Jd[p] * Jd[q];
                B[p][EDGE_PARAMS] -= wi * Jd[p] * r;
            }
        }
        double scale = 0;
        for (int p = 0; p < EDGE_PARAMS; p++) scale = fmax(scale, fabs(B[p][p]));
        for (int p = 0; p < EDGE_PARAMS; p++)
            for (int q = 0; q <= EDGE_PARAMS; q++) {
                assert(fabs(A[p][q] - B[p][q]) <= 1e-12 * scale);
                cases++;
            }
    }
    return cases;
}

/* A line of 32 stations (an outer side when outer, else an interior line of alternating 4-station segments of each
 * polarity) with residuals scattered at most `spread` about 0, weighted residuals in z. */
static int misfit_line(const edge_frame *f, edge_row *rows, double *z, int line, double spread) {
    const int outer = line % 9 == 0 || line % 9 == 8;
    for (int j = 0; j < 32; j++) {
        rows[j] = random_row(f, line, outer ? (line % 9 ? -1 : 1) : (j / 4) & 1 ? 1 : -1);
        rows[j].along = -0.99 + 1.98 * (j + 0.5) / 32;
        z[j] = uniform(-spread, spread) * rows[j].root;
    }
    return 32;
}

/* Each piece's median against its bound, NAPA_EDGE_OUTER_MISFIT_PX (outer) or NAPA_EDGE_INNER_MISFIT_PX (interior)
 * + 3 * 1.2533 sigma / sqrt(count): an outer quarter (8 stations) or an interior polarity (16) moved just past it is
 * unexplained, just short of it explained; moving under half of a piece's stations (outliers the robust weights drop)
 * or a piece of fewer than EDGE_MIN_PIECE stations is not judged a misfit. */
static int check_explained(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[68];
        double z[68];
        random_frame(&f, 0.3);
        const int outer = trial & 1, line = outer ? (trial & 2 ? 8 : 9) : 1 + (int)uniform(0, 7) + 9 * (trial >> 1 & 1);
        const double sigma = uniform(0.03, 0.3), spread = 0.002;
        int n = misfit_line(&f, rows, z, line, spread);
        n += misfit_line(&f, rows + n, z + n, outer ? 4 : 0, spread);
        assert(tag_edge_explained(rows, n, z, sigma, 1));
        const int piece = (int)uniform(0, outer ? 4 : 2), count = outer ? 8 : 16;
        const double bound = (outer ? NAPA_EDGE_OUTER_MISFIT_PX : NAPA_EDGE_INNER_MISFIT_PX) +
                             NAPA_EDGE_MISFIT_SE * 1.2533 * sigma / sqrt(count);
        for (int k = 0; k < 4; k++) {
            const double shift = (k & 1 ? 1 : -1) * bound * (k < 2 ? 1.01 + 2 * spread : 0.99 - 2 * spread);
            double moved[68];
            memcpy(moved, z, sizeof moved);
            int hit = 0;
            for (int j = 0; j < 32; j++)
                if (outer ? j / 8 == piece : (rows[j].sigma > 0) == piece) moved[j] += shift * rows[j].root, hit++;
            assert(hit == count);
            assert(tag_edge_explained(rows, n, moved, sigma, 1) == (k >= 2));
            assert(tag_edge_explained(rows, n, moved, sigma, 1.1) && !tag_edge_explained(rows, n, moved, sigma, 0.9));
            /* Fewer than half of the piece: the median stays put. */
            memcpy(moved, z, sizeof moved);
            for (int j = 0, m = 0; j < 32 && m < count / 2 - 1; j++)
                if (outer ? j / 8 == piece : (rows[j].sigma > 0) == piece) moved[j] += 10 * shift * rows[j].root, m++;
            assert(tag_edge_explained(rows, n, moved, sigma, 1));
            cases += 2;
        }
        /* Three stations of their own polarity on another line: too few to judge, however far off; a fourth makes a
         * piece. */
        for (int j = 0; j < 3; j++) {
            rows[n + j] = random_row(&f, 13, 1), rows[n + j].along = uniform(-0.9, 0.9);
            z[n + j] = 5 * rows[n + j].root;
        }
        assert(tag_edge_explained(rows, n + 3, z, sigma, 1));
        rows[n + 3] = random_row(&f, 13, 1), z[n + 3] = 5 * rows[n + 3].root;
        assert(!tag_edge_explained(rows, n + 4, z, sigma, 1));
        cases += 2;
    }
    return cases;
}

/* Points no fit should meet: an outer station measured past its side's ends, or at NaN, still falls in an end
 * quarter (the sanitizers watch the index), and a point on or behind the tag's horizon is not placed. */
static int check_guards(void) {
    static const double along[3] = {-2, 2, NAN}, horizon[2] = {0, -1};
    const uint64_t saved = state;
    int cases = 0;
    for (int trial = 0; trial < 20; trial++) {
        edge_frame f, g;
        edge_row rows[32], row;
        double z[32];
        random_frame(&f, 0.1);
        const int n = misfit_line(&f, rows, z, trial & 1 ? 8 : 9, 0.002);
        for (int k = 0; k < 3; k++) rows[k].along = along[k];
        assert(tag_edge_explained(rows, n, z, 0.1, 1));
        g = f;
        for (int k = 0; k < 2; k++) {
            g.G[6] = g.G[7] = 0, g.G[8] = horizon[k];
            assert(tag_edge_place(&f, f.c0x, f.c0y, 0, 1, &row) && !tag_edge_place(&g, f.c0x, f.c0y, 0, 1, &row));
        }
        cases += 3;
    }
    state = saved;
    return cases;
}

/* The whole-tag fit's starting covariance: probes kept when both directions are over 0.3 px^2 and within 4 times the
 * widest edge's variance, with the cross term clamped to 0.95 of their geometric mean; otherwise (failed probes, a
 * thin or a far too wide probe, NaN) the ordinary sides' round blur. */
static int check_blur_start(void) {
    const double wv = NAPA_EDGE_WIDTH_VARIANCE, width = 2.5, round = width * width / wv;
    static const double probe[][4] = {
        /* V xx, xy, yy, widest^2 / wv; then whether the probe is kept */
        {4, 1, 3, 4}, {4, 3.9, 4, 4}, {4, -3.9, 4, 4}, {15.999, 0, 1, 4}, {16.001, 0, 1, 4}, {1, 0, 16.001, 4},
        {100, 0, 1, 20}, {0.29, 0, 4, 4}, {4, 0, 0.29, 4}, {0, 0, 0, 0}, {NAN, 0, 4, 4}, {4, 0, NAN, 4}, {4, NAN, 4, 4}};
    static const int kept[] = {1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int cases = 0;
    for (size_t i = 0; i < sizeof kept / sizeof *kept; i++, cases++) {
        const double *t = probe[i], cov[3] = {t[0] * wv, t[1] * wv, t[2] * wv};
        double V[3];
        blur_start(cov, sqrt(t[3] * wv), width, V);
        if (!kept[i]) {
            assert(V[0] == round && V[1] == 0 && V[2] == round);
            continue;
        }
        const double most = 0.95 * sqrt(fabs(cov[0] / wv * (cov[2] / wv)));
        assert(V[0] == cov[0] / wv && V[2] == cov[2] / wv);
        assert(fabs(V[1]) <= most && (fabs(cov[1] / wv) > most ? fabs(V[1]) == most : V[1] == cov[1] / wv));
        assert(V[1] * cov[1] >= 0 && V[0] * V[2] > V[1] * V[1]);
    }
    return cases;
}

/* The support test against its bound: 32 stations along each outer side and an interior line, residuals within 2e-4
 * px of a straight run from e0 at one fitted corner to e1 at the other, so each side's own scale is the floor and the
 * corner's standard error is that floor times sqrt of its entry of (X^T W X)^-1, X = (1 - s, s) and W the stations'
 * root^2. A run reaching 2% past NAPA_EDGE_SUPPORT_PX plus 4 of them (NAPA_EDGE_SUPPORT_SE, pinned) at a corner is
 * unsupported, 2% short of it supported, and on an interior line not judged. */
static int check_support(void) {
    static const int lines[5] = {0, 4, 8, 9, 17}, ends[5][2] = {{0, 3}, {0, 1}, {1, 2}, {0, 1}, {3, 2}};
    const uint64_t saved = state;
    int cases = 0;
    state = 0x853c49e6748fea9bull;
    assert(NAPA_EDGE_SUPPORT_SE == 4.0);
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[5 * 32];
        double z[5 * 32], moved[5 * 32], s[5 * 32], m[3] = {0};
        vec2 corner[4];
        random_frame(&f, 0.3);
        assert(tag_edge_corners(f.G, f.H, corner));
        const int pick = (int)uniform(0, 5), outer = pick != 1, end = trial & 1;
        const double sigma = 1e3;
        for (int g = 0, i = 0; g < 5; g++)
            for (int j = 0; j < 32; j++, i++) {
                const double a = 0.3 + 7.4 * (j + uniform(0.2, 0.8)) / 32;
                const vec2 c0 = corner[ends[g][0]], c1 = corner[ends[g][1]];
                tag_edge_on_line(f.H, lines[g], a, &rows[i].x, &rows[i].y);
                rows[i].root = sqrt(uniform(0.2, 3)), rows[i].k = f.s, rows[i].along = (a - 4) * 0.25;
                rows[i].line = lines[g], rows[i].sigma = lines[g] % 9 ? -1 : 1;
                z[i] = uniform(-2e-4, 2e-4) * rows[i].root;
                s[i] = ((rows[i].x - c0.x) * (c1.x - c0.x) + (rows[i].y - c0.y) * (c1.y - c0.y)) /
                       ((c1.x - c0.x) * (c1.x - c0.x) + (c1.y - c0.y) * (c1.y - c0.y));
                if (g == pick) {
                    const double t = end ? s[i] : 1 - s[i], w = rows[i].root * rows[i].root;
                    m[0] += w * t * t, m[1] += w * t * (1 - t), m[2] += w * (1 - t) * (1 - t);
                }
            }
        /* The variance factor of the run's value at that corner, (X^T W X)^-1 there. */
        const double se = NAPA_EDGE_SIGMA_FLOOR * sqrt(m[2] / (m[0] * m[2] - m[1] * m[1]));
        for (int k = 0; k < 2; k++) {
            const double e = (k ? 0.98 : 1.02) * (NAPA_EDGE_SUPPORT_PX + 4 * se) * (trial & 2 ? 1 : -1);
            memcpy(moved, z, sizeof z);
            for (int i = 32 * pick; i < 32 * pick + 32; i++) moved[i] += e * (end ? s[i] : 1 - s[i]) * rows[i].root;
            assert(tag_edge_supported(rows, 5 * 32, moved, sigma, corner) == (k || !outer));
            cases++;
        }
        /* A quarter of the side 1 px off, the side's stations at unit weight: outliers at scale 0.05, which leave it
         * supported, a misfit at 1e3 (outer sides only), by 1.35 times the limit at even spacing. Not always: a side
         * so foreshortened that the quarter covers a sixth of it stays supported (5 of 20000 random sides), and under
         * the random weights above 1-2 of 1640 do however far off the quarter lies, 9 at 1 px, where
         * NAPA_EDGE_SUPPORT_PX's allowance tells; this stream has none. The side cut to EDGE_MIN_PIECE stations 8
         * apart, all 0.5 px off, is unsupported; to one fewer, not judged. */
        {
            edge_row even[5 * 32];
            memcpy(even, rows, sizeof even);
            for (int i = 0; i < 5 * 32; i++) {
                moved[i] = z[i];
                if (i / 32 != pick) continue;
                moved[i] = (i % 32 < 8 ? 1 : 0) + z[i] / rows[i].root, even[i].root = 1;
            }
            assert(tag_edge_supported(even, 5 * 32, moved, 0.05, corner));
            assert(tag_edge_supported(even, 5 * 32, moved, sigma, corner) == !outer);
        }
        for (int cut = EDGE_MIN_PIECE; cut >= EDGE_MIN_PIECE - 1; cut--) {
            edge_row kept[5 * 32];
            int nk = 0;
            for (int i = 0; i < 5 * 32; i++)
                if (i / 32 != pick || (i % 8 == 0 && i % 32 / 8 < cut))
                    kept[nk] = rows[i], moved[nk++] = z[i] + (i / 32 == pick ? 0.5 * rows[i].root : 0);
            assert(tag_edge_supported(kept, nk, moved, sigma, corner) == (cut < EDGE_MIN_PIECE || !outer));
        }
        /* 20 of the side's stations 20 px off at scale 1, past the Tukey bound: dropped, they neither count nor widen
         * the side's own scale, so a run 2% past the bound on the other 12 is unsupported. */
        double km[3] = {0};
        for (int i = 32 * pick; i < 32 * pick + 32; i++)
            if (i % 8 < 3) {
                const double t = end ? s[i] : 1 - s[i], w = rows[i].root * rows[i].root;
                km[0] += w * t * t, km[1] += w * t * (1 - t), km[2] += w * (1 - t) * (1 - t);
            }
        const double run = 1.02 * (NAPA_EDGE_SUPPORT_PX +
                                   4 * NAPA_EDGE_SIGMA_FLOOR * sqrt(km[2] / (km[0] * km[2] - km[1] * km[1])));
        memcpy(moved, z, sizeof z);
        for (int i = 32 * pick; i < 32 * pick + 32; i++)
            moved[i] = i % 8 < 3 ? z[i] + run * (end ? s[i] : 1 - s[i]) * rows[i].root : 20 * rows[i].root;
        assert(tag_edge_supported(rows, 5 * 32, moved, 1, corner) == !outer);
        cases += 5;
    }
    state = saved;
    return cases;
}

/* The interior lines' corners: stations exactly on the interior lines of a homography near the frame's (the outer ones
 * anywhere) put the corners where that homography does, to first order, and stations on the frame's own interior
 * lines leave them. */
static int check_disagreement(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[EDGE_LINES * 12];
        double G[9], H[9], Ai[EDGE_PARAMS][EDGE_PARAMS + 1], w[EDGE_LINES * 12], expected = 0;
        const double inset[2] = {0, 0}, eps = trial & 1 ? 0 : 0.002;
        vec2 corner[4], moved[4], fitted[4];
        edge_lines ls;
        int n = 0;
        random_frame(&f, 0.3);
        memcpy(G, f.G, sizeof G);
        for (int p = 0; p < 8; p++) G[p] += uniform(-eps, eps);
        assert(tag_edge_inverse(G, H) && tag_edge_corners(f.G, f.H, corner) && tag_edge_corners(G, H, moved));
        for (int k = 0; k < 4; k++) {
            fitted[k] = (vec2){f.c0x + f.s * corner[k].x, f.c0y + f.s * corner[k].y};
            expected = fmax(expected, f.s * vec_length(moved[k].x - corner[k].x, moved[k].y - corner[k].y));
        }
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 12; j++) {
                const double a = 0.2 + 7.6 * (j + 0.5) / 12;
                const int outer = line % 9 % 8 == 0;
                double x, y;
                tag_edge_on_line(outer ? f.H : H, line, a, &x, &y);
                if (outer) x += uniform(-0.05, 0.05), y += uniform(-0.05, 0.05);
                rows[n++] = (edge_row){x, y, 1, f.s, (a - 4) * 0.25, line, j & 1 ? 1 : -1};
            }
        tag_edge_lines(f.G, &ls);
        tag_edge_normal(&ls, inset, rows, n, n, 1e3, 0, 0, w, Ai);
        const double d = tag_edge_disagreement(&f, Ai, fitted);
        assert(fabs(d - expected) <= 0.03 * expected + 1e-9);
        cases++;
    }
    return cases;
}

/* Pixel corners of map G under frame f; 0 when there are none. */
static int pixel_corners(const edge_frame *f, const double G[9], vec2 out[4]) {
    double H[9];
    vec2 corner[4];
    if (!tag_edge_inverse(G, H) || !tag_edge_corners(G, H, corner)) return 0;
    for (int k = 0; k < 4; k++)
        if (!tag_edge_pixel(f, corner[k].x, corner[k].y, &out[k], NULL)) return 0;
    return 1;
}

/* The interior lines' corner standard error (the largest of the four), against an explicit inverse of the normal
 * equations and central differences of the mapped pixel corners, skewed tags and lenses included: in proportion to the
 * robust scale, within 3.5e-10 of it relative (measured 3.17e-10). Without perspective, stations of one polarity
 * across an axis leave its shift free: they do not locate the corners (no Cholesky factor, HUGE_VAL, or a factor so
 * near singular that the error comes to 1.45e5 px and more), though the step they allow agrees with the fit. */
static int check_located(void) {
    double worst_error = 0;
    const uint64_t saved = state;
    const napa_lens lens = {NAPA_LENS_BROWN_CONRADY, 420, 410, 200, 200, 0, {-0.3, 0.1}, 0, 0, NULL, NULL};
    int cases = 0, bent = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[EDGE_LINES * 6];
        double A[EDGE_PARAMS][EDGE_PARAMS + 1], inv[EDGE_PARAMS][EDGE_PARAMS], w[EDGE_LINES * 6], worst = 0;
        double g[4][2][EDGE_PARAMS] = {{{0}}};
        const double inset[2] = {0, 0}, eps = 1e-6;
        const int single = trial % 4 == 0;
        vec2 corner[4], fitted[4];
        edge_lines ls;
        lens_frame lf;
        int n = 0;
        random_frame(&f, single ? 0 : 0.6);
        if (trial % 4 == 1) {
            vec2 in[4], plane[4], norm[4];
            double q[8];
            assert(tag_edge_corners(f.G, f.H, corner));
            for (int k = 0; k < 4; k++) in[k] = (vec2){f.c0x + f.s * corner[k].x, f.c0y + f.s * corner[k].y};
            if (!lens_frame_build(&lens, in, &lf, plane)) continue;
            for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
            if (!tag_edge_frame(q, &f, norm)) continue;
            f.lens = &lf;
        }
        if (!tag_edge_corners(f.G, f.H, corner) || !pixel_corners(&f, f.G, fitted)) continue;
        bent += f.lens != NULL;
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 6 && line % 9 % 8 != 0; j++) {
                const double a = uniform(0.2, 7.8);
                const int sigma = (single && line >= 9) || j & 1 ? 1 : -1;
                double x, y;
                tag_edge_on_line(f.H, line, a, &x, &y);
                rows[n++] = (edge_row){x, y, uniform(0.5, 1.7), f.s, (a - 4) * 0.25, line, sigma};
            }
        tag_edge_lines(f.G, &ls);
        tag_edge_normal(&ls, inset, rows, n, n, 1e3, 0, 0, w, A);
        if (single) {
            const double free_error = tag_edge_located(&f, &ls, A, corner, NAPA_EDGE_SIGMA_FLOOR);
            assert(free_error > 1e5);
            assert(tag_edge_disagreement(&f, A, fitted) < 1e-3);
            cases++;
            continue;
        }
        for (int c = 0; c < EDGE_PARAMS; c++) {
            double B[EDGE_PARAMS][EDGE_PARAMS + 1], x[EDGE_PARAMS];
            memcpy(B, A, sizeof B);
            for (int p = 0; p < EDGE_PARAMS; p++) B[p][EDGE_PARAMS] = p == c;
            assert(solve_linear(&B[0][0], EDGE_PARAMS, x));
            for (int p = 0; p < EDGE_PARAMS; p++) inv[p][c] = x[p];
        }
        for (int p = 0; p < 8; p++)
            for (int sign = -1; sign <= 1; sign += 2) {
                double G[9];
                vec2 moved[4];
                memcpy(G, f.G, sizeof G);
                G[p] += sign * eps;
                assert(pixel_corners(&f, G, moved));
                for (int k = 0; k < 4; k++)
                    g[k][0][p] += sign * moved[k].x / (2 * eps), g[k][1][p] += sign * moved[k].y / (2 * eps);
            }
        for (int k = 0; k < 4; k++) {
            double var = 0;
            for (int c = 0; c < 2; c++)
                for (int p = 0; p < EDGE_PARAMS; p++)
                    for (int q = 0; q < EDGE_PARAMS; q++) var += g[k][c][p] * inv[p][q] * g[k][c][q];
            worst = fmax(worst, sqrt(var));
        }
        const double sigma = uniform(0.03, 0.3), located = tag_edge_located(&f, &ls, A, corner, sigma);
        worst_error = fmax(worst_error, fabs(located / (sigma * worst) - 1));
        cases++;
    }
    assert(bent > 40 && worst_error < 3.5e-10);
    state = saved;
    return cases;
}
/* Through a Brown-Conrady and a fisheye lens, at random frame points of random tags: n is normal to the image of the
 * line with frame normal m, a frame step along m moves the pixel 1 / k across it, and e and t step the frame one pixel
 * along n and along the tangent. Central differences of lens_from_plane. */
static int check_lens_rays(void) {
    int cases = 0;
    for (int model = NAPA_LENS_BROWN_CONRADY; model <= NAPA_LENS_FISHEYE; model++) {
        napa_lens L = {model, 420, 410, 320, 240, 0, {0}, 0, 0, NULL, NULL};
        L.k[0] = model == NAPA_LENS_FISHEYE ? 0.05 : -0.3, L.k[1] = model == NAPA_LENS_FISHEYE ? -0.01 : 0.1;
        for (int trial = 0; trial < 100; trial++) {
            const double cx = uniform(150, 490), cy = uniform(100, 380), side = uniform(40, 140);
            const double turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
            static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
            vec2 in[4], plane[4];
            double q[8];
            for (int k = 0; k < 4; k++) {
                const double x = 0.5 * side * (ux[k] + uniform(-0.2, 0.2));
                const double y = 0.5 * side * (uy[k] + uniform(-0.2, 0.2));
                in[k] = (vec2){cx + c * x - s * y, cy + s * x + c * y};
            }
            lens_frame lf;
            edge_frame f;
            vec2 norm[4];
            assert(lens_frame_build(&L, in, &lf, plane));
            for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
            if (!tag_edge_frame(q, &f, norm)) continue;
            f.lens = &lf;
            const double x = uniform(-1, 1), y = uniform(-1, 1), normal = uniform(-3.2, 3.2), h = 1e-6;
            const double mx = cos(normal), my = sin(normal);
            edge_ray r;
            vec2 a, b;
            assert(tag_edge_ray(&f, x, y, mx, my, &r));
            /* Along the line (frame direction (-my, mx)) the pixel moves along the tangent, normal to n. */
            assert(tag_edge_pixel(&f, x - h * my, y + h * mx, &a, NULL));
            assert(tag_edge_pixel(&f, x + h * my, y - h * mx, &b, NULL));
            assert(fabs((b.x - a.x) * r.nx + (b.y - a.y) * r.ny) <= 1e-6 * vec_length(b.x - a.x, b.y - a.y));
            assert(tag_edge_pixel(&f, x - h * mx, y - h * my, &a, NULL));
            assert(tag_edge_pixel(&f, x + h * mx, y + h * my, &b, NULL));
            assert(fabs(((b.x - a.x) * r.nx + (b.y - a.y) * r.ny) / (2 * h) - r.k) <= 1e-6 * r.k);
            const double step[2][2] = {{r.ex, r.ey}, {r.tx, r.ty}}, want[2][2] = {{r.nx, r.ny}, {-r.ny, r.nx}};
            for (int d = 0; d < 2; d++) {
                const double g = 1e-3;
                assert(tag_edge_pixel(&f, x - g * step[d][0], y - g * step[d][1], &a, NULL) &&
                       tag_edge_pixel(&f, x + g * step[d][0], y + g * step[d][1], &b, NULL));
                assert(fabs((b.x - a.x) / (2 * g) - want[d][0]) <= 1e-6);
                assert(fabs((b.y - a.y) / (2 * g) - want[d][1]) <= 1e-6);
            }
            cases++;
        }
    }
    return cases;
}

/* Station weights are normalised by their median, capped at NAPA_EDGE_WEIGHT_CAP medians and square-rooted; the 8
 * prior rows after them are the two outer lines through each given corner, at NAPA_EDGE_PRIOR_ROOT, without a shift. */
static int check_weigh(void) {
    static const double raw[5] = {0.5, 16, 2, 1, 8}, want[5] = {0.25, 3, 1, 0.5, 3};
    static const int lines[8] = {0, 9, 8, 9, 8, 17, 0, 17};
    const vec2 norm[4] = {{-1, -1}, {1, -1.1}, {1.1, 1}, {-1, 1}};
    edge_row rows[5 + 8];
    double z[5];
    for (int i = 0; i < 5; i++) rows[i] = (edge_row){0, 0, raw[i], 1, 0, 4, 1};
    tag_edge_weigh(rows, 5, norm, 70, z);
    for (int i = 0; i < 5; i++) assert(rows[i].root == sqrt(want[i]));
    for (int k = 0; k < 8; k++) {
        const edge_row *p = &rows[5 + k];
        assert(p->x == norm[k / 2].x && p->y == norm[k / 2].y && p->root == NAPA_EDGE_PRIOR_ROOT && p->k == 70);
        assert(p->line == lines[k] && p->sigma == 0);
    }
    return 13;
}

/* A Gauss-Newton step solves well conditioned normal equations to 1e-7 of the step (its ridge is 1e-9 of their mean
 * diagonal), and still takes one, 0 in that parameter, when no row constrains a parameter. */
static int check_step(void) {
    int cases = 0;
    for (int trial = 0; trial < 100; trial++) {
        double R[EDGE_PARAMS][EDGE_PARAMS], A[EDGE_PARAMS][EDGE_PARAMS + 1], B[EDGE_PARAMS * (EDGE_PARAMS + 1)];
        double step[EDGE_PARAMS], x[EDGE_PARAMS], size = 0;
        const int free = trial & 1 ? (int)uniform(0, EDGE_PARAMS) : -1;
        for (int p = 0; p < EDGE_PARAMS; p++)
            for (int q = 0; q < EDGE_PARAMS; q++) R[p][q] = (p == q) + uniform(-0.1, 0.1);
        for (int p = 0; p < EDGE_PARAMS; p++) {
            for (int q = 0; q < EDGE_PARAMS; q++) {
                A[p][q] = 0;
                for (int k = 0; k < EDGE_PARAMS; k++) A[p][q] += R[k][p] * R[k][q];
            }
            A[p][EDGE_PARAMS] = uniform(-1, 1);
        }
        for (int k = 0; free >= 0 && k <= EDGE_PARAMS; k++) A[free][k] = k < EDGE_PARAMS ? (A[k][free] = 0) : 0;
        /* The reference: the same equations without the parameter no row constrains. */
        int map[EDGE_PARAMS], m = 0;
        for (int p = 0; p < EDGE_PARAMS; p++)
            if (p != free) map[m++] = p;
        for (int p = 0; p < m; p++) {
            for (int q = 0; q < m; q++) B[p * (m + 1) + q] = A[map[p]][map[q]];
            B[p * (m + 1) + m] = A[map[p]][EDGE_PARAMS];
        }
        assert(solve_linear(B, m, x) && tag_edge_step(A, step));
        for (int p = 0; p < m; p++) size = fmax(size, fabs(x[p]));
        for (int p = 0; p < m; p++) assert(fabs(step[map[p]] - x[p]) <= 1e-7 * size);
        if (free >= 0) assert(step[free] == 0);
        cases++;
    }
    return cases;
}

/* The solve keeps the 8 prior rows: a fit to 108 stations of unit weight exactly on the lines of a homography whose
 * corners lie 0.1-0.5 px from the given ones ends up to a share of that gap back toward the given corners, measured
 * 0.0711-0.3995 at NAPA_EDGE_PRIOR_ROOT 0.5, and none without the prior rows' weight. */
static int check_prior(void) {
    const uint64_t saved = state;
    double range[2];
    int cases = 0;
    state = 0x2545f4914f6cdd1dull;
    range[0] = HUGE_VAL, range[1] = 0;
    for (int trial = 0; trial < 40; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        double G[9], H[9];
        vec2 given[4], truth[4], norm[4];
        memcpy(G, f.G, sizeof G);
        for (int p = 0; p < 8; p++) G[p] += uniform(-1, 1) * 0.05 / f.s;
        if (!tag_edge_inverse(G, H) || !tag_edge_corners(G, H, truth)) continue;
        assert(tag_edge_corners(f.G, f.H, given));
        for (int k = 0; k < 4; k++) norm[k] = given[k];
        double far = 0;
        for (int k = 0; k < 4; k++) far = fmax(far, f.s * vec_length(truth[k].x - given[k].x, truth[k].y - given[k].y));
        if (far < 0.1 || far > 0.5) continue;
        static edge_row rows[EDGE_LINES * 6 + 8];
        double z[EDGE_LINES * 6], w[EDGE_LINES * 6], pull[2];
        int n = 0;
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 6; j++) {
                const double a = 0.5 + 7 * (j + 0.5) / 6;
                double x, y;
                tag_edge_on_line(H, line, a, &x, &y);
                rows[n++] = (edge_row){x, y, 1, f.s, (a - 4) * 0.25, line, j & 1 ? 1 : -1};
            }
        for (int weighted = 0; weighted < 2; weighted++) {
            edge_frame g = f;
            double inset[2] = {0, 0};
            vec2 corner[4];
            for (int i = 0; i < n; i++) rows[i].root = 1;
            tag_edge_weigh(rows, n, norm, f.s, z);
            for (int i = n; !weighted && i < n + 8; i++) rows[i].root = 0;
            assert(tag_edge_solve(&g, rows, n, 1, inset, corner, z, w));
            pull[weighted] = 0;
            for (int k = 0; k < 4; k++) {
                const double moved = vec_length(corner[k].x - truth[k].x, corner[k].y - truth[k].y);
                const double gap = vec_length(given[k].x - truth[k].x, given[k].y - truth[k].y);
                pull[weighted] = fmax(pull[weighted], moved / gap);
            }
        }
        assert(pull[0] < 1e-7);
        range[0] = fmin(range[0], pull[1]), range[1] = fmax(range[1], pull[1]);
        cases++;
    }
    assert(cases >= 10 && range[0] > 0.07 && range[1] < 0.4);
    state = saved;
    return cases;
}

/* Stations on an occluder's edge drop out: with 5 of the 16 on one outer side 0.4 px off its line and every other one
 * exact, the last pass's Tukey step leaves the corners within 0.001 px of the truth; the earlier passes' Huber steps
 * alone leave them 0.0160-0.0306 px off (measured). */
static int check_occluded_side(void) {
    const uint64_t saved = state;
    double huber[2];
    huber[0] = HUGE_VAL, huber[1] = 0;
    for (int trial = 0; trial < 20; trial++) {
        static edge_row rows[EDGE_LINES * 16 + 8];
        double z[EDGE_LINES * 16], w[EDGE_LINES * 16];
        edge_frame f;
        edge_lines ls;
        vec2 truth[4];
        int n = 0;
        random_frame(&f, 0.2);
        assert(tag_edge_corners(f.G, f.H, truth));
        tag_edge_lines(f.G, &ls);
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 16; j++, n++) {
                const double a = 0.5 + 7 * (j + 0.5) / 16, off = line == 0 && j < 5 ? 0.4 / f.s : 0;
                double x, y;
                tag_edge_on_line(f.H, line, a, &x, &y);
                rows[n] = (edge_row){x + off * ls.n[line][0], y + off * ls.n[line][1], 1, f.s, (a - 4) * 0.25, line,
                                     j & 1 ? 1 : -1};
            }
        tag_edge_weigh(rows, n, truth, f.s, z);
        for (int last = 0; last < 2; last++) {
            edge_frame g = f;
            double inset[2] = {0, 0}, worst = 0;
            vec2 corner[4];
            assert(tag_edge_solve(&g, rows, n, last, inset, corner, z, w));
            for (int k = 0; k < 4; k++)
                worst = fmax(worst, f.s * vec_length(corner[k].x - truth[k].x, corner[k].y - truth[k].y));
            if (last) assert(worst < 0.001);
            else huber[0] = fmin(huber[0], worst), huber[1] = fmax(huber[1], worst);
        }
    }
    assert(huber[0] > 0.015 && huber[1] < 0.031);
    state = saved;
    return 40;
}

/* Frames and maps that are not a tag seen from the front: a mirrored quad (its centre is behind G), and a G of
 * negative determinant whose H = adj(G) / its centre weight puts the corners in front of H but behind G. */
static int check_mirrors(void) {
    static const double mirrored[8] = {100, 100, 100, 220, 220, 220, 220, 100};
    static const double square[8] = {100, 100, 220, 100, 220, 220, 100, 220};
    const double G[9] = {1, 0, 3, 0, 1, 0, 0.5, 0, 1}; /* det -0.5, centre weight 1, corner weights 0.5..1.5 */
    edge_frame f;
    vec2 norm[4], corner[4];
    double H[9];
    assert(tag_edge_frame(square, &f, norm) && tag_edge_corners(f.G, f.H, corner));
    assert(!tag_edge_frame(mirrored, &f, norm));
    assert(tag_edge_inverse(G, H) && !tag_edge_corners(G, H, corner));
    return 3;
}

/* A probe that crosses the tag's mid level once but dark to light is not an edge of the tag; light to dark it is. A
 * sample at the level is on its light side, one just under it is not. */
static int check_crossing_direction(void) {
    const int64_t fall[6] = {200, 200, 150, 60, 40, 40}, rise[6] = {40, 40, 60, 150, 200, 200};
    assert(tag_edge_one_crossing(fall, 6, 120) == 2 && tag_edge_one_crossing(rise, 6, 120) < 0);
    assert(tag_edge_one_crossing(fall, 6, 150) == 2 && tag_edge_one_crossing(fall, 6, 150.5) == 1);
    return 4;
}

/* Predicted widths are floored at NAPA_EDGE_MIN_WIDTH: a sharp edge still has a reach and a plateau. */
static int check_width_floor(void) {
    const double sharp[3] = {0.04, 0, 0.09}, wide[3] = {4, 0, 9};
    assert(tag_edge_width(sharp, 1, 0) == NAPA_EDGE_MIN_WIDTH && tag_edge_width(sharp, 0, 1) == NAPA_EDGE_MIN_WIDTH);
    assert(tag_edge_width(wide, 1, 0) == 2 && tag_edge_width(wide, 0, 1) == 3);
    return 4;
}

/* A solve whose stations lie on the lines of a homography with a tag corner behind the camera fails: its steps head
 * there. */
static int check_solve_behind(void) {
    int cases = 0;
    for (int trial = 0; trial < 20; trial++) {
        edge_frame f, g;
        random_frame(&f, 0.1);
        g = f;
        double H[9], inset[2] = {0, 0}, z[EDGE_LINES * 6], w[EDGE_LINES * 6];
        static edge_row rows[EDGE_LINES * 6 + 8];
        vec2 norm[4], corner[4];
        memcpy(H, f.H, sizeof H);
        H[6] = H[7] = -0.6; /* tag corner (8, 8) has weight -0.2 */
        int n = 0;
        for (int line = 0; line < EDGE_LINES; line++)
            for (int j = 0; j < 6; j++) {
                const double a = 0.5 + 7 * (j + 0.5) / 6, c = line % 9;
                const double tu = ((line < 9 ? c : a) - 4) * 0.25, tv = ((line < 9 ? a : c) - 4) * 0.25;
                if (!(1 - 0.6 * (tu + tv) > 0.2)) continue;
                double x, y;
                tag_edge_on_line(H, line, a, &x, &y);
                rows[n++] = (edge_row){x, y, 1, f.s, (a - 4) * 0.25, line, j & 1 ? 1 : -1};
            }
        assert(tag_edge_corners(f.G, f.H, norm));
        tag_edge_weigh(rows, n, norm, f.s, z);
        assert(!tag_edge_solve(&g, rows, n, trial & 1, inset, corner, z, w));
        cases++;
    }
    return cases;
}

/* A lens that folds (its Jacobian's determinant falls through 0 past radius 0.27 of the focal length) has no edge ray
 * past the fold. */
static int check_lens_fold(void) {
    napa_lens L = {NAPA_LENS_BROWN_CONRADY, 300, 300, 160, 160, 0, {-5, 0, 0, 0, 0}, 0, 0, NULL, NULL};
    const vec2 in[4] = {{150, 150}, {170, 150}, {170, 170}, {150, 170}};
    lens_frame lf;
    edge_frame f;
    vec2 plane[4], norm[4];
    double q[8];
    edge_ray r;
    assert(lens_frame_build(&L, in, &lf, plane));
    for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
    assert(tag_edge_frame(q, &f, norm));
    f.lens = &lf;
    assert(tag_edge_ray(&f, 0, 0, 1, 0, &r) && !tag_edge_ray(&f, 9, 0, 1, 0, &r));
    return 2;
}

/* Width probes stay inside [0, w - 1) x [0, h - 1): one starting before the image or ending on its last column is
 * refused. */
static int check_sample_bounds(void) {
    enum { W = 48 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    uint32_t v[EDGE_MAX_SAMPLES];
    memset(img, 128, sizeof img);
    assert(tag_edge_samples(&im, 2, 2, 1, 0, 2 * (W - 3), v) && v[2 * (W - 3) - 1] == 128u << 24);
    assert(!tag_edge_samples(&im, 2, 2, 1, 0, 2 * (W - 3) + 1, v));
    assert(!tag_edge_samples(&im, -0.25, 2, 1, 0, 9, v) && !tag_edge_samples(&im, 2, -0.25, 0, 1, 9, v));
    return 4;
}

/* At least half of the stations planned on each outer side, and on each axis' interior lines together, must measure
 * and lie inside the Tukey bound: for each such group in turn, one fewer than half kept (the others missing, or
 * measured but past the bound) is refused and one more than half is enough. A group none of whose rows was walked
 * is refused, though nothing was planned there; one walked with nothing planned is not. */
static int check_covered(void) {
    static const int line[8] = {0, 8, 9, 17, 2, 5, 11, 16}, group[8] = {0, 1, 2, 3, 4, 4, 5, 5};
    const double sigma = 0.1, in = 0.999 * NAPA_EDGE_TUKEY * sigma, past = 1.001 * NAPA_EDGE_TUKEY * sigma;
    int cases = 0;
    for (int pick = 0; pick < 6; pick++)
        for (int more = 0; more < 2; more++)
            for (int dropped = 0; dropped < 2; dropped++) {
                edge_run run[8] = {{0}};
                edge_row rows[8 * 10] = {{0}};
                double z[8 * 10];
                int n = 0;
                for (int g = 0, seen = 0; g < 8; g++) {
                    run[g].line = line[g], run[g].planned = 10, run[g].seen = 12;
                    const int keep_n = (pick < 4 ? 5 : 10) + (more ? 1 : -1); /* of the group's 10 or 20 */
                    for (int j = 0; j < 10; j++) {
                        const int keep = group[g] != pick || seen++ < keep_n;
                        if (!keep && !dropped) continue;
                        rows[n].line = line[g], z[n++] = (j & 1 ? -1 : 1) * (keep ? in : past);
                    }
                }
                assert(tag_edge_covered(run, 8, rows, n, z, sigma) == more);
                cases++;
            }
    for (int walked = 0; walked < 2; walked++) {
        edge_run none[8] = {{0}};
        edge_row rows[8] = {{0}};
        const double z[8] = {0};
        for (int g = 0; g < 8; g++) none[g].line = rows[g].line = line[g], none[g].seen = g == 2 ? walked : 1;
        assert(tag_edge_covered(none, 8, rows, 0, z, sigma) == walked);
        cases++;
    }
    return cases;
}

/* Each eligibility condition alone keeps the ordinary corners; curved tags, and edges up to NAPA_EDGE_MAX_CELLS cells
 * wide, are tried. */
static int check_eligibility(void) {
    refined_quad q;
    border_correction c;
    memset(&q, 0, sizeof q), memset(&c, 0, sizeof c);
    q.cell = 10, q.side_widths_seen[1] = 2;
    assert(tag_edges_eligible(&q, &c, 0));
    for (int k = 0; k < 6; k++) {
        refined_quad qk = q;
        border_correction ck = c;
        switch (k) {
        case 0: ck.near_frame = 1; break;
        case 1: qk.weighed = 1; break;
        case 2: qk.cell = 2.99, qk.side_widths_seen[1] = 1; break;
        case 3: qk.side_widths_seen[1] = 0; break;
        case 4: qk.side_widths_seen[1] = 30.01; break;
        default: break;
        }
        assert(!tag_edges_eligible(&qk, &ck, k == 5));
    }
    c.accepted_curve = 1, c.raw_curve_span = 1e3, q.side_widths_seen[1] = 30;
    assert(tag_edges_eligible(&q, &c, 0));
    q.cell = 3, q.side_widths_seen[1] = 1;
    assert(tag_edges_eligible(&q, &c, 0));
    return 9;
}

/* ---- Rendered tags ---- */

/* Cells the payload's print moves along (1, 1) / sqrt(2) at the tag centre, by sin(pi u / 8) sin(pi v / 8) over it: a
 * warped plate seen obliquely, its border flat and exact. A streak of streak_px px at angle streak_turn: motion during
 * the exposure. render_lens: the tag lies in that lens frame's plane, seen through its lens. */
static double plate_bump, streak_px, streak_turn;
static const lens_frame *render_lens;

/* Tag `id` with cell coordinates (u, v) at image point H (u, v) (plane point, through render_lens), area-sampled 8x8
 * per pixel (4x4 at 16 points along a streak), then blurred with a Gaussian of sd sx along x and sy along y (to 6 sds
 * at most 4), scaled by gain and clipped. The n x n points are sheared, (i + (j + 1/2) / n) / n across and
 * (j + (n - i - 1/2) / n) / n down, so that no two share a place along x, y or either diagonal: on a square grid an
 * edge along one of those crosses every pixel at the same place, and its coverage, in steps of 1/n, puts it up to
 * 0.06 px off at 8x8. Through a lens, the plane points of the pixel corners are interpolated bilinearly, which at the
 * lenses below lies within 2.2e-4 px of mapping each point (measured at k1 -0.22). */
static void render_tag(const family_layout *L, int id, const double H[9], uint8_t *img, int w, int h, double sx,
                       double sy, double gain) {
    enum { R = 24 };
    static double light[256 * 256], tmp[256 * 256];
    static vec2 corner[257 * 257];
    static unsigned char mapped[257 * 257];
    signed char colour[10][10];
    double G[9];
    const int sub = streak_px > 0 ? 4 : 8, along = streak_px > 0 ? 16 : 1;
    const double cx = cos(streak_turn), cy = sin(streak_turn);
    assert(w <= 256 && h <= 256 && !(render_lens != NULL && streak_px > 0));
    tag_edge_template(L, id, colour);
    adjugate3(H, G);
    for (int y = 0; render_lens != NULL && y <= h; y++)
        for (int x = 0; x <= w; x++) {
            double ray[3];
            const int at = y * (w + 1) + x;
            mapped[at] = lens_ray(render_lens->L, (vec2){x - 0.5, y - 0.5}, ray) &&
                         lens_to_plane(render_lens, ray, &corner[at]);
        }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const vec2 *c00 = &corner[y * (w + 1) + x], *c10 = c00 + 1, *c01 = c00 + w + 1, *c11 = c01 + 1;
            const unsigned char *m = &mapped[y * (w + 1) + x];
            double sum = 0;
            if (render_lens != NULL && !(m[0] && m[1] && m[w + 1] && m[w + 2])) {
                light[y * w + x] = 230;
                continue;
            }
            for (int j = 0; j < sub; j++)
                for (int i = 0; i < sub; i++)
                    for (int k = 0; k < along; k++) {
                        const double t = streak_px * ((k + 0.5) / along - 0.5);
                        const double fx = (i + (j + 0.5) / sub) / sub, fy = (j + (sub - i - 0.5) / sub) / sub;
                        double px = x - 0.5 + fx + t * cx, py = y - 0.5 + fy + t * cy;
                        if (render_lens != NULL) {
                            px = (1 - fy) * ((1 - fx) * c00->x + fx * c10->x) + fy * ((1 - fx) * c01->x + fx * c11->x);
                            py = (1 - fy) * ((1 - fx) * c00->y + fx * c10->y) + fy * ((1 - fx) * c01->y + fx * c11->y);
                        }
                        const double tw = G[6] * px + G[7] * py + G[8];
                        const double u0 = (G[0] * px + G[1] * py + G[2]) / tw, v0 = (G[3] * px + G[4] * py + G[5]) / tw;
                        const double bump =
                            u0 > 0 && u0 < 8 && v0 > 0 && v0 < 8
                                ? plate_bump * sin(0.39269908169872414 * u0) * sin(0.39269908169872414 * v0)
                                : 0;
                        const double u = u0 - 0.7071067811865476 * bump, v = v0 - 0.7071067811865476 * bump;
                        const int cu = (int)floor(u), cv = (int)floor(v);
                        sum += cu < -1 || cu > 8 || cv < -1 || cv > 8 || colour[cv + 1][cu + 1];
                    }
            light[y * w + x] = 30 + 200 * sum / (sub * sub * along);
        }
    for (int pass = 0; pass < 2; pass++) {
        const double sigma = pass ? sy : sx;
        double k[2 * R + 1], ks = 0;
        if (!(sigma > 0)) continue;
        for (int i = -R; i <= R; i++) ks += k[i + R] = exp(-0.5 * i * i / (sigma * sigma));
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                double sum = 0;
                for (int i = -R; i <= R; i++) {
                    const int xx = pass ? x : (x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i);
                    const int yy = pass ? (y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i) : y;
                    sum += k[i + R] * light[yy * w + xx];
                }
                tmp[y * w + x] = sum / ks;
            }
        memcpy(light, tmp, sizeof(double) * (size_t)(w * h));
    }
    for (int i = 0; i < w * h; i++) {
        const double v = gain * light[i];
        img[i] = (uint8_t)(v >= 255 ? 255 : floor(v + 0.5));
    }
}

/* H for cells (u, v) in 0..8 from the tag's corner points. */
static void cell_map(const vec2 sq[4], double H[9]) {
    square_to_quad(sq, H);
    for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
}

/* Which gate of fit_tag_lines refused a tag. */
enum {
    GATE_KEPT, GATE_FEW, GATE_CLUTTER, GATE_SOLVE, GATE_EARLY_BOW, GATE_EARLY_MISFIT, GATE_INSET, GATE_UNMAPPED,
    GATE_MOVE, GATE_COVERED, GATE_STRAIGHT, GATE_EXPLAINED, GATE_SUPPORTED, GATE_LOCATED, GATE_AGREE, GATES
};

/* fit_tag_lines step for step, returning the gate that refused the tag (GATE_KEPT when none did); fit_check holds it
 * to fit_tag_edges' answers. */
static int lines_verdict(const edge_frame *init, const vec2 norm[4], const image_view *im, const edge_segment *seg,
                         int nseg, const napa_detection *d, double black, double white, const double axis[2],
                         double min_delta, int *whole, vec2 fitted[4]) {
    edge_frame f = *init;
    static edge_run run[EDGE_MAX_SEGMENTS];
    static edge_row rows[EDGE_MAX_STATIONS + EDGE_PRIORS];
    static double z[EDGE_MAX_STATIONS], w[EDGE_MAX_STATIONS];
    double A[EDGE_PARAMS][EDGE_PARAMS + 1], inset[2] = {0, 0};
    vec2 corner[4];
    edge_pass pass = {.gain = 1, .min_delta = min_delta, .mid = 0.5 * (black + white),
                      .clean = black + NAPA_EDGE_CLEAN * (white - black), .every = 1};
    for (int k = 0; k < 2; k++) {
        const double v = axis[k] * axis[k] / NAPA_EDGE_WIDTH_VARIANCE - NAPA_EDGE_PROBE_BLUR;
        pass.blur[k] = v > NAPA_EDGE_START_BLUR ? v : NAPA_EDGE_START_BLUR;
    }
    edge_blur blur[2];
    const double spacing = 2 * f.s / NAPA_EDGE_COARSE_ROWS;
    const int coarse = spacing < NAPA_MAX_SIDE ? (int)spacing : NAPA_MAX_SIDE;
    if (white >= NAPA_EDGE_CLIPPED) {
        static const double gains[] = {1.2, 1.5, 1.9, 2.5};
        edge_pass trial = pass, best = pass;
        edge_segment outer_seg[EDGE_MAX_SEGMENTS];
        double least = HUGE_VAL;
        int outer = 0;
        for (int g = 0; g < nseg; g++)
            if (tag_edge_outer(seg[g].line)) outer_seg[outer++] = seg[g];
        trial.every = coarse > 1 ? coarse : 1;
        for (int k = -1; k < (int)(sizeof gains / sizeof *gains); k++) {
            if (k >= 0) trial.gain = gains[k], trial.blur[0] = trial.blur[1] = NAPA_EDGE_START_BLUR;
            tag_edge_measure(&f, im, outer_seg, outer, &trial, blur, run, rows);
            const double weight = blur[0].weight + blur[1].weight;
            if (!(weight > 0)) continue;
            const double scatter = (blur[0].scatter + blur[1].scatter) / weight;
            if (scatter < least) least = scatter, best = trial;
        }
        pass.gain = best.gain, pass.blur[0] = best.blur[0], pass.blur[1] = best.blur[1];
    }
    int n = 0;
    for (int left = NAPA_EDGE_PASSES; left >= 0; left--) {
        pass.every = left && coarse > 1 ? coarse : 1;
        pass.shift[0] = inset[0], pass.shift[1] = inset[1];
        n = tag_edge_measure(&f, im, seg, nseg, &pass, left ? blur : NULL, run, rows);
        if (n < EDGE_PARAMS) return GATE_FEW;
        for (int g = 0; g < nseg; g++)
            if (run[g].cluttered > NAPA_EDGE_CLUTTERED * run[g].seen) return *whole = 1, GATE_CLUTTER;
        tag_edge_weigh(rows, n, norm, f.s, z);
        const int last = !left;
        if (left && tag_edge_sharpen(&pass, blur)) left = 1;
        if (!tag_edge_solve(&f, rows, n, last, inset, corner, z, w)) return GATE_SOLVE;
        if (left == 1) {
            edge_lines ls;
            tag_edge_lines(f.G, &ls);
            tag_edge_scaled_residuals(&ls, inset, rows, n, z);
            const double sigma_r = tag_edge_scale(z, n, w);
            if (!tag_edge_straight(rows, n, z, sigma_r, NAPA_EDGE_EARLY_BOW)) return *whole = 0, GATE_EARLY_BOW;
            if (!tag_edge_explained(rows, n, z, sigma_r, NAPA_EDGE_EARLY_MISFIT)) return GATE_EARLY_MISFIT;
        }
    }
    if (!(fabs(inset[0]) <= NAPA_EDGE_MAX_INSET * axis[0]) || !(fabs(inset[1]) <= NAPA_EDGE_MAX_INSET * axis[1]))
        return GATE_INSET;
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &fitted[k], NULL)) return GATE_UNMAPPED;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= NAPA_EDGE_MOVE_PX))
            return GATE_MOVE;
    }
    edge_lines ls;
    tag_edge_lines(f.G, &ls);
    tag_edge_scaled_residuals(&ls, inset, rows, n, z);
    const double sigma_r = tag_edge_scale(z, n, w);
    if (!tag_edge_covered(run, nseg, rows, n, z, sigma_r)) return GATE_COVERED;
    if (!tag_edge_straight(rows, n, z, sigma_r, 1)) return *whole = 0, GATE_STRAIGHT;
    if (!tag_edge_explained(rows, n, z, sigma_r, 1)) return GATE_EXPLAINED;
    if (!tag_edge_supported(rows, n, z, sigma_r, corner)) return GATE_SUPPORTED;
    tag_edge_normal(&ls, inset, rows, n, n, sigma_r, 1, 0, w, A);
    const double error = tag_edge_located(&f, &ls, A, corner, sigma_r);
    if (!(error <= NAPA_EDGE_LOCATE_PX)) return GATE_LOCATED;
    const double agree = NAPA_EDGE_AGREE_SE * error;
    return tag_edge_disagreement(&f, A, fitted) <= sqrt(NAPA_EDGE_AGREE_PX * NAPA_EDGE_AGREE_PX + agree * agree)
               ? GATE_KEPT
               : GATE_AGREE;
}

enum { PATH_NONE, PATH_LINES, PATH_WHOLE };

/* fit_tag_edges step for step without a lens: the fit it keeps (PATH_LINES, PATH_WHOLE or PATH_NONE) and the lines'
 * verdict, -1 when they are not tried. */
static int fit_path(const family_layout *L, const image_view *im, const napa_detection *d, double black,
                    double white, int min_contrast, double width, int *verdict, vec2 fitted[4]) {
    edge_frame f;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    double q[8], cov[3], axis[2], widest = 0;
    vec2 norm[4], corner[4];
    const double min_delta = 0.5 * min_contrast > NAPA_EDGE_MIN_DELTA ? 0.5 * min_contrast : NAPA_EDGE_MIN_DELTA;
    *verdict = -1;
    assert(im->lens == NULL);
    memcpy(q, d->corners, sizeof q);
    if (!tag_edge_frame(q, &f, norm) || !tag_edge_corners(f.G, f.H, corner)) return PATH_NONE;
    f.lens = NULL;
    tag_edge_template(L, d->id, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    const double cell = 0.25 * f.s;
    const int probed = tag_edge_width_model(&f, im, black, white, cov);
    if (probed) {
        for (int k = 0; k < 2; k++) {
            double l[3];
            edge_ray r;
            tag_edge_line(f.G, 4 + 9 * k, l);
            const double N = vec_length(l[0], l[1]);
            if (!tag_edge_ray(&f, f.H[2], f.H[5], l[0] / N, l[1] / N, &r)) return PATH_NONE;
            axis[k] = tag_edge_width(cov, r.nx, r.ny);
            if (axis[k] > widest) widest = axis[k];
        }
    } else cov[0] = cov[1] = cov[2] = 0;
    int whole = !probed || widest > NAPA_EDGE_BLUR_CELLS * cell;
    if (probed && widest <= NAPA_EDGE_LINES_CELLS * cell) {
        *verdict = lines_verdict(&f, norm, im, seg, nseg, d, black, white, axis, min_delta, &whole, fitted);
        if (*verdict == GATE_KEPT) return PATH_LINES;
    }
    if (!whole) return PATH_NONE;
    double V[3];
    blur_start(cov, widest, width, V); /* checked by check_blur_start */
    return fit_tag_blur(&f, im, seg, nseg, d, black, white, V, fitted) ? PATH_WHOLE : PATH_NONE;
}

/* fit_tag_edges, held to fit_path: the same answer and bit-identical corners. */
static int fit_check(const family_layout *L, const image_view *im, const napa_detection *d, double black,
                     double white, int min_contrast, double width, vec2 out[4], int *path, int *verdict) {
    vec2 mirror[4];
    int v;
    const int kept = fit_tag_edges(L, im, d, black, white, min_contrast, width, 0, out);
    const int p = fit_path(L, im, d, black, white, min_contrast, width, &v, mirror);
    assert(kept == (p != PATH_NONE) && (!kept || !memcmp(out, mirror, sizeof mirror)));
    if (path != NULL) *path = p;
    if (verdict != NULL) *verdict = v;
    return kept;
}

/* The width of a box pixel's edge under Gaussian blur of sd sigma (contrast over steepest slope), roughly: what the
 * caller passes for the ordinary sides. */
static double side_width(double sigma) { return sqrt(NAPA_EDGE_WIDTH_VARIANCE * (sigma * sigma + NAPA_BLUR_PIXEL)); }

typedef struct {
    int fits, paths[3], gates[GATES + 1]; /* gates[GATES]: lines not tried */
    double worst, given;                  /* worst corner error of the fits kept, and of the given corners */
} fit_stats;

/* Fits of 6 random tags: NAPA corners each 0.15 px off at random, then all moved by shift px along x; pixels get
 * uniform noise of +-noise grey levels. cover 1 paints the payload grey, cover 2 all of it but the cell row
 * 6 <= v < 7, which leaves few interior edges, often of one polarity only. */
static fit_stats fit_error(const family_layout *L, double sigma, double gain, int cover, double shift, double noise) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    fit_stats st;
    memset(&st, 0, sizeof st);
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        double q[8], H[9];
        vec2 sq[4];
        const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.15, 0.15)), y = 0.5 * side * (uy[k] + uniform(-0.15, 0.15));
            sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        if (streak_px > 0) streak_turn = uniform(-3.2, 3.2);
        cell_map(sq, H);
        render_tag(L, id, H, img, W, W, sigma, sigma, gain);
        if (cover) {
            double G[9];
            adjugate3(H, G);
            for (int y = 0; y < W; y++)
                for (int x = 0; x < W; x++) {
                    const double tw = G[6] * x + G[7] * y + G[8], u = (G[0] * x + G[1] * y + G[2]) / tw,
                                 v = (G[3] * x + G[4] * y + G[5]) / tw;
                    const int kept = cover == 2 && v > 5.6 && v < 7.4;
                    if (u > 0.6 && u < 7.4 && v > 0.6 && v < 7.4 && !kept) img[y * W + x] = 128;
                }
        }
        for (int i = 0; noise > 0 && i < W * W; i++) {
            const double v = img[i] + uniform(-noise, noise);
            img[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : floor(v + 0.5));
        }
        napa_detection d = {id, 0, 0, {0}};
        for (int k = 0; k < 8; k++) d.corners[k] = q[k] + uniform(-0.15, 0.15) + (k & 1 ? 0 : shift);
        for (int k = 0; k < 4; k++)
            st.given = fmax(st.given, vec_length(d.corners[2 * k] - q[2 * k], d.corners[2 * k + 1] - q[2 * k + 1]));
        vec2 out[4];
        int path, verdict;
        const double black = gain * 30, white = gain * 230 < 255 ? gain * 230 : 255;
        const int kept = fit_check(L, &im, &d, black, white, 20, side_width(sigma), out, &path, &verdict);
        st.paths[path]++, st.gates[verdict < 0 ? GATES : verdict]++;
        if (!kept) continue;
        st.fits++;
        for (int k = 0; k < 4; k++) st.worst = fmax(st.worst, vec_length(out[k].x - q[2 * k], out[k].y - q[2 * k + 1]));
    }
    return st;
}

/* A dark ring in the quiet zone within reach of a width probe makes it cross the tag's mid level twice, so it does not
 * count. Open beside one side and a corner of the next (8 and 2 probes clean) or two opposite ones (16 and 0) there is
 * no width model, beside two adjacent ones there is. A near-flat patch over one probe, which puts its width at 200 px,
 * barely widens the model (up to 1.7 times the width^2 uncapped). */
static int check_width_probes(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    int cases = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        double H[9], G[9], q[8], cov[3];
        vec2 sq[4], norm[4];
        for (int k = 0; k < 4; k++) {
            sq[k] = (vec2){W / 2 + 0.5 * side * (c * ux[k] - s * uy[k]), W / 2 + 0.5 * side * (s * ux[k] + c * uy[k])};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        square_to_quad(sq, H);
        for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
        render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
        edge_frame f;
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        assert(tag_edge_width_model(&f, &im, 30, 230, cov));
        const double widest = fmax(cov[0], cov[2]);
        adjugate3(H, G);
        for (int part = 0; part < 5; part++) {
            render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
            for (int yy = 0; yy < W; yy++)
                for (int xx = 0; xx < W; xx++) {
                    const double tw = G[6] * xx + G[7] * yy + G[8], u = (G[0] * xx + G[1] * yy + G[2]) / tw - 4,
                                 v = (G[3] * xx + G[4] * yy + G[5]) / tw - 4;
                    const double r = fmax(fabs(u), fabs(v));
                    const int next = u < -4.3 && (part > 1 || v > 1.9);
                    const int open = part == 4 ? fabs(v) > 4.3 && fabs(u) < 4.3 : part > 0 && (v < -4.3 || next);
                    if (part != 3 && !open && r > 4.35 && r < 4.6) img[yy * W + xx] = 30;
                    if (part == 3 && fabs(u - 0.5) < 0.5 && fabs(v + 4) < 0.95) img[yy * W + xx] = v < -4 ? 131 : 129;
                }
            const int modelled = tag_edge_width_model(&f, &im, 30, 230, cov);
            assert(modelled == (part == 2 || part == 3));
            assert(part != 3 || fmax(cov[0], cov[2]) < 1.15 * widest);
            cases++;
        }
    }
    return cases;
}

/* On an upright tag blurred along one axis only, the 16 probes of the sharp axis agree exactly, and contrast that fades
 * along a blurred side makes those of the other axis differ: with one blurred side occluded the sharp probes are the
 * majority, and still the blurred axis keeps the width of its Gaussian, 2.5 sd. */
static int check_width_scale(const family_layout *L) {
    enum { W = 256 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const double H[9] = {27, 0, 20.5, 0, 27, 20.5, 0, 0, 1};
    const double q[8] = {20.5, 20.5, 236.5, 20.5, 236.5, 236.5, 20.5, 236.5};
    for (int axis = 0; axis < 2; axis++) {
        double cov[3];
        edge_frame f;
        vec2 norm[4];
        render_tag(L, 5, H, img, W, W, axis ? 0 : 3, axis ? 3 : 0, 1);
        for (int along = 0; along < W; along++)
            for (int across = 0; across < W; across++) {
                uint8_t *p = axis ? &img[across * W + along] : &img[along * W + across];
                if (across >= 6 && across < 13) *p = 30;
                if (across > 224) *p = (uint8_t)(30 + (0.8 + 0.2 * along / W) * (*p - 30));
            }
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        assert(tag_edge_width_model(&f, &im, 30, 230, cov));
        const double blurred = sqrt(cov[axis ? 2 : 0]), sharp = sqrt(cov[axis ? 0 : 2]);
        assert(blurred > 7 && blurred < 9.5 && sharp < 1.2);
    }
    return 2;
}

/* A camera whose lens moves the tag by under NAPA_EDGE_LENS_STRAIGHT_PX leaves the fit in pixels: bit-identical to the
 * fit without one. */
static int check_lens_straight(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    int cases = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(90, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        double H[9];
        vec2 sq[4];
        for (int k = 0; k < 4; k++)
            sq[k] = (vec2){W / 2 + 0.5 * side * (c * ux[k] - s * uy[k]), W / 2 + 0.5 * side * (s * ux[k] + c * uy[k])};
        cell_map(sq, H);
        render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
        napa_detection d = {id, 0, 0, {0}};
        for (int k = 0; k < 4; k++)
            d.corners[2 * k] = sq[k].x + uniform(-0.15, 0.15), d.corners[2 * k + 1] = sq[k].y + uniform(-0.15, 0.15);
        napa_lens straight = {NAPA_LENS_BROWN_CONRADY, 400, 400, W / 2, W / 2, 0, {0}, 0, 0, NULL, NULL};
        straight.k[0] = 1e-9;
        const image_view plain = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0}, near = {img, W, W, W, 0, &straight, 0, 0, 0, 0, 0, 0, 0};
        vec2 a[4], b[4];
        assert(fit_check(L, &plain, &d, 30, 230, 20, side_width(1), a, NULL, NULL));
        assert(fit_tag_edges(L, &near, &d, 30, 230, 20, side_width(1), 0, b) && !memcmp(a, b, sizeof a));
        cases++;
    }
    return cases;
}

/* Tags seen through a Brown-Conrady lens (focal length 400 px, k1 = k), side 80-110 px about a point 10-25 px off the
 * image centre, the principal point, so that they and their white margin lie inside the image: fitted with the lens,
 * in its plane, and without it, where their sides bow. bow: the largest distance of the image of a side's middle from
 * the line through its corners (px); worst: the largest corner error of the fits with the lens; counts: fits with and
 * without the lens, and refusals without it by the straightness gates. */
static void lens_fits(const family_layout *L, double k, double *bow, double *worst, int counts[3]) {
    enum { W = 240 };
    static uint8_t img[W * W];
    napa_lens lens = {NAPA_LENS_BROWN_CONRADY, 400, 400, W / 2, W / 2, 0, {0}, 0, 0, NULL, NULL};
    lens.k[0] = k;
    const image_view plain = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0}, bent = {img, W, W, W, 0, &lens, 0, 0, 0, 0, 0, 0, 0};
    *bow = *worst = 0, counts[0] = counts[1] = counts[2] = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(80, 110), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        const double off = uniform(10, 25), at = uniform(-3.2, 3.2);
        const double cx = W / 2 + off * cos(at), cy = W / 2 + off * sin(at);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        double H[9];
        vec2 in[4], plane[4], out[4];
        lens_frame lf;
        for (int q = 0; q < 4; q++)
            in[q] = (vec2){cx + 0.5 * side * (c * ux[q] - s * uy[q]), cy + 0.5 * side * (s * ux[q] + c * uy[q])};
        assert(lens_frame_build(&lens, in, &lf, plane));
        for (int q = 0; q < 4; q++) {
            /* The image of the side's middle, off the line through its corners' images. */
            const vec2 a = in[q], b = in[(q + 1) & 3];
            vec2 m;
            const vec2 mid = {0.5 * (plane[q].x + plane[(q + 1) & 3].x), 0.5 * (plane[q].y + plane[(q + 1) & 3].y)};
            assert(lens_from_plane(&lf, mid.x, mid.y, &m));
            const double cross = (m.x - a.x) * (b.y - a.y) - (m.y - a.y) * (b.x - a.x);
            *bow = fmax(*bow, fabs(cross) / vec_length(b.x - a.x, b.y - a.y));
        }
        cell_map(plane, H);
        render_lens = &lf;
        render_tag(L, id, H, img, W, W, 1.0, 1.0, 1);
        render_lens = NULL;
        napa_detection d = {id, 0, 0, {0}};
        for (int q = 0; q < 4; q++)
            d.corners[2 * q] = in[q].x + uniform(-0.15, 0.15), d.corners[2 * q + 1] = in[q].y + uniform(-0.15, 0.15);
        if (fit_tag_edges(L, &bent, &d, 30, 230, 20, side_width(1), 0, out)) {
            counts[0]++;
            double e = 0;
            for (int q = 0; q < 4; q++) e = fmax(e, vec_length(out[q].x - in[q].x, out[q].y - in[q].y));
            *worst = fmax(*worst, e);
        }
        int path, verdict;
        counts[1] += fit_check(L, &plain, &d, 30, 230, 20, side_width(1), out, &path, &verdict);
        counts[2] += path == PATH_NONE && (verdict == GATE_STRAIGHT || verdict == GATE_EARLY_BOW);
    }
}

/* Stations need half the detector's min_contrast between their light and dark levels: a tag of 200 grey levels is
 * fitted at 20 and not at 420, and one of 18 at 30. However low min_contrast is, they need 10: 18 levels do, 9 do
 * not. */
static int check_min_contrast(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_detection d = {3, 0, 0, {70.1, 70, 170.1, 70, 170.1, 170, 70.1, 170}};
    vec2 out[4];
    render_tag(L, d.id, H, img, W, W, 1.0, 1.0, 1);
    assert(fit_check(L, &im, &d, 30, 230, 20, side_width(1), out, NULL, NULL));
    assert(!fit_check(L, &im, &d, 30, 230, 420, side_width(1), out, NULL, NULL));
    for (int levels = 9; levels <= 18; levels += 9) {
        render_tag(L, d.id, H, img, W, W, 1.0, 1.0, 1);
        for (int i = 0; i < W * W; i++) img[i] = (uint8_t)(100 + (levels * (img[i] - 30) + 100) / 200);
        assert(fit_check(L, &im, &d, 100, 100 + levels, 4, side_width(1), out, NULL, NULL) == (levels == 18));
    }
    assert(fit_check(L, &im, &d, 100, 118, 30, side_width(1), out, NULL, NULL)); /* half of 30 */
    return 5;
}

/* A lens the API accepts can stretch its plane without bound: focal lengths 1e23 and 100 px put a 100 px tag's
 * plane side near 1e12, whose coarse row spacing no int holds (float-cast-overflow under -fsanitize, as CI builds
 * this file). The fit runs to an answer either way. */
static int check_lens_stretch(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const vec2 sq[4] = {{70, 70}, {170, 70}, {170, 170}, {70, 170}};
    double H[9];
    vec2 out[4];
    cell_map(sq, H);
    render_tag(L, 5, H, img, W, W, 1.0, 1.0, 1);
    const napa_detection d = {5, 0, 0, {70, 70, 170, 70, 170, 170, 70, 170}};
    napa_lens stretch = {NAPA_LENS_BROWN_CONRADY, 1e23, 100, W / 2, W / 2, 0, {0}, 0, 0, NULL, NULL};
    stretch.k[0] = 0.001;
    const image_view im = {img, W, W, W, 0, &stretch, 0, 0, 0, 0, 0, 0, 0};
    if (fit_tag_edges(L, &im, &d, 30, 230, 20, side_width(1), 0, out))
        for (int k = 0; k < 4; k++) assert(isfinite(out[k].x) && isfinite(out[k].y));
    return 1;
}

/* What a lens cannot map has no plane or pixel position. Corners past the largest radius a folding lens reaches (0.172
 * of the focal length) keep the given corners, where the same tag is fitted without a lens; a plane point more than 90
 * degrees off the optical axis, beyond a tag seen at 84, has no pixel. */
static int check_lens_unmapped(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    napa_lens fold = {NAPA_LENS_BROWN_CONRADY, 300, 300, W / 2, W / 2, 0, {-5, 0, 0, 0, 0}, 0, 0, NULL, NULL};
    napa_lens wide = {NAPA_LENS_BROWN_CONRADY, 10, 10, W / 2, W / 2, 0, {0}, 0, 0, NULL, NULL};
    const vec2 sq[4] = {{70, 70}, {170, 70}, {170, 170}, {70, 170}};
    const vec2 edge[4] = {{210, 115}, {220, 115}, {220, 125}, {210, 125}};
    const image_view plain = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0}, folded = {img, W, W, W, 0, &fold, 0, 0, 0, 0, 0, 0, 0};
    double H[9], q[8];
    napa_detection d = {3, 0, 0, {0}};
    lens_frame lf;
    edge_frame f;
    vec2 plane[4], norm[4], out[4], p;
    square_to_quad(sq, H);
    for (int r = 0; r < 3; r++) H[3 * r] /= 8, H[3 * r + 1] /= 8;
    render_tag(L, d.id, H, img, W, W, 1.0, 1.0, 1);
    for (int k = 0; k < 4; k++) d.corners[2 * k] = sq[k].x + 0.1, d.corners[2 * k + 1] = sq[k].y;
    assert(fit_check(L, &plain, &d, 30, 230, 20, side_width(1), out, NULL, NULL));
    assert(!lens_frame_build(&fold, sq, &lf, plane) && !fit_tag_edges(L, &folded, &d, 30, 230, 20, side_width(1), 0, out));
    assert(lens_frame_build(&wide, edge, &lf, plane));
    for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
    assert(tag_edge_frame(q, &f, norm));
    f.lens = &lf;
    assert(tag_edge_pixel(&f, norm[1].x, norm[1].y, &p, NULL) && fabs(p.x - 220) < 1e-6);
    assert(!tag_edge_pixel(&f, 40 * norm[1].x, 0, &p, NULL));
    return 4;
}

/* Each napa_detect_options call substitutes only its own fits: a replacement left from the previous frame, here one
 * for the very read this frame makes, is not taken. The option does not outlive its call. */
static int check_fresh_table(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_params params = {16, 2, 20, 22, 25, 0};
    napa_detector *det = napa_create();
    napa_detection first[4], second[4];
    render_tag(L, 5, H, img, W, W, 1.0, 1.0, 1.6);
    assert(napa_detect(det, img, W, W, W, &params, second, 4) == 1);
    assert(det->edge_specs == NULL && det->edge_spec_capacity == 0);
    assert(napa_detect_options(det, img, W, W, W, &params, first, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES) == 1);
    assert(det->edge_spec_n == 1 && memcmp(det->edge_specs[0].from.corners, first[0].corners, sizeof first[0].corners) != 0);
    det->edge_specs[0].start_corners[0] += 100;
    assert(napa_detect_options(det, img, W, W, W, &params, second, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES) == 1);
    assert(memcmp(first[0].corners, second[0].corners, sizeof first[0].corners) == 0);
    assert(napa_detect(det, img, W, W, W, &params, second, 4) == 1 && det->edge_spec_n == 0 && det->placed_n == 0);
    assert(memcmp(first[0].corners, second[0].corners, sizeof first[0].corners) != 0);
    /* Worker buffers clear on every new top-level frame as well. */
    assert(napa_set_threads(det, 4) == 0);
    static uint8_t blank[W * W];
    memset(blank, 240, sizeof blank);
    for (int w = 0; w < det->worker_count; w++) {
        det->workers[w].edge_specs = (edge_fit_spec *)malloc(sizeof(edge_fit_spec));
        assert(det->workers[w].edge_specs != NULL);
        det->workers[w].edge_spec_capacity = 1, det->workers[w].edge_spec_n = 1;
    }
    assert(napa_detect_options(det, blank, W, W, W, &params, second, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES) == 0);
    assert(det->edge_spec_n == 0);
    for (int w = 0; w < det->worker_count; w++) assert(det->workers[w].edge_spec_n == 0);
    napa_destroy(det);
    return 2;
}

/* The fit's check decode is not a candidate for the soft pass, so the soft pass sees the same candidates either way. */
static int check_soft_candidates(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_params params = {16, 2, 20, 22, 25, 0};
    const unsigned options[2] = {NAPA_OPTION_SOFT_DECODE, NAPA_OPTION_SOFT_DECODE | NAPA_OPTION_FIT_TAG_EDGES};
    napa_detector *det = napa_create();
    napa_detection out[2][4];
    size_t soft[2], blocked[2];
    render_tag(L, 5, H, img, W, W, 1.0, 1.0, 1.6);
    for (int k = 0; k < 2; k++) {
        assert(napa_detect_options(det, img, W, W, W, &params, out[k], 4, 0, 0, options[k]) == 1);
        soft[k] = det->soft_count, blocked[k] = det->blocked_count;
    }
    assert(memcmp(out[0][0].corners, out[1][0].corners, sizeof out[0][0].corners) != 0); /* the fit ran */
    assert(blocked[0] > 0 && blocked[0] == blocked[1] && soft[0] == soft[1]);
    napa_destroy(det);
    return 1;
}

/* A segment's stations read only pixels whose centres lie in the two cells either side of it, along it, and on an
 * outer side in the white margin's ring along that side: changing every other pixel leaves its stations, its run and
 * its blur equations bit-identical, on sheared and steeply foreshortened tags, sharp to blurred, clipped or not, with
 * shifts, row spacings and blur variances at random. The ring's corner cells are read by the margin's clutter scan,
 * which the segment's end margins do not bound: rows near an outer side's ends walk along it as they leave the edge
 * (14 of these 458 segments read there, and for 2 that changes how many stations they measure). */
static int check_reads(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W], other[W * W];
    static edge_row rows[2][EDGE_MAX_STATIONS];
    static const double steep[8] = {60, 40, 150, 72, 150, 108, 60, 140}; /* 100 px on the near side, 36 px on the far */
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    const image_view im[2] = {{img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0}, {other, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0}};
    int cases = 0, changed = 0;
    for (int trial = 0; trial < 12; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double sigma = uniform(0, 2), gain = trial & 1 ? 1.5 : 1;
        const double side = uniform(70, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        double H[9], q[8];
        vec2 sq[4], norm[4];
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.3, 0.3)), y = 0.5 * side * (uy[k] + uniform(-0.3, 0.3));
            sq[k] = trial % 3 == 0 ? (vec2){steep[2 * k] + 15, steep[2 * k + 1] + 30}
                                   : (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        cell_map(sq, H);
        render_tag(L, id, H, img, W, W, sigma, sigma, gain);
        edge_frame f;
        edge_segment seg[EDGE_MAX_SEGMENTS];
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, id, f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double black = 30 * gain, white = fmin(230 * gain, 255);
        const edge_pass pass = {{uniform(-0.3, 0.3), uniform(-0.3, 0.3)}, {uniform(0.02, 2), uniform(0.02, 2)},
                                gain, 10, 0.5 * (black + white), black + NAPA_EDGE_CLEAN * (white - black),
                                1 + trial % 3};
        for (int g = 0; g < nseg; g++, cases++) {
            const int line = seg[g].line, at = line % 9;
            int n[2], moved = 0;
            edge_run run[2];
            edge_blur blur[2];
            for (int y = 0; y < W; y++)
                for (int x = 0; x < W; x++) {
                    const double fx = (x - f.c0x) * f.inv_s, fy = (y - f.c0y) * f.inv_s;
                    const double t0 = f.G[0] * fx + f.G[1] * fy + f.G[2], t1 = f.G[3] * fx + f.G[4] * fy + f.G[5];
                    const double t2 = f.G[6] * fx + f.G[7] * fy + f.G[8], u = 4 + 4 * t0 / t2, v = 4 + 4 * t1 / t2;
                    const double along = line < 9 ? v : u, across = line < 9 ? u : v;
                    const int strip = along >= seg[g].a0 && along <= seg[g].a1 && across >= at - 1 && across <= at + 1;
                    const int ring = tag_edge_outer(line) && along >= -1 && along <= 9 &&
                                     (at ? across >= 8 && across <= 9 : across >= -1 && across <= 0);
                    const int inside = t2 > 0 && (strip || ring);
                    other[y * W + x] = (uint8_t)(inside ? img[y * W + x] : img[y * W + x] ^ 0x80);
                    moved += !inside;
                }
            edge_grid grid;
            tag_edge_grid(&f, &grid);
            for (int k = 0; k < 2; k++) {
                edge_response r;
                r.skew = -1, memset(&blur[k], 0, sizeof blur[k]);
                n[k] = tag_edge_stations(&f, &grid, &im[k], &seg[g], &pass, &r, &blur[k], &run[k], rows[k]);
            }
            assert(n[0] == n[1] && !memcmp(rows[0], rows[1], sizeof(edge_row) * (size_t)n[0]));
            assert(!memcmp(&run[0], &run[1], sizeof run[0]) && !memcmp(&blur[0], &blur[1], sizeof blur[0]));
            changed += moved > 0 && n[0] > 0;
        }
    }
    assert(changed > 350);
    return cases;
}

/* tag_edge_row against its definition, pixel by pixel in doubles, on rows that cross random segments of sheared tags:
 * each side is walked outward while keep[side] holds and the pixel is within the levels' reach; on an outer side's
 * light one, whatever darkens the white margin ends the walk one settled reach before it. Levels, counts and flags are
 * equal, the sums within 2e-5 of the largest. Rows on which a pixel lies within 1e-6 of a limit are left out. */
static int check_rows(const family_layout *L) {
    enum { W = 400 };
    static edge_response q;
    const uint64_t saved = state;
    int cases = 0, blocked = 0, cluttered = 0, levels = 0;
    for (int trial = 0; trial < 400; trial++) {
        edge_frame f;
        edge_grid grid;
        edge_segment seg[EDGE_MAX_SEGMENTS];
        edge_chord c;
        random_frame(&f, 0.4);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        tag_edge_grid(&f, &grid);
        const int nseg = tag_edge_segments(f.colour, seg);
        const edge_segment *s = &seg[(int)uniform(0, nseg)];
        const double blur = uniform(0.02, 3), shift = uniform(-0.5, 0.5), gain = trial & 1 ? uniform(1.1, 2.5) : 1;
        if (!tag_edge_chord(&f, &grid, s, sqrt(blur), &c)) continue;
        edge_response_make(&q, c.n.x, c.n.y, blur, gain);
        const int by_row = fabs(c.n.x) >= fabs(c.n.y), outer = tag_edge_outer(s->line);
        const double dn = by_row ? c.n.x : c.n.y, da = by_row ? c.t.x : c.t.y;
        const edge_pass pass = {.mid = uniform(90, 130), .clean = uniform(140, 170)};
        edge_walk walk;
        tag_edge_walk(&c, &q, &pass, shift, dn, da, &walk);
        walk.stride = 1, walk.size = W, walk.outer = outer, walk.sums = trial % 3;
        for (int k = 0; k < 20; k++) {
            /* Half the rows cross near an end of the segment, where a slanted end can leave out the first pixel. */
            const double in = uniform(0, 1), a = k & 1 ? uniform(c.from, c.to) : k & 2 ? c.from + in : c.to - in;
            const double cross = uniform(-2, W + 1), dirt = k & 1 ? 0.02 : 0.1;
            uint8_t row[W];
            for (int x = 0; x < W; x++) {
                row[x] = (uint8_t)((x - cross) * dn > 0 ? uniform(10, 90) : uniform(170, 250));
                if (uniform(0, 1) < dirt) row[x] = (uint8_t)uniform(0, 255);
            }
            edge_sums got;
            memset(&got, 0, sizeof got);
            tag_edge_row(&walk, row, cross, a, &got);
            double want[4][4] = {{0}}, pairs[2][4] = {{0}}, margin = HUGE_VAL;
            int level[2] = {0, 0}, count[2] = {0, 0}, stop = 0, dirty = 0;
            for (int side = 0; side < 2 && cross >= 0 && cross < W - 1; side++) {
                const int step = (dn > 0) == (side == 0) ? 1 : -1;
                double end = c.settled + NAPA_EDGE_LEVEL_PX; /* the walk's, px from the edge */
                for (int look = outer && side ? 0 : 1; look < 2; look++) { /* the clutter scan, then the walk */
                    for (int x = (int)floor(cross) + (step > 0); x >= 0 && x < W; x += step) {
                        const double off = (x - cross) * dn, d = fabs(off), along = a + (x - cross) * da;
                        double keep[3];
                        for (int h = 0; h < 3; h++) {
                            const double *m = c.keep[side][h];
                            keep[h] = m[0] * along + m[1] * (off + shift) + m[2];
                        }
                        if (!look) keep[2] += NAPA_EDGE_MARGIN * c.settled;
                        const double room = (look ? end : c.settled + NAPA_EDGE_LEVEL_PX + c.settled) - d;
                        /* Only the next parallel edge bounds the scan; the segment's ends do at its first pixel. */
                        const int first = x == (int)floor(cross) + (step > 0);
                        const double ends = fmin(keep[0], keep[1]);
                        const double least = fmin(room, look || first ? fmin(ends, keep[2]) : keep[2]);
                        margin = fmin(margin, fmin(fabs(least), fabs(d - c.settled)));
                        if (least < 0) break;
                        if (!look) {
                            if (d > c.settled && row[x] < pass.clean) {
                                end = fmin(end, d - c.settled), dirty++, stop += d - c.settled < 0.5 * c.settled;
                                margin = fmin(margin, fabs(d - 1.5 * c.settled));
                                break;
                            }
                            continue;
                        }
                        if (d > c.settled) {
                            if (side ? row[x] < pass.mid : row[x] > pass.mid) {
                                stop++;
                                break;
                            }
                            level[side] += row[x], count[side]++;
                        }
                        margin = fmin(margin, fabs(d - q.range));
                        if (d > q.range) continue;
                        const double at = (off + NAPA_RESPONSE_HALF_PX) * NAPA_RESPONSE_STEPS + 0.5;
                        const response_at *e = &q.at[(int)at];
                        const double light = e->light - (at - 0.5 - (int)at) / NAPA_RESPONSE_STEPS * e->slope;
                        const double pixel[4] = {1, light, e->slope, row[x]};
                        const double by[4] = {e->filter, e->slope, e->spread, e->lift};
                        const double column[4] = {e->filter, e->spread, e->lift, 0};
                        for (int j = 0; j < 4; j++) {
                            for (int i = 0; i < 4; i++) want[i][j] += by[i] * pixel[j];
                            pairs[0][j] += e->spread * column[j], pairs[1][j] += e->lift * column[j];
                        }
                    }
                }
            }
            if (margin < 1e-6) continue;
            assert(got.level[0] == level[0] && got.level[1] == level[1] && got.count[0] == count[0]);
            assert(got.count[1] == count[1] && got.blocked == stop && got.cluttered == dirty);
            const four_floats sums[4] = {got.place, got.slope, got.spread, got.lift}, two[2] = {got.spreads, got.lifts};
            for (int i = 0; i < 6; i++) {
                const int need = i == 0 ? 0 : i == 3 || i == 5 ? 2 : 1;
                const double *w = i < 4 ? want[i] : pairs[i - 4];
                float g[4];
                four_store(g, i < 4 ? sums[i] : two[i - 4]);
                for (int j = 0; j < 4; j++) {
                    if (walk.sums < need) assert(g[j] == 0);
                    else assert(fabs(g[j] - w[j]) <= 2e-5 * (j == 3 && i < 4 ? 255 : 1) * gain * gain);
                }
            }
            assert(fabs(got.along - a * want[0][2]) <= 2e-5 * gain * gain * (1 + fabs(a)));
            cases++, blocked += stop > 0, cluttered += dirty > 0, levels += count[0] > 0 && count[1] > 0;
        }
    }
    assert(cases > 4000 && blocked > 200 && cluttered > 40 && levels > 1500);
    state = saved;
    return cases;
}

/* A segment's chord is refused when it is shorter than 2 px or than its end margins, each the edge's reach
 * (NAPA_EDGE_SETTLED_SD blur sds, half the square pixel's extent across it and NAPA_EDGE_SETTLED_PX) plus
 * NAPA_EDGE_END_PX: against the segment's length from its homography, on sheared tags and blur sds 0 to 12 px. Whole
 * passes over a rendered tag at such blurs, and at 1e5 px, measure at most EDGE_MAX_STATIONS stations, none on a
 * refused segment, and raise no floating-point exception. */
static int check_chords(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    static edge_row rows[EDGE_MAX_STATIONS];
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    int cases = 0, refused = 0;
    for (int trial = 0; trial < 400; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double sd = uniform(0, 12);
        edge_grid grid;
        tag_edge_grid(&f, &grid);
        for (int g = 0; g < nseg; g++, cases++) {
            edge_chord c;
            double x0, y0, x1, y1;
            tag_edge_on_line(f.H, seg[g].line, seg[g].a0, &x0, &y0);
            tag_edge_on_line(f.H, seg[g].line, seg[g].a1, &x1, &y1);
            const double dx = f.s * (x1 - x0), dy = f.s * (y1 - y0), length = vec_length(dx, dy);
            const double end = NAPA_EDGE_SETTLED_SD * sd + 0.5 * (fabs(dx) + fabs(dy)) / length + NAPA_EDGE_SETTLED_PX +
                               NAPA_EDGE_END_PX;
            const double room = fmin(length - 2, length - 2 * end);
            if (fabs(room) < 1e-9) continue;
            const int made = tag_edge_chord(&f, &grid, &seg[g], sd, &c);
            assert(made == (room > 0));
            refused += !made;
        }
    }
    for (int trial = 0; trial < 60; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(40, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        double H[9], q[8];
        vec2 sq[4], norm[4];
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.3, 0.3)), y = 0.5 * side * (uy[k] + uniform(-0.3, 0.3));
            sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        cell_map(sq, H);
        if (trial % 10 == 0) render_tag(L, id, H, img, W, W, 1, 1, 1);
        edge_frame f;
        edge_blur blur[2];
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, id, f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double sd = trial % 15 == 7 ? 1e5 : uniform(0, 12);
        const edge_pass pass = {{0, 0}, {sd * sd, sd * sd}, trial & 1 ? 1.5 : 1, 10, 130, 150, 1};
        feclearexcept(FE_ALL_EXCEPT);
        const int n = tag_edge_measure(&f, &im, seg, nseg, &pass, blur, run, rows);
        assert(!fetestexcept(FE_DIVBYZERO | FE_INVALID) && n <= EDGE_MAX_STATIONS && (sd < 1e5 || !n));
        edge_grid grid;
        tag_edge_grid(&f, &grid);
        for (int g = 0; g < nseg; g++) {
            edge_chord chord;
            if (!tag_edge_chord(&f, &grid, &seg[g], sd, &chord)) assert(!run[g].seen && !run[g].planned);
        }
        cases++;
    }
    assert(refused > 1000);
    return cases;
}

/* Passes of tag_edge_measure and tag_edge_sharpen on the exact corners of rendered tags settle on the blur that made
 * them: on tags turned up to 0.15 rad from upright, blurred by sd 0.6-1.6 px along x and, independently, along y, each
 * axis' variance comes within 0.0035 px^2 of that of the render's Gaussian kernel across it (measured 0.0032). On
 * clipped ones (gain 1.6) the gain and the variances trade off, a higher gain reading much like wider edges below the
 * clip: started at gain 1.5, the gain settles 0.0642-0.1117 above true white's height over the clip,
 * (1.6 * 230 - 48) / (255 - 48), and the variances 0.0628-0.1483 px^2 above the kernel's (measured). */
static int check_sharpen_rendered(const family_layout *L) {
    enum { W = 240, R = 24 };
    static uint8_t img[W * W];
    static edge_row rows[EDGE_MAX_STATIONS];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    double unclipped = 0, gain_over[2] = {HUGE_VAL, -HUGE_VAL}, wider[2] = {HUGE_VAL, -HUGE_VAL};
    for (int trial = 0; trial < 8; trial++) {
        const int id = (int)uniform(0, L->ncodes), clipped = trial >= 4;
        const double sx = uniform(0.6, 1.6), sy = uniform(0.6, 1.6), turn = uniform(-0.15, 0.15);
        const double side = uniform(100, 150);
        const double c = cos(turn), s = sin(turn), gain = clipped ? 1.6 : 1;
        double H[9], q[8], kv[2];
        vec2 sq[4], norm[4];
        for (int k = 0; k < 4; k++) {
            sq[k] = (vec2){W / 2 + 0.5 * side * (c * ux[k] - s * uy[k]), W / 2 + 0.5 * side * (s * ux[k] + c * uy[k])};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        for (int a = 0; a < 2; a++) {
            const double sd = a ? sy : sx;
            double m0 = 0, m2 = 0;
            for (int i = -R; i <= R; i++) {
                const double k = exp(-0.5 * i * i / (sd * sd));
                m0 += k, m2 += k * i * i;
            }
            kv[a] = m2 / m0;
        }
        cell_map(sq, H);
        render_tag(L, id, H, img, W, W, sx, sy, gain);
        edge_frame f;
        edge_segment seg[EDGE_MAX_SEGMENTS];
        edge_run run[EDGE_MAX_SEGMENTS];
        edge_blur blur[2];
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, id, f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double black = 30 * gain, white = fmin(230 * gain, 255);
        edge_pass pass = {{0, 0}, {NAPA_EDGE_START_BLUR, NAPA_EDGE_START_BLUR}, clipped ? 1.5 : 1, 10,
                          0.5 * (black + white), black + NAPA_EDGE_CLEAN * (white - black), 1};
        for (int round = 0; round < 12; round++) {
            tag_edge_measure(&f, &im, seg, nseg, &pass, blur, run, rows);
            tag_edge_sharpen(&pass, blur);
        }
        /* Axis 0 (lines u = c) has normal (c, s), axis 1 (-s, c). */
        const double want[2] = {kv[0] * c * c + kv[1] * s * s, kv[0] * s * s + kv[1] * c * c};
        if (!clipped) {
            assert(pass.gain == 1);
            for (int k = 0; k < 2; k++) unclipped = fmax(unclipped, fabs(pass.blur[k] - want[k]));
            continue;
        }
        const double over = pass.gain - (1.6 * 230 - 48) / (255.0 - 48);
        gain_over[0] = fmin(gain_over[0], over), gain_over[1] = fmax(gain_over[1], over);
        for (int k = 0; k < 2; k++)
            wider[0] = fmin(wider[0], pass.blur[k] - want[k]), wider[1] = fmax(wider[1], pass.blur[k] - want[k]);
    }
    assert(unclipped < 0.0035 && gain_over[0] > 0.06 && gain_over[1] < 0.12 && wider[0] > 0.06 && wider[1] < 0.15);
    return 8;
}

/* Quads with no usable perspective are refused without dividing by zero; an outer side whose kept stations all
 * coincide has no line to compare; a crossed quad, whose horizon passes through its side midpoints, is refused before
 * the lens is measured there. */
static int check_degenerate(const family_layout *L) {
    static const double refused[3][8] = {
        {50, 50, 50, 50, 50, 50, 50, 50},     /* one point */
        {10, 10, 110, 10, 110, 10, 10, 10},   /* a segment */
        {10, 10, 40, 40, 70, 70, 100, 100}};  /* four points of a line */
    edge_frame f;
    vec2 norm[4], corner[4];
    int cases = 0;
    feclearexcept(FE_ALL_EXCEPT);
    for (int k = 0; k < 3; k++, cases++) assert(!tag_edge_frame(refused[k], &f, norm));
    const double G[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, infinite[9] = {1, 0, 0, 0, 1, 0, -0.5, -0.5, 1};
    assert(!tag_edge_corners(G, infinite, corner)), cases++;
    edge_row same[8];
    double none[8] = {0};
    const vec2 unit[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    for (int k = 0; k < 8; k++) same[k] = (edge_row){0.5, 0, 1, 100, 0, 9, 1};
    assert(!tag_edge_supported(same, 8, none, 0.03, unit)), cases++;
    for (int k = 0; k < 8; k++) same[k].x = (k + 0.5) / 8;
    assert(tag_edge_supported(same, 8, none, 0.03, unit)), cases++;
    static uint8_t blank[128 * 128];
    napa_lens lens = {NAPA_LENS_BROWN_CONRADY, 100, 100, 60, 60, 0, {-0.3, 0.1}, 0, 0, NULL, NULL};
    const image_view im = {blank, 128, 128, 128, 0, &lens, 0, 0, 0, 0, 0, 0, 0}, plain = {blank, 128, 128, 128, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const napa_detection crossed = {.corners = {20, 20, 100, 100, 100, 20, 20, 100}, .id = 5};
    assert(!fit_tag_edges(L, &im, &crossed, 0, 255, 20, 2, 0, corner)), cases++;
    assert(!fit_check(L, &plain, &crossed, 0, 255, 20, 2, corner, NULL, NULL)), cases++;
    assert(!fetestexcept(FE_DIVBYZERO | FE_INVALID));
    return cases;
}

/* A tag slid down until its bottom side lies past the image's last row, in a buffer exactly the image's size: rows
 * the edge crosses outside the image are skipped, not read (ASan catches a read past the buffer). */
static int check_image_border(const family_layout *L) {
    enum { W = 160 };
    uint8_t *img = (uint8_t *)malloc(W * W);
    assert(img != NULL);
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    int cases = 0;
    for (double y0 = 50; y0 <= 80; y0 += 2, cases++) {
        const vec2 sq[4] = {{24, y0}, {124, y0}, {124, y0 + 100}, {24, y0 + 100}};
        const napa_detection d = {.corners = {24, y0, 124, y0, 124, y0 + 100, 24, y0 + 100}, .id = 5};
        double H[9];
        vec2 out[4];
        cell_map(sq, H);
        render_tag(L, 5, H, img, W, W, 0, 0, 1);
        fit_tag_edges(L, &im, &d, 30, 230, 20, 1.0, 0, out);
    }
    free(img);
    return cases;
}

/* Blur too wide for the edge-by-edge fit leaves a tag to the whole-tag fit, which keeps it, unless the tag was read as
 * curved: the whole picture is flat and has no straightness check of its own. */
static int check_curved_whole(const family_layout *L) {
    enum { W = 160 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const vec2 sq[4] = {{30.3, 28.6}, {132.1, 34.2}, {128.4, 131.7}, {27.5, 126.9}};
    const napa_detection d = {.corners = {30.4, 28.5, 132.0, 34.3, 128.5, 131.6, 27.4, 127.0}, .id = 5};
    double H[9];
    vec2 out[4];
    cell_map(sq, H);
    render_tag(L, 5, H, img, W, W, 4.5, 4.5, 1);
    assert(fit_tag_edges(L, &im, &d, 30, 230, 20, side_width(4.5), 0, out));
    assert(!fit_tag_edges(L, &im, &d, 30, 230, 20, side_width(4.5), 1, out));
    return 2;
}

/* Curved tags start from the straight sides, so fit_tag_edges_one still holds the fitted corners within
 * NAPA_EDGE_MOVE_PX of the reported curved corners. */
static int check_curved_near(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const double H[9] = {12.5, 0, 70, 0, 12.5, 70, 0, 0, 1};
    const napa_params params = {16, 2, 20, 22, 25, 0};
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    napa_detector *det = napa_create();
    napa_detection out[4];
    render_tag(L, 5, H, img, W, W, 1.0, 1.0, 1.6);
    assert(napa_detect_options(det, img, W, W, W, &params, out, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES) == 1);
    assert(det->edge_spec_n == 1);
    edge_fit_spec spec = det->edge_specs[0];
    spec.curved = 1;
    spec.from.corners[0] += 1.2;
    napa_detection far = spec.from;
    assert(fit_tag_edges_one(det, &im, &spec, &far));
    assert(memcmp(far.corners, spec.from.corners, sizeof far.corners) == 0);
    spec.from.corners[0] = det->edge_specs[0].from.corners[0] + 0.2;
    napa_detection close = spec.from;
    assert(fit_tag_edges_one(det, &im, &spec, &close));
    assert(memcmp(close.corners, spec.from.corners, sizeof close.corners) != 0);
    napa_destroy(det);
    return 2;
}

/* The lens fit (lens_fits) at three barrel lenses. With the lens the sides' bow costs nothing; without it the
 * straightness gates refuse tags whose sides bow 0.16 px and more, and the whole-tag fit, which assumes straight sides,
 * is not tried. Measured bow, fits with the lens and their worst corner error, fits without it and refusals there by
 * the straightness gates: k1 -0.02: 0.024 px, 5 fits, 0.0065 px, 5, 0 refused (the sixth is refused with the lens
 * and without it, there as unlocated); k1 -0.12: 0.161 px, 6, 0.0057 px, 2, 4; k1 -0.22: 0.309 px, 6, 0.0150 px, 0,
 * 6. */
static int check_lens_bow(const family_layout *L) {
    static const double ks[3] = {-0.02, -0.12, -0.22}, bows[3][2] = {{0.02, 0.03}, {0.15, 0.17}, {0.3, 0.32}};
    static const double worsts[3] = {0.007, 0.006, 0.016};
    static const int want[3][3] = {{5, 5, 0}, {6, 2, 4}, {6, 0, 6}};
    for (int i = 0; i < 3; i++) {
        double bow, worst;
        int counts[3];
        lens_fits(L, ks[i], &bow, &worst, counts);
        assert(bow > bows[i][0] && bow < bows[i][1] && worst < worsts[i]);
        assert(counts[0] == want[i][0] && counts[1] == want[i][1] && counts[2] == want[i][2]);
    }
    return 18;
}

/* The whole fit on batches of 6 rendered tags (fit_error), from a fixed seed: the rendered tags do not depend on the
 * checks above. The given corners are 0.15 px off at random and up to 0.21 px off in all; each bound sits just above
 * the measured worst corner error of the fits kept, written beside it. */
static void check_recovery(const family_layout *L) {
    fit_stats st;
    state = 0x9e3779b97f4a7c15ull;
    /* The edge-line fit: sharp, blurred, clipped (gains 1.3 to 2.3: true white 1.2 to 2.7 times the clip's height
     * over black), and with every corner a further 0.3 px off. */
    static const double kept[6][4] = {{0, 1, 0, 0.0065},    /* sigma, gain, shift, bound: 0.0062 */
                                      {1.2, 1, 0, 0.006},   /* 0.0057 */
                                      {1.0, 1.6, 0, 0.04},  /* 0.0391 */
                                      {1.0, 1.3, 0, 0.007}, /* 0.0066 */
                                      {1.0, 2.3, 0, 0.009}, /* 0.0085 */
                                      {1.0, 1, 0.3, 0.0085}}; /* 0.0082 */
    for (int k = 0; k < 6; k++) {
        st = fit_error(L, kept[k][0], kept[k][1], 0, kept[k][2], 0);
        assert(st.fits == 6 && st.paths[PATH_LINES] == 6 && st.worst < kept[k][3]);
    }
    /* Corners 0.7 px off (0.80 px given) are recovered (0.0102 px): a move of up to NAPA_EDGE_MOVE_PX, 1 px, is
     * trusted. 1.3 px off (1.40 given) every fit is refused for moving too far. */
    st = fit_error(L, 1.0, 1, 0, 0.7, 0);
    assert(st.fits == 6 && st.paths[PATH_LINES] == 6 && st.given > 0.7 && st.worst < 0.011);
    st = fit_error(L, 1.0, 1, 0, 1.3, 0);
    assert(st.fits == 0 && st.gates[GATE_MOVE] == 6);
    /* A payload painted grey leaves no interior edges; one payload row left leaves few, of one polarity across an
     * axis, and those tags are refused as covered (4), or as bowed (1) or misfitting (1) already on the coarse rows.
     * Noise of +-120 grey levels clutters the white margin, which refuses the whole-tag fit too. */
    st = fit_error(L, 0, 1, 1, 0, 0);
    assert(st.fits == 0 && st.gates[GATE_COVERED] == 6);
    st = fit_error(L, 1.0, 1, 2, 0, 0);
    assert(st.fits == 0 && st.gates[GATE_COVERED] + st.gates[GATE_EARLY_BOW] + st.gates[GATE_EARLY_MISFIT] == 6);
    st = fit_error(L, 1.0, 1, 0, 0, 120);
    assert(st.fits == 0 && st.gates[GATE_CLUTTER] == 6);
    /* Under noise of +-26 grey levels every fit is kept (24 of 24, worst 0.0834, 0.0775, 0.1031 and 0.0662 px per
     * batch). */
    for (int batch = 0; batch < 4; batch++) {
        st = fit_error(L, 1.0, 1, 0, 0, 26);
        assert(st.fits == 6 && st.worst < 0.104);
    }
    /* A payload printed 0.01 cell off the border's homography at its centre is fitted, its pull on the interior lines
     * putting the corners up to 0.0764 px off; at 0.05 cell its stations are left unexplained (2) or the corners
     * unsupported by the outer sides' own stations (4). Between the two some are kept: at 0.03 cell 1 of 6 here, 0.155
     * px off. */
    plate_bump = 0.01, st = fit_error(L, 1.0, 1, 0, 0, 0);
    assert(st.fits == 6 && st.worst < 0.077);
    plate_bump = 0.05, st = fit_error(L, 1.0, 1, 0, 0, 0);
    assert(st.fits == 0 && st.gates[GATE_EXPLAINED] + st.gates[GATE_SUPPORTED] == 6);
    plate_bump = 0;
    /* The whole-tag fit. Blur of sd 4.5 px is too wide for the edge-line fit to be tried (0.0124 px); at sd 2.5 the
     * edge-line fit keeps 4 and leaves 2 (one not tried, one refused as unlocated) to the whole-tag fit (0.0155 px). */
    st = fit_error(L, 4.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.gates[GATES] == 6 && st.worst < 0.013);
    st = fit_error(L, 2.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_LINES] == 4 && st.gates[GATE_LOCATED] == 1 && st.gates[GATES] == 1);
    assert(st.worst < 0.016);
    /* Streaks of 7 px (on blur of sd 0.7) blur the edges along one direction: of the edge-line fits 2 are refused as
     * unlocated, and the whole-tag fit recovers them (0.0104 px over all 6). Streaks of 12 px are left to it alone
     * (0.0166 px). */
    streak_px = 7, st = fit_error(L, 0.7, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 2 && st.gates[GATE_LOCATED] == 2 && st.worst < 0.011);
    streak_px = 12, st = fit_error(L, 0.7, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.gates[GATES] == 6 && st.worst < 0.017);
    streak_px = 0;
}

int main(void) {
    napa_detector *det = napa_create();
    assert(det != NULL);
    const family_layout *L = &det->fam;
    const int templates = check_templates(L), area = check_normal_area(), response = check_edge_response();
    const int power = check_blur_power(), tone = check_blur_tone(), light = check_blur_light(L) + check_blur_window(L);
    const int accumulate = check_blur_accumulate(), sharpen = check_sharpen(), jacobian = check_jacobian();
    const int normal = check_normal(), misfit = check_explained() + check_guards(), support = check_support();
    const int agreement = check_disagreement(), located = check_located(), rays = check_lens_rays();
    const int guards = check_weigh() + check_step() + check_prior() + check_occluded_side() + check_mirrors() +
                       check_crossing_direction() + check_width_floor() + check_solve_behind() + check_lens_fold() +
                       check_sample_bounds() + check_covered() + check_blur_start();
    const int eligibility = check_eligibility(), reads = check_reads(L), chords = check_chords(L);
    const int crossed = check_rows(L), settle = check_sharpen_rendered(L);
    const int degenerate = check_degenerate(L) + check_image_border(L) + check_curved_whole(L) + check_curved_near(L);
    const int probes = check_width_probes(L) + check_width_scale(L) + check_lens_straight(L) + check_min_contrast(L) +
                       check_lens_unmapped(L) + check_lens_stretch(L) + check_fresh_table(L);
    const int soft = check_soft_candidates(L), bowed = check_lens_bow(L);
    check_recovery(L);
    napa_destroy(det);
    printf("tag edge fit: %d templates, %d normal area, %d response, %d power, %d tone, %d blur light, "
           "%d accumulate, %d sharpen, %d settle, %d jacobian, %d normal, %d misfit, %d support, %d agreement, "
           "%d located, %d lens ray, %d guard, %d eligibility, %d read, %d row, %d chord, %d probe, %d degenerate, "
           "%d soft, %d bowed cases, recovery and gates passed\n",
           templates, area, response, power, tone, light, accumulate, sharpen, settle, jacobian, normal, misfit,
           support, agreement, located, rays, guards, eligibility, reads, crossed, chords, probes, degenerate, soft,
           bowed);
    return 0;
}
