/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Oracles for the NAPA_OPTION_FIT_TAG_EDGES kernels: the template against the public code tables; four_normal against
 * erfc and exp, and the eight-pixel words against loops; what a pixel near a blurred edge reads, edge_response_make
 * against a box pixel under Gaussian blur integrated by brute force; for the whole-tag fit, blur_power against pow,
 * blur_tone against the exact tone curve and its central differences, the near-linear branch included, blur_pixel_light
 * against the tag's picture summed under its blur and its derivatives against central differences, for round blur and
 * turned and stretched streaks, blur_pixels and blur_small_pixels against one place and one pixel at a time,
 * blur_accumulate against a plain sum, bit for bit, and blur_carry against the rows it moves; for the edge-line fit,
 * tag_edge_sharpen against the joint Gauss-Newton step of the blur and the gain, the Jacobian against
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
#include <stdlib.h>

/* One pass over the first nseg segments: stations into rows, runs into run, and, when blur is not NULL, its equations
 * per tag axis. Returns the stations measured. */
static int tag_edge_measure(const edge_frame *f, const image_view *im, const edge_segment *seg, int nseg,
                            const edge_pass *pass, edge_blur blur[2], edge_run *run, edge_row *rows) {
    edge_grid grid;
    tag_edge_grid(f, &grid);
    return tag_edge_measure_grid(f, &grid, im, seg, nseg, pass, blur, run, rows);
}

static const uint64_t seed = 0x9e3779b97f4a7c15ull; /* checks with bounds on measured errors start from it */
static uint64_t state = 0x9e3779b97f4a7c15ull;
static byte_buffer tile_buffer; /* what every fit turns its tag into */
static double fit_noise;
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

/* four_normal against erfc and exp, over |z| <= 7 at steps of 1e-4: both within 1e-4 (its claim; measured
 * 7.7e-5), and from 5 on exactly 0 or 1, and 0, as far as a float goes and at infinity. Four different places at a
 * time: no lane reads another's. */
static int check_normal(void) {
    double worst[2] = {0, 0};
    int cases = 0;
    for (int i = -70000; i <= 70000; i++, cases++) {
        const double at[4] = {i * 1e-4, -i * 1e-4, 0.5 * i * 1e-4, 1.5};
        const float z[4] = {(float)at[0], (float)at[1], (float)at[2], (float)at[3]};
        float area[4], density[4];
        four_floats d;
        four_store(area, four_normal(four_load(z), &d)), four_store(density, d);
        for (int k = 0; k < 4; k++) {
            worst[0] = fmax(worst[0], fabs(area[k] - cdf(z[k])));
            worst[1] = fmax(worst[1], fabs(density[k] - pdf(z[k])));
            if (fabs(z[k]) >= 5) assert(area[k] == (z[k] > 0) && density[k] == 0);
        }
    }
    assert(worst[0] < 1e-4 && worst[1] < 1e-4);
    for (int e = 0; e < 128; e++, cases++) {
        const float far = ldexpf(5, e); /* infinite from 2^126 on */
        float area[4], density[4];
        four_floats d;
        four_store(area, four_normal(four_of(far, -far, 1.07f * far, -1.07f * far), &d)), four_store(density, d);
        for (int k = 0; k < 4; k++) assert(area[k] == (k % 2 == 0) && density[k] == 0);
    }
    return cases;
}

/* Eight pixels in a word: eight_reach against a comparison per pixel, for every pixel value at every level, eight_sum
 * against a sum, and eight_turn against its definition, with strides that leave gaps. */
static int check_eight(void) {
    int cases = 0;
    for (int level = 0; level < 256; level++)
        for (int first = 0; first < 256; first += 8, cases++) {
            uint8_t p[8];
            uint64_t want = 0;
            for (int k = 0; k < 8; k++) {
                p[k] = (uint8_t)(first + (k * 5 & 7));
                want |= (uint64_t)(p[k] >= level) << (8 * k + 7);
            }
            assert(eight_reach(eight_pixels(p), UINT64_C(0x0101010101010101) * (uint64_t)level) == want);
        }
    for (int trial = 0; trial < 500; trial++, cases++) {
        uint8_t src[8 * 19], dst[8 * 23], p[8];
        int sum = 0;
        for (size_t k = 0; k < sizeof src; k++) src[k] = (uint8_t)uniform(0, 256);
        memset(dst, 7, sizeof dst);
        eight_turn(src, 19, dst, 23);
        for (int k = 0; k < 8; k++)
            for (int j = 0; j < 23; j++) assert(dst[k * 23 + j] == (j < 8 ? src[j * 19 + k] : 7));
        for (int k = 0; k < 8; k++) p[k] = trial ? src[k] : 255, sum += p[k];
        assert(eight_sum(eight_pixels(p)) == sum);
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

/* edge_response_make against brute force over every table entry a row may read, for edges from on a pixel axis to the
 * diagonal (below NAPA_RESPONSE_SKEW the table is made for that skew, which the brute force follows), blur variances
 * 0.0025-9 px^2 and gains 1 (unclipped) to 2.5: the products each entry holds of light, slope, spread, lift and the
 * filter, the slope smoothed by [1 2 1] / 4 over NAPA_RESPONSE_SMOOTH px; info, range, skew and pace; and that a table
 * made for fewer sums holds the same entries in the arrays it fills. The response settles within 0.07% of its plateau
 * at the range, where the range is not capped. The table's errors come from floats differenced over the square's four
 * corners, multiplied by the 1 / (|nx| |ny|) between them, and, in the filter, from smoothing between entries: times
 * the skew over 1 + sd, products are within 3.5e-3 of gain^2 (measured 3.08e-3, in the filter under the sharpest
 * blur), info within 2e-3 relative (1.79e-3). */
static int check_edge_response(void) {
    double worst[2] = {0, 0};
    static const double skews[7] = {0, 0.01, 0.02, 0.05, 0.2, 0.45, 0.7071}; /* the smaller component */
    static const double blurs[6] = {0.0025, 0.02, 0.15, 0.6, 2.5, 9};
    static const double gains[3] = {1, 1.4, 2.5};
    static edge_response r, fewer;
    static brute_at brute[RESPONSE_AT];
    static double filter[RESPONSE_AT];
    int cases = 0;
    state = seed;
    for (int a = 0; a < 7; a++)
        for (int b = 0; b < 6; b++) {
            const double q0 = skews[a], q = fmax(q0, NAPA_RESPONSE_SKEW), p = sqrt(1 - q0 * q0), blur = blurs[b];
            const double sd = sqrt(blur), step = p / NAPA_RESPONSE_STEPS, scale = q / (1 + sd);
            const double most = (RESPONSE_CENTRE - (int)(NAPA_RESPONSE_SMOOTH / step) - 9) * step;
            const double settled = 0.5 * (p + q) + NAPA_RESPONSE_TAILS * sd, range = fmin(settled, most);
            const int n = (int)(range / step) + 1;
            assert(n < RESPONSE_CENTRE);
            for (int i = -1 - n; i <= n; i++) {
                const double d = (i + 0.5) * step;
                brute[RESPONSE_CENTRE + i] = brute_response(d, p, q, sd);
                filter[RESPONSE_CENTRE + i] = 0.25 * (brute_response(d - NAPA_RESPONSE_SMOOTH, p, q, sd).slope +
                                                      2 * brute[RESPONSE_CENTRE + i].slope +
                                                      brute_response(d + NAPA_RESPONSE_SMOOTH, p, q, sd).slope);
            }
            if (range == settled) assert(brute[RESPONSE_CENTRE + n].light < 7e-4);
            for (int g = 0; g < 3; g++) {
                const double gain = gains[g], turn = uniform(0, 4);
                /* Either sign of either component, the larger one along x or y. */
                const double sx = turn < 2 ? 1 : -1, sy = (int)turn & 1 ? 1 : -1, big = p * sx, small = q0 * sy;
                const int upright = uniform(0, 1) < 0.5;
                double info = 0;
                edge_response_make(&r, upright ? big : small, upright ? small : big, blur, gain, 2);
                assert(r.range == n * step && r.skew == fmin(p, q0) && r.pace == fmax(p, q0));
                for (int i = -1 - n; i <= n; i++, cases++) {
                    const int e = RESPONSE_CENTRE + i;
                    const double lit = fmax(brute[e].light, 0), clips = gain > 1 && gain * lit > 1;
                    const double unit = clips ? 0 : gain, light = clips ? 1 : gain * brute[e].light;
                    const double by[4] = {unit * filter[e], unit * brute[e].slope, unit * brute[e].spread,
                                          gain > 1 && !clips ? lit : 0};
                    const double pixel[3] = {1, light, by[1]};
                    const double last[4] = {0, by[2] * by[3], by[2] * by[2], by[3] * by[3]};
                    const float *const got[5] = {r.weight[e], r.place[e], r.tilt[e], r.blur[e], r.gain[e]};
                    info += filter[e] * brute[e].slope;
                    if (gain > 1 && fabs(gain * lit - 1) < 1e-4) continue; /* either side of the clip */
                    for (int k = 0; k < 4; k++) {
                        worst[0] = fmax(worst[0], fabs(got[0][k] - by[k]) * scale / (gain * gain));
                        for (int j = 0; j < 4; j++) {
                            const double want = j < 3 ? by[k] * pixel[j] : last[k];
                            worst[0] = fmax(worst[0], fabs(got[1 + k][j] - want) * scale / (gain * gain));
                        }
                    }
                }
                worst[1] = fmax(worst[1], fabs(r.info / (info * step * gain * gain) - 1));
                for (int sums = 0; sums < 2; sums++) {
                    edge_response_make(&fewer, upright ? big : small, upright ? small : big, blur, gain, sums);
                    const size_t at = (size_t)(RESPONSE_CENTRE - 1 - n), size = (size_t)(2 * n + 2) * sizeof *r.weight;
                    assert(!memcmp(fewer.weight[at], r.weight[at], size));
                    assert(!memcmp(fewer.place[at], r.place[at], size));
                    if (!sums) continue;
                    assert(!memcmp(fewer.blur[at], r.blur[at], size));
                    for (int k = 0; k < 2 * n + 2; k++) assert(!memcmp(fewer.tilt[at + k], r.tilt[at + k], 3 * sizeof(float)));
                }
            }
        }
    assert(worst[0] < 3.5e-3 && worst[1] < 2e-3);
    return cases;
}

/* The response's filter reads only slopes the table has set: made over a table of NaN, every entry it makes is a
 * number, the last round's spare ones too, for edges in 40 directions under 50 blurs. 225 of those tables' rounds end
 * where their smoothing reaches furthest. */
static int check_response_set(void) {
    int cases = 0;
    for (int a = 0; a < 40; a++)
        for (int i = 0; i < 50; i++, cases++) {
            static edge_response_base b;
            const double turn = a * (1.5707963 / 40);
            memset(&b, 0xff, sizeof b);
            edge_response_core(&b, NULL, cos(turn), sin(turn), 0.0025 + 0.1 * i);
            for (int k = 0; k < (b.n & ~3) + 4; k++) assert(isfinite(b.filter[k]));
        }
    return cases;
}

/* ---- The whole-tag fit's kernels (tag_edge_blur.c) ---- */

/* blur_power against pow(base, 1 / 2.2) over [2^-10, 2^11), at random and either side of its powers of two: within 5e-7
 * of the value, relative (measured 3.75e-7). blur_tone only asks for bases within [e^-6, e^6]. */
static int check_blur_power(void) {
    double worst = 0;
    int cases = 0;
    for (int i = 0; i < 200000; i += 4)
        for (int k = 0; k < 4; k++, cases++) {
            float base[4], got[4];
            for (int j = 0; j < 4; j++) {
                const float edge = ldexpf(1, (i / 4 + j) % 21 - 10);
                const int beside = i % 400 == 0 && (i / 4 + j) % 21;
                base[j] = beside ? nextafterf(edge, k & 1 ? 0 : 4096) : (float)exp2(uniform(-10, 11));
            }
            four_store(got, blur_power(four_load(base)));
            for (int j = 0; j < 4; j++) worst = fmax(worst, fabs(got[j] / pow(base[j], NAPA_BLUR_GAMMA) - 1));
        }
    assert(worst < 5e-7);
    assert(exp(-NAPA_BLUR_TONE) > ldexp(1, -10) && exp(NAPA_BLUR_TONE) < ldexp(1, 11));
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
 * -6..6. In floats the full curve loses digits as the range nears 0, and its first-order bend, used under
 * NAPA_BLUR_STRAIGHT, gains error with the range: value, slope (relative to 1 + |range|) and change are measured within
 * 2.05e-5, 3.75e-6 and 6.31e-4 on the curve and 6.05e-6, 5.92e-5 and 4.05e-4 on the bend, both worst where they
 * meet. */
static int check_blur_tone(void) {
    double worst[6] = {0};
    int cases = 0;
    state = seed;
    for (int trial = 0; trial < 8000; trial++, cases++) {
        const int near = trial & 1;
        const double most = 0.999 * NAPA_BLUR_STRAIGHT, least = 1.001 * NAPA_BLUR_STRAIGHT;
        const double size = near ? uniform(0, most) : uniform(least, trial % 3 ? NAPA_BLUR_TONE : 0.1);
        const double r = trial % 50 == 1 ? 0 : trial & 2 ? size : -size;
        const float t[4] = {trial % 40 == 0 ? 0 : (float)uniform(0, 1), trial % 40 == 2 ? 1 : (float)uniform(0, 1),
                            (float)uniform(0, 1), (float)uniform(0, 1)};
        const blur_curve c = blur_curve_make(r);
        four_floats slopes, changes;
        float value[4], slope[4], change[4];
        four_store(value, blur_tone(four_load(t), &c, &slopes, &changes));
        four_store(slope, slopes), four_store(change, changes);
        for (int k = 0; k < 4; k++) {
            const long double h = 1e-5L, lr = r, lt = t[k];
            long double dt = 1, unused;
            const long double want = r == 0 ? lt : exact_tone(lt, lr, &dt);
            const long double dr = (exact_tone(lt, lr + h, &unused) - exact_tone(lt, lr - h, &unused)) / (2 * h);
            worst[3 * near] = fmax(worst[3 * near], (double)fabsl(value[k] - want));
            worst[3 * near + 1] = fmax(worst[3 * near + 1], (double)fabsl(slope[k] - dt) / (1 + fabs(r)));
            worst[3 * near + 2] = fmax(worst[3 * near + 2], (double)fabsl(change[k] - dr));
        }
    }
    assert(worst[0] < 2.3e-5 && worst[1] < 4.2e-6 && worst[2] < 7e-4);
    assert(worst[3] < 7e-6 && worst[4] < 6.5e-5 && worst[5] < 4.5e-4);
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

/* The normal equations of rows [0, nall), the outer lines' left out unless outer. */
static void normal_equations(const edge_lines *ls, const double inset[2], const edge_row *rows, int n, int nall,
                             double sigma, int tukey, int outer, double *w, double A[EDGE_PARAMS][EDGE_PARAMS + 1]) {
    double M[EDGE_LINES][14];
    const unsigned lines = tag_edge_moments(ls, inset, rows, n, nall, sigma, tukey, w, M);
    tag_edge_equations(M, outer ? lines : lines & ~EDGE_OUTER_LINES, A);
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

/* The light blur_pixel_light gives at four frame points of f's tag, the lines from G, and its J: under blur V, its
 * shape from blur_shape_make; or, when held is not NULL, under held's shape, the lines' places moved to G's but their
 * sds and correlations kept. open: every line counts, however far. 0 when blur_shape_make refuses V. */
static int light_at(const edge_frame *f, const double G[9], const double V[3], const blur_shape *held, int open,
                    const blur_four *p, float light[4], float J[11][4], blur_shape *shape) {
    static blur_picture picture; /* what the shape given back points to */
    edge_frame g = *f;
    edge_lines ls;
    blur_shape b;
    four_floats lanes[11];
    memcpy(g.G, G, sizeof g.G);
    tag_edge_lines(G, &ls);
    blur_picture_make(f, &picture);
    if (held != NULL) {
        b = *held;
        for (int l = 0; l < EDGE_LINES; l++)
            for (int k = 0; k < 3; k++) b.z[l][k] = (float)(ls.n[l][k] * f->s * b.per_sd[l]);
    } else if (!blur_shape_make(V, &g, &ls, &picture, BLUR_NODES, &b))
        return 0;
    if (open) b.reach[0] = b.reach[1] = 1e6f;
    four_store(light, blur_pixel_light(&g, &b, p, lanes));
    for (int k = 0; k < 11; k++) four_store(J[k], lanes[k]);
    if (shape != NULL) *shape = b;
    return 1;
}

/* The light at frame point (x, y): the tag's picture summed under a Gaussian of variance r, px^2, drawn out into a
 * uniform streak of variance st along (ex, ey), on a grid 0.04 of the Gaussian's sds fine, out to 4.5 of them. */
static double summed_light(const edge_frame *f, double r, double st, double ex, double ey, double x, double y) {
    const double sd = sqrt(r), half = 0.5 * sqrt(12 * st) / sd, step = 0.04;
    const int across = (int)(4.5 / step), along = (int)((4.5 + half) / step);
    double sum = 0, total = 0;
    for (int i = -along; i <= along; i++) {
        const double t = i * step, w = half > 1e-6 ? (cdf(t + half) - cdf(t - half)) / (2 * half) : pdf(t);
        for (int j = -across; j <= across; j++) {
            const double c = j * step, u = t * sd * f->inv_s, v = c * sd * f->inv_s, weight = w * exp(-0.5 * c * c);
            const double px = x + u * ex - v * ey, py = y + u * ey + v * ex;
            const double k = f->G[6] * px + f->G[7] * py + f->G[8];
            const double cu = floor(4 + 4 * (f->G[0] * px + f->G[1] * py + f->G[2]) / k);
            const double cv = floor(4 + 4 * (f->G[3] * px + f->G[4] * py + f->G[5]) / k);
            const int out = !(k > 0) || cu < 0 || cu > 7 || cv < 0 || cv > 7;
            total += weight, sum += weight * (out ? 1 : f->colour[(int)cv + 1][(int)cu + 1]);
        }
    }
    return sum / total;
}

/* blur_pixel_light at fours of points a pixel or two apart in and around random tags, some seen steeply: round blur,
 * blur stretched too little for a streak, and streaks of 1 to 9 nodes in every direction. The light against the picture
 * summed under the same Gaussian and uniform streak, within 0.0042 (measured 0.0037: lines past NAPA_BLUR_REACH sds
 * left out, the corners' series, the nodes and the sum's own grid); leaving those lines out changes it by up to 0.0061.
 * J, with every line counted (the light jumps where one is left out), against central differences over 0.02 of its
 * natural scales, s / sd in G and 1 / sd^2 in the covariance, sd the narrowest line's: J[0, 8) with every line's sd and
 * every grid corner's correlation held, as the fit recomputes them each round. Relative to those scales:
 * - Without a streak J[0, 8) is within 0.0036 (measured 0.0033) and J[8, 11) within 0.0015 (0.0014). What is left is
 *   the corners' series, cut after 2 to 5 terms in the correlation of a corner's two lines: cut, J's slopes are not
 *   quite the light's, by about its first term left out.
 * - With one they are within 0.018 (0.0166) and 0.039 (0.0369). The streak's nodes stand for what it bends the light by
 *   to fourth order, and J leaves out how that bend at a grid corner goes with the lines' places, and how it turns with
 *   the streak: both small next to the slopes themselves, and a Gauss-Newton step needs no better.
 * Where two lines' distances correlate past 0.9, as a long streak's over a tag seen steeply (16 of the 1200), five terms
 * are too few, and the light is up to 0.057 off. Differences that cross into another number of nodes or terms, or
 * between a streak and none, where the light jumps within those limits, say nothing of the slopes and are left out. */
static int check_blur_light(const family_layout *L) {
    static const double steep[8] = {100, 164, 140, 120, 140, 280, 100, 236};
    double worst[2][2] = {{0}}; /* of the light, by whether two lines' distances correlate past 0.9 */
    double slopes[2][2] = {{0}}; /* of J[0, 8) and J[8, 11), by whether there is a streak */
    int cases = 0, alike = 0, kinds[3] = {0, 0, 0}, streak_nodes[BLUR_NODES + 1] = {0};
    state = seed;
    for (int trial = 0; trial < 1200; trial++) {
        edge_frame f;
        const int kind = trial % 3;
        random_frame(&f, trial % 6 == 0 ? 0 : 0.3);
        if (trial % 10 == 9) {
            vec2 norm[4];
            assert(tag_edge_frame(steep, &f, norm));
            f.lens = NULL;
        }
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const double r0 = uniform(0.1, 2), turn = uniform(-3.2, 3.2), ex = cos(turn), ey = sin(turn);
        const double own = r0 + NAPA_BLUR_PIXEL, length = uniform(1.6, 9 * NAPA_BLUR_NODE_SD); /* in sds */
        const double st = own * (kind == 0 ? 0 : kind == 1 ? uniform(0, NAPA_BLUR_STREAK) : length * length / 12);
        const double V[3] = {r0 + st * ex * ex, st * ex * ey, r0 + st * ey * ey};
        /* Points near the tag's corners half the time, where both axes' lines are in reach. */
        const int near = trial & 8, at = (int)uniform(0, 4);
        const double x = near ? (at & 1 ? 1 : -1) * uniform(0.6, 1.2) : uniform(-1.4, 1.4);
        const double y = near ? (at & 2 ? 1 : -1) * uniform(0.6, 1.2) : uniform(-1.4, 1.4);
        const double way = uniform(-3.2, 3.2), apart = uniform(1, 2) * f.inv_s;
        blur_four p = {.counts = {1, 1, 1, 1}};
        for (int k = 0; k < 4; k++)
            p.x[k] = (float)(x + k * apart * cos(way)), p.y[k] = (float)(y + k * apart * sin(way));
        float light[4], open[4], J[11][4], J_open[11][4], value[2][4], unused[11][4];
        blur_shape held;
        if (!light_at(&f, f.G, V, NULL, 0, &p, light, J, &held)) continue;
        assert(light_at(&f, f.G, V, NULL, 1, &p, open, J_open, NULL) && held.bends == (kind == 2));
        if (kind == 2) streak_nodes[held.nodes]++;
        kinds[kind]++;
        double wide = 0;
        for (int l = 0; l < EDGE_LINES; l++) wide = fmax(wide, held.per_sd[l]);
        int tied = 0;
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < 9; j++)
                tied |= (held.picture->turns[i] >> j & 1) &&
                        fabsf(held.corner[i][j].series[0]) > 0.9f * fabsf(held.corner[i][j].turn);
        double *to = worst[tied];
        alike += tied;
        for (int k = 0; k < 4; k++) {
            to[1] = fmax(to[1], fabs(light[k] - open[k]));
            if (trial < 300 || tied)
                to[0] = fmax(to[0], fabs(light[k] - summed_light(&f, own, st, ex, ey, p.x[k], p.y[k])));
        }
        const double gscale = f.s * wide, vscale = wide * wide;
        for (int q = 0; q < 11; q++, cases++) {
            const double scale = q < 8 ? gscale : vscale, h = 0.02 / scale;
            for (int side = 0; side < 2; side++) {
                double G[9], U[3];
                memcpy(G, f.G, sizeof G), memcpy(U, V, sizeof U);
                if (q < 8) G[q] += side ? h : -h;
                else U[q - 8] += side ? h : -h;
                blur_shape made;
                made.nodes = held.nodes;
                if (!light_at(&f, G, U, q < 8 ? &held : NULL, 1, &p, value[side], unused, &made) ||
                    made.nodes != held.nodes || made.bends != held.bends || made.terms != held.terms)
                    goto next;
            }
            for (int k = 0; k < 4; k++) {
                const double numeric = ((double)value[1][k] - value[0][k]) / (2 * h);
                double *const by = &slopes[kind == 2][q >= 8];
                *by = fmax(*by, fabs(J_open[q][k] - numeric) / scale);
            }
        next:;
        }
    }
    int spread = 0;
    for (int k = 1; k <= BLUR_NODES; k++) spread += streak_nodes[k] > 0;
    assert(kinds[0] > 300 && kinds[1] > 300 && kinds[2] > 300 && spread == BLUR_NODES && alike > 0 && alike < 30);
    assert(worst[0][0] < 0.0042 && worst[0][1] < 0.0065 && worst[1][0] < 0.06 && worst[1][1] < 0.06);
    assert(slopes[0][0] < 0.0036 && slopes[0][1] < 0.0015 && slopes[1][0] < 0.018 && slopes[1][1] < 0.039);
    return cases;
}

/* blur_accumulate against a plain sum, lane by lane and row after row, of J J^T's upper triangle, for every number of
 * rows a batch may hold: bit-identical. Then blur_carry, once the unknowns have moved: the rows' residuals less J times
 * the move, and the sums' last column and the squares those give, within rounding. */
static int check_blur_accumulate(void) {
    int cases = 0;
    for (int trial = 0; trial < 500; trial++, cases++) {
        float want[BLUR_SUMS][4], J[BLUR_BATCH][BLUR_PARAMS + 1][4], got[4];
        four_floats N[BLUR_SUMS], rows[BLUR_BATCH][BLUR_PARAMS + 1];
        for (int at = 0; at < BLUR_SUMS; at++) {
            for (int k = 0; k < 4; k++) want[at][k] = (float)uniform(-1e3, 1e3);
            N[at] = four_load(want[at]);
        }
        const int count = trial % (BLUR_BATCH + 1);
        for (int i = 0; i < BLUR_BATCH; i++)
            for (int q = 0; q <= BLUR_PARAMS; q++) {
                for (int k = 0; k < 4; k++) J[i][q][k] = (float)uniform(-30, 30);
                rows[i][q] = four_load(J[i][q]);
            }
        blur_accumulate(N, rows, count);
        for (int p = 0, at = 0; p < BLUR_PARAMS; p++)
            for (int q = p; q <= BLUR_PARAMS; q++, at++) {
                for (int i = 0; i < count; i++)
                    for (int k = 0; k < 4; k++) {
                        const float product = J[i][p][k] * J[i][q][k];
                        want[at][k] += product;
                    }
                four_store(got, N[at]);
                assert(!memcmp(got, want[at], sizeof got));
            }
        double by[BLUR_PARAMS], pull[BLUR_PARAMS][4] = {{0}}, squares[4] = {0};
        for (int p = 0; p < BLUR_PARAMS; p++) by[p] = uniform(-0.1, 0.1);
        float sum[4];
        four_store(sum, blur_carry(N, rows, count, by));
        for (int i = 0; i < count; i++)
            for (int k = 0; k < 4; k++) {
                double left = J[i][BLUR_PARAMS][k];
                for (int p = 0; p < BLUR_PARAMS; p++) left -= J[i][p][k] * by[p];
                for (int p = 0; p < BLUR_PARAMS; p++) pull[p][k] += J[i][p][k] * left;
                squares[k] += left * left;
            }
        for (int p = 0, at = 0; p < BLUR_PARAMS; p++)
            for (int q = p; q <= BLUR_PARAMS; q++, at++) {
                four_store(got, N[at]);
                for (int k = 0; k < 4; k++)
                    assert(q < BLUR_PARAMS ? got[k] == want[at][k] : fabs(got[k] - pull[p][k]) < 0.01);
            }
        for (int k = 0; k < 4; k++) assert(fabs(sum[k] - squares[k]) < 0.01);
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
                          150, 1, NULL};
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
static int check_equations(void) {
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
        normal_equations(&ls, inset, rows, n, 60, sigma, tukey, outer, w, A);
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

enum { SIDE = NAPA_EDGE_OUTER_CAP }; /* most stations of one side */

/* A line of SIDE stations (an outer side when outer, else an interior line of alternating 2-station segments of each
 * polarity) with residuals scattered at most `spread` about 0, weighted residuals in z. */
static int misfit_line(const edge_frame *f, edge_row *rows, double *z, int line, double spread) {
    const int outer = line % 9 == 0 || line % 9 == 8;
    for (int j = 0; j < SIDE; j++) {
        rows[j] = random_row(f, line, outer ? (line % 9 ? -1 : 1) : (j / 2) & 1 ? 1 : -1);
        rows[j].along = -0.99 + 1.98 * (j + 0.5) / SIDE;
        z[j] = uniform(-spread, spread) * rows[j].root;
    }
    return SIDE;
}

/* Each piece's median against its bound, NAPA_EDGE_OUTER_MISFIT_PX (outer) or NAPA_EDGE_INNER_MISFIT_PX (interior)
 * + 3 * 1.2533 sigma / sqrt(count): an outer quarter (4 stations) or an interior polarity (8) moved just past it is
 * unexplained, just short of it explained; moving under half of a piece's stations (outliers the robust weights drop)
 * or a piece of fewer than EDGE_MIN_PIECE stations is not judged a misfit. */
static int check_explained(void) {
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        edge_frame f;
        edge_row rows[2 * SIDE + EDGE_MIN_PIECE];
        double z[2 * SIDE + EDGE_MIN_PIECE];
        random_frame(&f, 0.3);
        const int outer = trial & 1, line = outer ? (trial & 2 ? 8 : 9) : 1 + (int)uniform(0, 7) + 9 * (trial >> 1 & 1);
        const double sigma = uniform(0.03, 0.3), spread = 0.002;
        int n = misfit_line(&f, rows, z, line, spread);
        n += misfit_line(&f, rows + n, z + n, outer ? 4 : 0, spread);
        assert(tag_edge_explained(rows, n, z, sigma, 1));
        const int piece = (int)uniform(0, outer ? 4 : 2), count = outer ? SIDE / 4 : SIDE / 2;
        const double bound = (outer ? NAPA_EDGE_OUTER_MISFIT_PX : NAPA_EDGE_INNER_MISFIT_PX) +
                             NAPA_EDGE_MISFIT_SE * 1.2533 * sigma / sqrt(count);
        for (int k = 0; k < 4; k++) {
            const double shift = (k & 1 ? 1 : -1) * bound * (k < 2 ? 1.01 + 2 * spread : 0.99 - 2 * spread);
            double moved[2 * SIDE + EDGE_MIN_PIECE];
            memcpy(moved, z, sizeof moved);
            int hit = 0;
            for (int j = 0; j < SIDE; j++)
                if (outer ? j / (SIDE / 4) == piece : (rows[j].sigma > 0) == piece)
                    moved[j] += shift * rows[j].root, hit++;
            assert(hit == count);
            assert(tag_edge_explained(rows, n, moved, sigma, 1) == (k >= 2));
            assert(tag_edge_explained(rows, n, moved, sigma, 1.1) && !tag_edge_explained(rows, n, moved, sigma, 0.9));
            /* Half of the piece, as a dirty cell may move. */
            memcpy(moved, z, sizeof moved);
            for (int j = 0, m = 0; j < SIDE && m < count / 2; j++)
                if (outer ? j / (SIDE / 4) == piece : (rows[j].sigma > 0) == piece)
                    moved[j] += 10 * shift * rows[j].root, m++;
            assert(tag_edge_explained(rows, n, moved, sigma, 1));
            cases += 2;
        }
        /* One station of its own polarity on another line: too few to judge, however far off; a second makes a
         * piece. */
        for (int j = 0; j < EDGE_MIN_PIECE; j++) {
            rows[n + j] = random_row(&f, 13, 1), rows[n + j].along = uniform(-0.9, 0.9);
            z[n + j] = 5 * rows[n + j].root;
            assert(tag_edge_explained(rows, n + j + 1, z, sigma, 1) == (j + 1 < EDGE_MIN_PIECE));
        }
        cases += 2;
    }
    return cases;
}

/* Points no fit should meet: an outer station measured past its side's ends, or at NaN, still falls in an end
 * quarter (the sanitizers watch the index), and a point on or behind the tag's horizon is not placed. */
static int check_guards(void) {
    static const double along[3] = {-2, 2, NAN}, horizon[2] = {0, -1};
    static const edge_segment side = {0, 0, 8, 1};
    const uint64_t saved = state;
    int cases = 0;
    for (int trial = 0; trial < 20; trial++) {
        edge_frame f, g;
        edge_row rows[SIDE], row;
        double z[SIDE];
        random_frame(&f, 0.1);
        const int n = misfit_line(&f, rows, z, trial & 1 ? 8 : 9, 0.002);
        for (int k = 0; k < 3; k++) rows[k].along = along[k];
        assert(tag_edge_explained(rows, n, z, 0.1, 1));
        g = f;
        for (int k = 0; k < 2; k++) {
            g.G[6] = g.G[7] = 0, g.G[8] = horizon[k];
            assert(tag_edge_place(&f, f.c0x, f.c0y, &side, 1, NULL, &row));
            assert(!tag_edge_place(&g, f.c0x, f.c0y, &side, 1, NULL, &row));
        }
        cases += 3;
    }
    state = saved;
    return cases;
}

/* The whole-tag fit's starting covariance: probes kept when both directions are over 0.3 px^2 and within 4 times the
 * widest edge's variance, with the cross term clamped to 0.95 of their geometric mean; otherwise (failed probes, a
 * thin or a far too wide probe, NaN) the ordinary sides' round blur. */
/* blur_spread: V plus the largest of the whole, half, quarter or eighth step that leaves every direction's variance over
 * the floor; where none does, plus the whole step, its eigenvectors kept and its eigenvalues raised to the floor. */
static int check_blur_spread(void) {
    const double floor_at = NAPA_BLUR_LEAST - NAPA_BLUR_PIXEL;
    const uint64_t saved = state;
    int raised = 0, parts[4] = {0};
    for (int trial = 0; trial < 4000; trial++) {
        const double big = trial & 1 ? 0.2 : 4, a = floor_at + uniform(0, big), c = floor_at + uniform(0, big);
        const double most = sqrt((a - floor_at) * (c - floor_at));
        const double V[3] = {a, uniform(-0.999, 0.999) * most, c};
        const double step[3] = {uniform(-1.5, 0.5) * big, uniform(-1, 1) * big, uniform(-1.5, 0.5) * big};
        double out[3] = {V[0], V[1], V[2]}, want[3];
        int k = 0;
        for (; k < 4; k++) {
            for (int j = 0; j < 3; j++) want[j] = V[j] + ldexp(step[j], -k);
            const double mean = 0.5 * (want[0] + want[2]), apart = hypot(0.5 * (want[0] - want[2]), want[1]);
            if (mean - apart > floor_at) break;
        }
        blur_spread(out, step);
        if (k < 4) {
            parts[k]++;
            assert(out[0] == want[0] && out[1] == want[1] && out[2] == want[2]);
            continue;
        }
        raised++;
        /* Along the full step's eigenvectors (c, s) and (-s, c), out is diagonal, each entry its eigenvalue or the
         * floor. */
        const double full[3] = {V[0] + step[0], V[1] + step[1], V[2] + step[2]};
        const double turn = 0.5 * atan2(2 * full[1], full[0] - full[2]), co = cos(turn), si = sin(turn);
        const double axes[2][2] = {{co, si}, {-si, co}};
        for (int j = 0; j < 2; j++) {
            const double *e = axes[j], *o = axes[!j];
            const double was = e[0] * e[0] * full[0] + 2 * e[0] * e[1] * full[1] + e[1] * e[1] * full[2];
            const double is = e[0] * e[0] * out[0] + 2 * e[0] * e[1] * out[1] + e[1] * e[1] * out[2];
            const double cross = e[0] * o[0] * out[0] + (e[0] * o[1] + e[1] * o[0]) * out[1] + e[1] * o[1] * out[2];
            assert(fabs(is - fmax(was, floor_at)) < 1e-12 && fabs(cross) < 1e-12);
        }
        assert(out[0] + out[2] + 2 * NAPA_BLUR_PIXEL >= 2 * NAPA_BLUR_LEAST - 1e-12);
    }
    state = saved;
    assert(raised > 1000 && parts[0] > 300 && parts[1] > 300 && parts[2] > 300 && parts[3] > 300);
    return 4000;
}

/* four_lowest and four_highest pair their lanes alike everywhere, signed zeros and NaN included. */
static int check_pairs(void) {
    static const float some[] = {0.0f, -0.0f, 1, -2, 3, NAN};
    enum { N = sizeof some / sizeof *some };
    for (int trial = 0; trial < N * N * N * N; trial++) {
        const float v[4] = {some[trial % N], some[trial / N % N], some[trial / N / N % N], some[trial / N / N / N]};
        const float b = v[0] < v[2] ? v[0] : v[2], c = v[1] < v[3] ? v[1] : v[3], low = b < c ? b : c;
        const float d = v[0] > v[2] ? v[0] : v[2], e = v[1] > v[3] ? v[1] : v[3], high = d > e ? d : e;
        const float is[2] = {four_lowest(four_load(v)), four_highest(four_load(v))}, want[2] = {low, high};
        for (int k = 0; k < 2; k++)
            assert(want[k] != want[k] ? is[k] != is[k] : !memcmp(&is[k], &want[k], sizeof *is));
    }
    return N * N * N * N;
}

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

/* The support test against its bound: SIDE stations along each outer side and an interior line, residuals within 2e-4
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
        edge_row rows[5 * SIDE];
        double z[5 * SIDE], moved[5 * SIDE], s[5 * SIDE], m[3] = {0};
        vec2 corner[4];
        random_frame(&f, 0.3);
        assert(tag_edge_corners(f.G, f.H, corner));
        const int pick = (int)uniform(0, 5), outer = pick != 1, end = trial & 1;
        const double sigma = 1e3;
        for (int g = 0, i = 0; g < 5; g++)
            for (int j = 0; j < SIDE; j++, i++) {
                const double a = 0.3 + 7.4 * (j + uniform(0.2, 0.8)) / SIDE;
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
        const double se = NAPA_EDGE_SUPPORT_FLOOR * sqrt(m[2] / (m[0] * m[2] - m[1] * m[1]));
        for (int k = 0; k < 2; k++) {
            const double e = (k ? 0.98 : 1.02) * (NAPA_EDGE_SUPPORT_PX + 4 * se) * (trial & 2 ? 1 : -1);
            memcpy(moved, z, sizeof z);
            for (int i = SIDE * pick; i < SIDE * pick + SIDE; i++)
                moved[i] += e * (end ? s[i] : 1 - s[i]) * rows[i].root;
            assert(tag_edge_supported(rows, 5 * SIDE, moved, sigma, corner) == (k || !outer));
            cases++;
        }
        /* Three eighths of the side 1 px off, the side's stations at unit weight: outliers at scale 0.05, which leave
         * it supported, a misfit at 1e3 (outer sides only), by 1.5 times the limit at even spacing (a quarter of it only
         * reaches the limit). The side cut to EDGE_MIN_PIECE stations 4 apart, all 0.5 px off, is unsupported; to one
         * fewer, not judged. */
        {
            edge_row even[5 * SIDE];
            memcpy(even, rows, sizeof even);
            for (int i = 0; i < 5 * SIDE; i++) {
                moved[i] = z[i];
                if (i / SIDE != pick) continue;
                moved[i] = (i % SIDE < 3 * SIDE / 8 ? 1 : 0) + z[i] / rows[i].root, even[i].root = 1;
            }
            assert(tag_edge_supported(even, 5 * SIDE, moved, 0.05, corner));
            assert(tag_edge_supported(even, 5 * SIDE, moved, sigma, corner) == !outer);
        }
        for (int cut = EDGE_MIN_PIECE; cut >= EDGE_MIN_PIECE - 1; cut--) {
            edge_row kept[5 * SIDE];
            int nk = 0;
            for (int i = 0; i < 5 * SIDE; i++)
                if (i / SIDE != pick || (i % 4 == 0 && i % SIDE / 4 < cut))
                    kept[nk] = rows[i], moved[nk++] = z[i] + (i / SIDE == pick ? 0.5 * rows[i].root : 0);
            assert(tag_edge_supported(kept, nk, moved, sigma, corner) == (cut < EDGE_MIN_PIECE || !outer));
        }
        /* 10 of the side's stations 20 px off at scale 1, past the Tukey bound: dropped, they neither count nor widen
         * the side's own scale, so a run 2% past the bound on the other 6 is unsupported. */
        double km[3] = {0};
        for (int i = SIDE * pick; i < SIDE * pick + SIDE; i++)
            if (i % 8 < 3) {
                const double t = end ? s[i] : 1 - s[i], w = rows[i].root * rows[i].root;
                km[0] += w * t * t, km[1] += w * t * (1 - t), km[2] += w * (1 - t) * (1 - t);
            }
        const double run = 1.02 * (NAPA_EDGE_SUPPORT_PX +
                                   4 * NAPA_EDGE_SUPPORT_FLOOR * sqrt(km[2] / (km[0] * km[2] - km[1] * km[1])));
        memcpy(moved, z, sizeof z);
        for (int i = SIDE * pick; i < SIDE * pick + SIDE; i++)
            moved[i] = i % 8 < 3 ? z[i] + run * (end ? s[i] : 1 - s[i]) * rows[i].root : 20 * rows[i].root;
        assert(tag_edge_supported(rows, 5 * SIDE, moved, 1, corner) == !outer);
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
        normal_equations(&ls, inset, rows, n, n, 1e3, 0, 0, w, Ai);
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
 * robust scale, within 4.5e-10 of it relative (measured 3.85e-10). Without perspective, stations of one polarity
 * across an axis leave its shift free: they do not locate the corners (no Cholesky factor, HUGE_VAL, or a factor so
 * near singular that the error comes to 1.45e5 px and more), though the step they allow agrees with the fit. */
static int check_located(void) {
    double worst_error = 0;
    const uint64_t saved = state;
    const napa_lens lens = {NAPA_LENS_BROWN_CONRADY, 420, 410, 200, 200, 0, {-0.3, 0.1}, 0, 0, NULL, NULL};
    int cases = 0, bent = 0;
    state = seed;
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
            tag_edge_through(&f, &lf, NULL);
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
        normal_equations(&ls, inset, rows, n, n, 1e3, 0, 0, w, A);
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
    assert(bent > 40 && worst_error < 4.5e-10);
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
            tag_edge_through(&f, &lf, NULL);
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
    /* Exercise tag_edge_median across odd/even lengths, ties, all-equal, sorted, reversed, and random inputs. */
    const uint64_t saved = state;
    for (int trial = 0; trial < 80; trial++) {
        const int n = trial < 10 ? trial + 1 : 1 + (int)uniform(0, EDGE_MAX_STATIONS);
        double a[EDGE_MAX_STATIONS], ref[EDGE_MAX_STATIONS];
        for (int i = 0; i < n; i++) {
            double v = trial % 5 == 0 ? 3.5
                     : trial % 5 == 1 ? (double)(i % 3)
                     : trial % 5 == 2 ? (double)i
                     : trial % 5 == 3 ? (double)(n - i)
                                      : uniform(-10, 10);
            a[i] = ref[i] = v;
        }
        for (int i = 1; i < n; i++) {
            const double x = ref[i];
            int j = i;
            while (j > 0 && ref[j - 1] > x) ref[j] = ref[j - 1], j--;
            ref[j] = x;
        }
        const double expected = (n & 1) ? ref[n / 2] : 0.5 * (ref[n / 2 - 1] + ref[n / 2]);
        const double got_med = tag_edge_median(a, n);
        assert(memcmp(&got_med, &expected, sizeof got_med) == 0);
    }
    state = saved;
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
 * 0.0190-0.1059 at NAPA_EDGE_PRIOR_ROOT 0.25, and none without the prior rows' weight. */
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
    assert(cases >= 10 && range[0] > 0.018 && range[1] < 0.11);
    state = saved;
    return cases;
}

/* Stations on an occluder's edge drop out: with 5 of the 16 on one outer side 0.4 px off its line and every other one
 * exact, the last pass's Tukey step leaves the corners within 0.001 px of the truth; the earlier passes' Huber steps
 * alone leave them 0.0146-0.0295 px off (measured). */
static int check_occluded_side(void) {
    const uint64_t saved = state;
    double huber[2];
    state = seed;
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
    assert(huber[0] > 0.014 && huber[1] < 0.031);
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
    const uint32_t fall[6] = {200, 200, 150, 60, 40, 40}, rise[6] = {40, 40, 60, 150, 200, 200};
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

/* The frame the whole-tag fit reads through a lens: corners in (pixels) laid over the lens' plane. 0 when the lens or the
 * corners do not allow it. */
static int laid_frame(const napa_lens *L, const vec2 in[4], lens_frame *lf, double warp[9], edge_frame *f) {
    const double q[8] = {in[0].x, in[0].y, in[1].x, in[1].y, in[2].x, in[2].y, in[3].x, in[3].y};
    double Hp[9], Hq[9];
    vec2 plane[4], norm[4];
    if (!tag_edge_frame(q, f, norm) || !lens_frame_build(L, in, lf, plane)) return 0;
    square_to_quad(plane, Hp), square_to_quad(in, Hq);
    blur_warp(Hq, Hp, warp);
    tag_edge_through(f, lf, warp);
    return 1;
}

/* tag_edge_pixel's cubic, one coordinate and one sum at a time. */
static void cubic_pixel(const edge_frame *f, double x, double y, vec2 *p, double J[4]) {
    double at[2];
    for (int d = 0; d < 2; d++) {
        double q[10];
        for (int k = 0; k < 10; k++) q[k] = f->cubic[k][d];
        const double by = q[5] + x * q[6], yy = q[7] + x * q[8];
        at[d] = q[0] + x * (q[1] + x * (q[2] + x * q[3])) + y * (q[4] + x * by + y * (yy + y * q[9]));
        J[2 * d] = q[1] + x * (2 * q[2] + 3 * x * q[3]) + y * (by + x * q[6] + y * q[8]);
        J[2 * d + 1] = q[4] + x * by + y * (2 * yy + 3 * y * q[9]);
    }
    *p = (vec2){at[0], at[1]};
}

/* tag_edge_count through a lens for five trials that take turns on one chord, against tag_edge_place on a chord of each
 * trial's own: the counts agree as far as they are asked for, wherever the other trials looked in between. */
static int count_stations(const edge_frame *f) {
    edge_grid grid;
    tag_edge_grid(f, &grid);
    int past = 0;
    for (int line = 0; line < EDGE_LINES; line += line % 9 ? 1 : 8) {
        const edge_segment s = {line, 0, 8, line % 9 ? -1 : 1};
        edge_chord c, own[5];
        edge_anchor near[5];
        int got[5] = {0}, want[5] = {0};
        if (!tag_edge_chord(f, &grid, &s, 0.5, &c)) continue;
        for (int t = 0; t < 5; t++) own[t] = c, near[t] = c.near;
        for (int k = 0; k < 40; k++) {
            const int t = (int)uniform(0, 5);
            const double a = uniform(-0.2, 1.2) * c.length, y = uniform(-3, 3);
            const edge_chord *d = &own[t];
            edge_row row;
            past += want[t] >= EDGE_MIN_PIECE;
            want[t] += tag_edge_place(f, d->p.x + a * d->t.x + y * d->n.x, d->p.y + a * d->t.y + y * d->n.y, &s, 0,
                                      &own[t], &row);
            tag_edge_count(f, a, y, &s, &c, &near[t], &got[t]);
            assert(got[t] == (want[t] < EDGE_MIN_PIECE ? want[t] : EDGE_MIN_PIECE));
        }
    }
    return past;
}

/* The cubic that stands for the lens over a tag, over random tags of 16-140 px under barrel, pincushion and fisheye
 * lenses: where it is taken (174 of 400), pixels lie within 0.0025 px of the lens' own (measured 0.0021) and slopes
 * within 0.0002 px per px (0.0001); where it is not, they are the lens' own. Either way tag_edge_unproject takes a
 * pixel back to within 0.0025 px (0.0021) from an anchor at the tag's middle, and a chord's own cubic (tag_edge_curve)
 * a point on or beside an edge to within 0.0035 px (0.0027) at a scale across it within 4% (3.3%). Both coordinates at
 * once give what one at a time does, bit for bit. */
static int check_lens_cubic(void) {
    static const struct { int model; double k1; } lenses[4] = {
        {NAPA_LENS_BROWN_CONRADY, -0.3}, {NAPA_LENS_BROWN_CONRADY, 0.2}, {NAPA_LENS_BROWN_CONRADY, -0.04},
        {NAPA_LENS_FISHEYE, -0.05}};
    int taken = 0, cases = 0, past = 0, on_chord = 0;
    double off = 0, slope = 0, back = 0, chord = 0, across = 0;
    const uint64_t before = state;
    state = seed;
    for (int trial = 0; trial < 400; trial++) {
        const napa_lens L = {lenses[trial % 4].model, 500, 490, 320, 240, 0, {lenses[trial % 4].k1}, 0, 0, NULL, NULL};
        const double cx = uniform(180, 460), cy = uniform(130, 350), half = uniform(8, 70), turn = uniform(-3.2, 3.2);
        static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
        vec2 in[4], plane[4], norm[4];
        double q[8];
        for (int k = 0; k < 4; k++) {
            const double x = half * (ux[k] + uniform(-0.2, 0.2)), y = half * (uy[k] + uniform(-0.2, 0.2));
            in[k] = (vec2){cx + cos(turn) * x - sin(turn) * y, cy + sin(turn) * x + cos(turn) * y};
        }
        lens_frame lf;
        edge_frame f;
        edge_anchor middle, near, at;
        if (!lens_frame_build(&L, in, &lf, plane)) continue; /* past what the lens can map */
        for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
        assert(tag_edge_frame(q, &f, norm));
        tag_edge_through(&f, &lf, NULL);
        assert(tag_edge_anchor(&f, f.H[2], f.H[5], &middle));
        taken += f.reach > 0, cases++;
        for (int k = 0; k < 30; k++) {
            double x, y, X, Y, J[4], K[4];
            vec2 p, want;
            tag_edge_point(f.H, uniform(-0.3, 8.3), uniform(-0.3, 8.3), &x, &y);
            assert(tag_edge_pixel(&f, x, y, &p, J) && tag_edge_project(&f, x, y, &want, K));
            const double by = vec_length(p.x - want.x, p.y - want.y);
            if (f.reach > 0 && fabs(x) <= f.reach && fabs(y) <= f.reach) {
                double one[4];
                vec2 q1, alone;
                cubic_pixel(&f, x, y, &q1, one);
                assert(!memcmp(&q1, &p, sizeof p) && !memcmp(one, J, sizeof J));
                assert(tag_edge_pixel(&f, x, y, &alone, NULL) && !memcmp(&alone, &p, sizeof p));
            }
            if (f.reach > 0) off = fmax(off, by);
            else assert(by == 0 && !memcmp(J, K, sizeof J));
            for (int c = 0; c < 4; c++) slope = fmax(slope, fabs(J[c] - K[c]) * f.inv_s);
            near = middle;
            assert(tag_edge_unproject(&f, want, &near, &at, &X, &Y) && tag_edge_project(&f, X, Y, &p, NULL));
            back = fmax(back, vec_length(p.x - want.x, p.y - want.y));
        }
        const uint64_t drawn = state;
        edge_grid grid;
        tag_edge_grid(&f, &grid);
        for (int g = 0; g < 24; g++) {
            const int line = (int)uniform(0, EDGE_LINES), a0 = (int)uniform(0, 7), whole = tag_edge_outer(line);
            const edge_segment s = {line, whole ? 0 : a0, whole ? 8 : a0 + 1, line % 9 ? -1 : 1};
            edge_chord c;
            if (!tag_edge_chord(&f, &grid, &s, 0.2, &c)) continue;
            for (int k = 0; k < 10; k++) {
                const double e = uniform(0, 1) * c.length, aside = uniform(-1, 1) * NAPA_EDGE_ANCHOR_PX;
                const vec2 at_px = {c.p.x + e * c.t.x + aside * c.n.x, c.p.y + e * c.t.y + aside * c.n.y};
                const double lies = fabs((at_px.x - c.middle.p.x) * c.n.x + (at_px.y - c.middle.p.y) * c.n.y);
                edge_row row;
                edge_anchor own;
                vec2 p;
                if (!(lies <= c.aside)) continue;
                assert(tag_edge_place(&f, at_px.x, at_px.y, &s, 0, &c, &row));
                assert(tag_edge_pixel(&f, row.x, row.y, &p, NULL) && tag_edge_anchor(&f, row.x, row.y, &own));
                chord = fmax(chord, vec_length(p.x - at_px.x, p.y - at_px.y));
                across = fmax(across, fabs(row.k / tag_edge_across(&c, own.back) - 1)), on_chord++;
            }
        }
        state = drawn;
        past += count_stations(&f);
        state = drawn;
    }
    assert(on_chord > 75000 && chord < 0.0035 && across < 0.04);
    assert(taken == 174 && off < 0.0025 && slope < 0.0002 && back < 0.0025 && past > 1000);
    state = before;
    return cases;
}

/* A chord's own cubic (tag_edge_curve) where the lens bows edges most: four wide lenses, over random tags of 24-154 px
 * anywhere in the image, its corners included, at points within a pixel of the bowed edge itself, as stations lie.
 * Every point a look through the lens places is placed. Where the cubic serves, 73-82% of each lens' chords, the point
 * lies on its pixel within 0.0095 px and, across the edge, 0.0065 (by lens below; measured 0.0084 and 0.0056), at a
 * scale across it within 7% (6.2%). Then chords whose parallel line is moved so that a divisor in the cubic is 0 or no
 * number: the cubic is refused or finite, and points are placed all the same. */
static int check_chord_curve(void) {
    static const struct { int model; double f, k1, across, total; } lenses[4] = {
        {NAPA_LENS_FISHEYE, 300, 0, 0.0065, 0.0095}, {NAPA_LENS_FISHEYE, 220, -0.08, 0.005, 0.0075},
        {NAPA_LENS_BROWN_CONRADY, 520, -0.3, 0.0053, 0.0075}, {NAPA_LENS_FISHEYE, 500, -0.05, 0.0025, 0.0025}};
    enum { W = 1280, H = 960 };
    int cases = 0;
    const uint64_t before = state;
    state = seed;
    for (int l = 0; l < 4; l++) {
        const napa_lens L = {lenses[l].model, lenses[l].f, lenses[l].f, 640, 480, 0, {lenses[l].k1}, 0, 0, NULL, NULL};
        double total = 0, across = 0, scale = 0;
        int chords = 0, own = 0;
        for (int trial = 0; trial < 500; trial++) {
            static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
            const double half = uniform(12, 77), turn = uniform(-3.2, 3.2);
            const double cx = uniform(half, W - half), cy = uniform(half, H - half);
            vec2 in[4], plane[4], norm[4];
            double q[8];
            for (int k = 0; k < 4; k++) {
                const double x = half * (ux[k] + uniform(-0.2, 0.2)), y = half * (uy[k] + uniform(-0.2, 0.2));
                in[k] = (vec2){cx + cos(turn) * x - sin(turn) * y, cy + sin(turn) * x + cos(turn) * y};
            }
            lens_frame lf;
            edge_frame f;
            edge_grid grid;
            if (!lens_frame_build(&L, in, &lf, plane)) continue;
            for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
            if (!tag_edge_frame(q, &f, norm)) continue;
            tag_edge_through(&f, &lf, NULL), tag_edge_grid(&f, &grid);
            for (int g = 0; g < 40; g++, cases++) {
                const int line = (int)uniform(0, EDGE_LINES), a0 = (int)uniform(0, 7), whole = tag_edge_outer(line);
                const edge_segment s = {line, whole ? 0 : a0, whole ? 8 : a0 + 1, line % 9 ? -1 : 1};
                edge_chord c;
                if (!tag_edge_chord(&f, &grid, &s, 0.2, &c)) continue;
                const double own_reach = c.aside;
                chords++, own += own_reach > 0;
                for (int k = 0; k < 10; k++) {
                    const double e = uniform(0, 1) * c.length, y = c.bow * e * (c.length - e) + uniform(-1, 1);
                    const vec2 at = {c.p.x + e * c.t.x + y * c.n.x, c.p.y + e * c.t.y + y * c.n.y};
                    const double aside = (at.x - c.middle.p.x) * c.n.x + (at.y - c.middle.p.y) * c.n.y;
                    edge_row row, looked;
                    edge_anchor there;
                    vec2 p;
                    c.aside = -1;
                    const int found = tag_edge_place(&f, at.x, at.y, &s, 0, &c, &looked);
                    c.aside = own_reach;
                    assert(tag_edge_place(&f, at.x, at.y, &s, 0, &c, &row) == found);
                    if (!found || !(fabs(aside) <= own_reach)) continue;
                    assert(tag_edge_project(&f, row.x, row.y, &p, NULL) && tag_edge_anchor(&f, row.x, row.y, &there));
                    const double dx = p.x - at.x, dy = p.y - at.y;
                    total = fmax(total, vec_length(dx, dy)), across = fmax(across, fabs(dx * c.n.x + dy * c.n.y));
                    scale = fmax(scale, fabs(row.k / tag_edge_across(&c, there.back) - 1));
                }
                if (whole || g >= 6) continue;
                /* The parallel line's nodes: one, then the other, level with the chord's middle; both on the chord's own
                 * ends; one level with the middle along the chord too; and one the lens does not map. */
                edge_grid bent = grid;
                edge_chord b = c;
                vec2 *const near0 = (vec2 *)tag_edge_node(bent.at, line % 9 ? line - 1 : line + 1, s.a0);
                vec2 *const near1 = (vec2 *)tag_edge_node(bent.at, line % 9 ? line - 1 : line + 1, s.a1);
                const vec2 m = c.middle.p, end0 = c.p, end1 = *tag_edge_node(grid.at, line, s.a1);
                const double way = 0.4 * c.length;
                if (g == 0) *near0 = (vec2){m.x - way * c.t.x, m.y - way * c.t.y};
                if (g == 1) *near1 = (vec2){m.x + way * c.t.x, m.y + way * c.t.y};
                if (g == 2) *near0 = end0, *near1 = end1;
                if (g == 3) *near0 = m;
                if (g == 4) *near1 = *near0;
                if (g == 5) *near0 = (vec2){NAN, NAN};
                tag_edge_curve(&f, &bent, &s, &b);
                for (int d = 0; d < 2 && b.aside >= 0; d++)
                    for (int k = 0; k < 3; k++) assert(isfinite(b.curve[d][k]));
                if (g == 2 || g == 5) assert(b.aside < 0);
                edge_row row;
                assert(tag_edge_place(&f, m.x + c.n.x, m.y + c.n.y, &s, 0, &b, &row));
            }
        }
        assert(chords > 2000 && own > 0.7 * chords && scale < 0.07);
        assert(total < lenses[l].total && across < lenses[l].across);
    }
    state = before;
    return cases;
}

/* How far off its pixel (x, y) a placed row's frame point lies, px. */
static double placed_off(const edge_frame *f, const edge_row *row, double x, double y) {
    vec2 p;
    assert(tag_edge_pixel(f, row->x, row->y, &p, NULL));
    return vec_length(p.x - x, p.y - y);
}

/* A tag 3 px inside the fold of a barrel lens (r = 325.3 px), whose right side's stations can read past it, where no
 * frame point maps. Such a point fails, whether it is the side's first or follows others up to the fold, and leaves the
 * chord's anchor as it was, so the next one, back inside, lands on its pixel. So does a point from 0.01 px inside the
 * fold, and it leaves the anchor too. Without that, points up to 0.5 px past the fold were taken, or up to 0.95 px after
 * others, and the next one then lay up to 66 px off. */
static int check_anchor_kept(void) {
    static const double fold = 965.300024, by[4] = {0.01, 0.03, 0.1, 0.3}, far[6] = {966.5, 967, 968, 970, 975, 990};
    static const vec2 walk[5] = {{961.8, 468}, {962.5, 470.5}, {963.1, 473}, {963.7, 475.5}, {964.3, 478.5}};
    const napa_lens L = {NAPA_LENS_BROWN_CONRADY, 500, 500, 640, 480, 0, {-0.35}, 0, 0, NULL, NULL};
    const vec2 in[4] = {{932, 465}, {962, 465}, {962, 495}, {932, 495}};
    const edge_segment s = {8, 0, 8, -1};
    double q[8];
    lens_frame lf;
    edge_frame f;
    edge_grid grid;
    edge_chord c;
    edge_row row;
    vec2 plane[4], norm[4];
    int cases = 0;
    assert(lens_frame_build(&L, in, &lf, plane));
    for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
    assert(tag_edge_frame(q, &f, norm));
    tag_edge_through(&f, &lf, NULL);
    tag_edge_grid(&f, &grid);
    assert(tag_edge_chord(&f, &grid, &s, 0.5, &c));
    for (int walked = 0; walked < 2; walked++) {
        for (int k = 0; k < 5 * walked; k++) {
            assert(tag_edge_place(&f, walk[k].x, walk[k].y, &s, 1, &c, &row));
            assert(placed_off(&f, &row, walk[k].x, walk[k].y) < 0.03);
        }
        for (int k = 0; k < 35; k++, cases++) {
            const int inside = k >= 31;
            const double x = k < 21 ? 965.35 + 0.05 * k : k < 27 ? far[k - 21] : fold + (inside ? -by[k - 31] : by[k - 27]);
            edge_chord next = c;
            assert(tag_edge_place(&f, x, 480, &s, 1, &next, &row) == inside);
            if (inside) assert(placed_off(&f, &row, x, 480) < 1e-5);
            assert(!memcmp(&next.near, &c.near, sizeof c.near));
            assert(tag_edge_place(&f, 964.8746, 480.4, &s, 1, &next, &row));
            assert(placed_off(&f, &row, 964.8746, 480.4) < 1e-5);
        }
    }
    return cases;
}

/* The cubic over tags 40-160 px wide along a wide lens whose terms past a cubic change sign on the way, where those in x
 * and y together vanish before those in x alone: wherever it is taken it stays within 0.004 px of the lens (measured
 * 0.0031), and it is refused where only its ends tell (off by 0.013 px on the tag). */
static int check_cubic_ends(void) {
    const napa_lens L = {NAPA_LENS_BROWN_CONRADY, 600, 600, 600, 450, 0, {-0.45, 0.3, 0, 0, -0.1}, 0, 0, NULL, NULL};
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    int cases = 0, taken = 0;
    double off = 0;
    for (int i = 0; i <= 1000; i++) {
        const double at = i < 1000 ? 0.5 + 0.02 * (i / 40) : 0.7626, half = i < 1000 ? 0.03 + 0.003 * (i % 40) : 0.09;
        vec2 in[4], plane[4], norm[4];
        double q[8];
        lens_frame lf;
        edge_frame f;
        int seen = 1;
        for (int k = 0; k < 4; k++) {
            const double ray[3] = {at + half * ux[k], half * uy[k], 1};
            seen = seen && lens_project_d(&L, ray, &in[k], NULL);
        }
        if (!seen || !lens_frame_build(&L, in, &lf, plane)) continue;
        for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
        assert(tag_edge_frame(q, &f, norm));
        tag_edge_through(&f, &lf, NULL);
        cases++;
        if (i == 1000) assert(f.reach < 0);
        if (f.reach < 0) continue;
        taken++;
        for (int k = 0; k < 81; k++) {
            double x, y;
            vec2 p, want;
            tag_edge_point(f.H, k % 9, k / 9, &x, &y);
            assert(tag_edge_pixel(&f, x, y, &p, NULL) && tag_edge_project(&f, x, y, &want, NULL));
            off = fmax(off, vec_length(p.x - want.x, p.y - want.y));
        }
    }
    assert(taken > 50 && off < 0.004);
    return cases;
}

/* The pixel nearest the image of frame point (x, y) moved (off_x, off_y) px, and the frame point that lies on it; 0
 * where the lens cannot map the point or nearly folds. */
static int nearest_pixel(const edge_frame *f, double x, double y, double off_x, double off_y, double to[2],
                         float at[2]) {
    double J[4] = {f->s, 0, 0, f->s};
    vec2 p = {0, 0};
    x += off_x * f->inv_s, y += off_y * f->inv_s;
    if (!tag_edge_pixel(f, x, y, &p, f->lens == NULL ? NULL : J)) return 0;
    const double det = J[0] * J[3] - J[1] * J[2], squares = J[0] * J[0] + J[1] * J[1] + J[2] * J[2] + J[3] * J[3];
    if (!(det > 0 && det * (1 / NAPA_BLUR_FOLD + NAPA_BLUR_FOLD) > squares)) return 0;
    to[0] = floor(p.x + 0.5), to[1] = floor(p.y + 0.5);
    const double ex = to[0] - p.x, ey = to[1] - p.y;
    at[0] = (float)(x + (J[3] * ex - J[1] * ey) / det), at[1] = (float)(y + (J[0] * ey - J[2] * ex) / det);
    return 1;
}

/* blur_pixels one place at a time. */
static int slow_pixels(const edge_frame *f, const image_view *im, const edge_segment *seg, int nseg, const double V[3],
                       blur_four *out) {
    int n = 0;
    for (int g = 0; g < nseg + 64; g++) {
        const int centre = g >= nseg, cell = g - nseg, outer = !centre && tag_edge_outer(seg[g].line);
        const int cells = centre ? 1 : seg[g].a1 - seg[g].a0;
        const int count = centre ? 1 : cells * (outer ? NAPA_BLUR_OUTER : NAPA_BLUR_INNER);
        double nx = 0, ny = 0;
        if (!centre) {
            double l[3];
            tag_edge_line(f->G, seg[g].line, l);
            const double inv = seg[g].sigma / vec_length(l[0], l[1]), mx = l[0] * inv, my = l[1] * inv;
            const double var = V[0] * mx * mx + 2 * V[1] * mx * my + V[2] * my * my;
            nx = mx * NAPA_BLUR_ASIDE_SD * sqrt(fmax(var, 0.1)), ny = my * NAPA_BLUR_ASIDE_SD * sqrt(fmax(var, 0.1));
        }
        for (int k = 0; k < count; k++) {
            const int way = centre ? 0 : outer ? k % 3 == 1 : k % 3 - 1;
            double x, y, to[2];
            float at[2];
            if (centre) tag_edge_point(f->H, cell % 8 + 0.5, cell / 8 + 0.5, &x, &y);
            else tag_edge_on_line(f->H, seg[g].line, seg[g].a0 + cells * (k + 0.5) / count, &x, &y);
            if (!nearest_pixel(f, x, y, way * nx, way * ny, to, at)) continue;
            if (!(to[0] >= 0 && to[1] >= 0 && to[0] < im->w && to[1] < im->h)) continue;
            blur_put(out, n++, at[0], at[1], im->p[(int)to[1] * im->stride + (int)to[0]], centre ? -1 : seg[g].line);
        }
    }
    return n;
}

/* blur_small_pixels one pixel of the image at a time. */
static int slow_small_pixels(const edge_frame *f, const image_view *im, blur_four *out) {
    const double cell = 0.25 * f->s;
    int n = 0;
    for (int y = 0; y < im->h; y++)
        for (int x = 0; x < im->w; x++) {
            double to[2], at[2], nearest = NAPA_BLUR_NEAR_PX;
            float p[2];
            int line = -1, centre = 1, in = 1;
            if (!nearest_pixel(f, (x - f->c0x) * f->inv_s, (y - f->c0y) * f->inv_s, 0, 0, to, p) || to[0] != x ||
                to[1] != y) continue;
            const double w = f->G[6] * p[0] + f->G[7] * p[1] + f->G[8];
            for (int axis = 0; axis < 2; axis++) {
                const double *g = f->G + 3 * axis;
                at[axis] = 4 + 4 * (g[0] * p[0] + g[1] * p[1] + g[2]) / w;
                in &= w > 0 && at[axis] > -NAPA_BLUR_MARGIN && at[axis] < 8 + NAPA_BLUR_MARGIN;
            }
            for (int axis = 0; axis < 2 && in; axis++) {
                const int by = (int)floor(at[axis] + 0.5), a = (int)floor(at[!axis]) + 1;
                const double off = cell * fabs(at[axis] - by);
                const int past = axis ? f->colour[by + 1][a] : f->colour[a][by + 1];
                const int steps = past != (axis ? f->colour[by][a] : f->colour[a][by]);
                if (off <= nearest && steps) nearest = off, line = 9 * axis + by;
                centre &= 0.5 * cell - off <= 0.5;
            }
            if (in && (line >= 0 || centre)) {
                if (n == 4 * BLUR_MAX_FOURS) return 0;
                blur_put(out, n++, p[0], p[1], im->p[y * im->stride + x], line);
            }
        }
    return n;
}

/* How many of n pixels are not among the m others, or lie over 0.01 px from where those have them. */
static int pixels_missed(const edge_frame *f, const blur_four *a, int n, const blur_four *b, int m) {
    int missed = 0;
    for (int i = 0, from = 0; i < n; i++) {
        int k = 0;
        for (; k < m; k++) {
            const int j = (from + k) % m;
            const double dx = a[i / 4].x[i % 4] - b[j / 4].x[j % 4], dy = a[i / 4].y[i % 4] - b[j / 4].y[j % 4];
            if (a[i / 4].line[i % 4] == b[j / 4].line[j % 4] && a[i / 4].v[i % 4] == b[j / 4].v[j % 4] &&
                f->s * vec_length(dx, dy) < 0.01) break;
        }
        if (k < m) from += k + 1;
        else missed++;
    }
    return missed;
}

/* The whole-tag fit's places, without a lens (every fifth trial) and through barrel, pincushion and fisheye ones, over
 * random tags of 25-120 px: the tag's corners stay on their pixels within NAPA_EDGE_CUBIC_PX, the cubic's error
 * (measured 0.0012), and tag_edge_pixel's slopes match central differences. The pixels read, and on small tags (16-31
 * px) those of blur_small_pixels, are those one place at a time gives, but for the few that single precision puts on
 * another side of a limit, none of 126783; through a lens their frame points lie on them within 0.01 px (0.0062).
 * In every other trial the image ends across the tag, at one side or at two, and its rows are always further apart than
 * they are long. Then a tag against the edge of what a barrel lens can map, where the slope alone puts pixels over 100
 * px off: those are left out and the others lie within 0.1 px (measured 0.086). Last, a small tag whose horizon runs
 * through its rows of pixels, one of which has no place in the tag at all: 0 / 0 on both axes. It is left out too. */
static int check_blur_places(const family_layout *L) {
    static const struct { int model; double k1; } lenses[4] = {
        {NAPA_LENS_BROWN_CONRADY, -0.3}, {NAPA_LENS_BROWN_CONRADY, 0.2}, {NAPA_LENS_BROWN_CONRADY, -0.04},
        {NAPA_LENS_FISHEYE, -0.05}};
    enum { W = 640, H = 480, STRIDE = W + 37 };
    uint8_t *img = malloc(STRIDE * H);
    int cases = 0, left_out = 0, all = 0, missed = 0, cut = 0;
    double corner = 0, slope = 0, place[2] = {0, 0};
    const uint64_t before = state;
    state = seed;
    assert(img != NULL);
    for (int k = 0; k < STRIDE * H; k++) img[k] = (uint8_t)uniform(0, 256);
    for (int trial = 0; trial < 400; trial++) {
        image_view im = {.p = img, .w = W, .h = H, .stride = STRIDE};
        const int folding = trial >= 360, plain = trial % 5 == 4 && !folding, small = trial % 3 == 0 && !folding;
        napa_lens lens = {lenses[trial % 4].model, 300, 290, 320, 240, 0, {lenses[trial % 4].k1}, 0, 0, NULL, NULL};
        vec2 in[4] = {{352, 180}, {382.709, 180}, {377, 213}, {349, 213}};
        if (folding) lens = (napa_lens){NAPA_LENS_BROWN_CONRADY, 260, 260, 200, 180, 0, {-0.3}, 0, 0, NULL, NULL};
        else {
            const double cx = uniform(180, 460), cy = uniform(130, 350), turn = uniform(-3.2, 3.2);
            const double half = small ? uniform(8, 15.5) : uniform(12, 60);
            static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
            for (int k = 0; k < 4; k++) {
                const double x = half * (ux[k] + uniform(-0.2, 0.2)), y = half * (uy[k] + uniform(-0.2, 0.2));
                in[k] = (vec2){cx + cos(turn) * x - sin(turn) * y, cy + sin(turn) * x + cos(turn) * y};
            }
            if (trial % 2) { /* only the part of the image to one side of a column and, half the time, of a row */
                const uint64_t drawn = state;
                const int x = (int)(cx + uniform(-1, 1) * half), y = (int)(cy + uniform(-1, 1) * half);
                const int side = (int)uniform(0, 4), x0 = side & 1 ? x : 0, y0 = trial % 4 == 3 && side & 2 ? y : 0;
                im.w = side & 1 ? W - x : x, im.h = trial % 4 == 1 ? H : side & 2 ? H - y : y;
                im.p = img + y0 * STRIDE + x0, lens.cx -= x0, lens.cy -= y0;
                for (int k = 0; k < 4; k++) in[k].x -= x0, in[k].y -= y0;
                state = drawn;
            }
        }
        lens_frame lf;
        edge_frame f;
        double warp[9];
        if (!laid_frame(&lens, in, &lf, warp, &f)) {
            assert(!folding);
            continue;
        }
        if (plain) f.lens = NULL;
        cases++;
        for (int k = 0; k < 4; k++) {
            vec2 p;
            const double x = (in[k].x - f.c0x) * f.inv_s, y = (in[k].y - f.c0y) * f.inv_s;
            assert(tag_edge_pixel(&f, x, y, &p, NULL));
            corner = fmax(corner, vec_length(p.x - in[k].x, p.y - in[k].y));
        }
        for (int at = 0; at < 50 && !plain; at++) {
            const double h = 1e-5;
            double x, y, J[4];
            vec2 p, a, b, c, d;
            tag_edge_on_line(f.H, at % 2 ? 8 : at % 9, uniform(0, 8), &x, &y);
            if (!tag_edge_pixel(&f, x, y, &p, J) || !tag_edge_pixel(&f, x + h, y, &a, NULL) ||
                !tag_edge_pixel(&f, x - h, y, &b, NULL) || !tag_edge_pixel(&f, x, y + h, &c, NULL) ||
                !tag_edge_pixel(&f, x, y - h, &d, NULL)) {
                assert(folding);
                continue;
            }
            const double by = 0.5 / (h * f.s);
            const double off[4] = {(a.x - b.x) * by - J[0] / f.s, (c.x - d.x) * by - J[1] / f.s,
                                   (a.y - b.y) * by - J[2] / f.s, (c.y - d.y) * by - J[3] / f.s};
            for (int k = 0; k < 4; k++) slope = fmax(slope, fabs(off[k]));
        }
        static blur_four got[BLUR_MAX_FOURS + 1], want[BLUR_MAX_FOURS + 1];
        edge_segment seg[EDGE_MAX_SEGMENTS];
        blur_picture picture;
        tag_edge_template(L, trial % 587, f.colour);
        blur_picture_make(&f, &picture);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double wide = uniform(0, 4), V[3] = {wide + uniform(0, 4), uniform(-1, 1) * wide, wide};
        const int n = small ? blur_small_pixels(&f, &picture, &im, got) : blur_pixels(&f, &im, seg, nseg, V, got);
        const int m = small ? slow_small_pixels(&f, &im, want) : slow_pixels(&f, &im, seg, nseg, V, want);
        assert(im.w < W || (n > 0 && m > 0));
        for (int k = 0; k < 4; k++) cut += in[k].x < 0 || in[k].y < 0 || in[k].x >= im.w || in[k].y >= im.h;
        all += m, missed += pixels_missed(&f, got, n, want, m) + pixels_missed(&f, want, m, got, n);
        for (int k = 0; k < n; k++) {
            vec2 p;
            assert(tag_edge_pixel(&f, got[k / 4].x[k % 4], got[k / 4].y[k % 4], &p, NULL));
            const double off = vec_length(p.x - floor(p.x + 0.5), p.y - floor(p.y + 0.5));
            place[folding] = fmax(place[folding], off);
            assert(got[k / 4].v[k % 4] == im.p[(int)floor(p.y + 0.5) * STRIDE + (int)floor(p.x + 0.5)]);
        }
        if (!folding) continue;
        left_out += 64 - n;
        for (int g = 0; g < nseg; g++)
            left_out += (seg[g].a1 - seg[g].a0) * (tag_edge_outer(seg[g].line) ? NAPA_BLUR_OUTER : NAPA_BLUR_INNER);
    }
    assert(corner < NAPA_EDGE_CUBIC_PX && slope < 1e-5 && place[0] < 0.01 && place[1] < 0.1 && left_out > 700);
    assert(missed < 10 && all > 110000 && cut > 400);
    static blur_four got[BLUR_MAX_FOURS + 1];
    const image_view im = {.p = img, .w = 128, .h = 128, .stride = STRIDE};
    edge_frame f = {.G = {1, 0, 0, 0.25, 2, 1, 0.5, 2, 1}, .c0x = 64, .c0y = 64, .s = 16, .inv_s = 1.0 / 16};
    blur_picture picture; /* 1 + x / 2 + 2 y, x and 1 + x / 4 + 2 y are all 0 at pixel (64, 56) */
    tag_edge_inverse(f.G, f.H), tag_edge_template(L, 3, f.colour), blur_picture_make(&f, &picture);
    const int n = blur_small_pixels(&f, &picture, &im, got);
    assert(n > 0);
    for (int k = 0; k < n; k++) assert(got[k / 4].x[k % 4] != 0 || got[k / 4].y[k % 4] != -0.5f);
    free(img);
    state = before; /* later checks count what their own tags give */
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
    tag_edge_through(&f, &lf, NULL);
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
        case 2: qk.cell = 1.49, qk.side_widths_seen[1] = 1; break;
        case 3: qk.side_widths_seen[1] = 0; break;
        case 4: qk.side_widths_seen[1] = 30.01; break;
        default: break;
        }
        assert(!tag_edges_eligible(&qk, &ck, k == 5));
    }
    c.accepted_curve = 1, c.raw_curve_span = 1e3, q.side_widths_seen[1] = 30;
    assert(tag_edges_eligible(&q, &c, 0));
    q.cell = 1.5, q.side_widths_seen[1] = 1;
    assert(tag_edges_eligible(&q, &c, 0));
    return 9;
}

/* ---- Rendered tags ---- */

/* Cells the payload's print moves along (1, 1) / sqrt(2) at the tag centre, by sin(pi u / 8) sin(pi v / 8) over it: a
 * warped plate seen obliquely, its border flat and exact. A streak of streak_px px at angle streak_turn: motion during
 * the exposure. render_lens: the tag lies in that lens frame's plane, seen through its lens. */
static double plate_bump, streak_px, streak_turn;
static double camera_range, camera_top = 230; /* fit_error's camera curve, blur_curve_make's range (0 a linear
                                               * camera), and the level its white reads */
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
    GATE_KEPT, GATE_FEW, GATE_CLUTTER, GATE_SOLVE, GATE_EARLY_BOW, GATE_EARLY_MISFIT, GATE_EARLY_MOVE,
    GATE_INSET, GATE_UNMAPPED, GATE_MOVE, GATE_COVERED, GATE_STRAIGHT, GATE_EXPLAINED, GATE_SUPPORTED, GATE_LOCATED, GATE_AGREE, GATES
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
    edge_segment some[EDGE_MAX_SEGMENTS];
    const int clipped = white >= NAPA_EDGE_CLIPPED;
    const double spacing = 2 * f.s / (clipped ? NAPA_EDGE_COARSE_CLIPPED_ROWS : NAPA_EDGE_COARSE_ROWS);
    const int coarse = spacing < NAPA_MAX_SIDE ? (int)spacing : NAPA_MAX_SIDE;
    const double share = fmin(NAPA_EDGE_MOVE_PX, NAPA_EDGE_MOVE_WIDTHS * fmax(axis[0], axis[1]));
    const double farthest = clipped || f.lens != NULL ? NAPA_EDGE_MOVE_PX : share;
    if (clipped) {
        static const double gains[] = {1.2, 1.5, 1.9, 2.5};
        edge_pass trial = pass, best = pass;
        double least = HUGE_VAL;
        int outer = 0;
        for (int g = 0; g < nseg; g++)
            if (tag_edge_outer(seg[g].line)) some[outer++] = seg[g];
        trial.every = coarse > 1 ? coarse : 1;
        for (int k = -1; k < (int)(sizeof gains / sizeof *gains); k++) {
            if (k >= 0) trial.gain = gains[k], trial.blur[0] = trial.blur[1] = NAPA_EDGE_START_BLUR;
            tag_edge_measure(&f, im, some, outer, &trial, blur, run, rows);
            const double weight = blur[0].weight + blur[1].weight;
            if (!(weight > 0)) continue;
            const double scatter = (blur[0].scatter + blur[1].scatter) / weight;
            if (scatter < least) least = scatter, best = trial;
        }
        pass.gain = best.gain, pass.blur[0] = best.blur[0], pass.blur[1] = best.blur[1];
    }
    int n = 0, nsome = 0;
    /* The passes before the last leave out interior segments one cell long, unless the light is clipped. */
    for (int g = 0; g < nseg; g++)
        if (clipped || tag_edge_outer(seg[g].line) || seg[g].a1 - seg[g].a0 > 1) some[nsome++] = seg[g];
    for (int left = NAPA_EDGE_PASSES; left >= 0; left--) {
        const int nread = left ? nsome : nseg;
        pass.every = left && coarse > 1 ? coarse : 1;
        pass.shift[0] = inset[0], pass.shift[1] = inset[1];
        n = tag_edge_measure(&f, im, left ? some : seg, nread, &pass, left ? blur : NULL, run, rows);
        if (n < EDGE_PARAMS) return GATE_FEW;
        for (int g = 0; g < nread; g++)
            if (run[g].cluttered > NAPA_EDGE_CLUTTERED * run[g].seen) return *whole = 1, GATE_CLUTTER;
        tag_edge_weigh(rows, n, norm, f.s, z);
        const int last = !left;
        if (left && tag_edge_sharpen(&pass, blur)) left = 1;
        if (!tag_edge_solve(&f, rows, n, last, inset, corner, z, w)) return GATE_SOLVE;
        if (last || (left > 1 && *whole)) continue;
        if (left == 1 || (clipped && left < NAPA_EDGE_PASSES)) {
            edge_lines ls;
            tag_edge_lines(f.G, &ls);
            tag_edge_scaled_residuals(&ls, inset, rows, n, z);
            const double sigma_r = tag_edge_scale(z, n, NAPA_EDGE_SIGMA_FLOOR, w);
            if (left == 1 && !tag_edge_straight(rows, n, z, sigma_r, NAPA_EDGE_EARLY_BOW))
                return *whole = 0, GATE_EARLY_BOW;
            if (!tag_edge_explained(rows, n, z, sigma_r, NAPA_EDGE_EARLY_MISFIT)) return GATE_EARLY_MISFIT;
        }
        for (int k = 0; k < 4; k++) {
            vec2 p;
            if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &p, NULL)) return GATE_UNMAPPED;
            if (!(vec_length(p.x - d->corners[2 * k], p.y - d->corners[2 * k + 1]) <= NAPA_EDGE_EARLY_MOVE * farthest))
                return GATE_EARLY_MOVE;
        }
    }
    if (!(fabs(inset[0]) <= NAPA_EDGE_MAX_INSET * axis[0]) || !(fabs(inset[1]) <= NAPA_EDGE_MAX_INSET * axis[1]))
        return GATE_INSET;
    for (int k = 0; k < 4; k++) {
        if (!tag_edge_pixel(&f, corner[k].x, corner[k].y, &fitted[k], NULL)) return GATE_UNMAPPED;
        if (!(vec_length(fitted[k].x - d->corners[2 * k], fitted[k].y - d->corners[2 * k + 1]) <= farthest))
            return GATE_MOVE;
    }
    edge_lines ls;
    tag_edge_lines(f.G, &ls);
    tag_edge_scaled_residuals(&ls, inset, rows, n, z);
    const double own = tag_edge_scale(z, n, NAPA_EDGE_BOW_FLOOR, w);
    const double sigma_r = own > NAPA_EDGE_SIGMA_FLOOR ? own : NAPA_EDGE_SIGMA_FLOOR;
    if (!tag_edge_covered(run, nseg, rows, n, z, sigma_r)) return GATE_COVERED;
    if (!tag_edge_straight(rows, n, z, own, 1)) return *whole = 0, GATE_STRAIGHT;
    if (!tag_edge_explained(rows, n, z, sigma_r, 1)) return GATE_EXPLAINED;
    if (!tag_edge_supported(rows, n, z, sigma_r, corner)) return GATE_SUPPORTED;
    normal_equations(&ls, inset, rows, n, n, sigma_r, 1, 0, w, A);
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
    const int probed = tag_edge_width_model(&f, im, black, white, width, cov);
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
    const int small = cell < NAPA_BLUR_SMALL_CELL_PX;
    int whole = small || !probed || widest > NAPA_EDGE_BLUR_CELLS * cell;
    if (cell >= NAPA_EDGE_MIN_CELL_PX && probed && widest <= NAPA_EDGE_LINES_CELLS * cell) {
        *verdict = lines_verdict(&f, norm, im, seg, nseg, d, black, white, axis, min_delta, &whole, fitted);
        if (*verdict == GATE_KEPT) return PATH_LINES;
    }
    if (!whole) return PATH_NONE;
    double V[3];
    blur_start(cov, widest, width, V); /* checked by check_blur_start */
    return fit_tag_blur(&f, im, seg, nseg, d, black, white, V, small, fitted, &fit_noise) ? PATH_WHOLE : PATH_NONE;
}

/* fit_tag_edges, held to fit_path: the same answer and bit-identical corners. */
static int fit_check(const family_layout *L, const image_view *im, const napa_detection *d, double black,
                     double white, int min_contrast, double width, vec2 out[4], int *path, int *verdict) {
    vec2 mirror[4];
    int v;
    const int kept = fit_tag_edges(L, im, d, black, white, min_contrast, width, 0, &tile_buffer, out, &fit_noise);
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
        for (int i = 0; camera_range > 0 && i < W * W; i++) {
            const double light = (img[i] - 30) / 200.0, top = exp(NAPA_BLUR_GAMMA * camera_range);
            const double v = (pow(1 + (exp(camera_range) - 1) * light, NAPA_BLUR_GAMMA) - 1) / (top - 1);
            img[i] = (uint8_t)floor(30 + (camera_top - 30) * v + 0.5);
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
        const double black = gain * 30, white = gain * camera_top < 255 ? gain * camera_top : 255;
        const int kept = fit_check(L, &im, &d, black, white, 20, side_width(sigma), out, &path, &verdict);
        st.paths[path]++, st.gates[verdict < 0 ? GATES : verdict]++;
        if (!kept) continue;
        st.fits++;
        for (int k = 0; k < 4; k++) st.worst = fmax(st.worst, vec_length(out[k].x - q[2 * k], out[k].y - q[2 * k + 1]));
    }
    return st;
}

/* A dark ring in the quiet zone within reach of a width probe makes it cross the tag's mid level twice, so it does not
 * count. Open beside one side and a corner of the next (4 and 1 probes clean) or two opposite ones (8 and 0) there is
 * no width model, beside two adjacent ones there is. A near-flat patch over one probe, which puts its width at 200 px,
 * barely widens the model (up to 1.7 times the width^2 uncapped). */
static int check_width_probes(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    int cases = 0;
    for (int trial = 0; trial < 6; trial++) {
        const int id = (int)uniform(0, L->ncodes);
        const double side = uniform(90, 105), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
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
        assert(tag_edge_width_model(&f, &im, 30, 230, side_width(1.0), cov));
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
                    if (part == 3 && fabs(u - 1) < 0.5 && fabs(v + 4) < 0.95) img[yy * W + xx] = v < -4 ? 131 : 129;
                }
            const int modelled = tag_edge_width_model(&f, &im, 30, 230, side_width(1.0), cov);
            assert(modelled == (part == 2 || part == 3));
            assert(part != 3 || fmax(cov[0], cov[2]) < 1.15 * widest);
            cases++;
        }
    }
    return cases;
}

/* On an upright tag blurred along one axis only, the 8 probes of the sharp axis agree exactly, and contrast that fades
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
        assert(tag_edge_width_model(&f, &im, 30, 230, side_width(1.0), cov));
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
        assert(fit_tag_edges(L, &near, &d, 30, 230, 20, side_width(1), 0, &tile_buffer, b, &fit_noise));
        assert(!memcmp(a, b, sizeof a));
        cases++;
    }
    return cases;
}

/* Tags seen through a Brown-Conrady lens (focal length 400 px, k1 = k), side 80-110 px about a point 10-25 px off the
 * image centre, the principal point, so that they and their white margin lie inside the image: fitted with the lens,
 * in its plane, and without it, where their sides bow. bow: the largest distance of the image of a side's middle from
 * the line through its corners (px); worst: the largest corner error of the fits with the lens; counts: fits with and
 * without the lens, and refusals without it by the straightness gates. */
static void lens_fits(const family_layout *L, double k, double sigma, double shift, double *bow, double *worst, int counts[3]) {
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
        render_tag(L, id, H, img, W, W, sigma, sigma, 1);
        render_lens = NULL;
        napa_detection d = {id, 0, 0, {0}};
        for (int q = 0; q < 4; q++)
            d.corners[2 * q] = in[q].x + shift + uniform(-0.15, 0.15), d.corners[2 * q + 1] = in[q].y + uniform(-0.15, 0.15);
        if (fit_tag_edges(L, &bent, &d, 30, 230, 20, side_width(sigma), 0, &tile_buffer, out, &fit_noise)) {
            counts[0]++;
            double e = 0;
            for (int q = 0; q < 4; q++) e = fmax(e, vec_length(out[q].x - in[q].x, out[q].y - in[q].y));
            *worst = fmax(*worst, e);
        }
        int path, verdict;
        counts[1] += fit_check(L, &plain, &d, 30, 230, 20, side_width(sigma), out, &path, &verdict);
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
    if (fit_tag_edges(L, &im, &d, 30, 230, 20, side_width(1), 0, &tile_buffer, out, &fit_noise))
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
    assert(!lens_frame_build(&fold, sq, &lf, plane) &&
           !fit_tag_edges(L, &folded, &d, 30, 230, 20, side_width(1), 0, &tile_buffer, out, &fit_noise));
    assert(lens_frame_build(&wide, edge, &lf, plane));
    for (int k = 0; k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
    assert(tag_edge_frame(q, &f, norm));
    tag_edge_through(&f, &lf, NULL);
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
    const uint64_t saved = state;
    int cases = 0, changed = 0;
    state = seed;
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
                                1 + trial % 3, NULL};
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
                edge_resp_fast r;
                r.skew = r.pace = -1, memset(&blur[k], 0, sizeof blur[k]);
                n[k] = tag_edge_stations(&f, &grid, &im[k], &seg[g], nseg - g - 1, &pass, &r, &blur[k], &run[k],
                                         rows[k]);
            }
            assert(n[0] == n[1] && !memcmp(rows[0], rows[1], sizeof(edge_row) * (size_t)n[0]));
            assert(!memcmp(&run[0], &run[1], sizeof run[0]) && !memcmp(&blur[0], &blur[1], sizeof blur[0]));
            changed += moved > 0 && n[0] > 0;
        }
    }
    state = saved;
    assert(changed > 350);
    return cases;
}

/* The rows' three steps (tag_edge_extents, tag_edge_levels, tag_edge_add), on pixels tag_edge_strip gathers, against
 * their definition, pixel by pixel in doubles, on rows that cross random segments of sheared tags: each side is walked
 * outward while keep[side] holds and the pixel is within the levels' reach; on an outer side's light one, whatever
 * darkens the white margin ends the walk one settled reach before it. A pixel's entry is the table's nearest, its light
 * read to first order from there. Levels, counts and flags are equal, the sums within 3e-7 of the largest (measured
 * 2.45e-7). Rows lie along x and along y, at the image's border and not. Rows on which a pixel lies within 1e-3 of a
 * limit, whose floats may tell otherwise, are left out. */
static int check_rows(const family_layout *L) {
    enum { W = 320 };
    static edge_response q;
    static edge_resp_fast qf;
    static uint8_t img[W * W];
    const uint64_t saved = state;
    double worst = 0;
    int cases = 0, blocked = 0, cluttered = 0, levels = 0;
    for (int trial = 0; trial < 900; trial++) {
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
        const int sums = trial % 3;
        if (!tag_edge_chord(&f, &grid, s, sqrt(blur), &c)) continue;
        edge_response_make(&q, c.n.x, c.n.y, blur, gain, sums);
        edge_resp_fast_make(&qf, c.n.x, c.n.y, blur, gain, sums);
        assert(qf.range == q.range && qf.skew == q.skew && qf.pace == q.pace &&
               memcmp(&qf.info, &q.info, sizeof q.info) == 0);
        const int by_row = fabs(c.n.x) >= fabs(c.n.y), outer = tag_edge_outer(s->line);
        const double dn = by_row ? c.n.x : c.n.y, da = by_row ? c.t.x : c.t.y;
        const edge_pass pass = {.mid = uniform(90, 130), .clean = uniform(140, 170)};
        edge_walk walk;
        walk.back = dn < 0, walk.last = W - 1, walk.outer = outer;
        tag_edge_walk(&c, &q, &pass, shift, fabs(dn), dn < 0 ? -da : da, &walk);
        /* m rows together from row j0, their pixels along x or, turned, along y. */
        const int turned = trial >> 1 & 1, m = 1 + (int)uniform(0, EDGE_TOGETHER), j0 = turned && trial & 4 ? W - m : 3;
        const double about = trial % 5 ? uniform(60, W - 60) : trial % 2 ? uniform(0, 12) : uniform(W - 12, W - 1.001);
        double cross[EDGE_TOGETHER], a[EDGE_TOGETHER];
        uint8_t pixels[EDGE_TOGETHER][W], strip[EDGE_TOGETHER * EDGE_STRIP];
        const uint8_t *middle[EDGE_TOGETHER];
        edge_reach reach;
        int lo = W, hi = -1;
        memset(&reach, 0, sizeof reach);
        for (int k = 0; k < m; k++) {
            /* Half the rows cross near an end of the segment, where a slanted end can leave out the first pixel. */
            const double in = uniform(0, 1), dirt = k & 1 ? 0.02 : 0.1;
            a[k] = k & 1 ? uniform(c.from, c.to) : k & 2 ? c.from + in : c.to - in;
            cross[k] = fmin(fmax(about + uniform(-3, 3), 0), W - 1.001);
            const int below = (int)cross[k];
            reach.below[k] = below, reach.part[k] = (float)(cross[k] - below), reach.a[k] = (float)a[k];
            lo = below < lo ? below : lo, hi = below > hi ? below : hi;
            for (int x = 0; x < W; x++) {
                uint8_t v = (uint8_t)((x - cross[k]) * dn > 0 ? uniform(10, 90) : uniform(170, 250));
                if (uniform(0, 1) < dirt) v = (uint8_t)uniform(0, 255);
                pixels[k][x] = v;
                if (turned) img[x * W + j0 + k] = v;
                else img[(j0 + k) * W + x] = v;
            }
        }
        tag_edge_extents(&walk, &reach, m);
        lo -= walk.reach + 8, hi += walk.reach + 8;
        assert(hi - lo + 8 <= EDGE_STRIP);
        const int inside = lo >= 0 && hi < W;
        /* Verify tight strip + batched levels (poisoning strip2 with 0xA5 to catch any unread-range bug). */
        uint8_t strip2[EDGE_TOGETHER * EDGE_STRIP];
        const uint8_t *middle2[EDGE_TOGETHER];
        edge_reach reach2 = reach;
        edge_sums got2[EDGE_TOGETHER];
        memset(strip2, 0xA5, sizeof strip2);
        memset(got2, 0, sizeof got2);
        const int seen = (1 << m) - 1;
        tag_edge_strip_rows(turned ? img + j0 : img + j0 * W, turned ? 1 : W, turned ? W : 1, m, lo, hi, W,
                            (trial & 8) ? 0 : W - j0, &walk, &reach2, seen, strip2, middle2);
        tag_edge_levels_loop(&walk, middle2, &reach2, m, lo, seen, walk.back, outer, inside, 0, 0, 1, got2);
        tag_edge_strip(turned ? img + j0 : img + j0 * W, turned ? 1 : W, turned ? W : 1, m, lo, hi, W, W - j0, strip,
                       middle);
        for (int k = 0; k < m; k++) {
            edge_sums got;
            memset(&got, 0, sizeof got);
            const uint8_t *row = pixels[k];
            middle[k] += reach.below[k] - lo;
            assert(*middle[k] == row[reach.below[k]]);
            tag_edge_levels(&walk, middle[k], &reach, k, inside, &got);
            assert(reach.in[2 * k] == reach2.in[2 * k] && reach.in[2 * k + 1] == reach2.in[2 * k + 1]);
            assert(got.level[0] == got2[k].level[0] && got.level[1] == got2[k].level[1] &&
                   got.count[0] == got2[k].count[0] && got.count[1] == got2[k].count[1] &&
                   got.blocked == got2[k].blocked && got.cluttered == got2[k].cluttered);
            edge_sums fast = got;
            tag_edge_add(&walk, middle[k], &reach, k, sums, &got);
            tag_edge_add(&walk, middle2[k], &reach2, k, sums, &got2[k]);
            assert(!memcmp(&got, &got2[k], sizeof got));
            tag_edge_add_fast(&walk, &qf, middle[k], &reach, k, sums, &fast);
            float gp[4], fp[4], gr[4], fr[4];
            four_store(gp, got.place), four_store(fp, fast.place);
            four_store(gr, got.read), four_store(fr, fast.read);
            assert(!memcmp(gp, fp, sizeof gp) && !memcmp(&got.place_by, &fast.place_by, sizeof got.place_by) &&
                   !memcmp(&got.along, &fast.along, sizeof got.along));
            if (sums == 0) assert(!memcmp(&gr[0], &fr[0], sizeof gr[0]));
            else {
                assert(!memcmp(gr, fr, sizeof gr) && !memcmp(&got.tilt, &fast.tilt, sizeof got.tilt) &&
                       !memcmp(&got.tilt_by, &fast.tilt_by, sizeof got.tilt_by) &&
                       !memcmp(&got.blur, &fast.blur, sizeof got.blur) &&
                       !memcmp(&got.blur_by, &fast.blur_by, sizeof got.blur_by));
                if (sums > 1)
                    assert(!memcmp(&got.gain, &fast.gain, sizeof got.gain) &&
                           !memcmp(&got.gain_by, &fast.gain_by, sizeof got.gain_by));
            }
            double want[4][4] = {{0}}, read[4] = {0}, margin = HUGE_VAL;
            int level[2] = {0, 0}, count[2] = {0, 0}, stop = 0, dirty = 0;
            for (int side = 0; side < 2; side++) {
                const int step = (dn > 0) == (side == 0) ? 1 : -1;
                double end = c.settled + NAPA_EDGE_LEVEL_PX; /* the walk's, px from the edge */
                for (int look = outer && side ? 0 : 1; look < 2; look++) { /* the clutter scan, then the walk */
                    for (int x = (int)cross[k] + (step > 0); x >= 0 && x < W; x += step) {
                        const double off = (x - cross[k]) * dn, d = fabs(off);
                        double keep[3];
                        for (int h = 0; h < 3; h++) {
                            const double *g = c.keep[side][h];
                            const double more = !look && h == 2 ? NAPA_EDGE_MARGIN * c.settled : 0;
                            const double from = g[0] * a[k] + g[1] * shift + g[2] + more; /* at the crossing */
                            const double fall = -step * (g[0] * da + g[1] * dn);          /* per pixel outward */
                            /* One that hardly falls keeps the whole side or, already under 0 at the crossing, none. */
                            if (fall > NAPA_EDGE_FALL) keep[h] = from - fall * fabs(x - cross[k]);
                            else keep[h] = from > 0 ? HUGE_VAL : -HUGE_VAL, margin = fmin(margin, fabs(from));
                        }
                        const double room = (look ? end : c.settled + NAPA_EDGE_LEVEL_PX + c.settled) - d;
                        /* Only the next parallel edge bounds the scan; the segment's ends do at its first pixel. */
                        const int first = x == (int)cross[k] + (step > 0);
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
                        const double at = off / q.pace * NAPA_RESPONSE_STEPS;
                        const double short_by = (floor(at) + 0.5 - at) * walk.by_step;
                        const int e = RESPONSE_CENTRE + (int)floor(at);
                        margin = fmin(margin, fabs(at - floor(at + 0.5)));
                        const float *const entry[4] = {q.place[e], q.tilt[e], q.blur[e], q.gain[e]};
                        for (int g = 0; g < 4; g++) {
                            read[g] += (double)q.weight[e][g] * row[x];
                            for (int j = 0; j < 4 && (g == 0 || g < 3 ? g == 0 || sums : sums > 1); j++)
                                want[g][j] += entry[g][j] + (j == 1 ? short_by * entry[g][2] : 0);
                        }
                    }
                }
            }
            if (margin < 1e-3) continue;
            assert(got.level[0] == level[0] && got.level[1] == level[1] && got.count[0] == count[0]);
            assert(got.count[1] == count[1] && got.blocked == stop && got.cluttered == dirty);
            const four_floats sum[4] = {got.place, got.tilt, got.blur, got.gain};
            const four_floats by[4] = {got.place_by, got.tilt_by, got.blur_by, got.gain_by};
            float r[4], along[4];
            four_store(r, got.read), four_store(along, got.along);
            for (int g = 0; g < 4; g++) {
                float v[4], v_by[4];
                four_store(v, sum[g]), four_store(v_by, by[g]);
                v[1] += v_by[2];
                worst = fmax(worst, fabs(r[g] - read[g]) / (255 * gain * gain));
                for (int j = 0; j < 4; j++) worst = fmax(worst, fabs(v[j] - want[g][j]) / (gain * gain));
            }
            worst = fmax(worst, fabs(along[2] - a[k] * want[0][2]) / (gain * gain * (1 + fabs(a[k]))));
            cases++, blocked += stop > 0, cluttered += dirty > 0, levels += count[0] > 0 && count[1] > 0;
        }
    }
    assert(cases > 3000 && blocked > 200 && cluttered > 40 && levels > 1000 && worst < 3e-7);
    state = saved;
    return cases;
}

/* A segment's chord is refused when it is shorter than 2 px or than its end margins, each the edge's reach
 * (NAPA_EDGE_SETTLED_SD blur sds, half the square pixel's extent across it and NAPA_EDGE_SETTLED_PX) plus
 * NAPA_EDGE_END_PX: against the segment's length from its homography, on sheared tags and blur sds 0 to 12 px. Whole
 * passes over a rendered tag at such blurs, and at 1e5 px, measure at most EDGE_MAX_STATIONS stations, none on a
 * refused segment, and raise no floating-point exception. An interior segment tag_edge_levelled refuses has on one side
 * no pixel that is both past the blur of its edge and short of the next one's. A table made for several segments'
 * directions serves the first of them, and in all at least 35000 of those after it. */
static int check_chords(const family_layout *L) {
    enum { W = 240 };
    static uint8_t img[W * W];
    static edge_row rows[EDGE_MAX_STATIONS];
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    edge_segment seg[EDGE_MAX_SEGMENTS];
    edge_run run[EDGE_MAX_SEGMENTS];
    int cases = 0, refused = 0, unlevelled = 0, shared = 0;
    for (int trial = 0; trial < 400; trial++) {
        edge_frame f;
        random_frame(&f, 0.3);
        tag_edge_template(L, (int)uniform(0, L->ncodes), f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const double sd = uniform(0, 12);
        edge_grid grid;
        tag_edge_grid(&f, &grid);
        for (int g = 0; g < nseg; g += 1 + trial % 3) {
            int left = 0;
            while (g + left + 1 < nseg && (seg[g + left + 1].line < 9) == (seg[g].line < 9)) left++;
            edge_resp_fast table;
            for (int k = 0; k <= left; k++) {
                const vec2 a = *tag_edge_node(grid.at, seg[g + k].line, seg[g + k].a0);
                const vec2 b = *tag_edge_node(grid.at, seg[g + k].line, seg[g + k].a1);
                const double dx = fabs(b.x - a.x), dy = fabs(b.y - a.y), length = vec_length(dx, dy);
                if (k == 0) tag_edge_table(&grid, &seg[g], left, dy / length, -dx / length, 1, 1, 0, &table);
                const int serves = fabs(table.skew - fmin(dx, dy) / length) <= NAPA_RESPONSE_SAME &&
                                   fabs(table.pace - fmax(dx, dy) / length) <= NAPA_RESPONSE_SAME_PACE;
                assert(k > 0 || serves);
                if (!serves) break;
                shared += k > 0;
            }
        }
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
            if (!made || tag_edge_outer(seg[g].line)) continue;
            const double shift = uniform(-1, 1);
            if (tag_edge_levelled(&c, shift)) continue;
            double reached = HUGE_VAL; /* how far inside the next edge's limit the first settled pixel lies, at best */
            for (int side = 0; side < 2; side++) {
                const double *to = c.keep[side][2], at = shift + (side ? -c.settled : c.settled);
                reached = fmin(reached, fmax(to[0] * c.from, to[0] * c.to) + to[1] * at + to[2]);
            }
            assert(reached < 1e-6), unlevelled++;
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
        const edge_pass pass = {{0, 0}, {sd * sd, sd * sd}, trial & 1 ? 1.5 : 1, 10, 130, 150, 1, NULL};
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
    assert(refused > 1000 && unlevelled > 1000 && shared > 35000);
    return cases;
}

/* Passes of tag_edge_measure and tag_edge_sharpen on the exact corners of rendered tags settle on the blur that made
 * them: on tags turned up to 0.15 rad from upright, blurred by sd 0.6-1.6 px along x and, independently, along y, each
 * axis' variance comes within 0.0035 px^2 of that of the render's Gaussian kernel across it (measured 0.0033). On
 * clipped ones (gain 1.6) the gain and the variances trade off, a higher gain reading much like wider edges below the
 * clip: started at gain 1.5, the gain settles 0.008-0.063 above true white's height over the clip,
 * (1.6 * 230 - 48) / (255 - 48), and the variances 0.001-0.101 px^2 above the kernel's (measured). */
static int check_sharpen_rendered(const family_layout *L) {
    enum { W = 240, R = 24 };
    static uint8_t img[W * W];
    static edge_row rows[EDGE_MAX_STATIONS];
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    double unclipped = 0, gain_over[2] = {HUGE_VAL, -HUGE_VAL}, wider[2] = {HUGE_VAL, -HUGE_VAL};
    const uint64_t saved = state;
    state = seed;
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
                          0.5 * (black + white), black + NAPA_EDGE_CLEAN * (white - black), 1, NULL};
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
    assert(unclipped < 0.0035 && gain_over[0] > 0 && gain_over[1] < 0.07 && wider[0] > 0 && wider[1] < 0.12);
    state = saved;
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
    assert(!fit_tag_edges(L, &im, &crossed, 0, 255, 20, 2, 0, &tile_buffer, corner, &fit_noise)), cases++;
    assert(!fit_check(L, &plain, &crossed, 0, 255, 20, 2, corner, NULL, NULL)), cases++;
    assert(!fetestexcept(FE_DIVBYZERO | FE_INVALID));
    return cases;
}

/* What clipping leaves of a tag's contrast, and a picture clipped whole: with no pixel left to read, its fit divides by
 * none and is refused. */
static int check_clipped(const family_layout *L) {
    enum { W = 96 };
    static uint8_t img[W * W];
    static const double V[3] = {0.9, 0, 0.9};
    static const double levels[5][3] = {
        {30, 200, 200}, {-40, 200, 160}, {100, 300, 155}, {-40, 400, 255}, {260, 50, -5}}; /* dark, contrast, visible */
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const napa_detection d = {.corners = {20, 20, 60, 20, 60, 60, 20, 60}, .id = 5};
    edge_frame f;
    edge_segment seg[EDGE_MAX_SEGMENTS];
    vec2 norm[4], out[4];
    for (int k = 0; k < 5; k++) assert(fabs(blur_visible(levels[k][0], levels[k][1]) - levels[k][2]) < 1e-12);
    memset(img, 255, sizeof img);
    assert(tag_edge_frame(d.corners, &f, norm));
    f.lens = NULL;
    tag_edge_template(L, d.id, f.colour);
    const int nseg = tag_edge_segments(f.colour, seg);
    feclearexcept(FE_ALL_EXCEPT);
    for (int small = 0; small < 2; small++)
        assert(!fit_tag_blur(&f, &im, seg, nseg, &d, 254, 280, V, small, out, &fit_noise));
    assert(!fetestexcept(FE_DIVBYZERO | FE_INVALID));
    return 7;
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
        fit_tag_edges(L, &im, &d, 30, 230, 20, 1.0, 0, &tile_buffer, out, &fit_noise);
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
    assert(fit_tag_edges(L, &im, &d, 30, 230, 20, side_width(4.5), 0, &tile_buffer, out, &fit_noise));
    assert(!fit_tag_edges(L, &im, &d, 30, 230, 20, side_width(4.5), 1, &tile_buffer, out, &fit_noise));
    return 2;
}

/* The whole-tag fit on 300 sharp tags 24-34 px across, started from a blur of 0.9 px^2: the first steps overshoot to
 * covariances next to none, which NAPA_BLUR_LEAST keeps ones the next round can work with. 285 are kept, the worst
 * corner 0.086 px off; one round fewer costs 5 that would settle. */
static int check_small_sharp(const family_layout *L) {
    enum { W = 96 };
    static uint8_t img[W * W];
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1}, V[3] = {0.9, 0, 0.9};
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const uint64_t saved = state;
    double worst = 0;
    int kept = 0;
    state = seed;
    for (int trial = 0; trial < 300; trial++) {
        const double side = uniform(24, 34), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        napa_detection d = {(int)uniform(0, L->ncodes), 0, 0, {0}};
        double H[9];
        vec2 sq[4], norm[4], out[4];
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.1, 0.1)), y = 0.5 * side * (uy[k] + uniform(-0.1, 0.1));
            sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
            d.corners[2 * k] = sq[k].x + uniform(-0.1, 0.1), d.corners[2 * k + 1] = sq[k].y + uniform(-0.1, 0.1);
        }
        cell_map(sq, H);
        render_tag(L, d.id, H, img, W, W, 0, 0, 1);
        edge_frame f;
        edge_segment seg[EDGE_MAX_SEGMENTS];
        assert(tag_edge_frame(d.corners, &f, norm));
        f.lens = NULL;
        tag_edge_template(L, d.id, f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        if (!fit_tag_blur(&f, &im, seg, nseg, &d, 30, 230, V, 0, out, &fit_noise)) continue;
        kept++;
        for (int k = 0; k < 4; k++) worst = fmax(worst, vec_length(out[k].x - sq[k].x, out[k].y - sq[k].y));
    }
    state = saved;
    assert(kept >= 284 && worst < 0.09);
    return 300;
}

/* A very sharp tag's edges are fitted one by one from cells of 3 px; smaller ones go to the whole-tag fit. */
static int check_small_paths(const family_layout *L) {
    enum { W = 96 };
    static uint8_t img[W * W];
    static const double cells[4] = {2.9, 3.3, 3.5, 3.9};
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 4; k++) {
        const double low = 47.7 - 4 * cells[k], high = 47.7 + 4 * cells[k];
        const napa_detection d = {.corners = {low, low, high, low, high, high, low, high}, .id = 5};
        const vec2 sq[4] = {{low, low}, {high, low}, {high, high}, {low, high}};
        double H[9];
        vec2 out[4];
        int path;
        cell_map(sq, H);
        render_tag(L, d.id, H, img, W, W, 0.3, 0.3, 1);
        assert(fit_check(L, &im, &d, 30, 230, 20, side_width(0.3), out, &path, NULL));
        assert(path == (cells[k] < 3 ? PATH_WHOLE : PATH_LINES));
    }
    return 4;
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
    fit_noise = -1;
    assert(fit_tag_edges_one(det, &im, &spec, &far, &fit_noise) && fit_noise == -1);
    assert(memcmp(far.corners, spec.from.corners, sizeof far.corners) == 0);
    spec.from.corners[0] = det->edge_specs[0].from.corners[0] + 0.2;
    napa_detection close = spec.from;
    assert(fit_tag_edges_one(det, &im, &spec, &close, &fit_noise) && fit_noise > 0);
    assert(memcmp(close.corners, spec.from.corners, sizeof close.corners) != 0);
    napa_destroy(det);
    return 2;
}

/* The lens fit (lens_fits) at three barrel lenses. With the lens the sides' bow costs nothing; without it the
 * straightness gates refuse most tags whose sides bow 0.16 px and all at 0.28 px, and the whole-tag fit, which assumes
 * straight sides, is not tried. Measured bow, fits with the lens and their worst corner error, fits without it and
 * refusals there by the straightness gates: k1 -0.02: 0.020 px, 6 fits, 0.0272 px, 6, 0 refused; k1 -0.12: 0.164 px,
 * 6, 0.0085 px, 1, 5; k1 -0.22: 0.279 px, 6, 0.0048 px, 0, 6. */
static int check_lens_bow(const family_layout *L) {
    static const double ks[3] = {-0.02, -0.12, -0.22}, bows[3][2] = {{0.015, 0.025}, {0.15, 0.17}, {0.27, 0.29}};
    static const double worsts[3] = {0.028, 0.009, 0.005};
    static const int want[3][3] = {{6, 6, 0}, {6, 0, 6}, {6, 0, 6}};
    const uint64_t saved = state;
    state = seed;
    for (int i = 0; i < 3; i++) {
        double bow, worst;
        int counts[3];
        lens_fits(L, ks[i], 1, 0, &bow, &worst, counts);
        assert(bow > bows[i][0] && bow < bows[i][1] && worst < worsts[i]);
        assert(counts[0] == want[i][0] && counts[1] == want[i][1] && counts[2] == want[i][2]);
    }
    /* Corners 0.7 px off: a lens may put them there, so with it NAPA_EDGE_MOVE_PX holds and all 6 are
     * fitted (0.0057 px); without it blur sets the limit, on sharp edges a lower one, and none is. */
    double bow, worst;
    int counts[3];
    lens_fits(L, -0.02, 0, 0.7, &bow, &worst, counts);
    assert(counts[0] == 6 && counts[1] == 0 && worst < 0.006);
    state = saved;
    return 18;
}

/* The whole fit on batches of 6 rendered tags (fit_error), from a fixed seed: the rendered tags do not depend on the
 * checks above. The given corners are 0.15 px off at random and up to 0.21 px off in all; each bound sits just above
 * the measured worst corner error of the fits kept, written beside it. */
static void check_recovery(const family_layout *L) {
    fit_stats st;
    state = seed;
    /* The edge-line fit: sharp, blurred, clipped (gains 1.3 to 2.3: true white 1.2 to 2.7 times the clip's height
     * over black), and with every corner a further 0.3 px off. */
    static const double kept[6][4] = {{0, 1, 0, 0.0062},     /* sigma, gain, shift, bound: 0.0055 */
                                      {1.2, 1, 0, 0.0054},   /* 0.0051 */
                                      {1.0, 1.6, 0, 0.041},  /* 0.0401 */
                                      {1.0, 1.3, 0, 0.0056}, /* 0.0050 */
                                      {1.0, 2.3, 0, 0.0066}, /* 0.0062 */
                                      {1.0, 1, 0.3, 0.0064}}; /* 0.0054 */
    for (int k = 0; k < 6; k++) {
        st = fit_error(L, kept[k][0], kept[k][1], 0, kept[k][2], 0);
        assert(st.fits == 6 && st.paths[PATH_LINES] == 6 && st.worst < kept[k][3]);
    }
    /* Under clipped light the ordinary corners can be far off, and 0.7 px (0.80 px given) is recovered (0.0125 px).
     * Elsewhere blur sets how far, and on sharp edges it is refused, past NAPA_EDGE_MOVE_WIDTHS: 4 before the full
     * pass, 2 within NAPA_EDGE_EARLY_MOVE of the limit after it. */
    st = fit_error(L, 1.0, 1.3, 0, 0.7, 0);
    assert(st.fits == 6 && st.paths[PATH_LINES] == 6 && st.given > 0.7 && st.worst < 0.014);
    st = fit_error(L, 0, 1, 0, 0.7, 0);
    assert(st.fits == 0 && st.gates[GATE_EARLY_MOVE] == 4 && st.gates[GATE_MOVE] == 2);
    /* A payload painted grey leaves no interior edges; one payload row left leaves few, of one polarity across an
     * axis, and those tags are refused as covered (4), or as bowed (1) or misfitting (1) already on the coarse rows.
     * Noise of +-120 grey levels clutters the white margin, which refuses the whole-tag fit too. */
    st = fit_error(L, 0, 1, 1, 0, 0);
    assert(st.fits == 0 && st.gates[GATE_COVERED] == 6);
    st = fit_error(L, 1.0, 1, 2, 0, 0);
    assert(st.fits == 0 && st.gates[GATE_COVERED] + st.gates[GATE_EARLY_BOW] + st.gates[GATE_EARLY_MISFIT] == 6);
    st = fit_error(L, 1.0, 1, 0, 0, 120);
    assert(st.fits == 0 && st.gates[GATE_CLUTTER] == 6);
    /* Under noise of +-26 grey levels every fit is kept (24 of 24, worst 0.0700, 0.0706, 0.0939 and 0.0682 px per
     * batch). */
    for (int batch = 0; batch < 4; batch++) {
        st = fit_error(L, 1.0, 1, 0, 0, 26);
        assert(st.fits == 6 && st.worst < 0.096);
    }
    /* A payload printed 0.01 cell off the border's homography at its centre is fitted, its pull on the interior lines
     * putting the corners up to 0.0763 px off; at 0.05 cell its stations are left unexplained on the coarse rows (1) or
     * the corners unsupported by the outer sides' own stations (5). */
    plate_bump = 0.01, st = fit_error(L, 1.0, 1, 0, 0, 0);
    assert(st.fits == 6 && st.worst < 0.08);
    plate_bump = 0.05, st = fit_error(L, 1.0, 1, 0, 0, 0);
    assert(st.fits == 0 && st.gates[GATE_EARLY_MISFIT] + st.gates[GATE_SUPPORTED] == 6);
    plate_bump = 0;
    /* The whole-tag fit. Blur of sd 4.5 px is too wide for the edge-line fit to be tried (0.0137 px); at sd 2.5 the
     * edge-line fit keeps 4 and leaves 2 (one not tried, one refused as unlocated) to the whole-tag fit (0.0173 px). */
    st = fit_error(L, 4.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.gates[GATES] == 6 && st.worst < 0.0145);
    st = fit_error(L, 2.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_LINES] == 4 && st.gates[GATE_LOCATED] == 1 && st.gates[GATES] == 1);
    assert(st.worst < 0.018);
    /* Streaks of 7 px (on blur of sd 0.7) blur the edges along one direction: of the edge-line fits 3 are refused as
     * unlocated, and the whole-tag fit recovers them (0.0083 px over all 6). Streaks of 12 px are left to it alone
     * (0.0163 px). */
    streak_px = 7, st = fit_error(L, 0.7, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 3 && st.gates[GATE_LOCATED] == 3 && st.worst < 0.009);
    streak_px = 12, st = fit_error(L, 0.7, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.gates[GATES] == 6 && st.worst < 0.0175);
    streak_px = 0;
    /* Cameras whose curves span light e^3 and e^5 times the dark's are fitted (0.0200 and 0.0313 px). */
    camera_range = 3, st = fit_error(L, 4.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.worst < 0.021);
    camera_range = 5, st = fit_error(L, 4.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.worst < 0.033);
    /* Where white clips, the curve stands in for the clipping, and the fit is kept (0.0268 px). */
    camera_top = 255, st = fit_error(L, 4.5, 1, 0, 0, 0);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.worst < 0.027);
    camera_top = 230, camera_range = 0;
    /* So wide a blur leaves noise much say over the corners: +-15 grey levels put them up to 0.3856 px off, and +-40
     * are refused by NAPA_BLUR_RESIDUAL. */
    st = fit_error(L, 4.5, 1, 0, 0, 15);
    assert(st.fits == 6 && st.paths[PATH_WHOLE] == 6 && st.worst < 0.4);
    st = fit_error(L, 4.5, 1, 0, 0, 40);
    assert(st.fits == 0);
}

/* The turned tile of tags of 6-220 px across, some past the image's border: every pixel it holds is the image's, it holds
 * what lies within 4 px of the corners, and tag_edge_rows takes from it the rows it covers and gathers the others. */
static int check_tile(void) {
    enum { W = 290, H = 260, STRIDE = 301 };
    static uint8_t img[H * STRIDE];
    const image_view im = {img, W, H, STRIDE, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const uint64_t saved = state;
    byte_buffer own = {NULL, 0};
    int held = 0, passed = 0, over = 0;
    for (int i = 0; i < H * STRIDE; i++) img[i] = (uint8_t)uniform(0, 256);
    for (int trial = 0; trial < 600; trial++) {
        const double cx = uniform(-10, W + 10), cy = uniform(-10, H + 10), half = uniform(3, 110), sd = uniform(0.2, 3);
        const double turn = uniform(-3.2, 3.2), c = half * cos(turn), s = half * sin(turn);
        const double q[8] = {cx - c + s, cy - s - c, cx + c + s, cy + s - c, cx + c - s, cy + s + c, cx - c - s, cy - s + c};
        edge_tile tile;
        tag_edge_turn(&im, q, sd, &own, &tile);
        if (tile.p == NULL) {
            over++;
            continue;
        }
        assert(tile.x0 >= 0 && tile.y0 >= 0 && tile.x1 <= W && tile.y1 <= H && own.capacity <= EDGE_TILE_BYTES);
        for (int k = 0; k < 4; k++) {
            const double x = fmin(fmax(q[2 * k], 0), W - 1), y = fmin(fmax(q[2 * k + 1], 0), H - 1);
            assert(x >= tile.x0 && x < tile.x1 && y >= tile.y0 && y < tile.y1);
        }
        for (int x = tile.x0; x < tile.x1; x++)
            for (int y = tile.y0; y < tile.y1; y++)
                assert(tile.p[(x - tile.x0) * tile.stride + y - tile.y0] == img[y * STRIDE + x]);
        const edge_pass pass = {.tile = &tile};
        const edge_walk walk = {.last = H - 1};
        const edge_reach reach = {.below = {0}};
        for (int k = 0; k < 8; k++) {
            const int m = 1 + (int)uniform(0, EDGE_TOGETHER), every = 1 + (int)uniform(0, 3);
            const int j0 = (int)uniform(0, W - (m - 1) * every), lo = (int)uniform(-8, H - 60), hi = lo + 50;
            const int covered = j0 >= tile.x0 && j0 + (m - 1) * every < tile.x1 && lo >= tile.y0 && hi < tile.y1;
            uint8_t strip[EDGE_TOGETHER * EDGE_STRIP];
            const uint8_t *at[EDGE_TOGETHER];
            tag_edge_rows(&im, &pass, 0, j0, every, m, lo, hi, &walk, &reach, 0, strip, at);
            for (int r = 0; r < m; r++) {
                const int gathered = at[r] >= strip && at[r] < strip + sizeof strip;
                assert(gathered == !covered);
                for (int i = lo; covered && i <= hi; i++) assert(at[r][i - lo] == img[i * STRIDE + j0 + r * every]);
            }
            if (covered) held++;
            else passed++;
        }
    }
    free(own.p);
    state = saved;
    assert(held > 300 && passed > 500 && over > 10);
    return held + passed;
}

/* tag_edge_gain_search and edge_gain_resp_make against the five-call tag_edge_measure reference: bit-identical
 * response tables, per-trial scatter and weight, and chosen (gain, blur) across orientations, sizes, coarse steps,
 * symmetric and asymmetric initial blurs, and both unlensed and lensed frames. */
static int check_gain_search(const family_layout *L) {
    static const double gains[5] = {1.0, 1.2, 1.5, 1.9, 2.5};
    int cases = 0;
    for (int trial = 0; trial < 200; trial++) {
        const double ang = uniform(-3.2, 3.2), nx = cos(ang), ny = sin(ang);
        const double blur_v = uniform(NAPA_EDGE_MIN_BLUR, 3.0);
        edge_response_base base;
        edge_response_base_make(&base, nx, ny, blur_v);
        edge_gain_resp4 got4;
        edge_gain_resp4_make(&got4, &base, gains + 1);
        for (int g = 0; g < 5; g++, cases++) {
            edge_response want;
            edge_response_make(&want, nx, ny, blur_v, gains[g], 1);
            edge_gain_resp got;
            edge_gain_resp_make(&got, &base, gains[g]);
            assert(got.clipped == (gains[g] > 1) && base.pace == want.pace && base.range == want.range);
            assert(memcmp(&got.info, &want.info, sizeof got.info) == 0);
            if (g > 0) assert(memcmp(&got4.info[g - 1], &want.info, sizeof got4.info[0]) == 0);
            for (int i = -1 - base.n; i <= base.n; i++) {
                const int e = RESPONSE_CENTRE + i, ph = e & (NAPA_RESPONSE_STEPS - 1), sl = e / NAPA_RESPONSE_STEPS;
                const float *w = want.weight[e], *p = want.place[e];
                assert(memcmp(&got.w0[ph][sl], &w[0], sizeof(float)) == 0);
                assert(memcmp(&got.w1[ph][sl], &w[1], sizeof(float)) == 0);
                const float l_prod = got.lit[ph][sl] * got.w0[ph][sl];
                assert(memcmp(&l_prod, &p[1], sizeof(float)) == 0);
                if (g > 0) {
                    assert(memcmp(&got4.w[ph][sl][0][g - 1], &w[0], sizeof(float)) == 0);
                    assert(memcmp(&got4.w[ph][sl][1][g - 1], &w[1], sizeof(float)) == 0);
                    assert(memcmp(&got4.lit[ph][sl][g - 1], &got.lit[ph][sl], sizeof(float)) == 0);
                }
            }
        }
    }
    enum { W = 240 };
    static uint8_t img[W * W];
    static edge_row rows[EDGE_MAX_STATIONS];
    static const double ux[4] = {-1, 1, 1, -1}, uy[4] = {-1, -1, 1, 1};
    const image_view im = {img, W, W, W, 0, NULL, 0, 0, 0, 0, 0, 0, 0};
    const uint64_t saved = state;
    int picked_gt1 = 0, picked_eq1 = 0, exact = 0; /* exact: tags whose lens no cubic stands for */
    state = seed ^ 0x51a7u;
    for (int trial = 0; trial < 160; trial++, cases++) {
        const int id = (int)uniform(0, L->ncodes);
        const double sigma = uniform(0.1, 1.8), gain = trial % 5 == 0 ? 1.0 : uniform(1.1, 2.8);
        const double side = uniform(48, 150), turn = uniform(-3.2, 3.2), c = cos(turn), s = sin(turn);
        double H[9], q[8];
        vec2 sq[4], norm[4];
        for (int k = 0; k < 4; k++) {
            const double x = 0.5 * side * (ux[k] + uniform(-0.2, 0.2)), y = 0.5 * side * (uy[k] + uniform(-0.2, 0.2));
            sq[k] = (vec2){W / 2 + c * x - s * y, W / 2 + s * x + c * y};
            q[2 * k] = sq[k].x, q[2 * k + 1] = sq[k].y;
        }
        cell_map(sq, H);
        render_tag(L, id, H, img, W, W, sigma, sigma, gain);
        edge_frame f;
        edge_segment seg[EDGE_MAX_SEGMENTS], outer_seg[EDGE_MAX_SEGMENTS];
        const napa_lens lens = {NAPA_LENS_FISHEYE, 100, 100, uniform(-80, W + 80), uniform(-80, W + 80), 0,
                                {-0.12, 0.08, -0.04, 0.01}, 0, 0, NULL, NULL};
        lens_frame lf;
        vec2 plane[4];
        const int bent = trial >= 40 && lens_frame_build(&lens, sq, &lf, plane);
        for (int k = 0; bent && k < 4; k++) q[2 * k] = plane[k].x, q[2 * k + 1] = plane[k].y;
        assert(tag_edge_frame(q, &f, norm));
        f.lens = NULL;
        if (bent) tag_edge_through(&f, &lf, NULL), exact += f.reach < 0;
        tag_edge_template(L, id, f.colour);
        const int nseg = tag_edge_segments(f.colour, seg);
        const int outer = tag_edge_longer(seg, nseg, 9, outer_seg);
        const double black = 30 * gain, white = fmin(230 * gain, 255);
        const double b0 = trial & 1 ? NAPA_EDGE_START_BLUR : uniform(0.05, 1.5);
        const double b1 = trial & 2 ? NAPA_EDGE_START_BLUR : uniform(0.05, 1.5);
        edge_pass p_want = {{0, 0}, {b0, b1}, 1, 10, 0.5 * (black + white), black + NAPA_EDGE_CLEAN * (white - black), 1,
                            NULL};
        edge_pass p_got = p_want;
        const int coarse = 1 + trial % 4;
        edge_pass tr = p_want, best = p_want;
        tr.every = coarse;
        double least = HUGE_VAL;
        edge_run run[EDGE_MAX_SEGMENTS];
        edge_blur blur[2];
        edge_grid grid;
        tag_edge_grid(&f, &grid);
        for (int k = 0; k < 5; k++) {
            if (k > 0) tr.gain = gains[k], tr.blur[0] = tr.blur[1] = NAPA_EDGE_START_BLUR;
            memset(blur, 0, sizeof blur);
            edge_resp_fast table;
            for (int g = 0; g < outer; g++) { /* no table made for more than one side's direction, as the search's */
                const int axis = outer_seg[g].line >= 9;
                if (g == 0 || axis != (outer_seg[g - 1].line >= 9)) table.skew = table.pace = -1;
                tag_edge_stations(&f, &grid, &im, &outer_seg[g], 0, &tr, &table, &blur[axis], &run[g], rows);
            }
            const double wt = blur[0].weight + blur[1].weight;
            if (!(wt > 0)) continue;
            const double sc = (blur[0].scatter + blur[1].scatter) / wt;
            if (sc < least) least = sc, best = tr;
        }
        p_want.gain = best.gain, p_want.blur[0] = best.blur[0], p_want.blur[1] = best.blur[1];
        tag_edge_gain_search(&f, &grid, &im, outer_seg, outer, &p_got, coarse);
        assert(memcmp(&p_got.gain, &p_want.gain, sizeof p_got.gain) == 0);
        assert(memcmp(p_got.blur, p_want.blur, sizeof p_got.blur) == 0);
        picked_gt1 += p_got.gain > 1;
        picked_eq1 += p_got.gain == 1;
    }
    state = saved;
    assert(picked_gt1 > 40 && picked_eq1 > 12 && exact > 40);
    return cases;
}

int main(void) {
    napa_detector *det = napa_create();
    assert(det != NULL);
    const family_layout *L = &det->fam;
    const int templates = check_templates(L), area = check_normal(), eight = check_eight() + check_pairs();
    const int response = check_edge_response() + check_response_set();
    const int power = check_blur_power(), tone = check_blur_tone(), light = check_blur_light(L);
    const int accumulate = check_blur_accumulate(), sharpen = check_sharpen(), jacobian = check_jacobian();
    const int normal = check_equations(), misfit = check_explained() + check_guards(), support = check_support();
    const int agreement = check_disagreement(), located = check_located(), rays = check_lens_rays();
    const int guards = check_weigh() + check_step() + check_prior() + check_occluded_side() + check_mirrors() +
                       check_crossing_direction() + check_width_floor() + check_solve_behind() + check_lens_fold() +
                       check_lens_cubic() + check_chord_curve() + check_cubic_ends() + check_anchor_kept() + check_blur_places(L) +
                       check_sample_bounds() + check_covered() + check_blur_start() + check_blur_spread();
    const int eligibility = check_eligibility(), reads = check_reads(L), chords = check_chords(L);
    const int crossed = check_rows(L), tiles = check_tile(), settle = check_sharpen_rendered(L);
    const int sharp = check_small_sharp(L) + check_small_paths(L);
    const int degenerate = check_degenerate(L) + check_clipped(L) + check_image_border(L) + check_curved_whole(L) +
                           check_curved_near(L);
    const int probes = check_width_probes(L) + check_width_scale(L) + check_lens_straight(L) + check_min_contrast(L) +
                       check_lens_unmapped(L) + check_lens_stretch(L) + check_fresh_table(L);
    const int soft = check_soft_candidates(L), bowed = check_lens_bow(L), gain_s = check_gain_search(L);
    check_recovery(L);
    napa_destroy(det);
    printf("tag edge fit: %d templates, %d normal, %d eight, %d response, %d power, %d tone, %d blur light, "
           "%d accumulate, %d sharpen, %d settle, %d jacobian, %d normal, %d misfit, %d support, %d agreement, "
           "%d located, %d lens ray, %d guard, %d eligibility, %d read, %d row, %d tile, %d chord, %d probe, "
           "%d degenerate, %d soft, %d bowed, %d small sharp, %d gain search cases, recovery and gates passed\n",
           templates, area, eight, response, power, tone, light, accumulate, sharpen, settle, jacobian, normal, misfit,
           support, agreement, located, rays, guards, eligibility, reads, crossed, tiles, chords, probes, degenerate,
           soft, bowed, sharp, gain_s);
    return 0;
}
