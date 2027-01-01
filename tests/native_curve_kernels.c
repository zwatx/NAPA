/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

/* Fit both means and sum squared residuals independently for every split. */
static int profile_residual_oracle(const uint32_t p[11], double min_drop, int *chosen_split) {
    const double unit = 16777216.0;
    double least = INFINITY;
    *chosen_split = -1;
    for (int split = 1; split < 11; split++) {
        double white = 0, black = 0;
        for (int i = 0; i < split; i++) white += p[i] / unit;
        for (int i = split; i < 11; i++) black += p[i] / unit;
        white /= split;
        black /= 11 - split;
        if (white <= black || white - black < min_drop / unit) continue;
        double residual = 0;
        for (int i = 0; i < 11; i++) {
            double error = p[i] / unit - (i < split ? white : black);
            residual += error * error;
        }
        if (residual < least) least = residual, *chosen_split = split;
    }
    if (*chosen_split < 0) return -1;
    int peak = -1;
    int64_t largest = INT64_MIN;
    for (int j = 1; j < 10; j++) {
        if (!(j == *chosen_split || j + 1 == *chosen_split)) continue;
        int64_t derivative = (int64_t)p[j - 1] - p[j + 1];
        if (derivative > largest) largest = derivative, peak = j;
    }
    return peak;
}

static int check_profile_against_residuals(const int values[11], double min_g, int *split) {
    uint32_t p[11];
    for (int i = 0; i < 11; i++) p[i] = (uint32_t)values[i] * UINT32_C(16777216);
    int expected = profile_residual_oracle(p, min_g, split);
    int actual = initial_plateau_peak(p, 11, min_g);
    assert(actual == expected);
    return actual;
}

static void check_initial_plateau_peak(void) {
    const double unit = 16777216.0;
    int p[11], split;
    /* Both end splits have only one adjacent central derivative. */
    for (int i = 0; i < 11; i++) p[i] = i == 0 ? 140 : 100;
    assert(check_profile_against_residuals(p, 10 * unit, &split) == 1 && split == 1);
    for (int i = 0; i < 11; i++) p[i] = i == 10 ? 100 : 140;
    assert(check_profile_against_residuals(p, 10 * unit, &split) == 9 && split == 10);

    /* Only splits 3 and 10 have positive drops. Their squared scores round
     * to the same double, so split 3 must win even if split 10 is tried first. */
    uint32_t tied[11];
    for (int i = 0; i < 11; i++) tied[i] = UINT32_C(1) << 31;
    tied[2] += 206230862;
    tied[3] -= 206230862;
    tied[9] += 133121449;
    tied[10] -= 133121449;
    assert(initial_plateau_peak(tied, 11, 0) == 2);

    /* Splits 3 and 7 score one unit in the last place apart and 7 is larger. Multiplying by a rounded reciprocal
     * instead of dividing makes them equal, and the tie then goes to split 3. */
    const uint32_t near_tie[11] = {2443378689, 2455857724, 2455857724, 1817535743, 2163537562, 2164265173,
                                   2517720235, 1898934713, 1898934713, 1900636030, 1905661822};
    assert(initial_plateau_peak(near_tie, 11, 0) == 7);

    /* Equality passes; one fixed-point unit above the measured step does not. */
    for (int i = 0; i < 11; i++) p[i] = i < 6 ? 140 : 100;
    assert(check_profile_against_residuals(p, 40 * unit, &split) == 5 && split == 6);
    assert(check_profile_against_residuals(p, 40 * unit + 1, &split) == -1);

    /* A strong plateau fit does not bypass the caller's derivative-strength gate.
     * In particular, split1 must not borrow the stronger nonadjacent derivative2. */
    const int boundary[11] = {197, 74, 195, 19, 185, 125, 127, 125, 149, 92, 97};
    int peak = check_profile_against_residuals(boundary, 10 * unit, &split);
    assert(split == 1 && peak == 1);
    assert((boundary[peak - 1] - boundary[peak + 1]) * unit < 10 * unit);
    for (int i = 0; i < 11; i++) p[i] = 140 - 4 * i;
    peak = check_profile_against_residuals(p, 20 * unit, &split);
    assert(peak >= 1 && (p[peak - 1] - p[peak + 1]) * unit < 20 * unit);

    for (int i = 0; i < 11; i++) p[i] = 100;
    assert(check_profile_against_residuals(p, 10 * unit, &split) == -1);
    for (int i = 0; i < 11; i++) p[i] = i < 6 ? 100 : 140;
    assert(check_profile_against_residuals(p, 10 * unit, &split) == -1);

    /* General profiles exercise the objective, not a universal notch-rejection rule. */
    uint32_t state = UINT32_C(0x12345678);
    for (int trial = 0; trial < 512; trial++) {
        for (int i = 0; i < 11; i++) {
            state = UINT32_C(1664525) * state + UINT32_C(1013904223);
            p[i] = (int)(state >> 24);
        }
        (void)check_profile_against_residuals(p, (trial % 4 + 1) * 5 * unit, &split);
    }
}

static void check_x_corners(void) {
    uint8_t pixels[64 * 64];
    image_view view = {pixels, 64, 64, 64, 0, NULL};
    for (int turn = 0; turn < 4; turn++) for (int phase = 0; phase < 4; phase++) {
        const double angle = 0.3 * turn, tx = 31 + 0.25 * phase, ty = 32.75 - 0.25 * phase;
        /* Gaussian-blurred crossing of two orthogonal edges, integrated over each pixel.
         * Its intersection is (tx, ty), independently of the gradient fit under test. */
        for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
            double sum = 0;
            for (int sy = 0; sy < 4; sy++) for (int sx = 0; sx < 4; sx++) {
                double ox = x + (sx + 0.5) / 4 - 0.5 - tx, oy = y + (sy + 0.5) / 4 - 0.5 - ty;
                double u = cos(angle) * ox + sin(angle) * oy, v = -sin(angle) * ox + cos(angle) * oy;
                sum += 127.5 + 110 * erf(u / (sqrt(2.0) * 0.7)) * erf(v / (sqrt(2.0) * 0.7));
            }
            pixels[y * 64 + x] = (uint8_t)floor(sum / 16 + 0.5);
        }
        for (int invert = 0; invert < 2; invert++) for (int start = 0; start < 4; start++) {
            double x = tx + (start & 1 ? 0.8 : -0.8), y = ty + (start & 2 ? 0.8 : -0.8);
            view.invert = invert;
            assert(refine_x_corner(&view, &x, &y));
            assert(hypot(x - tx, y - ty) < 0.1);
        }
    }
    /* Flat patches and a lone edge do not determine a corner, and must leave the input unchanged. */
    view.invert = 0;
    for (int edge = 0; edge < 2; edge++) {
        for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++)
            pixels[y * 64 + x] = (uint8_t)(edge && x < 32 ? 0 : 255);
        double x = 31.5, y = 32.5;
        assert(!refine_x_corner(&view, &x, &y));
        assert(x == 31.5 && y == 32.5);
    }
}

/* Analytic blurred edges: the unseen profile entries are deliberately unrelated to the image.
 * They cannot affect a supported crossing, its balance correction, or its derivative weight. */
static void check_observed_profiles(void) {
    const image_view im = {.w = 64, .h = 64};
    const vec2 bases[4] = {{2.2, 32}, {60.8, 32}, {32, 2.2}, {32, 60.8}};
    const vec2 normals[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const double step = 10.0 / 14;
    for (int side = 0; side < 4; side++) for (int phase = -2; phase <= 2; phase++) {
        const double truth = phase * 0.2;
        double first_position = 0, first_weight = 0;
        for (int poison = 0; poison < 2; poison++) {
            uint32_t prof[15];
            for (int j = 0; j < 15; j++) {
                const double o = -5 + j * step;
                const double x = bases[side].x + normals[side].x * o, y = bases[side].y + normals[side].y * o;
                double value = 20 + 100 * erfc((o - truth) / (sqrt(2.0) * 0.8));
                if (x < 0 || y < 0 || x > 63 || y > 63) value = ((j + poison) & 1) ? 255 : 0;
                prof[j] = (uint32_t)(value * 16777216.0 + 0.5);
            }
            double position, weight;
            assert(observed_profile_edge(&im, prof, 15, bases[side], normals[side], 5, step, 120, 20,
                                         &position, &weight));
            assert(fabs(position - truth) < 0.04 && weight > 0);
            if (!poison) first_position = position, first_weight = weight;
            else assert(position == first_position && weight == first_weight);
        }
    }
    uint32_t prof[11];
    for (int j = 0; j < 11; j++) prof[j] = (uint32_t)((20 + 100 * erfc((j - 5) / sqrt(2.0))) * 16777216.0 + 0.5);
    double position, weight;
    /* A boundary pixel is observed, but a bracket without the symmetric balance window is insufficient. */
    assert(sample_is_observed(&im, 63, 32));
    assert(!observed_profile_edge(&im, prof, 11, (vec2){63, 32}, (vec2){-1, 0}, 5, 1, 120, 20, &position, &weight));
    assert(observed_profile_edge(&im, prof, 11, (vec2){62, 32}, (vec2){-1, 0}, 5, 1, 120, 20, &position, &weight));
    assert(position == 0);
    assert(!observed_profile_edge(&im, prof, 11, (vec2){64.5, 32}, (vec2){-1, 0}, 5, 1, 120, 20, &position, &weight));
    for (int j = 0; j < 11; j++) prof[j] = (uint32_t)((100 + erfc((j - 5) / sqrt(2.0))) * 16777216.0 + 0.5);
    assert(!observed_profile_edge(&im, prof, 11, (vec2){60.8, 32}, (vec2){-1, 0}, 5, 1, 101, 20, &position, &weight));
}

/* Independent order-statistic definition, including ties, for odd and even observed counts. */
static double visible_median_oracle(const double *values, int n) {
    double ranks[2] = {0, 0};
    for (int i = 0; i < n; i++) {
        int below = 0, equal = 0;
        for (int j = 0; j < n; j++) below += values[j] < values[i], equal += values[j] == values[i];
        const int wanted[2] = {(n - 1) / 2, n / 2};
        for (int k = 0; k < 2; k++) if (below <= wanted[k] && wanted[k] < below + equal) ranks[k] = values[i];
    }
    return 0.5 * (ranks[0] + ranks[1]);
}

static void check_visible_light(void) {
    napa_detector *det = napa_create();
    assert(det != NULL);
    const family_layout *L = &det->fam;
    uint8_t pixels[64 * 64];
    memset(pixels, 90, sizeof pixels);
    const image_view im = {pixels, 64, 64, 64, 0, NULL};
    const vec2 q[4] = {{-4, 13}, {36, 17}, {39, 57}, {-1, 54}};
    double H[9], border[64], ring[68], observed_black[64], observed_white[68];
    square_to_quad(q, H);
    edge_levels reference = {0};
    int odd_seen = 0;
    for (int poison = 0; poison < 2; poison++) {
        int bi = 0, wi = 0, nb = 0, nw = 0;
        const int W = L->width;
        for (int r = 0; r < W; r++) for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) {
            const vec2 pos = project(H, (c + 0.5) / L->cells, (r + 0.5) / L->cells);
            const double value = 20 * (1 + 0.001 * pos.x + 0.002 * pos.y);
            if (pos.x >= 0 && pos.y >= 0 && pos.x <= 63 && pos.y <= 63)
                observed_black[nb++] = border[bi++] = value;
            else border[bi++] = poison ? 255 : 0;
        }
        for (int group = 0; group < 2; group++) {
            const int begin = group ? 1 : 0, end = group ? W + 1 : W + 2;
            for (int i = begin; i < end; i++) for (int side = 0; side < 2; side++) {
                const double a = (i - 0.5) / L->cells, b = (side ? W + 0.5 : -0.5) / L->cells;
                const vec2 pos = project(H, group ? b : a, group ? a : b);
                const double value = 200 * (1 + 0.001 * pos.x + 0.002 * pos.y);
                if (pos.x >= 0 && pos.y >= 0 && pos.x <= 63 && pos.y <= 63)
                    observed_white[nw++] = ring[wi++] = value;
                else ring[wi++] = poison ? 255 : 0;
            }
        }
        odd_seen |= (nb & 1) || (nw & 1);
        edge_levels levels = {0};
        edge_light_model(L, H, q, ring, border, &levels, &im);
        assert(levels.has_model);
        assert(levels.black == visible_median_oracle(observed_black, nb));
        assert(levels.white == visible_median_oracle(observed_white, nw));
        for (int i = 0; i < 4; i++) {
            const double mid = levels.midpoint[0] + levels.midpoint[1] * (q[i].x - levels.cx) / levels.scale +
                               levels.midpoint[2] * (q[i].y - levels.cy) / levels.scale;
            assert(fabs(mid - 110 * (1 + 0.001 * q[i].x + 0.002 * q[i].y)) < 1e-8);
        }
        if (!poison) reference = levels;
        else {
            assert(levels.black == reference.black && levels.white == reference.white);
            for (int i = 0; i < 3; i++) assert(levels.midpoint[i] == reference.midpoint[i]);
        }
    }
    assert(odd_seen);
    /* An uninformative visible image must not retain an earlier clamped illumination model. */
    reference.model_family = L;
    reference.model_pending = reference.has_model = 1;
    refresh_edge_light(&im, q, &reference, 1);
    assert(!reference.has_model && !reference.model_pending && reference.black >= reference.white);
    /* Most virtual cells clamp onto the dark frame boundary, hiding the contrast of the three black
     * and five white cell centers actually visible in this corner. The visible fit uses those cells. */
    for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++)
        pixels[y * 64 + x] = (uint8_t)((x >= 62 || y >= 62) ? 0 : x >= 50 && y >= 50 ? 20 : 200);
    const vec2 mostly_outside[4] = {{50, 50}, {106, 50}, {106, 106}, {50, 106}};
    double aggregate_grid[256], aggregate_border[64], aggregate_black, aggregate_white;
    square_to_quad(mostly_outside, H);
    (void)read_border(L, &im, H, 0, aggregate_grid, aggregate_border, &aggregate_black, &aggregate_white, NULL);
    assert(aggregate_white <= aggregate_black);
    refresh_edge_light(&im, mostly_outside, &reference, 1);
    assert(reference.has_model && !reference.model_pending);
    assert(reference.black == 20 && reference.white == 200);
    napa_destroy(det);
}

/* Cover every above-floor pattern, including separated peaks and ties.
 * An initial plateau may select a different run from the first maximum. */
static void check_gradient_lobes(int K) {
    const uint32_t cutoff = UINT32_MAX / NAPA_LOBE_FLOOR_DIV;
    uint32_t g[REFINEMENT_PROFILE_POINTS + 1] = {0};
    /* Only interior gradients are initialized by the sampler. */
    g[0] = g[K - 1] = g[K] = UINT32_MAX;
    /* Zero floor, then a tie across the sign bit after a weaker run. */
    int start, end;
    g[1] = g[K - 2] = 1;
    gradient_lobe(g, K, 1, -1, &start, &end);
    assert(start == 1 && end == 1);
    g[1] = INT32_MAX;
    g[3] = g[5] = UINT32_C(0x80000000);
    gradient_lobe(g, K, g[3], -1, &start, &end);
    assert(start == 3 && end == 3);

    for (unsigned mask = 1; mask < (1u << (K - 2)); mask++) {
        int first = 0;
        for (int j = 1; j < K - 1; j++) {
            g[j] = mask & (1u << (j - 1)) ? cutoff + 1 : cutoff;
            if (!first && g[j] > cutoff) first = j;
        }
        assert(gradient_mask(g, K, cutoff) == (mask << 1));
        for (int peak = first; peak < K - 1; peak++) {
            if (g[peak] <= cutoff) continue;
            g[peak] = UINT32_MAX;
            for (int mode = 0; mode < 3; mode++) {
                /* Unique maximum, tied maximum, then the supplied plateau. */
                g[first] = (mode != 0 || peak == first) ? UINT32_MAX : cutoff + 1;
                int lo = mode == 1 ? first : peak, hi = lo, left, right;
                while (lo > 1 && g[lo - 1] > cutoff) lo--;
                while (hi < K - 2 && g[hi + 1] > cutoff) hi++;
                gradient_lobe(g, K, UINT32_MAX, mode == 2 ? peak : -1, &left, &right);
                assert(left == lo && right == hi);
            }
            g[first] = cutoff + 1;
            g[peak] = cutoff + 1;
        }
    }
}

/* Exercise unequal and empty margins. Weak samples in the middle
 * contribute to the reference line, but only weak ends force a retake. */
static void check_side_margins(void) {
    /* Compare with the original per-sample check, including positions
     * that round onto a margin. Drop each scheduled sample in turn. */
    const double margins[] = {0.09, 3.0 / 30.000000000000004};
    for (int k = 0; k < 2; k++) {
        const double margin = margins[k], dt = (1 - 2 * margin) / 20;
        for (int skip = 0; skip < 20; skip++) {
            int left = 0, right = 0, missed = 0;
            for (int i = 0; i < 20; i++) {
                const double t = margin + dt * (i + 0.5);
                if (i == skip) missed = t < NAPA_SIDE_MARGIN || t > 1 - NAPA_SIDE_MARGIN;
                else {
                    left += t < NAPA_SIDE_MARGIN;
                    right += t > 1 - NAPA_SIDE_MARGIN;
                }
            }
            assert(missed_end_sample(20, margin, dt, left, right) == missed);
        }
    }

    const double x[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const double y[8] = {0};
    double w[] = {1, 1, 1, 1, 1, 1, 1, 1};
    for (int first = 0; first <= 2; first++) {
        for (int end = 6; end <= 8; end++) {
            for (int i = 0; i < 8; i++) {
                w[i] = 0.25;
                const int broken = side_ends_broken(x, y, w, 8, first, end, (vec2){0, 0}, 1, 0, 0, 1, 8, 8);
                assert(broken == (i < first || i >= end));
                w[i] = 1;
            }
        }
    }
}

/* The top edge loses one end and must be resampled. Its dim half never
 * reaches the model midpoint, so only the bright half shifts outward. */
static void check_alternate_retake(void) {
    enum { W = 256 };
    uint8_t pixels[W * W];
    const image_view im = {.p = pixels, .w = W, .h = W, .stride = W};
    const vec2 square[4] = {{48, 48}, {208, 48}, {208, 208}, {48, 208}};
    for (int y = 0; y < W; y++) for (int x = 0; x < W; x++) {
        const double d = fmin(fmin(x - 48, 208 - x), fmin(y - 48, 208 - y));
        const double mix = fmax(0, fmin(1, 0.5 - d / 14));
        pixels[y * W + x] = (uint8_t)(20 + (x < 128 ? 86 : 212) * mix + 0.5);
    }
    for (int y = 26; y < 68; y++) memset(pixels + y * W + 56, 220, 9);
    edge_levels lv = {.white = 220, .black = 20, .has_model = 1, .scale = 160, .midpoint = {133, 0, 0}};
    vec2 plain[4], alt[4];
    double width;
    assert(fit_sides_alternate(&im, square, plain, 9.5, 9.5, 4, NAPA_FINAL_POINTS, &width, &lv, 8,
                               alt, NULL, NULL, NULL, NULL, NULL));
    assert(fabs(plain[0].y - 48) < 0.01 && fabs(plain[1].y - 48) < 0.01);
    assert(fabs(alt[0].y - 48) < 0.25 && alt[1].y < 47.5);

    vec2 plain_d[4], alt_d[4];
    edge_levels lv_d = lv;
    lv_d.defer_alt = 1;
    double width_d = 0;
    assert(fit_sides_alternate(&im, square, plain_d, 9.5, 9.5, 4, NAPA_FINAL_POINTS, &width_d, &lv_d, 8,
                               alt_d, NULL, NULL, NULL, NULL, NULL));
    assert(lv_d.alt_deferred && memcmp(plain_d, plain, sizeof plain) == 0 && width_d == width);
    assert(memcmp(alt_d, plain_d, sizeof plain_d) == 0);
}

/* Positive central differences allow alternating high and low samples.
 * Check the shortcut against a full search, including ties and both ends. */
static void check_lobe_crossings(void) {
    enum { K = REFINEMENT_PROFILE_POINTS };
    uint32_t p[K];
    for (int offset = -6; offset <= 6; offset++) {
        for (int j = 0; j < K; j++)
            p[j] = (uint32_t)(100 - 3 * j + (j % 2) * offset) << 24;
        for (int left = 1; left < K - 1; left++)
            for (int right = left; right < K - 1; right++)
                for (int j = left - 1; j <= right + 1; j++) {
                    for (int k = 0; k < K; k++) {
                        const double mid = p[k] + (k % 2) * 0.5;
                        for (int h = 0; h <= 1; h++) {
                            const double center = j + h * 0.5;
                            assert(lobe_crossing(p, K, left, right, mid, center) ==
                                   nearest_midpoint_crossing(p, K, left, right, mid, center));
                        }
                    }
                }
    }

    /* Uneven slopes with several falling edges near the same level. */
    const uint32_t uneven[K] = {UINT32_MAX, 250, 210, 230, 192, 220, 78, 196, 64, 80, 61, 65, 20, 12, 0};
    const double levels[] = {-1, 64, nextafter(64, INFINITY), 70, UINT32_MAX, INFINITY, NAN};
    const double centers[] = {-0.5, 0, 6.5, 8, nextafter(K - 1, 0), K - 1, NAN};
    for (size_t i = 0; i < sizeof levels / sizeof levels[0]; i++)
        for (size_t j = 0; j < sizeof centers / sizeof centers[0]; j++)
            assert(lobe_crossing(uneven, K, 1, K - 2, levels[i], centers[j]) ==
                   nearest_midpoint_crossing(uneven, K, 1, K - 2, levels[i], centers[j]));
}

/* The equal-area crossing as one plain Newton loop per profile. */
static double balanced_reference(const uint32_t *prof, int K, double step, double c, double mid) {
    const double h = 1.0 / step, start = c;
    for (int it = 0; it < 3; it++) {
        const double a = c - h, b = c + h;
        if (!(a >= 0) || !(b <= K - 1)) return start;
        const int ja = (int)a, jb = (int)b;
        const double fa = a - ja, fb = b - jb;
        const double pa = (double)prof[ja] + ((double)prof[ja + (ja < K - 1)] - (double)prof[ja]) * fa;
        const double pb = (double)prof[jb] + ((double)prof[jb + (jb < K - 1)] - (double)prof[jb]) * fb;
        double area = 0, x0 = a, v0 = pa;
        for (int j = ja + 1; j <= jb; j++) {
            area += 0.5 * (v0 + (double)prof[j] - 2 * mid) * (j - x0);
            x0 = j, v0 = (double)prof[j];
        }
        area += 0.5 * (v0 + pb - 2 * mid) * (b - x0);
        if (!(pa - pb > 0)) return start;
        const double move = area / (pa - pb);
        c += move;
        if (fabs(move) < 1e-3) break;
    }
    return fabs(c - start) < NAPA_BALANCE_MAX_MOVE * h ? c : start;
}

/* Batches of none, one, all and most profiles mix one, two and three Newton steps, windows of zero to several
 * samples, windows that leave the profile, flat or rising edges and non-finite starts and levels. Every crossing,
 * single or batched, must be the plain loop's double, and profiles left out of the batch must keep their value. */
static void check_balanced_crossings(void) {
    enum { K = REFINEMENT_PROFILE_POINTS, N = NAPA_SIDE_SAMPLES };
    static uint32_t prof[N][PROFILE_STRIDE];
    const double steps[] = {0.3, 0.6, 0.75, 1.0, 1.35, 2.5, 4.0};
    uint32_t seed = 2024;
    long cases = 0, steps3 = 0;
    for (int round = 0; round < 400; round++) {
        double c[N], mid[N], want[N];
        int pick[N], n = 0;
        const double step = steps[round % 7];
        for (int m = 0; m < N; m++) {
            seed = seed * 1664525u + 1013904223u;
            const double edge = 2 + (seed >> 8) % 1000 / 100.0, width = m % 4 ? 0.3 + (seed >> 20) % 400 / 100.0 : 0;
            for (int j = 0; j < K; j++) {
                double v = width > 0 ? 0.5 - atan((j - edge) / width) / 3.15 : j < edge ? 0.9 : 0.1;
                if (m % 5 == 1) v += ((int)((seed >> (j % 16)) % 64) - 32) / 400.0;
                if (m % 7 == 2 && j == (int)edge) v = 1.2 - v;
                prof[m][j] = (uint32_t)((v < 0 ? 0 : v > 1 ? 1 : v) * 4278190080.0);
            }
            if (m == 3) for (int j = 0; j < K; j++) prof[m][j] = j < 7 ? UINT32_MAX : 0;
            const double levels[] = {prof[m][(int)edge], 0.5 * ((double)prof[m][0] + prof[m][K - 1]), prof[m][0],
                                     prof[m][K - 1] + 1.0, 1.7e9, -1, INFINITY, NAN};
            c[m] = m % 31 == 30 ? (m % 2 ? NAN : -INFINITY) : -1.25 + (K + 1.5) * ((seed >> 12) % 4096) / 4096.0;
            mid[m] = levels[(m + round) % 8];
            want[m] = balanced_reference(prof[m], K, step, c[m], mid[m]);
            assert(memcmp(&want[m], &(double){balanced_crossing(prof[m], K, 1.0 / step, c[m], mid[m])},
                          sizeof want[m]) == 0);
            const int batch = round % 4, chosen = batch == 0 ? 0 : batch == 1 ? m == round % N : batch == 2 || m % 6 != 5;
            if (chosen) pick[n++] = m;
            else want[m] = c[m];
            double move = 0, next = 0, last = 0;
            steps3 += chosen && balance_step(prof[m], K, 1.0 / step, c[m], mid[m], &move) && !(fabs(move) < 1e-3) &&
                      balance_step(prof[m], K, 1.0 / step, c[m] + move, mid[m], &next) && !(fabs(next) < 1e-3) &&
                      balance_step(prof[m], K, 1.0 / step, c[m] + move + next, mid[m], &last);
        }
        balanced_crossings((const uint32_t (*)[PROFILE_STRIDE])prof, K, 1.0 / step, pick, n, mid, c);
        assert(memcmp(c, want, sizeof c) == 0);
        cases += N;
    }
    assert(steps3 > 0);
    printf("%ld balanced crossings match the plain Newton loop\n", cases);
}

int main(void) {
    check_balanced_crossings();
    check_gradient_lobes(INITIAL_PROFILE_POINTS);
    check_gradient_lobes(REFINEMENT_PROFILE_POINTS);
    check_lobe_crossings();
    check_side_margins();
    check_alternate_retake();
    check_observed_profiles();
    check_visible_light();
    check_initial_plateau_peak();
    check_x_corners();
    double px[48], py[48], wt[48];
    curve_side side;
    vec2 a = {0, 0}, b = {200, 0};
    for (int i = 0; i < 48; i++) {
        double u = -0.38 + 0.76 * (i + 0.5) / 48;
        px[i] = 200 * (u + 0.5);
        py[i] = 20 * u * u;
        wt[i] = 1;
    }
    fit_curve_side(&side, a, b, px, py, wt, 48);
    assert(side.qualified && fabs(side.c[2] - 20) < 1e-8);

    for (int i = 0; i < 48; i++) py[i] = 0.02 * ((i * 17) % 11 - 5);
    fit_curve_side(&side, a, b, px, py, wt, 48);
    assert(!side.qualified);
    for (int i = 0; i < 48; i++) py[i] = 3;
    fit_curve_side(&side, a, b, px, py, wt, 48);
    assert(!side.qualified);

    for (int i = 0; i < 48; i++) {
        double u = px[i] / 200 - 0.5;
        py[i] = 20 * u * u;
        wt[i] = i < 24 ? 1e-12 : 1;
    }
    fit_curve_side(&side, a, b, px, py, wt, 48);
    assert(!side.qualified); /* a nearly weightless half cannot support an extrapolated endpoint */
    for (int i = 0; i < 48; i++) wt[i] = 1;
    fit_curve_side(&side, a, b, px, py, wt, 11);
    assert(!side.qualified);

    curve_side sides[4];
    memset(sides, 0, sizeof sides);
    fit_curve_side(&sides[0], a, b, px, py, wt, 48);
    vec2 input[4] = {{0, 0}, {200, 0}, {200, 200}, {0, 200}}, result[4];
    double lx[4] = {100, 200, 100, 0}, ly[4] = {0, 100, 200, 100};
    double dx[4] = {1, 0, -1, 0}, dy[4] = {0, 1, 0, -1};
    assert(intersect_curves(sides, input, input, lx, ly, dx, dy, 1, result));
    /* The quadratic y=20*(x/200-0.5)^2 meets the unchanged vertical sides at y=5. */
    assert(fabs(result[0].y - 5) < 1e-6 && fabs(result[1].y - 5) < 1e-6 && result[2].y == 200);
    assert(!intersect_curves(sides, input, input, lx, ly, dx, dy, 0.1, result));
    dx[3] = 1; dy[3] = 0;
    assert(!intersect_curves(sides, input, input, lx, ly, dx, dy, 1, result));
    dx[3] = 0; dy[3] = -1;
    sides[0].c[2] = NAN;
    assert(!intersect_curves(sides, input, input, lx, ly, dx, dy, 1, result));
    puts("curved-edge numerical guard cases passed");
    return 0;
}
