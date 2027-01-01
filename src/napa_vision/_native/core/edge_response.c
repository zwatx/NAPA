/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* What a pixel near a straight light-to-dark edge reads, for tag_edges.c: the step averaged over the square pixel and
 * blurred by a Gaussian. Tables of constants and +, -, *, /, sqrt, fabs: the same on every platform. */

#define NAPA_RESPONSE_STEPS 8      /* table entries per pixel of a row */
#define NAPA_RESPONSE_HALF_PX 8    /* table half-length, px */
#define NAPA_RESPONSE_TAILS 3.2    /* blur sds past the square pixel where the response has settled (0.07%) */
#define NAPA_RESPONSE_SKEW 0.02    /* least |nx| or |ny|: the square's profile across the edge needs sloping sides */
#define NAPA_RESPONSE_SMOOTH 0.7   /* px: the filter's smoothing, which adds 0.25 px^2 of variance */

enum {
    RESPONSE_CENTRE = NAPA_RESPONSE_HALF_PX * NAPA_RESPONSE_STEPS * 3 / 2 + 8, /* a row's pixel is at least 0.7 px */
    RESPONSE_AT = 2 * RESPONSE_CENTRE,
    RESPONSE_SLOTS = RESPONSE_AT / NAPA_RESPONSE_STEPS /* entries per phase: RESPONSE_CENTRE is a multiple of 8 */
};

/* Gain-independent part of an edge response (for a given normal and blur), shared across clipped-light gain trials. */
typedef struct {
    float light[RESPONSE_CENTRE + 4], slope[RESPONSE_CENTRE + 4], filter[RESPONSE_CENTRE + 4];
    double range, info_base, skew, pace;
    int n;
} edge_response_base;

/* Compact response table for one gain trial (only filter, slope and clipped light, grouped by phase), plus a lazy
 * per-phase cache of pixel-independent place/tilt sums. */
typedef struct {
    float w0[NAPA_RESPONSE_STEPS][RESPONSE_SLOTS];
    float w1[NAPA_RESPONSE_STEPS][RESPONSE_SLOTS];
    float lit[NAPA_RESPONSE_STEPS][RESPONSE_SLOTS];
    int16_t c_light[NAPA_RESPONSE_STEPS], c_dark[NAPA_RESPONSE_STEPS];
    four_floats c_place[NAPA_RESPONSE_STEPS], c_tilt[NAPA_RESPONSE_STEPS];
    double info;
    int clipped;
} edge_gain_resp;

static NAPA_NOINLINE void edge_response_base_make(edge_response_base *b, double nx, double ny, double blur) {
    double p = fabs(nx), q = fabs(ny);
    if (p < q) {
        const double swap = p;
        p = q, q = swap;
    }
    b->skew = q, b->pace = p;
    if (q < NAPA_RESPONSE_SKEW) q = NAPA_RESPONSE_SKEW;
    const double sd = sqrt(blur), step = p / NAPA_RESPONSE_STEPS, inv = 1 / sd, k = 1 / (p * q);
    const double span = NAPA_RESPONSE_SMOOTH / step;
    const int smooth = (int)span + 1;
    const float back = (float)(smooth - span);
    double range = 0.5 * (p + q) + NAPA_RESPONSE_TAILS * sd;
    const double most = (RESPONSE_CENTRE - smooth - 8) * step;
    if (range > most) range = most;
    const int n = (int)(range / step) + 1, all = n + smooth + 1;
    enum { HALF = NAPA_RESPONSE_STEPS / 2 };
    float over[2][RESPONSE_CENTRE + 2 * HALF + 4], under[2][RESPONSE_CENTRE + 2 * HALF + 4];
    static const float four_steps[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    for (int i = -HALF; i <= all + HALF; i += 4)
        for (int side = 0; side < 2; side++) {
            const four_floats d = four_scaled(four_add(four_all((float)i), four_load(four_steps)), (float)step);
            const four_floats x = four_add(d, four_all((float)(side ? -0.5 * q : 0.5 * q)));
            four_floats density;
            const four_floats area = four_normal(four_scaled(x, (float)inv), &density);
            const four_floats g1 = four_add_scaled(four_mul(x, area), density, (float)sd);
            const four_floats twice_g2 = four_add_scaled(four_mul(x, g1), area, (float)blur);
            float(*to)[RESPONSE_CENTRE + 2 * HALF + 4] = side ? under : over;
            four_store(to[0] + (i + HALF), four_scaled(twice_g2, (float)(0.5 * k)));
            four_store(to[1] + (i + HALF), four_scaled(g1, (float)k));
        }
    for (int i = 0; i <= all; i += 4) {
        float *const to[2] = {b->light, b->slope};
        for (int c = 0; c < 2; c++) {
            const four_floats rise = four_sub(four_load(over[c] + i + 2 * HALF), four_load(under[c] + i + 2 * HALF));
            four_store(to[c] + i, four_sub(rise, four_sub(four_load(over[c] + i), four_load(under[c] + i))));
        }
    }
    double info = 0;
    for (int i = 0; i <= n; i++) {
        float ends = 0;
        for (int side = -1; side < 2; side += 2) {
            const int far = i + side * smooth, near = far - side;
            const float at_far = b->slope[far < 0 ? -1 - far : far], at_near = b->slope[near < 0 ? -1 - near : near];
            ends += at_far + back * (at_near - at_far);
        }
        b->filter[i] = 0.25f * (ends + 2 * b->slope[i]);
        info += 2 * (double)b->filter[i] * b->slope[i];
    }
    b->n = n, b->range = n * step, b->info_base = info * step;
}

static void edge_gain_resp_make(edge_gain_resp *r, const edge_response_base *b, double gain) {
    const int n = b->n;
    const float g = (float)gain;
    r->info = b->info_base * gain * gain, r->clipped = gain > 1;
    for (int p = 0; p < NAPA_RESPONSE_STEPS; p++) r->c_light[p] = -1, r->c_dark[p] = -1;
    for (int i = -1 - n; i <= n; i++) {
        const int j = i < 0 ? -1 - i : i, e = RESPONSE_CENTRE + i;
        const int ph = e & (NAPA_RESPONSE_STEPS - 1), slot = e / NAPA_RESPONSE_STEPS;
        const float lit = i < 0 ? b->light[j] : 1 - b->light[j], up = lit > 0 ? lit : 0;
        const int clips = gain > 1 && g * up > 1;
        const float l = clips ? 1 : gain > 1 ? g * up : lit, scale = clips ? 0 : g;
        r->w0[ph][slot] = scale * b->filter[j];
        r->w1[ph][slot] = scale * b->slope[j];
        r->lit[ph][slot] = l;
    }
}

/* What a pixel d px from an edge, toward its dark side, reads: light, 1 to 0, of true white over dark; slope, minus
 * its derivative in d; filter, the slope smoothed, the weight a pixel's residual gets in the edge's position; and
 * spread and lift, the light's derivatives in the blur variance and in the gain. gain > 1 models light that clips: true
 * white is `gain` times the brightest level recorded, 1. Entry RESPONSE_CENTRE + j is for d = (j + 1/2) step,
 * NAPA_RESPONSE_STEPS of them to a pixel of the row, so that a row's pixels all lie the same way past their entries.
 * Entries hold what the sums over pixels need, already multiplied: weight is (filter, slope, spread, lift), to go with
 * the readings; and place, tilt, blur and gain are the filter's, slope's, spread's and lift's products with (1, light,
 * slope), and in the last lane nothing, spread lift, spread^2 and lift^2. */
typedef struct {
    float weight[RESPONSE_AT][4], place[RESPONSE_AT][4], tilt[RESPONSE_AT][4], blur[RESPONSE_AT][4],
        gain[RESPONSE_AT][4];
    double range, info; /* |d| the table covers, px; unclipped sum of filter * slope over pixels 1 px apart in d */
    double skew, pace;  /* the smaller and the larger of |nx|, |ny| it was made for */
} edge_response;

/* For an edge with unit normal (nx, ny) under Gaussian blur of variance `blur`, px^2. The square pixel's profile
 * across the edge is a trapezoid; the light is its double integral against the normal distribution, a second
 * difference of G2(x) = integral of G1, G1 of the distribution. sums as edge_walk's: which products to make. */
static void edge_response_make(edge_response *r, double nx, double ny, double blur, double gain, int sums) {
    double p = fabs(nx), q = fabs(ny);
    if (p < q) {
        const double swap = p;
        p = q, q = swap;
    }
    r->skew = q, r->pace = p;
    if (q < NAPA_RESPONSE_SKEW) q = NAPA_RESPONSE_SKEW;
    const double sd = sqrt(blur), step = p / NAPA_RESPONSE_STEPS, inv = 1 / sd, k = 1 / (p * q);
    const double span = NAPA_RESPONSE_SMOOTH / step; /* the filter's smoothing in entries, between two of them */
    const int smooth = (int)span + 1;
    const float back = (float)(smooth - span);
    double range = 0.5 * (p + q) + NAPA_RESPONSE_TAILS * sd;
    const double most = (RESPONSE_CENTRE - smooth - 8) * step;
    if (range > most) range = most;
    const int n = (int)(range / step) + 1, all = n + smooth + 1; /* entries 0 .. n either side of the edge are read */
    float light[RESPONSE_CENTRE + 4], slope[RESPONSE_CENTRE + 4], spread[RESPONSE_CENTRE + 4],
        filter[RESPONSE_CENTRE + 4];
    /* The trapezoid's corners lie half a pixel of the row, HALF entries, and q / 2 to either side of its middle, so two
     * runs of places serve all four. */
    enum { HALF = NAPA_RESPONSE_STEPS / 2 };
    float over[3][RESPONSE_CENTRE + 2 * HALF + 4], under[3][RESPONSE_CENTRE + 2 * HALF + 4]; /* from entry -HALF up */
    static const float four_steps[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    for (int i = -HALF; i <= all + HALF; i += 4)
        for (int side = 0; side < 2; side++) {
            const four_floats d = four_scaled(four_add(four_all((float)i), four_load(four_steps)), (float)step);
            const four_floats x = four_add(d, four_all((float)(side ? -0.5 * q : 0.5 * q)));
            four_floats density;
            const four_floats area = four_normal(four_scaled(x, (float)inv), &density);
            const four_floats g1 = four_add_scaled(four_mul(x, area), density, (float)sd);
            const four_floats twice_g2 = four_add_scaled(four_mul(x, g1), area, (float)blur);
            float(*to)[RESPONSE_CENTRE + 2 * HALF + 4] = side ? under : over;
            four_store(to[0] + (i + HALF), four_scaled(twice_g2, (float)(0.5 * k)));
            four_store(to[1] + (i + HALF), four_scaled(g1, (float)k));
            four_store(to[2] + (i + HALF), four_scaled(area, (float)(0.5 * k)));
        }
    for (int i = 0; i <= all; i += 4) {
        float *const to[3] = {light, slope, spread};
        for (int c = 0; c < 3; c++) {
            const four_floats rise = four_sub(four_load(over[c] + i + 2 * HALF), four_load(under[c] + i + 2 * HALF));
            four_store(to[c] + i, four_sub(rise, four_sub(four_load(over[c] + i), four_load(under[c] + i))));
        }
    }
    double info = 0;
    for (int i = 0; i <= n; i++) {
        float ends = 0;
        for (int side = -1; side < 2; side += 2) {
            const int far = i + side * smooth, near = far - side;
            const float at_far = slope[far < 0 ? -1 - far : far], at_near = slope[near < 0 ? -1 - near : near];
            ends += at_far + back * (at_near - at_far);
        }
        filter[i] = 0.25f * (ends + 2 * slope[i]);
        info += 2 * (double)filter[i] * slope[i];
    }
    r->range = n * step, r->info = info * step * gain * gain;
    for (int i = -1 - n; i <= n; i++) {
        const int j = i < 0 ? -1 - i : i, e = RESPONSE_CENTRE + i;
        const float g = (float)gain, lit = i < 0 ? light[j] : 1 - light[j], up = lit > 0 ? lit : 0;
        const int clips = gain > 1 && g * up > 1;
        const float l = clips ? 1 : gain > 1 ? g * up : lit, scale = clips ? 0 : g;
        const float f = scale * filter[j], s = scale * slope[j], v = scale * (i < 0 ? spread[j] : -spread[j]);
        const float u = clips || !(gain > 1) ? 0 : up;
        const four_floats row = four_of(1, l, s, 0);
        four_store(r->weight[e], four_of(f, s, v, u)), four_store(r->place[e], four_scaled(row, f));
        if (!sums) continue;
        four_store(r->tilt[e], four_scaled(row, s)), four_store(r->blur[e], four_scaled(four_of(1, l, s, v), v));
        if (sums < 2) continue;
        r->tilt[e][3] = v * u, four_store(r->gain[e], four_scaled(four_of(1, l, s, u), u));
    }
}
