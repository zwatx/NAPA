/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* What a pixel near a straight light-to-dark edge reads, for tag_edges.c: the step averaged over the square pixel and
 * blurred by a Gaussian. Tables of constants and +, -, *, /, sqrt, fabs: the same on every platform. */

#define NAPA_RESPONSE_STEPS 16     /* table entries per px */
#define NAPA_RESPONSE_FINE (1 << 20) /* places between table entries: positions are 12.20 fixed point */
#define NAPA_RESPONSE_HALF_PX 8    /* table half-length, px */
#define NAPA_RESPONSE_TAILS 3.2    /* blur sds past the square pixel where the response has settled (0.07%) */
#define NAPA_RESPONSE_SKEW 0.02    /* least |nx| or |ny|: the square's profile across the edge needs sloping sides */

/* Standard normal distribution at z, and its density: fifth-order Taylor steps from values 1/4 apart (errors under
 * 3e-8 in the distribution, 6e-7 in the density, for |z| under 5; past it 0 or 1, off by under 3e-7). */
static double normal_area(double z, double *density) {
    static const double table[21][2] = {
        {0.5, 0.3989422804014327}, {0.4012936743170763, 0.3866681168028493},
        {0.30853753872598694, 0.3520653267642995}, {0.2266273523768682, 0.30113743215480443},
        {0.15865525393145707, 0.24197072451914337}, {0.10564977366685528, 0.18264908538902191},
        {0.06680720126885809, 0.12951759566589174}, {0.04005915686381709, 0.08627731882651153},
        {0.022750131948179216, 0.05399096651318806}, {0.012224472655044704, 0.03173965183566742},
        {0.006209665325776139, 0.01752830049356854}, {0.0029797632350545577, 0.009093562501591053},
        {0.0013498980316300957, 0.0044318484119380075}, {0.0005770250423907673, 0.002029048057299768},
        {0.00023262907903552504, 0.0008726826950457602}, {8.841728520080404e-05, 0.00035259568236744546},
        {3.167124183311997e-05, 0.00013383022576488537}, {1.068852577493443e-05, 4.771863654120495e-05},
        {3.397673124730062e-06, 1.5983741106905478e-05}, {1.0170832425687061e-06, 5.029507288592446e-06},
        {2.8665157187919455e-07, 1.4867195147342979e-06}};
    const double t = fabs(z);
    if (!(t < 5)) {
        *density = 0;
        return z > 0;
    }
    /* The Taylor steps' coefficients at x = i / 4: -x/2, (x^2 - 1)/6, x (3 - x^2)/24, ((x^2 - 6) x^2 + 3)/120, and
     * the first three times 2, 3, 4, each rounded as computing them would round it. */
    static const double step[21][7] = {
        {-0.0, -0.16666666666666666, 0.0, 0.025, -0.0, -0.5, 0.0},
        {-0.125, -0.15625, 0.030598958333333332, 0.021907552083333334, -0.25, -0.46875, 0.12239583333333333},
        {-0.25, -0.125, 0.057291666666666664, 0.013020833333333334, -0.5, -0.375, 0.22916666666666666},
        {-0.375, -0.07291666666666667, 0.076171875, -0.00048828125, -0.75, -0.21875, 0.3046875},
        {-0.5, 0.0, 0.08333333333333333, -0.016666666666666666, -1.0, 0.0, 0.3333333333333333},
        {-0.625, 0.09375, 0.07486979166666667, -0.03277994791666667, -1.25, 0.28125, 0.2994791666666667},
        {-0.75, 0.20833333333333334, 0.046875, -0.0453125, -1.5, 0.625, 0.1875},
        {-0.875, 0.34375, -0.004557291666666667, -0.049967447916666664, -1.75, 1.03125, -0.018229166666666668},
        {-1.0, 0.5, -0.08333333333333333, -0.041666666666666664, -2.0, 1.5, -0.3333333333333333},
        {-1.125, 0.6770833333333334, -0.193359375, -0.01455078125, -2.25, 2.03125, -0.7734375},
        {-1.25, 0.875, -0.3385416666666667, 0.03802083333333333, -2.5, 2.625, -1.3541666666666667},
        {-1.375, 1.09375, -0.5227864583333334, 0.12347005208333334, -2.75, 3.28125, -2.0911458333333335},
        {-1.5, 1.3333333333333333, -0.75, 0.25, -3.0, 4.0, -3.0},
        {-1.625, 1.59375, -1.0240885416666667, 0.4265950520833333, -3.25, 4.78125, -4.096354166666667},
        {-1.75, 1.875, -1.3489583333333333, 0.6630208333333333, -3.5, 5.625, -5.395833333333333},
        {-1.875, 2.1770833333333335, -1.728515625, 0.96982421875, -3.75, 6.53125, -6.9140625},
        {-2.0, 2.5, -2.1666666666666665, 1.3583333333333334, -4.0, 7.5, -8.666666666666666},
        {-2.125, 2.84375, -2.6673177083333335, 1.8406575520833333, -4.25, 8.53125, -10.669270833333334},
        {-2.25, 3.2083333333333335, -3.234375, 2.4296875, -4.5, 9.625, -12.9375},
        {-2.375, 3.59375, -3.8717447916666665, 3.1390950520833334, -4.75, 10.78125, -15.486979166666666},
        {-2.5, 4.0, -4.583333333333333, 3.9833333333333334, -5.0, 12.0, -18.333333333333332}};
    const int i = (int)(4 * t + 0.5);
    const double x = 0.25 * i, d = t - x, b = table[i][1], *c = step[i];
    const double tail = table[i][0] - b * d * (1 + d * (c[0] + d * (c[1] + d * (c[2] + d * c[3]))));
    *density = b * (1 + d * (c[4] + d * (c[5] + d * (c[6] + d * 5 * c[3]))));
    return z > 0 ? 1 - tail : tail;
}

/* Entry [centre + NAPA_RESPONSE_STEPS d], d px from the edge toward its dark side: the light the pixel reads, 1 to 0;
 * minus its derivative in d; that derivative smoothed, the weight a pixel's residual gets in the edge's position; and
 * the light's derivatives in the blur variance and in the gain. gain > 1 models light that clips: true white is `gain`
 * times the brightest level recorded, 1. one, light and slope lead so that a pixel's (1, light, slope, reading) is one
 * load and two lanes set; fall is what light loses per NAPA_RESPONSE_FINE-th of an entry past its place. */
typedef struct {
    float one, light, slope, fall, filter, spread, lift, unused;
} response_at;

typedef struct {
    response_at at[2 * NAPA_RESPONSE_HALF_PX * NAPA_RESPONSE_STEPS + 2];
    double range, info; /* |d| the table covers, px; unclipped sum of filter * slope over pixels 1 px apart in d */
    double skew;        /* the smaller of |nx|, |ny| it was made for */
} edge_response;

/* For an edge with unit normal (nx, ny) under Gaussian blur of variance `blur`, px^2. The square pixel's profile
 * across the edge is a trapezoid; the light is its double integral against the normal distribution, a second
 * difference of G2(x) = integral of G1, G1 of the distribution. */
static void edge_response_make(edge_response *r, double nx, double ny, double blur, double gain) {
    enum { CENTRE = NAPA_RESPONSE_HALF_PX * NAPA_RESPONSE_STEPS, SMOOTH = 13 /* steps: adds 0.33 px^2 of variance */ };
    double p = fabs(nx), q = fabs(ny);
    if (p < q) {
        const double swap = p;
        p = q, q = swap;
    }
    const double p0 = q;
    if (q < NAPA_RESPONSE_SKEW) q = NAPA_RESPONSE_SKEW;
    const double sd = sqrt(blur), inv = 1 / sd, k = 1 / (p * q), step = 1.0 / NAPA_RESPONSE_STEPS;
    const double at[4] = {0.5 * (p + q), 0.5 * (p - q), -0.5 * (p - q), -0.5 * (p + q)}; /* signs +, -, -, + */
    double range = at[0] + NAPA_RESPONSE_TAILS * sd;
    if (range > NAPA_RESPONSE_HALF_PX - (SMOOTH + 2) * step) range = NAPA_RESPONSE_HALF_PX - (SMOOTH + 2) * step;
    const int n = (int)(range * NAPA_RESPONSE_STEPS) + 1, all = n + SMOOTH + 1;
    const double fine = 1.0 / ((double)NAPA_RESPONSE_STEPS * NAPA_RESPONSE_FINE);
    double fall[CENTRE + 1]; /* the slopes, which the filter and info below want in full */
    for (int i = 0; i <= all; i++) {
        const double d = i * step;
        double light = 0, slope = 0, spread = 0;
        for (int j = 0; j < 4; j++) {
            const double x = d + at[j], z = x * inv, sign = j == 0 || j == 3 ? k : -k;
            double density;
            const double area = normal_area(z, &density), g1 = x * area + sd * density;
            light += sign * 0.5 * (x * g1 + blur * area), slope += sign * g1, spread += sign * area;
        }
        const float falls = (float)(slope * fine), spreads = (float)(0.5 * spread);
        fall[i] = slope;
        r->at[CENTRE + i] = (response_at){1, (float)(1 - light), (float)slope, falls, 0, -spreads, 0, 0};
        r->at[CENTRE - i] = (response_at){1, (float)light, (float)slope, falls, 0, spreads, 0, 0};
    }
    double info = 0;
    for (int i = 0; i <= n + 1; i++) {
        const double h = 0.25 * (fall[i < SMOOTH ? SMOOTH - i : i - SMOOTH] + 2 * fall[i] + fall[i + SMOOTH]);
        r->at[CENTRE + i].filter = (float)h; /* one statement each: at i = 0 both are the same entry */
        r->at[CENTRE - i].filter = (float)h;
        info += (i ? 2 : 1) * h * fall[i];
    }
    r->skew = p0, r->range = n * step, r->info = info * step * gain * gain;
    if (!(gain > 1)) return;
    for (int i = CENTRE - n - 1; i <= CENTRE + n + 1; i++) {
        response_at *e = &r->at[i];
        const float g = (float)gain, lit = e->light > 0 ? e->light : 0;
        if (g * lit > 1) *e = (response_at){.one = 1, .light = 1};
        else *e = (response_at){1, g * lit, g * e->slope, g * e->fall, g * e->filter, g * e->spread, lit, 0};
    }
}

/* Four floats at a time, for sums over pixels: the same operations in the same order on every platform. four_reading:
 * (1, light, slope, v); four_columns: (filter, spread, lift, 0). */
#if defined(NAPA_NEON64)
typedef float32x4_t four_floats;
static inline four_floats four_zero(void) { return vdupq_n_f32(0); }
static inline four_floats four_add(four_floats a, four_floats b) { return vaddq_f32(a, b); }
static inline four_floats four_add_scaled(four_floats sum, four_floats x, float k) {
    return vaddq_f32(sum, vmulq_n_f32(x, k));
}
static inline void four_store(float *p, four_floats x) { vst1q_f32(p, x); }
static inline four_floats four_reading(const response_at *e, float light, float v) {
    return vsetq_lane_f32(v, vsetq_lane_f32(light, vld1q_f32((const float *)e), 1), 3);
}
static inline four_floats four_columns(const response_at *e) { return vld1q_f32((const float *)e + 4); }
#elif defined(NAPA_SSE2)
typedef __m128 four_floats;
static inline four_floats four_zero(void) { return _mm_setzero_ps(); }
static inline four_floats four_add(four_floats a, four_floats b) { return _mm_add_ps(a, b); }
static inline four_floats four_add_scaled(four_floats sum, four_floats x, float k) {
    return _mm_add_ps(sum, _mm_mul_ps(x, _mm_set1_ps(k)));
}
static inline void four_store(float *p, four_floats x) { _mm_storeu_ps(p, x); }
static inline four_floats four_reading(const response_at *e, float light, float v) {
    return _mm_movelh_ps(_mm_unpacklo_ps(_mm_load_ss(&e->one), _mm_set_ss(light)),
                         _mm_unpacklo_ps(_mm_load_ss(&e->slope), _mm_set_ss(v)));
}
static inline four_floats four_columns(const response_at *e) { return _mm_loadu_ps((const float *)e + 4); }
#else
typedef struct {
    float v[4];
} four_floats;
static inline four_floats four_zero(void) { return (four_floats){{0, 0, 0, 0}}; }
static inline four_floats four_add(four_floats a, four_floats b) {
    for (int k = 0; k < 4; k++) a.v[k] += b.v[k];
    return a;
}
static inline four_floats four_add_scaled(four_floats sum, four_floats x, float k) {
    for (int i = 0; i < 4; i++) sum.v[i] += x.v[i] * k;
    return sum;
}
static inline void four_store(float *p, four_floats x) { memcpy(p, x.v, sizeof x.v); }
static inline four_floats four_reading(const response_at *e, float light, float v) {
    return (four_floats){{e->one, light, e->slope, v}};
}
static inline four_floats four_columns(const response_at *e) {
    return (four_floats){{e->filter, e->spread, e->lift, e->unused}};
}
#endif
