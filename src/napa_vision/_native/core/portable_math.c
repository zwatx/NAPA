/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* In-tree exp, log, erf, atan2 and sincos so detections never depend on the platform libm (glibc, Apple and MSVC
 * round transcendentals differently, and glibc 2.43 changed erf). Each is a fixed sequence of C99 double operations
 * with literal coefficients; uses only correctly rounded or exact libm calls (sqrt, floor, frexp, ldexp, copysign).
 * Assumes -ffp-contract=off. Accuracy within about 3 ulp; tests/native_portable_math.c pins the bits. */

static const double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10;

/* exp(x + tail) for |tail| far below 1: tail joins the reduced argument, so a split x keeps full precision. */
static double exp_tail(double x, double tail) {
    static const double c[14] = {1.0, 1.0, 0.5, 0.16666666666666666, 0.041666666666666664, 0.008333333333333333,
                                 0.001388888888888889, 0.0001984126984126984, 2.48015873015873e-05,
                                 2.7557319223985893e-06, 2.755731922398589e-07, 2.505210838544172e-08,
                                 2.08767569878681e-09, 1.6059043836821613e-10};
    if (x > 709.78) return HUGE_VAL;
    if (!(x >= -745.2)) return x != x ? x : 0;
    const double k = floor(x * 1.4426950408889634 + 0.5), r = ((x - k * LN2_HI) - k * LN2_LO) + tail;
    double p = c[13];
    for (int n = 12; n >= 0; n--) p = p * r + c[n];
    return ldexp(p, (int)k);
}

static double portable_exp(double x) { return exp_tail(x, 0); }

/* x > 0 finite; log(0) = -inf. */
static double portable_log(double x) {
    static const double c[12] = {0.6666666666666666, 0.4, 0.2857142857142857, 0.2222222222222222,
                                 0.18181818181818182, 0.15384615384615385, 0.13333333333333333,
                                 0.11764705882352941, 0.10526315789473684, 0.09523809523809523,
                                 0.08695652173913043, 0.08};
    if (x == 0) return -HUGE_VAL;
    int e;
    double m = frexp(x, &e);
    if (m < 0.70710678118654752440) m *= 2, e--;
    /* log(1+f) = f - f*f/2 + s*(f*f/2 + R(s*s)) with s = f/(2+f). */
    const double f = m - 1, s = f / (2 + f), z = s * s, hfsq = 0.5 * f * f, k = e;
    double R = c[11];
    for (int n = 10; n >= 0; n--) R = R * z + c[n];
    R *= z;
    return k * LN2_HI - ((hfsq - (s * (hfsq + R) + k * LN2_LO)) - f);
}

static const double TWO_OVER_SQRTPI = 1.12837916709551257390;

/* exp(-a*a) with the square split exactly (Veltkamp), so its rounding does not scale with a*a. */
static double exp_minus_square(double a) {
    const double c = 134217729.0 * a, hi = c - (c - a), lo = a - hi;
    return exp_tail(-(hi * hi), -((2 * hi) * lo + lo * lo));
}

static double portable_erf(double x) {
    /* 2/sqrt(pi) * (-1)^n / (n! (2n+1)), n = 1..26. */
    static const double t[26] = {
        -0.37612638903183754, 0.11283791670955126, -0.026866170645131252, 0.005223977625442188,
        -0.0008548327023450852, 0.00012055332981789664, -1.492565035840625e-05, 1.6462114365889246e-06,
        -1.6365844691234924e-07, 1.4807192815879218e-08, -1.2290555301717926e-09, 9.422759064650411e-11,
        -6.7113668551641105e-12, 4.4632242632864775e-13, -2.7835162072109212e-14, 1.6342614095367152e-15,
        -9.063970842808673e-17, 4.763348040515068e-18, -2.3784598852774293e-19, 1.131218725924631e-20,
        -5.136209054585811e-22, 2.2308786802746453e-23, -9.28672901131906e-25, 3.71153285316323e-26,
        -1.4263930180784176e-27, 5.279103332510834e-29};
    const double a = fabs(x);
    double r = 1;
    if (a < 1.5) {
        const double z = a * a;
        double q = t[25];
        for (int n = 24; n >= 0; n--) q = q * z + t[n];
        r = a * (TWO_OVER_SQRTPI + z * q);
    } else if (a < 6) {
        /* erfc(a) = exp(-a^2)/sqrt(pi) / (a + (1/2)/(a + 1/(a + (3/2)/(a + ...)))); the depth covers the ~200/a^2
         * terms the fraction needs to converge to double precision. */
        double f = a;
        for (int k = (int)(240 / (a * a)) + 8; k > 0; k--) f = a + (0.5 * k) / f;
        r = 1 - exp_minus_square(a) * (0.5 * TWO_OVER_SQRTPI) / f;
    } else if (x != x) {
        return x;
    }
    return copysign(r, x);
}

static const double PI_HI = 3.14159265358979311600e+00, PI_LO = 1.22464679914735317720e-16;
static const double PIO2_HI = 1.57079632679489655800e+00, PIO2_LO = 6.12323399573676603587e-17;

/* atan(u) for 0 <= u <= 1: above tan(pi/8), atan(u) = pi/4 + atan((u-1)/(u+1)); then the Taylor series. */
static double atan_unit(double u) {
    static const double c[23] = {
        -0.3333333333333333, 0.2, -0.14285714285714285, 0.1111111111111111, -0.09090909090909091,
        0.07692307692307693, -0.06666666666666667, 0.058823529411764705, -0.05263157894736842,
        0.047619047619047616, -0.043478260869565216, 0.04, -0.037037037037037035, 0.034482758620689655,
        -0.03225806451612903, 0.030303030303030304, -0.02857142857142857, 0.02702702702702703,
        -0.02564102564102564, 0.024390243902439025, -0.023255813953488372, 0.022222222222222223,
        -0.02127659574468085};
    double t = u, hi = 0, lo = 0;
    if (u > 0.41421356237309503) t = (u - 1) / (u + 1), hi = 0.5 * PIO2_HI, lo = 0.5 * PIO2_LO;
    const double z = t * t;
    double p = c[22];
    for (int n = 21; n >= 0; n--) p = p * z + c[n];
    return hi + (t + (t * (z * p) + lo));
}

/* Finite arguments; atan2(+-0, +-0) = +-0. */
static double portable_atan2(double y, double x) {
    const double ax = fabs(x), ay = fabs(y);
    double t;
    if (ay <= ax) t = ax > 0 ? atan_unit(ay / ax) : 0;
    else t = PIO2_HI - (atan_unit(ax / ay) - PIO2_LO);
    if (x < 0) t = PI_HI - (t - PI_LO);
    return copysign(t, y);
}

/* |x| < 1e6: Cody-Waite reduction by pi/2 (33-bit high part, so k * high is exact), then Taylor series. */
static void portable_sincos(double x, double *sine, double *cosine) {
    static const double sc[10] = {-0.16666666666666666, 0.008333333333333333, -0.0001984126984126984,
                                  2.7557319223985893e-06, -2.505210838544172e-08, 1.6059043836821613e-10,
                                  -7.647163731819816e-13, 2.8114572543455206e-15, -8.22063524662433e-18,
                                  1.9572941063391263e-20};
    static const double cc[10] = {-0.5, 0.041666666666666664, -0.001388888888888889, 2.48015873015873e-05,
                                  -2.755731922398589e-07, 2.08767569878681e-09, -1.1470745597729725e-11,
                                  4.779477332387385e-14, -1.5619206968586225e-16, 4.110317623312165e-19};
    const double k = floor(x * 6.36619772367581382433e-01 + 0.5);
    const double r = (x - k * 1.57079632673412561417e+00) - k * 6.07710050650619224932e-11, z = r * r;
    double ps = sc[9], pc = cc[9];
    for (int n = 8; n >= 0; n--) ps = ps * z + sc[n], pc = pc * z + cc[n];
    const double s = r + r * (z * ps), c = 1 + z * pc;
    switch ((int)(k - 4 * floor(0.25 * k))) {
    case 0: *sine = s, *cosine = c; break;
    case 1: *sine = c, *cosine = -s; break;
    case 2: *sine = -s, *cosine = -c; break;
    default: *sine = -c, *cosine = s; break;
    }
}
