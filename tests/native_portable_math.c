/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* The in-tree transcendentals and the tables built from them are pinned bit for bit: a platform whose compiler
 * or arithmetic disagrees fails here instead of drifting detections. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

#define COUNT(a) (sizeof a / sizeof *a)

static uint64_t bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static uint64_t fnv(uint64_t h, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; i++) h = (h ^ (v >> 8 * i & 0xff)) * 0x100000001b3ULL;
    return h;
}

static uint64_t fnv_float(uint64_t h, float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return fnv(h, u, 4);
}

static int checked;

/* Exact to the bit, and within 3 ulp of the correctly rounded value. */
static void pin(const char *name, double x, double got, uint64_t want, double exact) {
    if (bits(got) != want) {
        printf("%s(%.17g) = %.17g (0x%016llx), pinned 0x%016llx\n", name, x, got, (unsigned long long)bits(got),
               (unsigned long long)want);
        assert(0);
    }
    const double ulp = nextafter(fabs(exact), HUGE_VAL) - fabs(exact);
    assert(exact == 0 ? got == 0 : fabs(got - exact) <= 3 * ulp);
    checked++;
}

static void check_pinned(void) {
    static const struct { double x; uint64_t want; double exact; } e[] = {
        {-745.1, 0x0000000000000001ULL, 5e-324}, {-700.5, 0x00c4ff475c68ca02ULL, 5.980196118639791e-305},
        {-20.25, 0x3e1b93de1e27ca3bULL, 1.6052280551856116e-09}, {-1.0, 0x3fd78b56362cef38ULL, 0.36787944117144233},
        {-0.5, 0x3fe368b2fc6f960aULL, 0.6065306597126334}, {-1.0 / 9, 0x3feca286101c9102ULL, 0.8948393168143698},
        {0.0, 0x3ff0000000000000ULL, 1.0}, {1e-10, 0x3ff000000006df38ULL, 1.0000000001},
        {0.3465, 0x3ff6a03146cf6eadULL, 1.4141094938303624}, {0.5, 0x3ffa61298e1e069cULL, 1.6487212707001282},
        {1.0, 0x4005bf0a8b14576aULL, 2.718281828459045}, {2.5, 0x40285d6fd931e0bbULL, 12.182493960703473},
        {88.7, 0x47ef4705bbffae5cULL, 3.325986980250579e+38}, {709.7, 0x7fed75ae7a50ee14ULL, 1.6549840276802644e+308}};
    for (size_t i = 0; i < COUNT(e); i++) pin("exp", e[i].x, portable_exp(e[i].x), e[i].want, e[i].exact);
    static const struct { double x; uint64_t want; double exact; } l[] = {
        {1.0 / 255, 0xc0162a40fda3e3ccULL, -5.541263545158426}, {0.5, 0xbfe62e42fefa39efULL, -0.6931471805599453},
        {0.7071, 0xbfd62e6b3842a25eULL, -0.346583180371942}, {0.99, 0xbf8495453e6fd4bcULL, -0.01005033585350145},
        {1.0, 0x0000000000000000ULL, 0.0}, {1.0000001, 0x3e7ad7f2847b6492ULL, 9.999999505838704e-08},
        {2.0, 0x3fe62e42fefa39efULL, 0.6931471805599453}, {10.0, 0x40026bb1bbb55516ULL, 2.302585092994046},
        {255.0 / 256, 0xbf70080559588b35ULL, -0.003913899321136329}, {1023.0, 0x401bb8d39eb37215ULL, 6.930494765951626},
        {1024.0, 0x401bb9d3beb8c86bULL, 6.931471805599453}, {1e-300, 0xc085963447f87fb5ULL, -690.7755278982137}};
    for (size_t i = 0; i < COUNT(l); i++) pin("log", l[i].x, portable_log(l[i].x), l[i].want, l[i].exact);
    static const struct { double x; uint64_t want; double exact; } f[] = {
        {0.0, 0x0000000000000000ULL, 0.0}, {1e-08, 0x3e483b547fb79514ULL, 1.1283791670955126e-08},
        {0.1, 0x3fbcca5ea24fb334ULL, 0.1124629160182849}, {0.5, 0x3fe0a7ef5c18edd2ULL, 0.5204998778130465},
        {0.9, 0x3fe98045a6c8a2e6ULL, 0.7969082124228322}, {1.2, 0x3fed214ac7b2d068ULL, 0.9103139782296353},
        {1.4999, 0x3feeea3c6518d3d0ULL, 0.9660932516622953}, {1.5, 0x3feeea5557137ae0ULL, 0.9661051464753108},
        {2.0, 0x3fefd9ae142795e3ULL, 0.9953222650189527}, {2.5, 0x3feffcaa8f4c9beaULL, 0.999593047982555},
        {3.7, 0x3fefffffa642eefcULL, 0.9999998328489421}, {5.9, 0x3fefffffffffffffULL, 0.9999999999999999},
        {6.0, 0x3ff0000000000000ULL, 1.0}, {-0.7, 0xbfe5b08c21171646ULL, -0.6778011938374184},
        {-3.1, 0xbfefffe7922cb8dbULL, -0.9999883513426328}};
    for (size_t i = 0; i < COUNT(f); i++) pin("erf", f[i].x, portable_erf(f[i].x), f[i].want, f[i].exact);
    static const struct { double y, x; uint64_t want; double exact; } a[] = {
        {1.0, 1.0, 0x3fe921fb54442d18ULL, 0.7853981633974483}, {1e-05, 1.0, 0x3ee4f8b588e06854ULL, 9.999999999666668e-06},
        {1.0, 1e-05, 0x3ff921f0d7e968a8ULL, 1.570786326794897}, {0.3, -2.0, 0x4007f10e1dc6b048ULL, 2.992702705980296},
        {2.0, -0.3, 0x3ffb83d5c13f26b9ULL, 1.719686274404394}, {-1.0, 3.0, 0xbfd4978fa3269ee1ULL, -0.3217505543966422},
        {0.4142, 1.0, 0x3fd921cac658ab6cULL, 0.3926875054336765}, {2.5, 0.0, 0x3ff921fb54442d18ULL, 1.5707963267948966},
        {0.0, 1.0, 0x0000000000000000ULL, 0.0}};
    for (size_t i = 0; i < COUNT(a); i++) pin("atan2", a[i].y, portable_atan2(a[i].y, a[i].x), a[i].want, a[i].exact);
    static const struct { double x; uint64_t sin, cos; double exact_sin, exact_cos; } t[] = {
        {0.0, 0x0000000000000000ULL, 0x3ff0000000000000ULL, 0.0, 1.0},
        {1e-09, 0x3e112e0be826d695ULL, 0x3ff0000000000000ULL, 1e-09, 1.0},
        {0.5, 0x3fdeaee8744b05f0ULL, 0x3fec1528065b7d50ULL, 0.479425538604203, 0.8775825618903728},
        {0.785, 0x3fe69e4fd79ac743ULL, 0x3fe6a2ecb934b59aULL, 0.706825181105366, 0.7073882691671998},
        {1.0, 0x3feaed548f090ceeULL, 0x3fe14a280fb5068cULL, 0.8414709848078965, 0.5403023058681398},
        {1.5707963, 0x3feffffffffffffdULL, 0x3e5cc553391a6262ULL, 0.9999999999999997, 2.6794896585028633e-08},
        {2.0, 0x3fed18f6ead1b446ULL, 0xbfdaa22657537205ULL, 0.9092974268256817, -0.4161468365471424},
        {2.356, 0x3fe6a1bec8ab043eULL, 0xbfe69f7df5f75366ULL, 0.7072442931458977, -0.7069692424798688},
        {3.0, 0x3fc210386db6d55bULL, 0xbfefae04be85e5d2ULL, 0.1411200080598672, -0.9899924966004454},
        {3.14159, 0x3ec6428a6aa44cd1ULL, 0xbfefffffffff8420ULL, 2.65358979335273e-06, -0.9999999999964793},
        {-1.0, 0xbfeaed548f090ceeULL, 0x3fe14a280fb5068cULL, -0.8414709848078965, 0.5403023058681398},
        {6.0, 0xbfd1e1f18ab0a2c0ULL, 0x3feeb9b7097822f6ULL, -0.27941549819892586, 0.960170286650366}};
    for (size_t i = 0; i < COUNT(t); i++) {
        double s, c;
        portable_sincos(t[i].x, &s, &c);
        pin("sin", t[i].x, s, t[i].sin, t[i].exact_sin);
        pin("cos", t[i].x, c, t[i].cos, t[i].exact_cos);
    }
}

/* Coarse agreement with the platform libm over each function's working range: catches a broken branch. */
static void check_sweeps(void) {
    for (int i = 0; i <= 20000; i++) {
        const double u = i / 20000.0, x = -40 + 80 * u, e = exp(x), g = 1e-3 + 2048 * u, y = -7 + 14 * u;
        assert(fabs(portable_exp(x) - e) <= 1e-15 * e);
        assert(fabs(portable_log(g) - log(g)) <= 1e-15 * fabs(log(g)) + 1e-300);
        assert(fabs(portable_erf(y) - erf(y)) <= 1e-15);
        const double t = 3.2 * u, py = 3 * u + 1e-6, px = 2 - 4 * u;
        double s, c;
        portable_sincos(t, &s, &c);
        assert(fabs(s - sin(t)) <= 1e-15 && fabs(c - cos(t)) <= 1e-15);
        assert(fabs(portable_atan2(py, px) - atan2(py, px)) <= 1e-15 * 4);
    }
}

/* Tables built once per detector from the functions above. */
static void check_tables(void) {
    napa_detector *det = napa_create();
    assert(det != NULL && soft_prepare(det) && tone_prepare(det));
    uint64_t soft = 0xcbf29ce484222325ULL, tone = soft, gamma = soft;
    for (int b = 0; b < NAPA_SOFT_BINS; b++) {
        const soft_bin *B = &det->soft->bins[b];
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++)
            for (int c = 0; c < 6; c++) soft = fnv_float(soft, B->blur[r][c]);
        for (int k = 0; k < NAPA_SOFT_AREA; k++) soft = fnv_float(soft, B->base[k]);
        for (int k = 0; k < NAPA_SOFT_IDS; k++) soft = fnv_float(soft, B->sigma[k]);
        for (int k = 0; k < NAPA_SOFT_NONTAGS; k++) soft = fnv_float(soft, B->nontag_sigma[k]);
        for (int r = 0; r < NAPA_SOFT_FIT; r++)
            for (int c = 0; c < NAPA_SOFT_FIT; c++) soft = fnv(soft, bits(B->free_fit[r][c]), 8);
    }
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++)
        for (int r = 0; r < 30; r++) {
            for (int c = 0; c < 10; c++) tone = fnv_float(tone, det->tone_blur[b].weights[r][c]);
            tone = fnv(tone, det->tone_blur[b].first[r] | (uint64_t)det->tone_blur[b].end[r] << 8, 2);
        }
    assert(napa_set_camera_gamma(det, 2.2) == 0);
    for (int v = 0; v < 256; v++) gamma = fnv(gamma, det->linearize[v], 1);
    /* The constant tables hold exactly what the functions they replace return. */
    assert(memcmp(det->linearize, gamma22_lut, sizeof gamma22_lut) == 0);
    for (int v = 1; v < 256; v++) assert(tone_log_lut[v] == portable_log(v / 255.0));
    const int same = soft == 0xfc40096489d4d5feULL && tone == 0x98365f82fed2a6c7ULL && gamma == 0x7f2061f259576d22ULL;
    if (!same)
        printf("table hashes soft %016llx tone %016llx gamma %016llx\n", (unsigned long long)soft,
               (unsigned long long)tone, (unsigned long long)gamma);
    assert(same);
    napa_destroy(det);
}

/* Equal leads keep acceptance order whatever the libc qsort does with ties. */
static void check_soft_lead_order(void) {
    soft_accepted a[9];
    memset(a, 0, sizeof a);
    const float leads[9] = {2, 5, 2, 5, 2, 7, 5, 2, 7};
    for (int i = 0; i < 9; i++) a[i].lead = leads[i], a[i].order = (size_t)i;
    qsort(a, 9, sizeof *a, compare_soft_lead);
    for (int i = 1; i < 9; i++) assert(a[i - 1].lead > a[i].lead || (a[i - 1].lead == a[i].lead && a[i - 1].order < a[i].order));
}

int main(void) {
    check_pinned();
    check_sweeps();
    check_tables();
    check_soft_lead_order();
    printf("%d pinned portable math values, sweeps, tables and soft lead order passed\n", checked);
    return 0;
}
