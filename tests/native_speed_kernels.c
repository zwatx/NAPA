/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Standalone exact-oracle tests for private speed kernels. The legacy median below
 * deliberately retains the pre-optimization algorithm as an independent oracle.
 * Run through test_native_speed_kernels.py; no packaged library is modified. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <stdio.h>
#include <assert.h>
static double median_legacy(double *v, int n) {
    int k = n / 2 - 1, lo = 0, hi = n - 1;
    while (lo < hi) {
        double pivot = v[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] < pivot) i++;
            while (v[j] > pivot) j--;
            if (i <= j) {
                double t = v[i];
                v[i++] = v[j];
                v[j--] = t;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    double upper = v[k + 1];
    for (int m = k + 2; m < n; m++) upper = v[m] < upper ? v[m] : upper;
    return 0.5 * (v[k] + upper);
}

/* These oracles retain literal byte arithmetic and sorted samples, independent of
 * production interpolation tables, pair_diffs and histogram accumulation. */
static double sample_literal(const image_view *im, double x, double y) {
    if (!(x >= 0)) x = 0;
    if (!(y >= 0)) y = 0;
    if (!(x <= im->w - 1.001)) x = im->w - 1.001;
    if (!(y <= im->h - 1.001)) y = im->h - 1.001;
    int ix = (int)x, iy = (int)y;
    double fx = x - ix, fy = y - iy;
    const uint8_t *p = im->p + (size_t)iy * im->stride + ix;
    double a = p[0] + (p[1] - p[0]) * fx;
    double b = p[im->stride] + (p[im->stride + 1] - p[im->stride]) * fx;
    double value = a + (b - a) * fy;
    return im->invert ? 255.0 - value : value;
}
static void sample_equal(double actual, double expected) {
    assert(memcmp(&actual, &expected, sizeof actual) == 0);
}
static void independent_samples(void) {
    uint8_t bytes[10], before[10];
    memset(bytes, 0xa7, sizeof bytes);
    image_view im = {bytes + 1, 2, 2, 3, 0};
    const double phases[] = {-0.0, 0.0, .125, .5, .875, .999};
    unsigned count = 0, points = 0;
    for (int a = 0; a < 256; a++) for (int b = 0; b < 256; b++) {
        bytes[1] = (uint8_t)a; bytes[2] = (uint8_t)b;
        bytes[4] = (uint8_t)(255 - a); bytes[5] = (uint8_t)(255 - b);
        memcpy(before, bytes, sizeof bytes);
        for (im.invert = 0; im.invert < 2; im.invert++) for (int k = 0; k < 6; k++) {
            double x = phases[k], y = phases[(k + 2) % 6];
            sample_equal(sample_bilinear(&im, x, y), sample_literal(&im, x, y)); count++;
        }
        assert(memcmp(bytes, before, sizeof bytes) == 0);
    }
    bytes[1] = 0; bytes[2] = 255; bytes[4] = 255; bytes[5] = 0;
    memcpy(before, bytes, sizeof bytes);
    double u[] = {-0.0, 0, -1, .999, 1, 2, NAN, INFINITY, -INFINITY};
    double v[] = {0, -0.0, 2, 1, .999, -1, INFINITY, -INFINITY, NAN};
    double H[9] = {1.1, .3, -.1, .7, 1.2, .6, .001, .002, 1}, out[9];
    for (im.invert = 0; im.invert < 2; im.invert++) for (int n = 0; n <= 9; n++) {
        sample_points(&im, H, u, v, n, out);
        for (int i = 0; i < n; i++) {
            vec2 p = project(H, u[i], v[i]);
            sample_equal(out[i], sample_literal(&im, p.x, p.y)); points++;
        }
        for (int i = 0; i < 9; i++) {
            sample_equal(sample_bilinear(&im, u[i], v[i]), sample_literal(&im, u[i], v[i])); count++;
        }
    }
    assert(memcmp(bytes, before, sizeof bytes) == 0);
    printf("%u independent scalar samples, %u independent projected samples passed\n", count, points);
}
static int compare_byte(const void *a, const void *b) {
    return (int)*(const uint8_t *)a - (int)*(const uint8_t *)b;
}
static int sorted_floor(uint8_t *values, size_t n, int minimum, double sigmas, int cap) {
    assert(n);
    qsort(values, n, 1, compare_byte);
    int floor = (int)(sigmas * values[(n - 1) / 2] / .954 + .5);
    if (floor > cap) floor = cap;
    return floor > minimum ? floor : minimum;
}
static void independent_floors(void) {
    const int heights[] = {1, 9, 57, 63, 64, 65, 129};
    const int extra_widths[] = {127, 128, 129, 193};
    const struct { int minimum; double sigmas; int cap; } settings[] = {
        {0, 6, 64}, {1, 7, 255}, {16, 0, 64}, {100, 6, 64}, {1, 1, 4}, {255, 7, 255}
    };
    unsigned calls = 0, regions = 0, unmeasured = 0, clipped = 0, nonuniform = 0, empty = 0;
    for (int wi = 1; wi <= 70; wi++) for (int hi = 0; hi < 7; hi++) for (int pattern = 0; pattern < 5; pattern++) {
        int w = wi <= 66 ? wi : extra_widths[wi - 67], h = heights[hi];
        size_t pixels = (size_t)w * h;
        uint8_t *owner = malloc(pixels + 38), *copy = malloc(pixels + 38);
        assert(owner && copy);
        uint8_t *image = owner + 19;
        memset(owner, 0xa7, pixels + 38);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            unsigned value = pattern == 0 ? 0 : pattern == 1 ? ((x & 1) ? 255 : 0) :
                pattern == 2 ? (unsigned)(x * 13 + y * 31) : pattern == 3 ?
                (unsigned)((x & 1) ? ((x / 64 + y / 64) % 3 ? 40 : 1) : 0) :
                (unsigned)((x & 1) ? (x / 2 * 17 + y * 7) % 96 : 0);
            image[(size_t)y * w + x] = (uint8_t)value;
        }
        memcpy(copy, owner, pixels + 38);
        int cols = (w + 63) / 64, rows = (h + 63) / 64, total = cols * rows;
        uint8_t guarded[50], want[12], values[256], all[2048];
        assert((size_t)total <= sizeof want && (size_t)total + 38 <= sizeof guarded);
        napa_detector det = {0}; det.floors = guarded + 19; det.floor_alloc = (size_t)total;
        for (int s = 0; s < 6; s++) {
            memset(guarded, 0xa7, sizeof guarded);
            size_t all_n = 0;
            for (int ry = 0; ry < rows; ry++) for (int rx = 0; rx < cols; rx++) {
                size_t n = 0;
                for (int y = ry * 64; y < h && y < (ry + 1) * 64; y += 8)
                    for (int x = rx * 64; x + 1 < w && x + 1 < (rx + 1) * 64; x += 2) {
                        int d = abs((int)image[(size_t)y * w + x + 1] - image[(size_t)y * w + x]);
                        values[n++] = (uint8_t)(d > 63 ? 63 : d);
                    }
                assert(all_n + n <= sizeof all); memcpy(all + all_n, values, n); all_n += n;
                want[ry * cols + rx] = (uint8_t)(n < 16 ? 0 :
                    sorted_floor(values, n, settings[s].minimum, settings[s].sigmas, settings[s].cap));
                unmeasured += n < 16;
            }
            int frame = all_n ? sorted_floor(all, all_n, settings[s].minimum, settings[s].sigmas, settings[s].cap) : settings[s].minimum;
            empty += all_n == 0;
            int uniform = 1;
            for (int i = 0; i < total; i++) {
                clipped += want[i] > frame;
                if (!want[i] || want[i] > frame) want[i] = (uint8_t)frame;
                uniform &= want[i] == want[0];
            }
            assert(contrast_floors(&det, image, w, h, settings[s].minimum, settings[s].sigmas, settings[s].cap) == frame);
            assert(det.floor_cols == cols && det.floor_rows == rows && det.floor_uniform == uniform);
            assert(memcmp(det.floors, want, (size_t)total) == 0);
            free(det.floor_hist); /* contrast_floors' per-row histograms */
            det.floor_hist = NULL, det.floor_hist_rows = 0;
            for (int i = 0; i < (int)sizeof guarded; i++) if (i < 19 || i >= 19 + total) assert(guarded[i] == 0xa7);
            assert(memcmp(owner, copy, pixels + 38) == 0);
            calls++; regions += (unsigned)total; nonuniform += !uniform;
        }
        free(copy); free(owner);
    }
    assert(unmeasured && clipped && nonuniform && empty);
    printf("%u independent floor cases, %u regional values; unmeasurable=%u clipped=%u nonuniform=%u empty=%u passed\n",
           calls, regions, unmeasured, clipped, nonuniform, empty);
}

static uint32_t seed = 83;
static uint32_t rnd(void) { return seed = seed * 1664525u + 1013904223u; }
int main(void) {
    uint8_t im[71*64]; for(int i=0;i<71*64;i++) im[i]=rnd()>>24;
    for(int t=0;t<10000;t++) {
        int k=t&1?11:15;
        int32_t x=(20<<16)+(rnd()&65535), y=(20<<16)+(rnd()&65535);
        int32_t dx=(int32_t)(rnd()%131071)-65535, dy=(int32_t)(rnd()%131071)-65535;
        uint32_t p[16]; profile_fixed(im,71,x,y,dx,dy,k,p);
        for(int j=0;j<k;j++,x+=dx,y+=dy) {
            const uint8_t *q=im+(y>>16)*71+(x>>16);
            int fx=(x>>4)&4095,fy=(y>>4)&4095;
            int32_t a=(q[0]<<12)+(q[1]-q[0])*fx,b=(q[71]<<12)+(q[72]-q[71])*fx;
            if(p[j]!=((int64_t)a<<12)+(int64_t)(b-a)*fy) return 12;
        }
        int n=2+2*(rnd()%34); double a[68],b[68];
        for(int i=0;i<n;i++) a[i]=b[i]=(rnd()%1024)*.25;
        if(median_even(a,n)!=median_legacy(b,n)) return 13;
    }
    independent_samples();
    independent_floors();
    puts("10000 profile/median cases passed");
    return 0;
}
