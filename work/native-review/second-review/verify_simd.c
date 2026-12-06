#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../src/napa_vision/_native/napa_core.c"

static uint32_t rng_state = 123456789u;
static uint32_t xorshift(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}

static uint64_t fnv1a(const void *data, size_t n, uint64_t h) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

int main(void) {
    uint64_t hash = 14695981039346656037ULL;
    /* 1. gather_row s=1,2,3,4 on odd/edge lengths */
    int lens[] = {1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129};
    for (int li = 0; li < 12; li++) {
        int n = lens[li];
        for (int s = 1; s <= 4; s++) {
            size_t src_len = (size_t)(n - 1) * s + 1;
            uint8_t *src = (uint8_t *)malloc(src_len);
            uint8_t *dst = (uint8_t *)malloc((size_t)n);
            for (size_t i = 0; i < src_len; i++) src[i] = (uint8_t)xorshift();
            gather_row(dst, src, n, s, 1);
            hash = fnv1a(dst, (size_t)n, hash);
            free(src); free(dst);
        }
    }
    /* 2. block_sums kernel=2,4,8,16 on odd counts */
    int kernels[] = {2, 4, 8, 16};
    for (int ki = 0; ki < 4; ki++) {
        int k = kernels[ki];
        int counts[] = {1, 2, 7, 8, 9, 15, 16, 17, 33};
        for (int ci = 0; ci < 9; ci++) {
            int cnt = counts[ci];
            uint8_t *row = (uint8_t *)malloc((size_t)cnt * k);
            uint16_t *sum = (uint16_t *)malloc((size_t)cnt * sizeof(uint16_t));
            for (int i = 0; i < cnt * k; i++) row[i] = (uint8_t)xorshift();
            block_sums(row, sum, cnt, k);
            hash = fnv1a(sum, (size_t)cnt * sizeof(uint16_t), hash);
            free(row); free(sum);
        }
    }
    /* 3. dark_bits & expand4 & pair_diffs */
    for (int li = 0; li < 12; li++) {
        int lw = lens[li];
        int words = (lw + 63) / 64;
        uint8_t *row = (uint8_t *)calloc((size_t)words * 64, 1);
        uint8_t *thr = (uint8_t *)calloc((size_t)words * 64, 1);
        uint64_t *bits = (uint64_t *)calloc((size_t)words, sizeof(uint64_t));
        for (int i = 0; i < lw; i++) row[i] = (uint8_t)xorshift(), thr[i] = (uint8_t)xorshift();
        dark_bits(row, thr, lw, bits);
        hash = fnv1a(bits, (size_t)words * sizeof(uint64_t), hash);
        uint8_t *exp = (uint8_t *)malloc((size_t)lw * 4);
        expand4(exp, row, lw);
        hash = fnv1a(exp, (size_t)lw * 4, hash);
        uint8_t *pd = (uint8_t *)malloc((size_t)(lw / 2 + 1));
        pair_diffs(row, lw / 2, pd);
        hash = fnv1a(pd, (size_t)(lw / 2), hash);
        free(row); free(thr); free(bits); free(exp); free(pd);
    }
    /* 4. tile_row_minmax on odd widths and short bands */
    int widths[] = {1, 3, 4, 5, 63, 64, 65, 127, 128, 129};
    for (int wi = 0; wi < 10; wi++) {
        int lw = widths[wi];
        for (int lh = 1; lh <= 7; lh++) {
            int tw = (lw + 3) / 4;
            uint8_t *L = (uint8_t *)malloc((size_t)lw * lh);
            for (int i = 0; i < lw * lh; i++) L[i] = (uint8_t)xorshift();
            uint8_t *vmin = (uint8_t *)malloc((size_t)tw * 4 + 16);
            uint8_t *vmax = (uint8_t *)malloc((size_t)tw * 4 + 16);
            uint8_t *tmin = (uint8_t *)malloc((size_t)tw);
            uint8_t *tmax = (uint8_t *)malloc((size_t)tw);
            for (int ty = 0; ty < (lh + 3) / 4; ty++) {
                tile_row_minmax(L, (size_t)lw, lw, lh, ty, tw, vmin, vmax, tmin, tmax);
                hash = fnv1a(tmin, (size_t)tw, hash);
                hash = fnv1a(tmax, (size_t)tw, hash);
            }
            free(L); free(vmin); free(vmax); free(tmin); free(tmax);
        }
    }
    /* 5. profile_fixed with max pixels (255) & random */
    {
        int w = 64, h = 64;
        uint8_t *img = (uint8_t *)malloc((size_t)w * h);
        for (int i = 0; i < w * h; i++) img[i] = (i < 1024) ? 255 : (uint8_t)xorshift();
        int64_t prof[16];
        for (int t = 0; t < 20; t++) {
            memset(prof, 0, sizeof prof);
            int32_t fxp = (int32_t)((24 + (xorshift() % 16)) * 65536 + (xorshift() & 65535));
            int32_t fyp = (int32_t)((24 + (xorshift() % 16)) * 65536 + (xorshift() & 65535));
            int32_t ixp = (int32_t)(((int)(xorshift() % 3) - 1) * 65536 + (int)(xorshift() & 65535) - 32768);
            int32_t iyp = (int32_t)(((int)(xorshift() % 3) - 1) * 65536 + (int)(xorshift() & 65535) - 32768);
            profile_fixed(img, w, fxp, fyp, ixp, iyp, t & 1 ? 11 : 15, prof);
            hash = fnv1a(prof, (size_t)(t & 1 ? 11 : 15) * sizeof(int64_t), hash);
        }
        /* All 255 case specifically */
        memset(img, 255, (size_t)w * h);
        memset(prof, 0, sizeof prof);
        profile_fixed(img, w, 10 * 65536 + 32768, 10 * 65536 + 32768, 65536, 65536, 15, prof);
        hash = fnv1a(prof, 15 * sizeof(int64_t), hash);
        if (prof[0] != (int64_t)255 * 16777216LL) {
            printf("MISMATCH on 255 profile_fixed: got %lld expected %lld\n", (long long)prof[0], (long long)255 * 16777216LL);
        }
        free(img);
    }
    /* 6. sample_points_impl including NaN, -inf, +inf, -0.0, inverted */
    {
        int w = 32, h = 32;
        uint8_t *img = (uint8_t *)malloc((size_t)w * h);
        for (int i = 0; i < w * h; i++) img[i] = (uint8_t)xorshift();
        double H[9] = {30.0, 1.0, 0.5, -1.0, 30.0, 0.5, 0.0, 0.0, 1.0};
        double u[9] = {0.1, 0.5, -5.0, 5.0, NAN, INFINITY, -INFINITY, -0.0, 0.99};
        double v[9] = {0.2, 0.5, 0.5, 5.0, 0.5, NAN, 0.5, -0.0, 0.99};
        double out[9];
        for (int inv = 0; inv < 2; inv++) {
            image_view im = {img, w, h, w, inv, NULL};
            sample_points(&im, H, u, v, 9, out);
            hash = fnv1a(out, sizeof out, hash);
        }
        free(img);
    }
    printf("SIMD_HASH=%016llx\n", (unsigned long long)hash);
    return 0;
}
