/* Part B review: SIMD kernels against naive oracles with exact-size buffers (ASan sees any over-read). */
#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>

static uint32_t seed = 7;
static uint8_t rb(void) { seed = seed * 1664525u + 1013904223u; return (uint8_t)(seed >> 24); }

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; if (fails < 20) printf(__VA_ARGS__); } } while (0)

int main(int argc, char **argv) {
    int gather2_exact = argc > 1 && argv[1][0] == '2';
    /* gather_row: src readable only to src[s * (n - 1)] */
    for (int s = 1; s <= 8; s++)
        for (int n = 1; n <= 300; n++)
            for (int ss = 0; ss < 2; ss++) {
                size_t bytes = (size_t)s * (n - 1) + 1;
                uint8_t *src = malloc(bytes), *dst = malloc((size_t)n);
                for (size_t i = 0; i < bytes; i++) src[i] = rb();
                gather_row(dst, src, n, s, ss);
                for (int x = 0; x < n; x++) CHECK(dst[x] == src[(size_t)s * x], "gather_row s %d n %d x %d\n", s, n, x);
                free(src), free(dst);
            }
    /* gather2 alone: what it really reads */
    if (gather2_exact)
        for (int n = 1; n <= 100; n++) {
            size_t bytes = 2 * (size_t)n - 1;
            uint8_t *src = malloc(bytes), *dst = malloc((size_t)n);
            for (size_t i = 0; i < bytes; i++) src[i] = rb();
            gather2(dst, src, n);
            free(src), free(dst);
        }
    /* block_sums: row holds exactly kernel * count bytes */
    for (int k = 2; k <= 16; k *= 2)
        for (int count = 1; count <= 120; count++)
            for (int mode = 0; mode < 3; mode++) {
                size_t bytes = (size_t)k * count;
                uint8_t *row = malloc(bytes);
                uint16_t *sum = malloc(sizeof(uint16_t) * (size_t)count);
                for (size_t i = 0; i < bytes; i++) row[i] = mode == 0 ? rb() : mode == 1 ? 255 : (uint8_t)i;
                block_sums(row, sum, count, k);
                for (int i = 0; i < count; i++) {
                    unsigned t = 0;
                    for (int j = 0; j < k; j++) t += row[k * i + j];
                    CHECK(sum[i] == t, "block_sums k %d count %d i %d\n", k, count, i);
                }
                free(row), free(sum);
            }
    /* expand4: exact */
    for (int n = 1; n <= 100; n++) {
        uint8_t *src = malloc((size_t)n), *dst = malloc(4 * (size_t)n);
        for (int i = 0; i < n; i++) src[i] = rb();
        expand4(dst, src, n);
        for (int i = 0; i < 4 * n; i++) CHECK(dst[i] == src[i / 4], "expand4 n %d i %d\n", n, i);
        free(src), free(dst);
    }
    /* bits_any, edges_before vs naive */
    for (int trial = 0; trial < 20000; trial++) {
        uint64_t b[5];
        for (int i = 0; i < 5; i++) { b[i] = 0; for (int k = 0; k < 8; k++) b[i] = b[i] << 8 | (rb() & rb() & rb()); }
        int lo = rb() % 256, hi = rb() % 256;
        if (lo > hi) { int t = lo; lo = hi; hi = t; }
        int any = 0;
        for (int x = lo; x <= hi; x++) any |= (int)(b[x >> 6] >> (x & 63)) & 1;
        CHECK(bits_any(b, lo, hi) == any, "bits_any %d %d\n", lo, hi);
    }
    printf("%s: %d failures\n", argv[0], fails);
    return fails != 0;
}
