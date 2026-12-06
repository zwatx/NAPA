/* Part B review: banded vs serial labelling with a borrowed exact-size level, saved extrema out and in. */
#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>

static uint32_t seed = 99;
static uint32_t rnd(void) { return seed = seed * 1664525u + 1013904223u; }

int main(void) {
    static const int sizes[][2] = {{320, 320}, {385, 257}, {129, 777}, {64, 1601}, {641, 161}, {1, 0}};
    int fails = 0, cases = 0;
    for (int s = 0; sizes[s][1]; s++) {
        const int w = sizes[s][0], h = sizes[s][1], tw = (w + 3) / 4, th = (h + 3) / 4;
        const size_t pixels = (size_t)w * h, tiles = (size_t)tw * th;
        for (int mode = 0; mode < 3; mode++)
            for (int shadow = 0; shadow < 2; shadow++) {
                napa_detector *det = napa_create();
                if (!det || ensure_buffers(det, pixels, tiles, (size_t)w, pixels / 2 + (size_t)h + 1)) return 2;
                uint8_t *view = malloc(pixels);
                for (size_t i = 0; i < pixels; i++) {
                    int x = (int)(i % w), y = (int)(i / w);
                    view[i] = mode == 0 ? (uint8_t)(rnd() >> 24) : mode == 1 ? (rnd() % 5 == 0 ? 0 : 255)
                            : (((x / 9 + y / 7) & 1) ? 30 : 220);
                }
                det->floors = malloc(1);
                det->floors[0] = 8, det->floor_cols = det->floor_rows = 1, det->floor_uniform = 1;
                det->level_view = view;
                uint8_t *ex_serial = malloc(2 * tiles), *ex_band = malloc(2 * tiles);
                memset(ex_serial, 0xaa, 2 * tiles), memset(ex_band, 0x55, 2 * tiles);
                det->level_extrema_out = ex_serial;
                const int n = threshold_rows(det, w, h, 1, 0, shadow, 0, th, 0);
                napa_run *runs = malloc((size_t)n * sizeof *runs);
                int32_t *roots = malloc((size_t)n * sizeof *roots);
                memcpy(runs, det->runs, (size_t)n * sizeof *runs);
                for (int i = 0; i < n; i++) roots[i] = find_root(det->parent, i);
                for (int threads = 2; threads <= 6; threads += 4) {
                    for (int in = 0; in < 2; in++) {
                        napa_set_threads(det, threads);
                        det->level_extrema_out = in ? NULL : ex_band;
                        det->level_extrema_in = in ? ex_serial : NULL;
                        int m = threshold_level(det, w, h, 1, 0, shadow);
                        det->level_extrema_in = NULL;
                        cases++;
                        if (m != n) { printf("count %d vs %d\n", m, n); fails++; continue; }
                        for (int i = 0; i < n; i++)
                            if (memcmp(&runs[i], &det->runs[i], shadow ? 6 : 8) || find_root(det->parent, i) != roots[i]) {
                                printf("%dx%d mode %d shadow %d threads %d in %d run %d differs\n", w, h, mode, shadow, threads, in, i);
                                fails++;
                                break;
                            }
                        if (!in && memcmp(ex_serial, ex_band, 2 * tiles)) { printf("extrema differ %dx%d\n", w, h); fails++; }
                    }
                }
                det->level_view = NULL;
                free(view), free(runs), free(roots), free(ex_serial), free(ex_band);
                napa_destroy(det);
            }
    }
    printf("%d cases, %d failures\n", cases, fails);
    return fails != 0;
}
