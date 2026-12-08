/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* The early read on a tag's unrefined corners (slack 2) only screens candidates. A pass that decodes at max_hamming
 * 0, such as the one for undersized outlines, must still let it through when the unrefined corners misread more
 * bits than 2: the family's soft range plus the slack. Tag 3 is drawn with every corner exact and soft range + 1
 * payload cells inverted. Run through test_native_speed_kernels.py. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

enum { CELL = 12, MARGIN = 24 };

int main(void) {
    const char *families[] = {"tag16h5", "tag25h9", "tag36h10"};
    for (int f = 0; f < 3; f++) {
        napa_detector *det = napa_create_family(families[f]);
        napa_family_layout info;
        uint64_t code;
        assert(det != NULL && napa_family_info(families[f], &info) == 0);
        assert(napa_family_code(families[f], 3, &code) == 0 && !info.reversed);
        const int size = info.width * CELL + 2 * MARGIN, wrong = det->fam.soft_hamming + 1;
        assert(wrong >= 3 && wrong <= 4);
        uint8_t *pixels = (uint8_t *)malloc((size_t)size * size);
        assert(pixels != NULL);
        memset(pixels, 230, (size_t)size * size);
        for (int y = 0; y < info.width * CELL; y++)
            for (int x = 0; x < info.width * CELL; x++) pixels[(MARGIN + y) * size + MARGIN + x] = 25;
        for (int k = 0; k < info.nbits; k++) {
            const int white = (int)(code >> (info.nbits - 1 - k) & 1) ^ (k < wrong);
            for (int y = 0; y < CELL; y++)
                for (int x = 0; x < CELL; x++)
                    pixels[(MARGIN + info.y[k] * CELL + y) * size + MARGIN + info.x[k] * CELL + x] = white ? 230 : 25;
        }
        const double lo = MARGIN - 0.5, hi = MARGIN + info.width * CELL - 0.5;
        const image_view im = {pixels, size, size, size, 0, NULL};
        const napa_params exact = {8, 0, 20, 0, 0, 0};
        vec2 q[4] = {{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}};
        napa_detection early;
        assert(decode_quad(det, &im, q, &exact, 2, &early, NULL, NULL, NULL));
        assert(early.hamming <= wrong);
        /* The final read accepts exact codes only. */
        napa_detection final;
        memcpy(q, (vec2[4]){{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}}, sizeof q);
        assert(!decode_quad(det, &im, q, &exact, 0, &final, NULL, NULL, NULL));
        free(pixels);
        napa_destroy(det);
    }
    printf("early reads at max_hamming 0 screen within each family's soft range plus 2\n");
    return 0;
}
