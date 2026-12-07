/* Part E review repro: does max_hamming = 0 guarantee exact codes for every family? */
#include "napa_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(void) {
    for (int f = 0; f < napa_family_count(); f++) {
        const char *name = napa_family_name(f);
        napa_family_layout L;
        napa_family_info(name, &L);
        const int cell = 10, W = 200, H = 200, x0 = 30, y0 = 30;
        uint8_t *img = malloc((size_t)W * H);
        memset(img, 235, (size_t)W * H);
        uint64_t code;
        napa_family_code(name, 3, &code);
        /* Upstream AprilTag's drawing, as napa_vision.tags.tag_cells does it: black, a one-cell white ring (around
         * the square for classic families, the square's own border for reversed ones), then the data cells. Reversed
         * families leave every other cell outside the black frame blank. */
        const int total = L.total_width, outer = (total - L.width) / 2, ring = L.width + (L.reversed ? 0 : 2);
        const int start = (total - ring) / 2;
        int white[16][16], bit[16][16];
        for (int y = 0; y < total; y++)
            for (int x = 0; x < total; x++) {
                const int on_ring = (y == start || y == start + ring - 1) && x >= start && x < start + ring;
                white[y][x] = on_ring || ((x == start || x == start + ring - 1) && y >= start && y < start + ring);
                bit[y][x] = -1;
            }
        for (int k = 0; k < L.nbits; k++) {
            bit[L.y[k] + outer][L.x[k] + outer] = k;
            white[L.y[k] + outer][L.x[k] + outer] = (int)((code >> (L.nbits - 1 - k)) & 1);
        }
        if (L.reversed)
            for (int y = 0; y < total; y++)
                for (int x = 0; x < total; x++) {
                    const double d = fmax(fabs(x - outer - (L.width - 1) / 2.0), fabs(y - outer - (L.width - 1) / 2.0));
                    if (bit[y][x] < 0 && d != (L.width - 1) / 2.0 && d != (L.width + 1) / 2.0) white[y][x] = 1;
                }
        int flipped = 0;
        for (int cy = 0; cy < total; cy++)
            for (int cx = 0; cx < total; cx++) {
                uint8_t v = white[cy][cx] ? 235 : 20;
                /* one payload bit drawn just across the threshold: the least certain, wrong reading */
                if (bit[cy][cx] >= 0 && !flipped && white[cy][cx]) { v = 120; flipped = 1; }
                for (int py = 0; py < cell; py++)
                    for (int px = 0; px < cell; px++) {
                        int y = y0 + cy * cell + py, x = x0 + cx * cell + px;
                        if (x < W && y < H) img[y * W + x] = v;
                    }
            }
        napa_detector *det = napa_create_family(name);
        napa_params p = {16, 0, 20, 0, 0, 0}; /* max_hamming 0: exact codes only, by the header */
        napa_detection out[8];
        int n = napa_detect(det, img, W, H, W, &p, out, 8);
        printf("%-18s recommended %d family-max %d  max_hamming=0 -> n=%d", name, L.recommended_hamming, L.max_hamming, n);
        for (int i = 0; i < n; i++) printf(" [id %d hamming %d]", out[i].id, out[i].hamming);
        printf("\n");
        napa_destroy(det);
        free(img);
    }
    return 0;
}
