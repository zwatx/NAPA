/* Part E review repro: does max_hamming = 0 guarantee exact codes for every family? */
#include "napa_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        const int total = L.total_width, pad = (total - L.width) / 2;
        int flipped = 0;
        for (int cy = 0; cy < total; cy++)
            for (int cx = 0; cx < total; cx++) {
                int sx = cx - pad, sy = cy - pad, white = sx < 0 || sy < 0 || sx >= L.width || sy >= L.width;
                uint8_t v;
                int bit = -1;
                if (!white) {
                    int border = sx == 0 || sy == 0 || sx == L.width - 1 || sy == L.width - 1;
                    if (!border)
                        for (int k = 0; k < L.nbits; k++)
                            if (L.x[k] == sx && L.y[k] == sy) bit = k, white = (int)((code >> (L.nbits - 1 - k)) & 1);
                }
                if (L.reversed) white = !white;
                v = white ? 235 : 20;
                /* one payload bit drawn just across the threshold: the least certain, wrong reading */
                if (bit >= 0 && !flipped && white == !L.reversed) { v = 120; flipped = 1; }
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
