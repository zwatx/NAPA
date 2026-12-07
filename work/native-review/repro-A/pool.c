#include "napa_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    const int w = 1280, h = 960;
    uint8_t *img = malloc((size_t)w * h);
    memset(img, 200, (size_t)w * h);
    srand(1);
    for (int n = 0; n < 300; n++) { /* dark squares with light holes: many tag-like candidates */
        int s = 12 + rand() % 60, x = rand() % (w - s), y = rand() % (h - s);
        for (int yy = y; yy < y + s; yy++) for (int xx = x; xx < x + s; xx++) img[(size_t)yy * w + xx] = 30;
        for (int yy = y + s/4; yy < y + s/2; yy++) for (int xx = x + s/4; xx < x + s/2; xx++) img[(size_t)yy * w + xx] = 220;
    }
    napa_params p = {16, 1, 20, 22, 25, 2};
    napa_detection out[64];
    napa_detector *det = napa_create();
    int counts[4] = {1, 4, 16, 2}, ref = -9;
    for (int i = 0; i < 4; i++) {
        if (napa_set_threads(det, counts[i]) != 0) { puts("set_threads failed"); return 1; }
        for (int r = 0; r < 3; r++) {
            int n = napa_detect(det, img, w, h, w, &p, out, 64);
            if (ref == -9) ref = n;
            if (n != ref) { printf("mismatch threads=%d n=%d ref=%d\n", counts[i], n, ref); return 1; }
        }
    }
    printf("threads 1/4/16/2 agree: %d detections; invalid threads -> %d %d\n", ref, napa_set_threads(det, 0), napa_set_threads(det, 17));
    napa_destroy(det);
    free(img);
    return 0;
}
