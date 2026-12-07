/* Review repro (part C): does a calibrated lens lose tags whose border runs off the frame? */
#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>
static uint8_t *load(const char *path, int *w, int *h) {
    FILE *f = fopen(path, "rb");
    if (!f || fscanf(f, "P5 %d %d 255", w, h) != 2) return NULL;
    fgetc(f);
    uint8_t *p = malloc((size_t)*w * *h);
    if (fread(p, 1, (size_t)*w * *h, f) != (size_t)*w * *h) return NULL;
    fclose(f);
    return p;
}
int main(int argc, char **argv) {
    for (int a = 1; a < argc; a++) {
        int w, h;
        uint8_t *img = load(argv[a], &w, &h);
        if (!img) { printf("load failed\n"); return 1; }
        const double intr[5] = {0.9 * w, 0.9 * w, 0.5 * (w - 1), 0.5 * (h - 1), 0};
        const double lenses[3][5] = {{0}, {-0.05, 0, 0, 0, 0}, {-0.3, 0.1, 0, 0, 0}};
        for (int l = 0; l < 3; l++) {
            napa_detector *det = napa_create();
            napa_params p = {22, 2, 20, 22, 25, 2};
            if (l) napa_set_lens(det, NAPA_LENS_BROWN_CONRADY, intr, lenses[l], 5);
            napa_detection out[8];
            int n = napa_detect(det, img, w, h, w, &p, out, 8);
            printf("%-14s lens k1=%5.2f: %d detection(s)", argv[a], lenses[l][0], n);
            for (int i = 0; i < n; i++) printf("  id %d c0 (%.2f, %.2f)", out[i].id, out[i].corners[0], out[i].corners[1]);
            printf("\n");
            napa_destroy(det);
        }
        free(img);
    }
    return 0;
}
