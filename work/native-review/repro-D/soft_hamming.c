/* Part D repro: with max_hamming = 0, does a short-code family still report corrected bits (decode_quad_impl's soft path)?
 * Also: rotating the image by 90 degrees must rotate the reported corners with it (decode_quad_impl's rotation mapping). */
#include "napa_core.c"
#include <stdio.h>

enum { CELL = 16, SIZE = 320 };

/* Draw `family` code `id` with its square's top-left at (ox, oy); cells listed in `wrong` get grey `level` flipped. */
static void draw(uint8_t *img, const char *family, int id, int ox, int oy, const int *wrong, int nwrong) {
    napa_family_layout info;
    uint64_t code;
    if (napa_family_info(family, &info) != 0 || napa_family_code(family, id, &code) != 0) exit(2);
    memset(img, 255, SIZE * SIZE);
    for (int y = 0; y < info.width * CELL; y++)
        for (int x = 0; x < info.width * CELL; x++) img[(oy + y) * SIZE + ox + x] = 0; /* border and default black */
    for (int k = 0; k < info.nbits; k++) {
        int white = (int)(code >> (info.nbits - 1 - k) & 1);
        uint8_t v = white ? 255 : 0;
        for (int w = 0; w < nwrong; w++)
            if (wrong[w] == k) v = white ? 118 : 137; /* just across the threshold: the least certain readings */
        for (int y = 0; y < CELL; y++)
            for (int x = 0; x < CELL; x++) img[(oy + info.y[k] * CELL + y) * SIZE + ox + info.x[k] * CELL + x] = v;
    }
}

static void rotate90(const uint8_t *src, uint8_t *dst) { /* dst(x, y) = src(y, SIZE - 1 - x): counter-clockwise */
    for (int y = 0; y < SIZE; y++)
        for (int x = 0; x < SIZE; x++) dst[y * SIZE + x] = src[x * SIZE + (SIZE - 1 - y)];
}

int main(void) {
    static uint8_t img[SIZE * SIZE], rot[SIZE * SIZE];
    napa_params p = {16, 0, 20, 22, 0, 0};
    napa_detection out[4];
    const char *fams[] = {"tag16h5", "tag25h9", "tag36h10", "tag36h11"};
    for (int f = 0; f < 4; f++) {
        napa_detector *det = napa_create_family(fams[f]);
        int wrong[2] = {3, 9};
        draw(img, fams[f], 7, 100, 100, wrong, 2);
        int n = napa_detect(det, img, SIZE, SIZE, SIZE, &p, out, 4);
        printf("%-9s max_hamming=0, two flipped near-threshold bits: n=%d", fams[f], n);
        if (n > 0) printf(" id=%d hamming=%d", out[0].id, out[0].hamming);
        printf("\n");
        /* rotation consistency on a clean tag */
        draw(img, fams[f], 7, 100, 100, NULL, 0);
        int n0 = napa_detect(det, img, SIZE, SIZE, SIZE, &p, out, 1);
        rotate90(img, rot);
        napa_detection r[1];
        int n1 = napa_detect(det, rot, SIZE, SIZE, SIZE, &p, r, 1);
        if (n0 == 1 && n1 == 1) {
            /* rotated point (x, y) came from source (SIZE - 1 - y, x) */
            double worst = 0;
            for (int k = 0; k < 4; k++) {
                double sx = SIZE - 1 - r[0].corners[2 * k + 1], sy = r[0].corners[2 * k];
                double e = hypot(sx - out[0].corners[2 * k], sy - out[0].corners[2 * k + 1]);
                worst = e > worst ? e : worst;
            }
            printf("          rotation: ids %d/%d, worst corner mismatch %.3f px\n", out[0].id, r[0].id, worst);
        } else printf("          rotation: n0=%d n1=%d\n", n0, n1);
        napa_destroy(det);
    }
    return 0;
}
