/* Part D repro: per-family decode limits, the errors_connected count, and border_bias's 1.75 factor. */
#include "napa_core.c"
#include <stdio.h>

int main(void) {
    for (int i = 0; i < NAPA_FAMILY_COUNT; i++) {
        family_layout L;
        int8_t perm[64];
        if (init_layout(&L, &napa_families[i], perm) != 0) { printf("%s: init failed\n", napa_families[i].name); continue; }
        /* border_bias's factor is (cell - width) / delta = 2 - 2 / cells. */
        printf("%-18s width %2d grid %2d nbits %2d max_h %d rec %d soft %d piece %2d  bias factor %.4f (code uses 1.75)\n",
               napa_families[i].name, L.width, L.grid, L.nbits, L.max_hamming, L.recommended_hamming, L.soft_hamming,
               L.piece_hamming, 2.0 - 2.0 / L.cells);
        if (strcmp(napa_families[i].name, "tag36h11") == 0) {
            int connected = 0, total = 0;
            for (int a = 0; a < L.nbits; a++)
                for (int b = a + 1; b < L.nbits; b++)
                    for (int c = b + 1; c < L.nbits; c++) {
                        uint64_t bits = ((uint64_t)1 << (L.nbits - 1 - a)) | ((uint64_t)1 << (L.nbits - 1 - b)) |
                                        ((uint64_t)1 << (L.nbits - 1 - c));
                        connected += errors_connected(&L, bits), total++;
                    }
            printf("  tag36h11 connected three-bit placements: %d of %d\n", connected, total);
        }
    }
    return 0;
}
