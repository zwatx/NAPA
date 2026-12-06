/* Part D repro: share of random payload patterns the slack-2 early decode accepts (nearest code within
 * soft_or_max_hamming + 2 bits), per short-code family. */
#include "napa_core.c"
#include <stdio.h>
int main(void) {
    const char *names[] = {"tag16h5", "tagCircle21h7", "tag25h9", "tag36h10", "tag36h11"};
    for (int f = 0; f < 5; f++) {
        napa_detector *det = napa_create_family(names[f]);
        family_layout *L = &det->fam;
        int maxh = 3 < L->max_hamming ? 3 : L->max_hamming; /* params max_hamming 3, capped */
        int soft = L->soft_hamming > maxh ? L->soft_hamming : maxh;
        int bits = soft + 2;
        uint64_t trials = L->nbits <= 22 ? ((uint64_t)1 << L->nbits) : 2000000, hit = 0, x = 88172645463325252ull;
        for (uint64_t i = 0; i < trials; i++) {
            uint64_t code;
            if (L->nbits <= 22) code = i;
            else { x ^= x << 13; x ^= x >> 7; x ^= x << 17; code = x & L->mask; }
            int d;
            hit += nearest_code(det, code, bits, &d) >= 0;
        }
        printf("%-14s early max_bits %d: %.4f of random patterns accepted\n", names[f], bits, (double)hit / trials);
        napa_destroy(det);
    }
    return 0;
}
