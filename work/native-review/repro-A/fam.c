#include "../../../src/napa_vision/_native/napa_core.c"
#include <stdio.h>
int main(void) {
    for (int i = 0; i < NAPA_FAMILY_COUNT; i++) {
        const napa_family *f = &napa_families[i];
        napa_detector *det = napa_create_family(f->name);
        if (!det) { printf("%s: create failed\n", f->name); continue; }
        family_layout *L = &det->fam;
        int mincell = 999, maxcell = -999;
        for (int k = 0; k < L->nbits; k++) { if (L->cell[k] < mincell) mincell = L->cell[k]; if (L->cell[k] > maxcell) maxcell = L->cell[k]; }
        /* chance per h, recomputed */
        double pl[4] = {1, f->nbits, 0.5*f->nbits*(f->nbits-1), 0};
        for (int a=0;a<f->nbits;a++) for (int b=a+1;b<f->nbits;b++) for (int c=b+1;c<f->nbits;c++) {
            uint64_t bits=((uint64_t)1<<(f->nbits-1-a))|((uint64_t)1<<(f->nbits-1-b))|((uint64_t)1<<(f->nbits-1-c));
            pl[3]+=errors_connected(L,bits);}
        double ch=0; printf("%-18s grid=%d outer=%d cell[%d..%d] maxh=%d rec=%d piece=%d soft=%d fill=%.4f chance:", f->name, L->grid, L->outer, mincell, maxcell, L->max_hamming, L->recommended_hamming, L->piece_hamming, L->soft_hamming, L->fill_limit);
        for (int h=0;h<=3;h++){ ch += L->nrot*pl[h]/ldexp(1.0,f->nbits); printf(" h%d=%.3g",h,ch);} printf("\n");
        /* check min distance between all rotated codes vs max_hamming uniqueness */
        int mind = 99;
        if (L->nrot <= 4*1000) for (int a=0;a<L->nrot;a++) for (int b=a+1;b<L->nrot;b++) if (L->ids[a]!=L->ids[b] || L->rotations[a]!=L->rotations[b]) { int d=napa_popcount64(L->codes[a]^L->codes[b]); if(d<mind) mind=d; }
        if (mind != 99) printf("   min pairwise distance among rotated codes: %d (declared %d)\n", mind, f->min_distance);
        napa_destroy(det);
    }
    return 0;
}
