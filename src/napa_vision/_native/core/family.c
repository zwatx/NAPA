/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * tag families: rotated codes, the multi-index code lookup, layouts and the family API. */

/* ---------------------------------------------------------------- family */

static uint64_t rotate_bits(const uint64_t code, const int8_t *perm, int nbits) {
    uint64_t out = 0;
    for (int k = 0; k < nbits; k++) out = (out << 1) | ((code >> (nbits - 1 - perm[k])) & 1u);
    return out;
}

static void free_index(code_index *ix) {
    for (int b = 0; b < 6; b++) {
        free(ix->start[b]);
        free(ix->list[b]);
    }
}

/* Split nbits into `blocks` blocks of bits (low bits first; the larger blocks last) and index every
 * rotated code by each block's value. Returns -1 if out of memory. */
static int build_index(code_index *ix, const uint64_t *codes, int n, int nbits, int blocks, int probe) {
    ix->blocks = blocks;
    ix->probe = probe;
    for (int b = 0, shift = 0; b < blocks; b++) {
        ix->shift[b] = shift;
        ix->bits[b] = nbits / blocks + (b >= blocks - nbits % blocks ? 1 : 0);
        shift += ix->bits[b];
        size_t buckets = (size_t)1 << ix->bits[b];
        uint32_t *st = (uint32_t *)calloc(buckets + 1, sizeof(uint32_t));
        uint32_t *ls = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        ix->start[b] = st, ix->list[b] = ls;
        if (st == NULL || ls == NULL) return -1;
        uint64_t m = buckets - 1;
        for (int i = 0; i < n; i++) st[((codes[i] >> ix->shift[b]) & m) + 1]++;
        for (size_t v = 0; v < buckets; v++) st[v + 1] += st[v];
        /* Fill each bucket in code order, using the next bucket's start as a cursor, then shift back. */
        for (int i = 0; i < n; i++) ls[st[(codes[i] >> ix->shift[b]) & m]++] = (uint32_t)i;
        for (size_t v = buckets; v > 0; v--) st[v] = st[v - 1];
        st[0] = 0;
    }
    return 0;
}

/* Index of the rotated code nearest `code` within max_bits (at most 5), the first in table order on a tie, or -1.
 * A code within the family's max_hamming is the only one that near (codes are 2 * max_hamming + 1 apart), so the
 * search stops there; a farther match must be compared with every other code within max_bits. */
static int nearest_code(napa_detector *det, uint64_t code, int max_bits, int *distance) {
    family_layout *L = &det->fam;
    const code_index *ix = max_bits <= 3 ? &L->index3 : &L->index5;
    /* Wider buckets repeat enough reads to justify stamping. In the unique-match
     * path or with narrow probe buckets, repeating a popcount is cheaper. */
    const int use_stamp = max_bits > L->max_hamming && !ix->probe;
    if (use_stamp && ++L->stamp_now == 0) {
        memset(L->stamp, 0, sizeof(uint32_t) * (size_t)L->nrot);
        L->stamp_now = 1;
    }
    int best = -1, best_d = max_bits + 1;
    for (int b = 0; b < ix->blocks; b++) {
        const uint32_t *st = ix->start[b];
        const uint32_t *ls = ix->list[b];
        uint64_t v0 = (code >> ix->shift[b]) & (((uint64_t)1 << ix->bits[b]) - 1);
        for (int flip = -1; flip < (ix->probe ? ix->bits[b] : 0); flip++) {
            uint64_t v = flip < 0 ? v0 : v0 ^ ((uint64_t)1 << flip);
            for (uint32_t e = st[v]; e < st[v + 1]; e++) {
                uint32_t i = ls[e];
                if (use_stamp) {
                    if (L->stamp[i] == L->stamp_now) continue;
                    L->stamp[i] = L->stamp_now;
                }
                int d = napa_popcount64(code ^ L->codes[i]);
                if (d <= L->max_hamming && d <= max_bits) {
                    *distance = d;
                    return (int)i;
                }
                if (d < best_d || (d == best_d && (int)i < best)) best = (int)i, best_d = d;
            }
        }
    }
    if (best >= 0) *distance = best_d;
    return best;
}

static int errors_connected(const family_layout *L, uint64_t diff);

static const napa_family *find_family(const char *name) {
    if (name == NULL) return NULL;
    for (int i = 0; i < NAPA_FAMILY_COUNT; i++)
        if (strcmp(napa_families[i].name, name) == 0) return &napa_families[i];
    return NULL;
}

static void free_family(family_layout *L) {
    free(L->codes);
    free(L->ids);
    free(L->rotations);
    free(L->stamp);
    free_index(&L->index3);
    free_index(&L->index5);
}

/* Geometry and correction limits need no code tables, including for metadata-only queries. */
static int init_layout(family_layout *L, const napa_family *f, int8_t perm[64]) {
    memset(L, 0, sizeof *L);
    L->f = f;
    L->width = f->width, L->nbits = f->nbits, L->ncodes = f->ncodes, L->nrot = 4 * f->ncodes;
    L->cells = f->width;
    L->is_tag36h11 = strcmp(f->name, "tag36h11") == 0;
    for (int j = 0; j < BORDER_PROFILE_SAMPLES; j++) {
        double t = (-0.5 + 2.0 * j / (BORDER_PROFILE_SAMPLES - 1)) / L->cells;
        L->border_depth[0][j] = t;
        L->border_depth[1][j] = 1 - t;
    }
    /* Each side's clipping estimate averages about (width - 2) / 2 border measurements: allow its noise. */
    L->bias_slack = sqrt(6.0 / (f->width - 2));
    L->max_hamming = (f->min_distance - 1) / 2;
    L->mask = f->nbits == 64 ? ~(uint64_t)0 : (((uint64_t)1 << f->nbits) - 1);
    int lo = 0, hi = f->width - 1;
    for (int k = 0; k < f->nbits; k++) {
        lo = f->x[k] < lo ? f->x[k] : lo, lo = f->y[k] < lo ? f->y[k] : lo;
        hi = f->x[k] > hi ? f->x[k] : hi, hi = f->y[k] > hi ? f->y[k] : hi;
    }
    L->outer = -lo, L->grid = hi - lo + 1;
    /* Asymmetric, or over 16 cells or 64 bits. */
    if (L->outer != hi - (f->width - 1) || L->grid > 16 || f->nbits > 64) return -1;
    for (int i = 0; i < L->grid + 2; i++)
        L->cell_center[i] = (i - L->outer - 0.5) / L->cells;
    for (int k = 0; k < f->nbits; k++) {
        int gx = f->x[k] + L->outer, gy = f->y[k] + L->outer;
        L->cell[k] = (uint8_t)(gy * L->grid + gx);
        L->is_data[gy * L->grid + gx] = 1;
    }
    for (int k = 0; k < f->nbits; k++) {
        int gx = L->cell[k] % L->grid, gy = L->cell[k] / L->grid;
        /* Turned 90 degrees counter-clockwise, as numpy's rot90: out[y][x] = in[x][grid - 1 - y]. */
        int src = gx * L->grid + (L->grid - 1 - gy);
        perm[k] = -1;
        for (int j = 0; j < f->nbits; j++)
            if (L->cell[j] == src) perm[k] = (int8_t)j;
        if (perm[k] < 0) return -1; /* a layout that doesn't rotate onto itself */
        for (int j = 0; j < f->nbits; j++) {
            int dx = L->cell[j] % L->grid - gx, dy = L->cell[j] / L->grid - gy;
            if (j != k && dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) L->near[k] |= (uint64_t)1 << (f->nbits - 1 - j);
        }
    }
    /* How likely a random pattern is to fall within h bits of some rotated code: nrot * sum_k C(n, k) / 2^n,
     * with three-bit corrections counted only for touching cells (errors_connected). Correct outright up to
     * the largest h whose chance is at most 1e-4, about three times tag36h11's at 3. */
    double placements[4] = {1, f->nbits, 0.5 * f->nbits * (f->nbits - 1), 0};
    for (int a = 0; a < f->nbits; a++)
        for (int b = a + 1; b < f->nbits; b++)
            for (int c = b + 1; c < f->nbits; c++) {
                uint64_t bits = ((uint64_t)1 << (f->nbits - 1 - a)) | ((uint64_t)1 << (f->nbits - 1 - b)) |
                                ((uint64_t)1 << (f->nbits - 1 - c));
                placements[3] += errors_connected(L, bits);
            }
    double chance = 0;
    L->piece_hamming = -1;
    for (int h = 0; h <= 3 && h <= L->max_hamming; h++) {
        chance += L->nrot * placements[h] / ldexp(1.0, f->nbits);
        if (h == 0 || chance <= 1e-4) L->hard_hamming = h;
        /* split_touching proposes many more blobs, mostly not tags: its pieces may correct only as many
         * bits as keep chance matches no likelier than tag36h11's at 2 (2.3e-5). Short codes (tag16h5,
         * tagCircle21h7) match random pieces too often even exactly, and aren't split. */
        if (h <= 2 && chance <= 2.5e-5) L->piece_hamming = h;
        if (chance > 1e-4) break;
    }
    /* Families that can't afford three hard corrections get soft ones (decode_quad), up to 3 bits. */
    int cap = L->max_hamming < 3 ? L->max_hamming : 3;
    L->soft_hamming = L->hard_hamming < cap ? cap : 0;
    L->recommended_hamming = L->soft_hamming ? L->soft_hamming : L->hard_hamming;
    return 0;
}

/* Allocate and populate the tables only when creating a detector. */
static int load_family(family_layout *L, const napa_family *f) {
    int8_t perm[64];
    if (init_layout(L, f, perm) != 0) return -1;
    L->codes = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)L->nrot);
    L->ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)L->nrot);
    L->rotations = (int8_t *)malloc((size_t)L->nrot);
    L->stamp = (uint32_t *)calloc((size_t)L->nrot, sizeof(uint32_t));
    if (L->codes == NULL || L->ids == NULL || L->rotations == NULL || L->stamp == NULL) return -1;
    int max_dark = 0;
    for (int id = 0; id < f->ncodes; id++) {
        /* Napa reads reversed families on the inverted image, where a printed white cell is dark. */
        uint64_t code = f->reversed ? ~f->codes[id] & L->mask : f->codes[id];
        int dark = 0;
        for (int k = 0; k < f->nbits; k++) {
            int gx = L->cell[k] % L->grid - L->outer, gy = L->cell[k] / L->grid - L->outer;
            int inside = gx > 0 && gy > 0 && gx < f->width - 1 && gy < f->width - 1;
            dark += inside && !((code >> (f->nbits - 1 - k)) & 1);
        }
        max_dark = dark > max_dark ? dark : max_dark;
        for (int rot = 0; rot < 4; rot++) {
            int index = rot * f->ncodes + id;
            L->codes[index] = code;
            L->ids[index] = id;
            L->rotations[index] = (int8_t)rot;
            code = rotate_bits(code, perm, f->nbits);
        }
    }
    /* Interior cells that aren't data (tagCustom48h12's centre) are left blank on the official artwork:
     * printed white, they're dark on the inverted image. Count them as dark. */
    for (int gy = 1; gy < f->width - 1; gy++)
        for (int gx = 1; gx < f->width - 1; gx++) max_dark += !L->is_data[(gy + L->outer) * L->grid + gx + L->outer];
    /* A tag36h11 tag is at most 54/64 dark (every code has at least 10 white payload cells); blobs are
     * rejected above 0.95 of the grown quad. Other families keep the same slack over their own bound. */
    int dark_cells = 4 * (f->width - 1) + max_dark;
    L->fill_limit = 0.95 + ((double)dark_cells / (f->width * f->width) - 54.0 / 64.0);
    if (build_index(&L->index3, L->codes, L->nrot, f->nbits, 4, 0) != 0) return -1;
    /* For wider codes or larger tables, probe three blocks including every one-bit change.
     * Five errors leave at least one block with at most one wrong bit. Narrower codes
     * use six exact blocks, where one block must be unchanged. */
    const int probe = L->nrot > 4096 || f->nbits >= 36;
    if (build_index(&L->index5, L->codes, L->nrot, f->nbits, probe ? 3 : 6, probe) != 0) return -1;
    return 0;
}

int napa_tag36h11_code(int id, uint64_t *code) {
    return napa_family_code("tag36h11", id, code);
}

int napa_family_code(const char *family, int id, uint64_t *code) {
    const napa_family *f = find_family(family);
    if (f == NULL || code == NULL || id < 0 || id >= f->ncodes) return -1;
    *code = f->codes[id];
    return 0;
}

int napa_params_size(void) { return (int)sizeof(napa_params); }

int napa_family_count(void) { return NAPA_FAMILY_COUNT; }

const char *napa_family_name(int index) {
    return index >= 0 && index < NAPA_FAMILY_COUNT ? napa_families[index].name : NULL;
}

int napa_family_info(const char *family, napa_family_layout *info) {
    const napa_family *f = find_family(family);
    if (f == NULL || info == NULL) return -1;
    info->ncodes = f->ncodes, info->nbits = f->nbits, info->width = f->width, info->total_width = f->total_width;
    info->reversed = f->reversed, info->min_distance = f->min_distance;
    family_layout L;
    int8_t perm[64];
    if (init_layout(&L, f, perm) != 0) return -1;
    info->max_hamming = L.max_hamming < 3 ? L.max_hamming : 3;
    info->recommended_hamming = L.recommended_hamming;
    for (int k = 0; k < 64; k++) {
        info->x[k] = k < f->nbits ? f->x[k] : 0;
        info->y[k] = k < f->nbits ? f->y[k] : 0;
    }
    return 0;
}
