/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * creating and destroying detectors, CPU feature checks, and scratch buffers. */

/* ---------------------------------------------------------------- lifecycle */

napa_detector *napa_create(void) { return napa_create_family("tag36h11"); }

#ifdef NAPA_SSSE3_DISPATCH
/* The CPU features the dispatched functions need. clang-cl defines __clang__, but __builtin_cpu_supports needs clang's
 * builtins library, which clang-cl doesn't link, so under _MSC_VER CPUID is read directly. */
static void cpu_features(int *ssse3, int *popcnt) {
#ifdef _MSC_VER
    int info[4];
    __cpuid(info, 1);
    *ssse3 = (info[2] >> 9) & 1;   /* leaf 1, ECX bit 9 */
    *popcnt = (info[2] >> 23) & 1; /* leaf 1, ECX bit 23 */
#else
    __builtin_cpu_init();
    *ssse3 = __builtin_cpu_supports("ssse3") != 0;
    const int pc = __builtin_cpu_supports("popcnt") != 0;
    *popcnt = pc | (pc && __builtin_cpu_supports("bmi2") ? 2 : 0);
#endif
}
#endif

napa_detector *napa_create_family(const char *family) {
    const napa_family *f = find_family(family);
    if (f == NULL) return NULL;
    napa_detector *det = (napa_detector *)calloc(1, sizeof(napa_detector));
    if (det == NULL || load_family(&det->fam, f) != 0) {
        napa_destroy(det);
        return NULL;
    }
    det->threads = 1;
#ifdef NAPA_SSSE3_DISPATCH
    cpu_features(&det->ssse3, &det->popcnt);
#endif
    return det;
}

static void band_free(napa_detector *det);
static void scratch_free(label_scratch *s);
/* Each worker owns its code stamps and replay arrays and borrows the immutable family tables. */
static void free_workers(napa_detector *det) {
    for (int w = 0; w < det->worker_count; w++) {
        free(det->workers[w].fam.stamp);
        free(det->workers[w].lens_candidates.entries);
        free(det->workers[w].lens_wholes.entries);
    }
    free(det->workers);
    det->workers = NULL, det->worker_count = 0;
}

/* n detectors for the pool's threads (see workers). Without them the threads still run, only without decoding ahead. */
static void make_workers(napa_detector *det, int n) {
    napa_detector *w = (napa_detector *)calloc((size_t)n, sizeof(napa_detector));
    if (w == NULL) return;
    det->workers = w;
    for (int i = 0; i < n; i++) {
        w[i].fam = det->fam;
        w[i].fam.stamp_now = 0;
        w[i].fam.stamp = (uint32_t *)calloc((size_t)det->fam.nrot, sizeof(uint32_t));
        if (w[i].fam.stamp == NULL) {
            free_workers(det);
            return;
        }
        det->worker_count = i + 1;
    }
}

/* The detector pool thread `worker` decodes on: det itself for the caller (0), else that thread's own. */
static napa_detector *thread_detector(napa_detector *det, int worker) {
    return worker == 0 ? det : &det->workers[worker - 1];
}

void napa_destroy(napa_detector *det) {
    if (det == NULL) return;
    free_workers(det);
    free(det->memo_order), free(det->cand_runs);
    free(det->spare.runs), free(det->spare.parent), free(det->spare.slot), free(det->spare.boxes), free(det->spare.level_bits);
    scratch_free(&det->spare.scratch);
    free(det->spare.cands), free(det->spare.memo), free(det->spare.memo_order), free(det->spare.cand_runs);
    free(det->dmemo), free(det->whole_index);
    pool_destroy(det->pool);
    free(det->rake_done);
    band_free(det);
    free(det->floor_hist);
    for (int i = 0; i < 32; i++) free(det->saved[i].tiles);
    free(det->level);
    free(det->failed);
    free(det->memo);
    free(det->lens_candidates.entries), free(det->lens_wholes.entries);
    free(det->regrow_stack);
    free(det->regrow_mark);
    free(det->tone_blur);
    free(det->blocked_candidates);
    free(det->blocked_codes);
    free(det->linear_frame);
    free(det->shrunk);
    free(det->soft);
    free(det->soft_candidates);
    free(det->recovery_fits);
    free_family(&det->fam);
    free(det->runs);
    free(det->parent);
    free(det->boxes);
    free(det->slot);
    free(det->cands);
    free(det->diag);
    free(det->neck);
    free(det->neck_root);
    free(det->pieces);
    free(det->piece_root);
    free(det->piece_cand);
    free(det->piece_next);
    free(det->piece_out);
    free(det->shape_out);
    free(det->shape_centers);
    free(det->fine_wholes);
    free(det->out_centers);
    free(det->piece_centers);
    free(det->fates);
    free(det->first_fits.entries), free(det->first_fits.slots);
    free(det->level_bits);
    scratch_free(&det->scratch);
    free(det->contour_tiles);
    free(det->floors);
    free(det->box_rows);
    free(det);
}

/* Reallocates p to hold `need` elements of `elem` bytes and sets *cap to need. On overflow or when out of memory it
 * returns NULL and leaves p and *cap as they were. Each caller picks need, so every buffer keeps its own first size and
 * growth factor. Arrays that share one capacity pass a scratch cap for all but the last. */
static void *grown(void *p, size_t *cap, size_t need, size_t elem) {
    if (need > SIZE_MAX / elem) return NULL;
    void *q = realloc(p, need * elem);
    if (q != NULL) *cap = need;
    return q;
}

enum { TILE = 4 }; /* samples per tile side */
/* Half-tile scratch rows: eight of minima and eight of maxima (a ring over half rows) and two of thresholds. */
enum { HALF_ROWS = 18 };
/* Bytes from one half-tile row to the next for a level row of lw samples: its (lw + 1) / 2 half tiles, then room for
 * the vector loads and zero padding past them. */
static inline size_t half_row_bytes(size_t lw) { return lw / 2 + 67; }
/* Grows s for level rows of up to `row` samples and up to `tiles` tiles. */
static int scratch_reserve(label_scratch *s, size_t row, size_t tiles) {
    if (row > s->row_capacity) {
        /* Row buffers run 128 bytes past the row: whole tiles plus whole 64-sample mask words. Tile rows hold up to
         * row / 4 + 1 tiles; the rest is room for vector loads past the last tile. */
        uint8_t **bytes[3] = {&s->row_min, &s->row_max, &s->row_thr}, **tile_rows[4] = {&s->nb_lo, &s->nb_hi, &s->nb_t, &s->nb_f};
        void *p;
        for (int k = 0; k < 3; k++) {
            if ((p = realloc(*bytes[k], row + 128)) == NULL) return -1;
            *bytes[k] = p;
        }
        for (int k = 0; k < 4; k++) {
            if ((p = realloc(*tile_rows[k], row / 4 + 32)) == NULL) return -1;
            *tile_rows[k] = p;
        }
        if ((p = realloc(s->row_bits, (row / 64 + 2) * sizeof(uint64_t))) == NULL) return -1;
        s->row_bits = p;
        /* Every edge of a row (row + 1 at most), plus room for index_pair, which stores edges four at a time. */
        if ((p = realloc(s->row_edges, (row + 16) * sizeof(uint16_t))) == NULL) return -1;
        s->row_edges = p;
        if ((p = realloc(s->pair_rank, 2 * (row / 2 + 2) * sizeof(row_link))) == NULL) return -1;
        s->pair_rank = p;
        if ((p = realloc(s->half, HALF_ROWS * half_row_bytes(row))) == NULL) return -1;
        s->half = p;
        if ((p = realloc(s->calm, 8 * ((row + TILE - 1) / TILE + 1))) == NULL) return -1;
        s->calm = p;
        s->row_capacity = row;
    }
    if (tiles > s->tile_capacity) {
        void *p;
        size_t room;
        if ((p = grown(s->tile_min, &room, tiles, 1)) == NULL) return -1;
        s->tile_min = p;
        if ((p = grown(s->tile_max, &s->tile_capacity, tiles, 1)) == NULL) return -1;
        s->tile_max = p;
    }
    return 0;
}

static void scratch_free(label_scratch *s) {
    free(s->row_min), free(s->row_max), free(s->row_thr);
    free(s->nb_lo), free(s->nb_hi), free(s->nb_t), free(s->nb_f);
    free(s->row_bits), free(s->row_edges), free(s->pair_rank);
    free(s->tile_min), free(s->tile_max);
    free(s->half);
    free(s->calm);
}

static int reserve_level_bits(napa_detector *det, size_t bit_words) {
    if (bit_words > det->level_bits_capacity) {
        uint64_t *p = (uint64_t *)grown(det->level_bits, &det->level_bits_capacity, bit_words, sizeof(uint64_t));
        if (p == NULL) return -1;
        det->level_bits = p;
    }
    return 0;
}

static int ensure_buffers(napa_detector *det, size_t pixels, size_t tiles, size_t row, size_t max_runs) {
    /* pixels / row rows of at least (row + 63) / 64 + 1 words. */
    const size_t bit_words = (row ? pixels / row : 0) * (row / 64 + 2);
    if (reserve_level_bits(det, bit_words) != 0) return -1;
    if (max_runs > det->run_capacity) {
        void *p;
        size_t room;
        if ((p = grown(det->runs, &room, max_runs, sizeof(napa_run))) == NULL) return -1;
        det->runs = (napa_run *)p;
        if ((p = grown(det->parent, &room, max_runs, sizeof(int32_t))) == NULL) return -1;
        det->parent = (int32_t *)p;
        if ((p = grown(det->boxes, &room, max_runs, sizeof(blob_box))) == NULL) return -1;
        det->boxes = (blob_box *)p;
        if ((p = grown(det->slot, &det->run_capacity, max_runs, sizeof(int32_t))) == NULL) return -1;
        det->slot = (int32_t *)p;
    }
    const size_t window_tiles = 4 * ((row + TILE - 1) / TILE);
    if (scratch_reserve(&det->scratch, row, tiles < window_tiles ? tiles : window_tiles) != 0) return -1;
    if (pixels > det->level_capacity) {
        /* 64 spare bytes: the last row's SIMD compares read up to 63 samples past its end. */
        uint8_t *level = (uint8_t *)realloc(det->level, pixels + 64);
        if (level == NULL) return -1;
        det->level = level;
        det->level_capacity = pixels;
    }
    return 0;
}
