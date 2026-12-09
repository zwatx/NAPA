/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * banded (multithreaded) labelling, threshold_level, and fixed-point edge profiles. */

/* ---------------------------------------------------------------- banded labelling */

/* Banded labelling (napa_set_threads). The level's tile rows are cut into contiguous bands; each band is
 * thresholded and labelled on its own, into its own runs, exactly as the serial pass would, except that its
 * first row has no row above. The bands' runs are then concatenated in raster order and each band's first
 * row is joined to the row above it with the same contact rule. Every union links the larger root to the
 * smaller, so a component's root is always its first run: the components, their raster order and every
 * later stage are identical to the serial pass. Only ordinary and shadow labelling are banded; split
 * labelling defers contacts in order and stays serial. Ordinary labelling's row pairs start on each tile
 * row's first row, so a band (whole tile rows) starts on a pair, and join_band_pairs joins it to the pair
 * above; each band writes only its own rows of the shared dark bits (level_bits). */

typedef struct napa_band napa_band;
struct napa_band {
    size_t at; /* the band's runs and parents start here in band_arenas[worker] */
    int worker, ty0, ty1, n, offset; /* offset: where the band's runs go in the level's runs */
};

typedef struct {
    napa_detector *det;
    int lw, lh, factor, shadow;
    const int *first, *need; /* with the deferred rake: band k's rows lie in chunks [first[k], need[k]) */
} band_job;

/* Room in a for at least `runs` runs; doubling, so a thread's arena settles after a few frames. */
static int arena_reserve(band_arena *a, size_t runs) {
    if (runs > a->run_capacity) {
        size_t cap = doubled_capacity(a->run_capacity, runs), room;
        void *p;
        if ((p = grown(a->runs, &room, cap, sizeof(napa_run))) == NULL) return -1;
        a->runs = (napa_run *)p;
        if ((p = grown(a->parent, &a->run_capacity, cap, sizeof(int32_t))) == NULL) return -1;
        a->parent = (int32_t *)p;
    }
    return 0;
}

static void band_free(napa_detector *det) {
    for (int w = 0; w < NAPA_MAX_THREADS; w++) {
        band_arena *a = &det->band_arenas[w];
        free(a->runs), free(a->parent);
        scratch_free(&a->scratch);
    }
    free(det->bands);
    det->bands = NULL, det->band_count = 0;
}

/* Each band receives its thread's buffers (runs and parents after those of the thread's earlier bands), shared
 * read-only inputs and its own rows of level_bits and optional output extrema. Split contact storage is absent. */
static void band_label(void *arg, int k, int worker) {
    band_job *job = (band_job *)arg;
    napa_band *b = &job->det->bands[k];
    band_arena *a = &job->det->band_arenas[worker];
    label_context ctx = label_context_for(job->det);
    if (k != 0) {
        /* Only band zero knows its final offset before labelling. */
        if (arena_reserve(a, a->used + (size_t)(b->ty1 - b->ty0) * TILE * ((size_t)job->lw / 2 + 1) + 1) != 0) {
            b->n = -1;
            return;
        }
        b->worker = worker, b->at = a->used;
        ctx.runs = a->runs + b->at, ctx.parent = a->parent + b->at;
    }
    ctx.scratch = &a->scratch;
    const int base = b->ty0 > 0 ? b->ty0 - 1 : 0;
    b->n = threshold_context(&ctx, NULL, job->lw, job->lh, job->factor, 0, job->shadow, b->ty0, b->ty1, base);
    if (k != 0 && b->n > 0) a->used += (size_t)b->n;
}

/* Band k's runs into the level's arrays at its offset, parents shifted with them. */
static void band_place(void *arg, int k, int worker) {
    (void)worker;
    k++; /* band zero is already in place */
    band_job *job = (band_job *)arg;
    napa_detector *det = job->det;
    const napa_band *b = &det->bands[k];
    const band_arena *a = &det->band_arenas[b->worker];
    memcpy(det->runs + b->offset, a->runs + b->at, (size_t)b->n * sizeof(napa_run));
    int32_t *NAPA_RESTRICT P = det->parent + b->offset;
    const int32_t *NAPA_RESTRICT bp = a->parent + b->at;
    const int n = b->n;
    const int32_t offset = b->offset;
    for (int i = 0; i < n; i++) P[i] = bp[i] + offset;
}

static void invert_bytes(uint8_t *p, size_t n);
enum { RAKE_CHUNK = 32 }; /* rows the raker marks done at a time */
enum { RAKE_PREFETCH_BYTES = 6 * 64 }; /* at most six cache lines of the row after next are prefetched */

/* Rows [y0, y1) that contrast_floors_raked left (all but every 8th), raked and inverted as it would have. */
static void rake_rows(napa_detector *det, int lw, int y0, int y1) {
    for (int y = y0; y < y1; y++) {
        if (!(y & 7)) continue;
        uint8_t *row = det->level + (size_t)y * lw;
#if defined(NAPA_LINUX_AARCH64) && defined(NAPA_NEON64)
        if (det->rake_s == 2 && lw <= det->rake_width / 2) {
            const int nxt = ((y + 2) & 7) ? y + 2 : y + 3;
            const uint8_t *src = det->rake_img + (size_t)y * 2 * det->rake_stride;
            if (nxt < y1) gather2_pf(row, src, det->rake_img + (size_t)nxt * 2 * det->rake_stride, lw);
            else gather2(row, src, lw);
            if (det->rake_invert) invert_bytes(row, (size_t)lw);
            continue;
        }
#endif
#if defined(NAPA_LINUX_AARCH64) && (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
        const int next = y + 2;
        if (next < y1 && (next & 7)) {
            const uint8_t *ahead = det->rake_img + (size_t)next * det->rake_s * det->rake_stride;
            int n = (lw - 1) * det->rake_s + 1;
            if (n > RAKE_PREFETCH_BYTES) n = RAKE_PREFETCH_BYTES;
            for (int x = 0; x < n; x += 64) __builtin_prefetch(ahead + x, 0, 0);
        }
#endif
        gather_image_row(row, det->rake_img + (size_t)y * det->rake_s * det->rake_stride, lw, det->rake_s, det->rake_width, det->ssse3);
        if (det->rake_invert) invert_bytes(row, (size_t)lw);
    }
}

typedef struct {
    napa_detector *det;
    int lw, lh, from;
} rake_rest_job;

static void rake_rest(void *arg, int k, int worker) {
    (void)worker;
    const rake_rest_job *j = (const rake_rest_job *)arg;
    k += j->from;
    const int y1 = (k + 1) * RAKE_CHUNK < j->lh ? (k + 1) * RAKE_CHUNK : j->lh;
    rake_rows(j->det, j->lw, k * RAKE_CHUNK, y1);
}

/* The deferred rows, before a threshold that isn't banded. */
static void finish_rake(napa_detector *det, int lw, int lh) {
    if (!det->rake_deferred) return;
    rake_rest_job j = {det, lw, lh, det->rake_next};
    pool_run(det->pool, rake_rest, &j, (lh + RAKE_CHUNK - 1) / RAKE_CHUNK - det->rake_next);
    det->rake_deferred = 0;
}

/* The serial pass over the whole level, after any rows the raker deferred. */
static int threshold_rows(napa_detector *det, int lw, int lh, int factor, int split, int shadow) {
    finish_rake(det, lw, lh);
    label_context ctx = label_context_for(det);
    label_contacts contacts = label_contacts_for(det);
    return threshold_context(&ctx, &contacts, lw, lh, factor, split, shadow, 0, (lh + TILE - 1) / TILE, 0);
}

/* Index 0 rakes the deferred rows chunk by chunk, in order, from where the floors' run left off; index k + 1 labels
 * band k once its chunks are raked. */
static void rake_band_job(void *arg, int i, int worker) {
    band_job *job = (band_job *)arg;
    napa_detector *det = job->det;
    if (i == 0) {
        for (int c = det->rake_next; c * RAKE_CHUNK < job->lh; c++) {
            const int y1 = (c + 1) * RAKE_CHUNK < job->lh ? (c + 1) * RAKE_CHUNK : job->lh;
            rake_rows(det, job->lw, c * RAKE_CHUNK, y1);
            pool_mark(det->pool, &det->rake_done[c]);
        }
        return;
    }
    pool_await(det->pool, det->rake_done, job->first[i - 1], job->need[i - 1]);
    band_label(arg, i - 1, worker);
}

/* A few bands per thread even out uneven rows, each at least MIN_BAND_TILE_ROWS tile rows. Below
 * PARALLEL_PLACE_RUNS runs, copying the bands' runs into place costs less than handing them back to the workers. */
enum { BANDS_PER_THREAD = 3, MIN_BAND_TILE_ROWS = 4, PARALLEL_PLACE_RUNS = 16384 };

static int threshold_banded(napa_detector *det, int lw, int lh, int factor, int shadow) {
    const int tw = (lw + TILE - 1) / TILE, th = (lh + TILE - 1) / TILE;
    int bands = det->threads * BANDS_PER_THREAD;
    if (bands > th / MIN_BAND_TILE_ROWS) bands = th / MIN_BAND_TILE_ROWS;
    if (bands < 2) return threshold_rows(det, lw, lh, factor, 0, shadow);
    if (bands > det->band_count) {
        napa_band *p = (napa_band *)realloc(det->bands, (size_t)bands * sizeof(napa_band));
        if (p == NULL) return -1;
        memset(p + det->band_count, 0, (size_t)(bands - det->band_count) * sizeof(napa_band));
        det->bands = p, det->band_count = bands;
    }
    /* Guided heights: band k gets (1.8 - 1.6 k / (bands - 1)) even shares, in whole tile rows and at least
     * MIN_BAND_TILE_ROWS. The pool takes the bands in order, so the small ones go last and the threads finish
     * together. */
    int edge[NAPA_MAX_THREADS * BANDS_PER_THREAD + 1];
    edge[0] = 0, edge[bands] = th;
    for (int k = 1; k < bands; k++) {
        /* shares before band k: 1.8 k - 0.8 k (k - 1) / (bands - 1), of bands in all */
        const double before = 1.8 * k - 0.8 * k * (k - 1) / (bands - 1);
        edge[k] = (int)(th * before / bands + 0.5);
        if (edge[k] < edge[k - 1] + MIN_BAND_TILE_ROWS) edge[k] = edge[k - 1] + MIN_BAND_TILE_ROWS;
    }
    for (int k = bands - 1; k > 0; k--)
        if (edge[k] > edge[k + 1] - MIN_BAND_TILE_ROWS) edge[k] = edge[k + 1] - MIN_BAND_TILE_ROWS;
    for (int k = 0; k < bands; k++) {
        napa_band *b = &det->bands[k];
        b->ty0 = edge[k], b->ty1 = edge[k + 1];
    }
    for (int w = 0; w < det->threads; w++) { /* one tile-row ring per worker */
        det->band_arenas[w].used = 0;
        if (scratch_reserve(&det->band_arenas[w].scratch, (size_t)lw, (size_t)4 * tw) != 0) return -1;
    }
    band_job job = {det, lw, lh, factor, shadow, NULL, NULL};
    if (det->rake_deferred) {
        const int chunks = (lh + RAKE_CHUNK - 1) / RAKE_CHUNK;
        int first[NAPA_MAX_THREADS * BANDS_PER_THREAD], need[NAPA_MAX_THREADS * BANDS_PER_THREAD];
        for (int k = 0; k < bands; k++) {
            /* The rows a band reads: its tile rows and one either side (tile extrema), a tile row more, and for
             * narrow levels (lw < 64) any following rows touched by dark_bits' rounded 64-byte load at the last row. */
            const int r0 = (det->bands[k].ty0 - 1) * TILE, r1_ext = (det->bands[k].ty1 + 2) * TILE;
            const int dark_end = det->bands[k].ty1 * TILE - 1 +
                (int)(((((size_t)lw + 63) & ~(size_t)63) + (size_t)lw - 1) / (size_t)lw);
            const int r1 = dark_end > r1_ext ? dark_end : r1_ext;
            first[k] = r0 > 0 ? r0 / RAKE_CHUNK : 0;
            need[k] = r1 < lh ? (r1 + RAKE_CHUNK - 1) / RAKE_CHUNK : chunks;
        }
        job.first = first, job.need = need;
        pool_run(det->pool, rake_band_job, &job, bands + 1);
        det->rake_deferred = 0;
    } else pool_run(det->pool, band_label, &job, bands);

    int n = 0;
    det->diag_n = det->neck_n = 0;
    for (int k = 0; k < bands; k++) {
        if (det->bands[k].n < 0) return -1;
        det->bands[k].offset = n;
        n += det->bands[k].n;
    }
    pool_run(n >= PARALLEL_PLACE_RUNS ? det->pool : NULL, band_place, &job, bands - 1);
    n = 0;
    label_context ctx = label_context_for(det);
    for (int k = 0; k < bands; k++) {
        const napa_band *b = &det->bands[k];
        const int y = b->ty0 * TILE;
        if (k > 0) {
            if (shadow) join_band_rows(&ctx, y, n, n + b->n);
            else join_band_pairs(&ctx, lw, lh, factor, y, n, n + b->n);
        }
        n += b->n;
    }
    return n;
}

static int threshold_level(napa_detector *det, int lw, int lh, int factor, int split, int shadow) {
    if (!split && pool_for(det, (size_t)lw * lh)) return threshold_banded(det, lw, lh, factor, shadow);
    return threshold_rows(det, lw, lh, factor, split, shadow);
}

enum { INITIAL_PROFILE_POINTS = 11, REFINEMENT_PROFILE_POINTS = 15 };

/* Bilinear profiles at 16.16 positions, returned in 8.24 fixed point. The caller checks image bounds and pads
 * prof to a multiple of four: the SIMD path writes all four lanes of the final group, even past K. */
#if defined(NAPA_SSE2) || (defined(NAPA_LINUX_AARCH64) && defined(__GNUC__) && !defined(__clang__))
#define NAPA_PROFILE_INLINE NAPA_FORCE_INLINE
#else
#define NAPA_PROFILE_INLINE
#endif

static NAPA_PROFILE_INLINE void profile_fixed(const uint8_t *img, int stride, int32_t fxp, int32_t fyp, int32_t ixp, int32_t iyp, int K,
                          uint32_t *prof) {
#ifdef NAPA_SSE2
    /* Vectors are built in registers, not stored point by point and loaded back four at a time: a load
     * spanning several smaller pending stores can't be forwarded from them and waits for them to retire.
     * Positions are the running sums as lane offsets; four points' pixel pairs pack into one 64-bit word. */
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi32(4096), low15 = _mm_set1_epi32(0x7fff);
    __m128i px = _mm_add_epi32(_mm_set1_epi32(fxp), _mm_setr_epi32(0, ixp, 2 * ixp, 3 * ixp));
    __m128i py = _mm_add_epi32(_mm_set1_epi32(fyp), _mm_setr_epi32(0, iyp, 2 * iyp, 3 * iyp));
    const __m128i px4 = _mm_set1_epi32(4 * ixp), py4 = _mm_set1_epi32(4 * iyp);
    for (int g = 0; g < K; g += 4, px = _mm_add_epi32(px, px4), py = _mm_add_epi32(py, py4)) {
        uint64_t u = 0, d = 0; /* lanes past K stay zero; their results are never read */
        for (int k = 0; k < 4 && g + k < K; k++, fxp += ixp, fyp += iyp) {
            const uint8_t *q = img + (size_t)(fyp >> 16) * stride + (fxp >> 16);
            uint16_t a, b;
            memcpy(&a, q, 2), memcpy(&b, q + stride, 2); /* x86 is little-endian: low byte left */
            u |= (uint64_t)a << (16 * k), d |= (uint64_t)b << (16 * k);
        }
        /* Weights as 16-bit pairs (4096 - f, f): f is bits 4-15 of the position. */
        __m128i fx = _mm_srli_epi32(_mm_slli_epi32(px, 16), 20), fy = _mm_srli_epi32(_mm_slli_epi32(py, 16), 20);
        __m128i wx = _mm_or_si128(_mm_sub_epi32(one, fx), _mm_slli_epi32(fx, 16));
        __m128i wy = _mm_or_si128(_mm_sub_epi32(one, fy), _mm_slli_epi32(fy, 16));
#if defined(__x86_64__) || defined(_M_X64)
        __m128i top = _mm_madd_epi16(_mm_unpacklo_epi8(_mm_cvtsi64_si128((int64_t)u), zero), wx);
        __m128i bot = _mm_madd_epi16(_mm_unpacklo_epi8(_mm_cvtsi64_si128((int64_t)d), zero), wx);
#else
        __m128i top = _mm_madd_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)&u), zero), wx);
        __m128i bot = _mm_madd_epi16(_mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i *)&d), zero), wx);
#endif
        __m128i lo = _mm_or_si128(_mm_and_si128(top, low15), _mm_slli_epi32(_mm_and_si128(bot, low15), 16));
        __m128i hi = _mm_or_si128(_mm_srli_epi32(top, 15), _mm_slli_epi32(_mm_srli_epi32(bot, 15), 16));
        __m128i v = _mm_add_epi32(_mm_slli_epi32(_mm_madd_epi16(hi, wy), 15), _mm_madd_epi16(lo, wy));
        _mm_storeu_si128((__m128i *)(prof + g), v);
    }
#elif defined(NAPA_NEON64_LE)
    /* The scalar formula four samples at a time, in exact integer arithmetic. Byte pairs move to the NEON registers as
     * two packed words (little-endian: low byte left), and positions are running sums, as in the SSE2 path above. */
    static const int32_t lanes[4] = {0, 1, 2, 3};
    const int32x4_t frac = vdupq_n_s32(4095);
    int32x4_t px = vaddq_s32(vdupq_n_s32(fxp), vmulq_s32(vdupq_n_s32(ixp), vld1q_s32(lanes)));
    int32x4_t py = vaddq_s32(vdupq_n_s32(fyp), vmulq_s32(vdupq_n_s32(iyp), vld1q_s32(lanes)));
    const int32x4_t px4 = vdupq_n_s32(4 * ixp), py4 = vdupq_n_s32(4 * iyp);
    for (int j = 0; j < K; j += 4, px = vaddq_s32(px, px4), py = vaddq_s32(py, py4)) {
        uint64_t u = 0, d = 0; /* lanes past K stay zero; their results are never read */
        for (int k = 0; k < 4 && j + k < K; k++, fxp += ixp, fyp += iyp) {
            const uint8_t *q = img + (size_t)(fyp >> 16) * stride + (fxp >> 16);
            uint16_t a, b;
            memcpy(&a, q, 2), memcpy(&b, q + stride, 2);
            u |= (uint64_t)a << (16 * k), d |= (uint64_t)b << (16 * k);
        }
        const uint8x8_t uv = vreinterpret_u8_u64(vcreate_u64(u));
        const uint8x8_t dv = vreinterpret_u8_u64(vcreate_u64(d));
        /* Unzip interleaved byte pairs across both rows: low half is top row, high half is bottom row. */
        const uint8x8_t lo = vuzp1_u8(uv, dv), hi = vuzp2_u8(uv, dv);
        const int16x8_t base = vreinterpretq_s16_u16(vmovl_u8(lo));
        const int16x8_t dx = vreinterpretq_s16_u16(vsubl_u8(hi, lo));
        const int16x4_t fx = vmovn_s32(vandq_s32(vshrq_n_s32(px, 4), frac));
        const int32x4_t fy = vandq_s32(vshrq_n_s32(py, 4), frac);
        const int32x4_t top = vmlal_s16(vshll_n_s16(vget_low_s16(base), 12), vget_low_s16(dx), fx);
        const int32x4_t bot = vmlal_s16(vshll_n_s16(vget_high_s16(base), 12), vget_high_s16(dx), fx);
        const int32x4_t diff = vsubq_s32(bot, top);
        /* top*4096 + diff*fy lies in [0, 255<<24]. Its low word is the exact result. */
        vst1q_u32(prof + j, vreinterpretq_u32_s32(vmlaq_s32(vshlq_n_s32(top, 12), diff, fy)));
    }
#else
    for (int j = 0; j < K; j++, fxp += ixp, fyp += iyp) {
        int x0 = fxp >> 16, y0 = fyp >> 16;
        int32_t fx = (fxp >> 4) & 4095, fy = (fyp >> 4) & 4095;
        const uint8_t *q = img + (size_t)y0 * stride + x0;
        int32_t top = (q[0] << 12) + (q[1] - q[0]) * fx;
        int32_t bot = (q[stride] << 12) + ((q + stride)[1] - q[stride]) * fx;
        prof[j] = ((uint32_t)top << 12) + (uint32_t)(bot - top) * (uint32_t)fy;
    }
#endif
}

#if defined(NAPA_SSE2) || (defined(NAPA_LINUX_AARCH64) && defined(__GNUC__) && !defined(__clang__))
/* Keep both lengths specialized without spilling the surrounding fit state. */
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
__attribute__((target("sse4.1")))
static NAPA_FORCE_INLINE void profile_fixed_sse41_impl(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                       int32_t ixp, int32_t iyp, int K, uint32_t *prof) {
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi32(4096);
    const uint8_t *ptrs[16];
    int32_t cx = fxp, cy = fyp;
    for (int j = 0; j < K; j++, cx += ixp, cy += iyp)
        ptrs[j] = img + (size_t)(cy >> 16) * stride + (cx >> 16);
    __m128i px = _mm_add_epi32(_mm_set1_epi32(fxp), _mm_setr_epi32(0, ixp, 2 * ixp, 3 * ixp));
    __m128i py = _mm_add_epi32(_mm_set1_epi32(fyp), _mm_setr_epi32(0, iyp, 2 * iyp, 3 * iyp));
    const __m128i px4 = _mm_set1_epi32(4 * ixp), py4 = _mm_set1_epi32(4 * iyp);
    for (int g = 0; g < K; g += 4, px = _mm_add_epi32(px, px4), py = _mm_add_epi32(py, py4)) {
        uint16_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        if (g + 4 <= K) {
            memcpy(&a0, ptrs[g], 2), memcpy(&b0, ptrs[g] + stride, 2);
            memcpy(&a1, ptrs[g + 1], 2), memcpy(&b1, ptrs[g + 1] + stride, 2);
            memcpy(&a2, ptrs[g + 2], 2), memcpy(&b2, ptrs[g + 2] + stride, 2);
            memcpy(&a3, ptrs[g + 3], 2), memcpy(&b3, ptrs[g + 3] + stride, 2);
        } else {
            memcpy(&a0, ptrs[g], 2), memcpy(&b0, ptrs[g] + stride, 2);
            if (g + 1 < K) memcpy(&a1, ptrs[g + 1], 2), memcpy(&b1, ptrs[g + 1] + stride, 2);
            if (g + 2 < K) memcpy(&a2, ptrs[g + 2], 2), memcpy(&b2, ptrs[g + 2] + stride, 2);
        }
        uint64_t u = ((uint64_t)a0 | ((uint64_t)a1 << 16)) | (((uint64_t)a2 | ((uint64_t)a3 << 16)) << 32);
        uint64_t d = ((uint64_t)b0 | ((uint64_t)b1 << 16)) | (((uint64_t)b2 | ((uint64_t)b3 << 16)) << 32);
        __m128i fx = _mm_srli_epi32(_mm_slli_epi32(px, 16), 20), fy = _mm_srli_epi32(_mm_slli_epi32(py, 16), 20);
        __m128i wx = _mm_or_si128(_mm_sub_epi32(one, fx), _mm_slli_epi32(fx, 16));
        __m128i top = _mm_madd_epi16(_mm_unpacklo_epi8(_mm_cvtsi64_si128((int64_t)u), zero), wx);
        __m128i bot = _mm_madd_epi16(_mm_unpacklo_epi8(_mm_cvtsi64_si128((int64_t)d), zero), wx);
        /* Modulo-2^32 sum equals top*(4096-fy) + bot*fy, which lies in [0, 255*2^24] < 2^32. */
        __m128i v = _mm_add_epi32(_mm_slli_epi32(top, 12), _mm_mullo_epi32(_mm_sub_epi32(bot, top), fy));
        _mm_storeu_si128((__m128i *)(prof + g), v);
    }
}
__attribute__((target("sse4.1")))
static NAPA_NOINLINE void profile_fixed_sse41(const uint8_t *img, int stride, int32_t x, int32_t y,
                                              int32_t dx, int32_t dy, int count, uint32_t *prof) {
    if (count == INITIAL_PROFILE_POINTS)
        profile_fixed_sse41_impl(img, stride, x, y, dx, dy, INITIAL_PROFILE_POINTS, prof);
    else profile_fixed_sse41_impl(img, stride, x, y, dx, dy, REFINEMENT_PROFILE_POINTS, prof);
}
#endif
/* count is fit_sides_impl's K: INITIAL_PROFILE_POINTS or REFINEMENT_PROFILE_POINTS. */
static NAPA_NOINLINE void profile_fixed_at_edge(const uint8_t *img, int stride, int32_t x, int32_t y,
                                                int32_t dx, int32_t dy, int count, uint32_t *prof) {
    if (count == INITIAL_PROFILE_POINTS) profile_fixed(img, stride, x, y, dx, dy, INITIAL_PROFILE_POINTS, prof);
    else profile_fixed(img, stride, x, y, dx, dy, REFINEMENT_PROFILE_POINTS, prof);
}
#else
#define profile_fixed_at_edge profile_fixed
#endif

#undef NAPA_PROFILE_INLINE
