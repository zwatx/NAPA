/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * noise and contrast floors, failed-quad memory and small-outline completion. */

/* ---------------------------------------------------------------- detect */

/* The median absolute difference of two samples of N(0, sigma^2) noise, in sigmas: sqrt(2) * Phi^-1(0.75). */
#define NOISE_MEDIAN_SIGMAS 0.954

static int hist_median(const uint32_t hist[64], uint32_t n) {
    uint32_t seen = 0;
    int median = 0;
    while (median < 63 && (seen += hist[median]) < (n + 1) / 2) median++;
    return median;
}

/* Tile contrast floor from a histogram of neighbouring-sample differences (clamped to 63): `sigmas`
 * times the noise. The median absolute difference of neighbouring samples is about 0.95 sigma for
 * Gaussian noise, and a flat noisy tile neighbourhood spans about 5.5 sigma, so a floor of 6 sigma
 * keeps noise from forming dark networks. */
static int floor_from(const uint32_t hist[64], uint32_t n, int min_contrast, double sigmas, int cap) {
    const int median = hist_median(hist, n);
    int level = (int)(sigmas * median / NOISE_MEDIAN_SIGMAS + 0.5);
    if (level > cap) level = cap;
    return level > min_contrast ? level : min_contrast;
}

/* Whether floor_from's histogram could come from sensor noise alone (NAPA_NEAR_EQUAL): a printed board's flat cells
 * leave many more neighbouring samples equal than noise of the same median spread. */
static int noise_like(const uint32_t hist[64], uint32_t n) {
    const int median = hist_median(hist, n);
    if (median == 0) return 0;
    const double expected = NAPA_NEAR_EQUAL * n / median;
    return (double)hist[0] + hist[1] - expected <= NAPA_NOISE_EXCESS * sqrt(expected);
}

#ifdef NAPA_SSSE3_DISPATCH
__attribute__((target("popcnt"))) static NAPA_NOINLINE void comp_add_pair_runs_popcnt(
    component *cands, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) comp_add_pair_run_impl(&cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride, 1);
}
#if !defined(_MSC_VER)
__attribute__((target("popcnt,bmi2"))) static NAPA_NOINLINE void comp_add_pair_runs_bmi2(
    component *cands, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) comp_add_pair_run_impl(&cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride, 1);
}
#endif
#endif

/* out[i] = min(|row[2i + 1] - row[2i]|, 63) for i < n: neighbouring-sample differences, 16 at a time. */
static void pair_diffs(const uint8_t *row, int n, uint8_t *out) {
    int i = 0;
#ifdef NAPA_SSE2
    const __m128i even = _mm_set1_epi16(0x00ff), cap = _mm_set1_epi8(63);
    for (; i + 16 <= n; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i *)(row + 2 * i));
        __m128i b = _mm_loadu_si128((const __m128i *)(row + 2 * i + 16));
        __m128i ae = _mm_and_si128(a, even), ao = _mm_srli_epi16(a, 8);
        __m128i be = _mm_and_si128(b, even), bo = _mm_srli_epi16(b, 8);
        __m128i da = _mm_sub_epi16(_mm_max_epi16(ae, ao), _mm_min_epi16(ae, ao));
        __m128i db = _mm_sub_epi16(_mm_max_epi16(be, bo), _mm_min_epi16(be, bo));
        _mm_storeu_si128((__m128i *)(out + i), _mm_min_epu8(_mm_packus_epi16(da, db), cap));
    }
#elif defined(NAPA_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16x2_t v = vld2q_u8(row + 2 * i);
        vst1q_u8(out + i, vminq_u8(vabdq_u8(v.val[1], v.val[0]), vdupq_n_u8(63)));
    }
#endif
    for (; i < n; i++) {
        int d = row[2 * i + 1] - row[2 * i];
        d = d < 0 ? -d : d;
        out[i] = (uint8_t)(d < 63 ? d : 63);
    }
}

struct gather_job;
typedef struct {
    napa_detector *det;
    const uint8_t *L;
    int lw, lh, cols, min_contrast, cap;
    double sigmas;
    uint32_t (*all)[64]; /* per region row: the sum of its regions' histograms */
    const struct gather_job *rake; /* threads: also rake the rows the floors read, and the rest (contrast_floors_raked) */
} floor_job;

/* The noise floors of region row ry, and that row's share of the frame histogram. */
static void floor_row_regions(void *arg, int ry, int worker) {
    (void)worker;
    floor_job *job = (floor_job *)arg;
    const int lw = job->lw, lh = job->lh, cols = job->cols;
    uint32_t *all = job->all[ry];
    memset(all, 0, 64 * sizeof(uint32_t));
    for (int rx = 0; rx < cols; rx++) {
        /* Four interleaved histograms: a flat region repeats the same few differences, and
         * consecutive increments of one counter would wait on each other. */
#if defined(NAPA_SSE2) && NAPA_REGION == 64
        /* NAPA_REGION is 64: at most 8 sampled rows x 8 pairs per lane = 64 <= 255. */
        uint8_t h4[4][64];
#else
        uint32_t h4[4][64];
#endif
        uint32_t hist[64], n = 0;
        memset(h4, 0, sizeof h4);
        int x0 = rx * NAPA_REGION, x1 = x0 + NAPA_REGION < lw ? x0 + NAPA_REGION : lw;
        int y1 = (ry + 1) * NAPA_REGION < lh ? (ry + 1) * NAPA_REGION : lh;
        int pairs = (x1 - x0) / 2;
        for (int y = ry * NAPA_REGION; y < y1; y += 8) {
            uint8_t d[NAPA_REGION / 2];
            pair_diffs(job->L + (size_t)y * lw + x0, pairs, d);
            int k = 0;
            for (; k + 4 <= pairs; k += 4) {
                h4[0][d[k]]++;
                h4[1][d[k + 1]]++;
                h4[2][d[k + 2]]++;
                h4[3][d[k + 3]]++;
            }
            for (; k < pairs; k++) h4[k & 3][d[k]]++;
            n += (uint32_t)pairs;
        }
#if defined(NAPA_SSE2) && NAPA_REGION == 64
        const __m128i zero = _mm_setzero_si128();
        for (int k = 0; k < 64; k += 16) {
            __m128i a = _mm_loadu_si128((const __m128i *)(h4[0] + k));
            __m128i b = _mm_loadu_si128((const __m128i *)(h4[1] + k));
            __m128i c = _mm_loadu_si128((const __m128i *)(h4[2] + k));
            __m128i d = _mm_loadu_si128((const __m128i *)(h4[3] + k));
            __m128i slo = _mm_add_epi16(_mm_add_epi16(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero)),
                                        _mm_add_epi16(_mm_unpacklo_epi8(c, zero), _mm_unpacklo_epi8(d, zero)));
            __m128i shi = _mm_add_epi16(_mm_add_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero)),
                                        _mm_add_epi16(_mm_unpackhi_epi8(c, zero), _mm_unpackhi_epi8(d, zero)));
            __m128i v0 = _mm_unpacklo_epi16(slo, zero), v1 = _mm_unpackhi_epi16(slo, zero);
            __m128i v2 = _mm_unpacklo_epi16(shi, zero), v3 = _mm_unpackhi_epi16(shi, zero);
            _mm_storeu_si128((__m128i *)(hist + k), v0);
            _mm_storeu_si128((__m128i *)(hist + k + 4), v1);
            _mm_storeu_si128((__m128i *)(hist + k + 8), v2);
            _mm_storeu_si128((__m128i *)(hist + k + 12), v3);
            _mm_storeu_si128((__m128i *)(all + k), _mm_add_epi32(_mm_loadu_si128((const __m128i *)(all + k)), v0));
            _mm_storeu_si128((__m128i *)(all + k + 4), _mm_add_epi32(_mm_loadu_si128((const __m128i *)(all + k + 4)), v1));
            _mm_storeu_si128((__m128i *)(all + k + 8), _mm_add_epi32(_mm_loadu_si128((const __m128i *)(all + k + 8)), v2));
            _mm_storeu_si128((__m128i *)(all + k + 12), _mm_add_epi32(_mm_loadu_si128((const __m128i *)(all + k + 12)), v3));
        }
#else
        for (int k = 0; k < 64; k++) {
            hist[k] = h4[0][k] + h4[1][k] + h4[2][k] + h4[3][k];
            all[k] += hist[k];
        }
#endif
        job->det->floors[ry * cols + rx] = (uint8_t)(n >= 16 ? floor_from(hist, n, job->min_contrast, job->sigmas, job->cap) : 0);
    }
}

typedef struct gather_job {
    napa_detector *det;
    const uint8_t *img;
    int width, stride, lw, lh, s, invert;
} gather_job;

/* On ARM, ask for the next source row while this one is gathered: on a wide frame each row is a fresh stretch of
 * memory. A prefetch is only a hint; it reads nothing and never faults. */
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
#define ROW_PREFETCH(p, n) do { __builtin_prefetch((p), 0, 0); if ((n) > 64) __builtin_prefetch((p) + 64, 0, 0); } while (0)
#else
#define ROW_PREFETCH(p, n) ((void)0)
#endif

enum { GATHER_ROWS = 64 };

/* Chunk k (64 rows) of the rows the noise floors skipped (all but every 8th); inverted for reversed families. */
static void gather_rest(void *arg, int k, int worker) {
    (void)worker;
    gather_job *job = (gather_job *)arg;
    const int y1 = (k + 1) * GATHER_ROWS < job->lh ? (k + 1) * GATHER_ROWS : job->lh;
    for (int y = k * GATHER_ROWS; y < y1; y++) {
        uint8_t *row = job->det->level + (size_t)y * job->lw;
#if defined(NAPA_LINUX_AARCH64) && defined(NAPA_NEON64)
        /* Stream wide frames (source width times level rows of at least 500000, about a 1 MP frame), prefetching
         * the level row two ahead, or three when that one is a floor row. gather2 reads 2 * lw source samples, so
         * only rows with lw <= width / 2. */
        if ((y & 7) && job->s == 2 && (size_t)job->width * (size_t)job->lh >= 500000 && job->lw <= job->width / 2) {
            const int nxt = ((y + 2) & 7) ? y + 2 : y + 3;
            const uint8_t *src = job->img + (size_t)y * 2 * job->stride;
            if (nxt < y1) gather2_pf(row, src, job->img + (size_t)nxt * 2 * job->stride, job->lw);
            else gather2(row, src, job->lw);
            if (job->invert) invert_bytes(row, (size_t)job->lw);
            continue;
        }
#endif
        if (y + 1 < job->lh) ROW_PREFETCH(job->img + (size_t)(y + 1) * job->s * job->stride, job->width);
        if (y & 7) gather_image_row(row, job->img + (size_t)y * job->s * job->stride, job->lw, job->s, job->width, job->det->ssse3);
        if (job->invert) invert_bytes(row, (size_t)job->lw);
    }
}

/* Gather the next band before labelling this one: its first tile row supplies
 * the threshold halo. Joining the first pair to the preceding band gives the
 * same run order and roots as threshold_rows over the complete level. */
static int threshold_streamed(gather_job *rake) {
    napa_detector *det = rake->det;
    const int lw = rake->lw, lh = rake->lh, bands = (lh + GATHER_ROWS - 1) / GATHER_ROWS;
    label_context ctx = label_context_for(det);
    det->diag_n = det->neck_n = 0;
    int n = 0;
    gather_rest(rake, 0, 0);
    for (int k = 0; k < bands; k++) {
        if (k + 1 < bands) gather_rest(rake, k + 1, 0);
        const int y = k * GATHER_ROWS, end = y + GATHER_ROWS < lh ? y + GATHER_ROWS : lh;
        const int ty = y / TILE, first = n;
        label_context band = ctx;
        band.runs += first, band.parent += first;
        n += threshold_context(&band, NULL, lw, lh, 1, 0, 0, ty, (end + TILE - 1) / TILE, ty ? ty - 1 : 0);
        if (first && first < n) {
            for (int i = first; i < n; i++) det->parent[i] += first;
            join_band_pairs(&ctx, lw, lh, 1, y, first, n);
        }
    }
    return n;
}

/* contrast_floors_raked's job ry + 1: region row ry's every-8th rows raked, then its floors, then those rows inverted
 * for reversed families. Job 0 rakes the level's other rows in chunks while floor jobs are left, and the threshold's
 * raker carries on from the next chunk (rake_band_job). Where job 0 stops depends only on timing: either way every
 * row is raked before a band reads it. */
static void floor_rake_job(void *arg, int ry, int worker) {
    floor_job *job = (floor_job *)arg;
    const gather_job *g = job->rake;
    napa_detector *det = g->det;
    if (ry == 0) {
        napa_pool *pool = det->pool;
        for (;;) {
            if (pool != NULL) napa_mutex_lock(&pool->lock);
            const int left = det->rake_floors_left;
            if (pool != NULL) napa_mutex_unlock(&pool->lock);
            const int c = det->rake_next;
            if (left == 0 || c * RAKE_CHUNK >= job->lh) return;
            rake_rows(det, job->lw, c * RAKE_CHUNK, (c + 1) * RAKE_CHUNK < job->lh ? (c + 1) * RAKE_CHUNK : job->lh);
            pool_mark(pool, &det->rake_done[c]);
            det->rake_next = c + 1;
        }
    }
    const int row = ry - 1;
    const int y0 = row * NAPA_REGION, y1 = y0 + NAPA_REGION < job->lh ? y0 + NAPA_REGION : job->lh;
    for (int y = y0; y < y1; y += 8)
        gather_image_row(det->level + (size_t)y * g->lw, g->img + (size_t)y * g->s * g->stride, g->lw, g->s, g->width, det->ssse3);
    floor_row_regions(arg, row, worker);
    if (g->invert)
        for (int y = y0; y < y1; y += 8) invert_bytes(det->level + (size_t)y * g->lw, (size_t)g->lw);
    if (det->pool != NULL) napa_mutex_lock(&det->pool->lock);
    det->rake_floors_left--;
    if (det->pool != NULL) napa_mutex_unlock(&det->pool->lock);
}

/* Every regional floor is clamped to the frame's. Once at least half the
 * frame's pairs give the configured minimum, the frame and all its regions
 * have that same floor, regardless of the other differences. */
static int minimum_frame_floor(const uint8_t *level, int lw, int lh, int minimum, double sigmas, int cap) {
    if (minimum >= cap) return 1;
    /* floor_from rounds to nearest before applying the minimum. */
    int limit = 0;
    while (limit < 63 && (int)(sigmas * (limit + 1) / NOISE_MEDIAN_SIGMAS + 0.5) <= minimum) limit++;
    const int pairs = lw / 2, rows = (lh + 7) / 8;
    int need = (pairs * rows + 1) / 2;
    for (int r = 0; r < rows; r++) {
        /* Visit alternating sample rows first so an early decision spans the frame. */
        const int y = r < (rows + 1) / 2 ? 16 * r : 16 * (r - (rows + 1) / 2) + 8;
        const uint8_t *row = level + (size_t)y * lw;
        int n = 0, k = 0;
#ifdef NAPA_NEON64
        uint32x4_t sum = vdupq_n_u32(0);
        uint8x16_t lim = vdupq_n_u8((uint8_t)limit);
        for (; k + 16 <= pairs; k += 16) {
            uint8x16x2_t p = vld2q_u8(row + 2 * k);
            uint8x16_t small = vshrq_n_u8(vcleq_u8(vabdq_u8(p.val[0], p.val[1]), lim), 7);
            sum = vpadalq_u16(sum, vpaddlq_u8(small));
        }
        n = (int)vaddvq_u32(sum);
#endif
        for (; k < pairs; k++) {
            const int diff = row[2 * k] - row[2 * k + 1];
            n += (unsigned)(diff + limit) <= 2u * (unsigned)limit;
        }
        need -= n;
        if (need <= 0) return 1;
        /* Little evidence for the minimum in this row: use the full estimator.
         * This only decides whether to keep looking for the certificate. */
        if (2 * n < pairs) break;
    }
    return 0;
}

/* Each region's floor into det->floors (from pairs of samples on every 8th row), at most the frame's,
 * which is returned; a region too small to measure takes the frame's. Returns -1 if out of memory. With rake set
 * (threads), the same pool run rakes the every-8th rows and, while floor jobs are left, other rows chunk by chunk,
 * inverted for reversed families; the threshold's raker samples the rest. */
static int contrast_floors_raked(napa_detector *det, const uint8_t *L, int lw, int lh, int min_contrast, double sigmas,
                                 int cap, const gather_job *rake) {
    int cols = (lw + NAPA_REGION - 1) / NAPA_REGION, rows = (lh + NAPA_REGION - 1) / NAPA_REGION;
    if ((size_t)cols * rows > det->floor_alloc) {
        uint8_t *p = (uint8_t *)grown(det->floors, &det->floor_alloc, (size_t)cols * rows, 1);
        if (p == NULL) return -1;
        det->floors = p;
    }
    if ((size_t)rows > det->floor_hist_rows) {
        uint32_t (*p)[64] = (uint32_t (*)[64])grown(det->floor_hist, &det->floor_hist_rows, (size_t)rows, sizeof *p);
        if (p == NULL) return -1;
        det->floor_hist = p;
    }
    det->floor_cols = cols, det->floor_rows = rows;
    det->limit_half_cap = 0;
    if (!rake && minimum_frame_floor(L, lw, lh, min_contrast, sigmas, cap)) {
        memset(det->floors, min_contrast, (size_t)cols * rows);
        det->floor_uniform = 1;
        return min_contrast;
    }
    floor_job job = {det, L, lw, lh, cols, min_contrast, cap, sigmas, det->floor_hist, rake};
    /* Region rows are independent and the frame histogram is a sum, so threads change nothing. */
    if (rake) {
        /* The floors' rows, and as many of the rest as one job rakes meanwhile; threshold_level rakes the others
         * alongside its bands (rake_band_job). */
        const int chunks = (lh + RAKE_CHUNK - 1) / RAKE_CHUNK;
        if ((size_t)chunks > det->rake_done_capacity) {
            int *p = (int *)grown(det->rake_done, &det->rake_done_capacity, (size_t)chunks, sizeof(int));
            if (p == NULL) return -1;
            det->rake_done = p;
        }
        memset(det->rake_done, 0, (size_t)chunks * sizeof(int));
        det->rake_img = rake->img, det->rake_width = rake->width, det->rake_stride = rake->stride, det->rake_s = rake->s, det->rake_invert = rake->invert;
        det->rake_next = 0, det->rake_floors_left = rows;
        det->rake_deferred = 1;
        pool_run(det->pool, floor_rake_job, &job, rows + 1);
    }
    else pool_run(pool_for(det, (size_t)lw * lh), floor_row_regions, &job, rows);
    uint32_t all[64] = {0}, n_all = 0;
    for (int ry = 0; ry < rows; ry++)
        for (int k = 0; k < 64; k++) all[k] += det->floor_hist[ry][k], n_all += det->floor_hist[ry][k];
    int frame = n_all ? floor_from(all, n_all, min_contrast, sigmas, cap) : min_contrast;
    /* The boxed cap is for noise across the frame. A wide spread with this many equal neighbours comes from structure,
     * such as the cells of a dense board of small tags, so the ordinary cap holds; the regions follow the frame below. */
    det->limit_half_cap = n_all && frame > min_contrast && !noise_like(all, n_all);
    if (cap == NAPA_BOXED_FLOOR_CAP && frame > NAPA_FLOOR_CAP && det->limit_half_cap)
        frame = floor_from(all, n_all, min_contrast, sigmas, NAPA_FLOOR_CAP);
    if (cap == NAPA_BOXED_FLOOR_CAP && n_all && frame == cap && min_contrast < cap) {
        /* The regional floors have saturated. Keep using the measured frame noise to
         * distinguish a moderately noisy print from its noisier surroundings. */
        int raw = floor_from(all, n_all, 0, sigmas, cap + QUIET_MAX_BUDGET - QUIET_BASE_BUDGET);
        det->quiet_budget = (uint8_t)(QUIET_BASE_BUDGET + raw - cap);
    }
    det->floor_uniform = 1;
    for (int i = 0; i < cols * rows; i++) {
        /* Never above the frame's: a region only lowers its floor, where it is cleaner than the frame
         * (a region's estimate, from fewer samples, also varies more). */
        if (det->floors[i] == 0 || det->floors[i] > frame) det->floors[i] = (uint8_t)frame;
        det->floor_uniform &= det->floors[i] == det->floors[0];
    }
    return frame;
}

static void invert_bytes(uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(255 - p[i]);
}

static int contrast_floors(napa_detector *det, const uint8_t *L, int lw, int lh, int min_contrast, double sigmas, int cap) {
    det->quiet_budget = QUIET_BASE_BUDGET;
    return contrast_floors_raked(det, L, lw, lh, min_contrast, sigmas, cap, NULL);
}

/* Remember a failed candidate's fitted quad. Best effort: without memory, nothing is remembered. */
static void remember_failure(napa_detector *det, const vec2 q[4], int s) {
    if (det->failed_n == det->failed_capacity) {
        size_t cap = det->failed_capacity ? 2 * det->failed_capacity : 64;
        failed_quad *p = (failed_quad *)grown(det->failed, &det->failed_capacity, cap, sizeof(failed_quad));
        if (p == NULL) return;
        det->failed = p;
    }
    failed_quad *f = &det->failed[det->failed_n++];
    for (int k = 0; k < 4; k++) f->xy[2 * k] = (float)q[k].x, f->xy[2 * k + 1] = (float)q[k].y;
    f->s = s;
}

/* Whether a finer level already rejected this quad: every corner of q within 0.3 pixels of a failed
 * quad's corner, in any cyclic order of the same winding. */
static int failed_before(const napa_detector *det, const vec2 q[4], int s) {
    const double tol = 0.3;
    for (size_t i = 0; i < det->failed_n; i++) {
        const failed_quad *f = &det->failed[i];
        if (f->s >= s) continue;
        for (int shift = 0; shift < 4; shift++) {
            int k = 0;
            for (; k < 4; k++) {
                int j = (k + shift) & 3;
                if (fabs(q[k].x - f->xy[2 * j]) > tol || fabs(q[k].y - f->xy[2 * j + 1]) > tol) break;
            }
            if (k == 4) return 1;
        }
    }
    return 0;
}

/* Whether the quad of picks is convex and wound positively, with no three corners collinear. */
static int picks_convex(int pick[4][2]) {
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) & 3, k = (i + 2) & 3;
        int64_t ax = (int64_t)pick[j][0] - pick[i][0], ay = (int64_t)pick[j][1] - pick[i][1];
        int64_t bx = (int64_t)pick[k][0] - pick[j][0], by = (int64_t)pick[k][1] - pick[j][1];
        if (ax * by - ay * bx <= 0) return 0;
    }
    return 1;
}

/* A small outline sampled sparsely can have three rough picks at box corners and the fourth along an edge or
 * inside the box: move the fourth to the box corner the other three leave free. Returns 0, leaving pick
 * unchanged, unless the result is convex and wound positively. */
static int complete_small_outline(int pick[4][2], int minx, int maxx, int miny, int maxy) {
    if (minx >= maxx || miny >= maxy) return 0;
    unsigned seen = 0;
    int missing = -1;
    for (int i = 0; i < 4; i++) {
        int x = pick[i][0], y = pick[i][1];
        if (x < minx || x > maxx || y < miny || y > maxy) return 0;
        int xb = x == minx ? 0 : x == maxx ? 1 : -1;
        int yb = y == miny ? 0 : y == maxy ? 1 : -1;
        if (xb < 0 || yb < 0) {
            if (missing >= 0) return 0;
            missing = i;
        } else {
            unsigned bit = 1u << (xb + 2 * yb);
            if (seen & bit) return 0;
            seen |= bit;
        }
    }
    if (missing < 0) return 0;
    unsigned absent = 15u ^ seen;
    int corner = 0;
    while (!(absent & (1u << corner))) corner++;
    int oldx = pick[missing][0], oldy = pick[missing][1];
    pick[missing][0] = corner & 1 ? maxx : minx;
    pick[missing][1] = corner & 2 ? maxy : miny;
    if (picks_convex(pick)) return 1;
    pick[missing][0] = oldx;
    pick[missing][1] = oldy;
    return 0;
}
