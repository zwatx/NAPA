/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

/* sqrt(2) * Phi^-1(0.75): median |d| of adjacent N(0, sigma^2) samples. */
#define NOISE_MEDIAN_SIGMAS 0.954

static int hist_median(const uint32_t hist[64], uint32_t n) {
    uint32_t seen = 0;
    int median = 0;
    while (median < 63 && (seen += hist[median]) < (n + 1) / 2) median++;
    return median;
}

static int floor_level(double sigmas, int median) {
    return (int)(sigmas * median / NOISE_MEDIAN_SIGMAS + 0.5);
}

static int floor_clamp(int level, int min_contrast, int cap) {
    if (level > cap) level = cap;
    return level > min_contrast ? level : min_contrast;
}

static int floor_from(const uint32_t hist[64], uint32_t n, int min_contrast, double sigmas, int cap) {
    return floor_clamp(floor_level(sigmas, hist_median(hist, n)), min_contrast, cap);
}

static int noise_like(const uint32_t hist[64], uint32_t n) {
    const int median = hist_median(hist, n);
    if (median == 0) return 0;
    const double expected = NAPA_NEAR_EQUAL * n / median;
    return (double)hist[0] + hist[1] - expected <= NAPA_NOISE_EXCESS * sqrt(expected);
}

#ifdef NAPA_SSSE3_DISPATCH
NAPA_TARGET("popcnt") static NAPA_NOINLINE void comp_add_pair_runs_popcnt(
    component *cands, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) comp_add_pair_run_impl(&cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride, 1);
}
#ifndef NAPA_MSVC
NAPA_TARGET("popcnt,bmi2") static NAPA_NOINLINE void comp_add_pair_runs_bmi2(
    component *cands, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) comp_add_pair_run_impl(&cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride, 1);
}
#endif
#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2,popcnt,bmi2") static NAPA_NOINLINE void comp_add_pair_runs_avx2(
    component *cands, int ncand, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) comp_add_pair_run_avx2(&cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride);
    for (int ci = 0; ci < ncand; ci++) comp_flush_pair_avx2(&cands[ci], bits, stride);
    NAPA_AVX2_LEAVE();
}
#endif
#endif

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
    size_t pitch;
    int lw, lh, cols;
    uint8_t floor_of[64]; /* floor_from by median */
    uint32_t (*all)[64];
    const struct gather_job *rake;
} floor_job;

/* A region's sampled pair count, split over four lanes, fits a byte counter. */
typedef char napa_region_fits_byte_counters[(NAPA_REGION / 8 * (NAPA_REGION / 2) + 3) / 4 <= 255 ? 1 : -1];

static void floor_row_regions(void *arg, int ry, int worker) {
    (void)worker;
    floor_job *job = (floor_job *)arg;
    const int lw = job->lw, lh = job->lh, cols = job->cols;
    uint32_t *all = job->all[ry];
    memset(all, 0, 64 * sizeof(uint32_t));
    for (int rx = 0; rx < cols; rx++) {
        uint8_t h4[4][64];
        uint32_t hist[64], n = 0;
        memset(h4, 0, sizeof h4);
        int x0 = rx * NAPA_REGION, x1 = x0 + NAPA_REGION < lw ? x0 + NAPA_REGION : lw;
        int y1 = (ry + 1) * NAPA_REGION < lh ? (ry + 1) * NAPA_REGION : lh;
        int pairs = (x1 - x0) / 2;
        /* All the region's rows, then one counting loop. */
        uint8_t diffs[NAPA_REGION / 8 * NAPA_REGION / 2];
        for (int y = ry * NAPA_REGION; y < y1; y += 8, n += (uint32_t)pairs)
            pair_diffs(job->L + (size_t)y * job->pitch + x0, pairs, diffs + n);
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            h4[0][diffs[i]]++;
            h4[1][diffs[i + 1]]++;
            h4[2][diffs[i + 2]]++;
            h4[3][diffs[i + 3]]++;
        }
        for (; i < n; i++) h4[i & 3][diffs[i]]++;
#ifdef NAPA_SSE2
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
#elif defined(NAPA_NEON)
        for (int k = 0; k < 64; k += 8) {
            const uint16x8_t ab = vaddl_u8(vld1_u8(h4[0] + k), vld1_u8(h4[1] + k));
            const uint16x8_t cd = vaddl_u8(vld1_u8(h4[2] + k), vld1_u8(h4[3] + k));
            const uint16x8_t s = vaddq_u16(ab, cd);
            const uint32x4_t v0 = vmovl_u16(vget_low_u16(s));
            const uint32x4_t v1 = vmovl_u16(vget_high_u16(s));
            vst1q_u32(hist + k, v0);
            vst1q_u32(hist + k + 4, v1);
            vst1q_u32(all + k, vaddq_u32(vld1q_u32(all + k), v0));
            vst1q_u32(all + k + 4, vaddq_u32(vld1q_u32(all + k + 4), v1));
        }
#else
        for (int k = 0; k < 64; k++) {
            hist[k] = h4[0][k] + h4[1][k] + h4[2][k] + h4[3][k];
            all[k] += hist[k];
        }
#endif
        job->det->floors[ry * cols + rx] = n >= 16 ? job->floor_of[hist_median(hist, n)] : 0;
    }
}

typedef struct gather_job {
    napa_detector *det;
    const uint8_t *img;
    int width, stride, lw, lh, s, invert;
} gather_job;

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
#define ROW_PREFETCH(p, n) do { __builtin_prefetch((p), 0, 0); if ((n) > 64) __builtin_prefetch((p) + 64, 0, 0); } while (0)
#else
#define ROW_PREFETCH(p, n) ((void)0)
#endif

enum { GATHER_ROWS = 64 };

/* Every 8th row was already gathered for floors; still invert all rows. */
static void gather_rest(void *arg, int k, int worker) {
    (void)worker;
    gather_job *job = (gather_job *)arg;
    const int y1 = (k + 1) * GATHER_ROWS < job->lh ? (k + 1) * GATHER_ROWS : job->lh;
    for (int y = k * GATHER_ROWS; y < y1; y++) {
        uint8_t *row = job->det->level + (size_t)y * job->lw;
        if ((y & 7) && job->s == 2 && gather_pf_sized((size_t)job->width * (size_t)job->lh) && job->lw <= job->width / 2) {
            const int nxt = ((y + 2) & 7) ? y + 2 : y + 3;
            const uint8_t *src = job->img + (size_t)y * 2 * job->stride;
            if (nxt < y1) gather2_pf(row, src, job->img + (size_t)nxt * 2 * job->stride, job->lw, job->det->avx2);
            else gather2(row, src, job->lw, job->det->avx2);
            if (job->invert) invert_bytes(row, (size_t)job->lw);
            continue;
        }
        if (y + 1 < job->lh) ROW_PREFETCH(job->img + (size_t)(y + 1) * job->s * job->stride, job->width);
        if (y & 7) gather_image_row(row, job->img + (size_t)y * job->s * job->stride, job->lw, job->s, job->width, job->det->ssse3, job->det->avx2);
        if (job->invert) invert_bytes(row, (size_t)job->lw);
    }
}

/* Gather next band before thresholding this one for its lower tile halo. */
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
    const int hint = g->s == 2 && g->lw <= g->width / 2 && gather_pf_sized((size_t)g->width * g->lh);
    for (int y = y0; y < y1; y += 8) {
        uint8_t *dst = det->level + (size_t)y * g->lw;
        const uint8_t *src = g->img + (size_t)y * g->s * g->stride;
        if (hint && y + 8 < y1) gather2_pf(dst, src, src + (size_t)16 * g->stride, g->lw, det->avx2);
        else gather_image_row(dst, src, g->lw, g->s, g->width, det->ssse3, det->avx2);
    }
    floor_row_regions(arg, row, worker);
    if (g->invert)
        for (int y = y0; y < y1; y += 8) invert_bytes(det->level + (size_t)y * g->lw, (size_t)g->lw);
    if (det->pool != NULL) napa_mutex_lock(&det->pool->lock);
    det->rake_floors_left--;
    if (det->pool != NULL) napa_mutex_unlock(&det->pool->lock);
}

/* Pairs (2k, 2k + 1) of row with |difference| <= limit. */
static int small_pairs(const uint8_t *row, int pairs, int limit) {
    int n = 0, k = 0;
#ifdef NAPA_SSE2
    const __m128i even = _mm_set1_epi16(0x00ff), lim = _mm_set1_epi8((char)limit), zero = _mm_setzero_si128();
    __m128i sum = zero;
    while (k + 16 <= pairs) {
        /* Byte lanes count down from 0 by the all-ones mask; 255 steps at most before widening. */
        const int end = k + 16 * 255 < pairs ? k + 16 * 255 : pairs;
        __m128i acc = zero;
        for (; k + 16 <= end; k += 16) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 2 * k));
            __m128i b = _mm_loadu_si128((const __m128i *)(row + 2 * k + 16));
            __m128i e = _mm_packus_epi16(_mm_and_si128(a, even), _mm_and_si128(b, even));
            __m128i o = _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8));
            __m128i d = _mm_or_si128(_mm_subs_epu8(e, o), _mm_subs_epu8(o, e));
            acc = _mm_sub_epi8(acc, _mm_cmpeq_epi8(_mm_subs_epu8(d, lim), zero));
        }
        sum = _mm_add_epi64(sum, _mm_sad_epu8(acc, zero));
    }
    n = _mm_cvtsi128_si32(sum) + _mm_cvtsi128_si32(_mm_srli_si128(sum, 8));
#elif defined(NAPA_NEON64)
    const uint8x16_t lim = vdupq_n_u8((uint8_t)limit);
    while (k + 16 <= pairs) {
        /* Byte lanes count down from 0 by the all-ones mask; 255 steps at most before widening. */
        const int end = k + 16 * 255 < pairs ? k + 16 * 255 : pairs;
        uint8x16_t acc = vdupq_n_u8(0);
        for (; k + 16 <= end; k += 16) {
            uint8x16x2_t p = vld2q_u8(row + 2 * k);
            acc = vsubq_u8(acc, vcleq_u8(vabdq_u8(p.val[0], p.val[1]), lim));
        }
        n += vaddlvq_u8(acc);
    }
#endif
    for (; k < pairs; k++) {
        const int diff = row[2 * k] - row[2 * k + 1];
        n += (unsigned)(diff + limit) <= 2u * (unsigned)limit;
    }
    return n;
}

static int minimum_frame_floor(const uint8_t *level, size_t pitch, int lw, int lh, int minimum, double sigmas, int cap) {
    if (minimum >= cap) return 1;
    int limit = 0;
    while (limit < 63 && floor_level(sigmas, limit + 1) <= minimum) limit++;
    const int pairs = lw / 2, rows = (lh + 7) / 8, need = (pairs * rows + 1) / 2;
    int small = 0, seen = 0;
    /* Rows in bit-reversed eighths, so each eighth spans the frame. */
    static const uint8_t eighth[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    for (int e = 0; e < 8; e++) {
        for (int u = eighth[e]; u < rows; u += 8) {
            small += small_pairs(level + (size_t)8 * u * pitch, pairs, limit), seen += pairs;
            if (small >= need) return 1;
            if (seen - small > pairs * rows - need) return 0;
        }
        /* Cost only: under 7/16 small in the first eighth leaves the decision to the histogram. */
        if (e == 0 && 16 * small < 7 * seen) return 0;
    }
    return 0;
}

static int contrast_floors_raked(napa_detector *det, const uint8_t *L, size_t pitch, int lw, int lh, int min_contrast,
                                 double sigmas, int cap, const gather_job *rake) {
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
    if (!rake && minimum_frame_floor(L, pitch, lw, lh, min_contrast, sigmas, cap)) {
        memset(det->floors, min_contrast, (size_t)cols * rows);
        det->floor_uniform = 1;
        return min_contrast;
    }
    floor_job job = {det, L, pitch, lw, lh, cols, {0}, det->floor_hist, rake};
    for (int m = 0; m < 64; m++) job.floor_of[m] = (uint8_t)floor_clamp(floor_level(sigmas, m), min_contrast, cap);
    if (rake) {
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
    det->limit_half_cap = n_all && frame > min_contrast && !noise_like(all, n_all);
    if (cap == NAPA_BOXED_FLOOR_CAP && frame > NAPA_FLOOR_CAP && det->limit_half_cap)
        frame = floor_from(all, n_all, min_contrast, sigmas, NAPA_FLOOR_CAP);
    if (cap == NAPA_BOXED_FLOOR_CAP && n_all && frame == cap && min_contrast < cap) {
        int raw = floor_from(all, n_all, 0, sigmas, cap + QUIET_MAX_BUDGET - QUIET_BASE_BUDGET);
        det->quiet_budget = (uint8_t)(QUIET_BASE_BUDGET + raw - cap);
    }
    det->floor_uniform = 1;
    for (int i = 0; i < cols * rows; i++) {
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
    return contrast_floors_raked(det, L, (size_t)lw, lw, lh, min_contrast, sigmas, cap, NULL);
}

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

static int picks_convex(int pick[4][2]) {
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) & 3, k = (i + 2) & 3;
        int64_t ax = (int64_t)pick[j][0] - pick[i][0], ay = (int64_t)pick[j][1] - pick[i][1];
        int64_t bx = (int64_t)pick[k][0] - pick[j][0], by = (int64_t)pick[k][1] - pick[j][1];
        if (ax * by - ay * bx <= 0) return 0;
    }
    return 1;
}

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
