/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
typedef struct napa_band napa_band;
struct napa_band {
    size_t at;
    int worker, ty0, ty1, n, offset;
};

typedef struct {
    napa_detector *det;
    int lw, lh, factor, shadow;
    const int *first, *need;
    const uint8_t *tile_mask;
    uint64_t wait_ns;
    int start_n;
} band_job;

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

static void band_label(void *arg, int k, int worker) {
    band_job *job = (band_job *)arg;
    napa_band *b = &job->det->bands[k];
    band_arena *a = &job->det->band_arenas[worker];
    label_context ctx = label_context_for(job->det);
    if (k != 0) {
        if (arena_reserve(a, a->used + (size_t)(b->ty1 - b->ty0) * TILE * ((size_t)job->lw / 2 + 1) + 1) != 0) {
            b->n = -1;
            return;
        }
        b->worker = worker, b->at = a->used;
        ctx.runs = a->runs + b->at, ctx.parent = a->parent + b->at;
    } else if (job->start_n > 0) {
        ctx.runs += job->start_n, ctx.parent += job->start_n;
    }
    ctx.scratch = &a->scratch;
    const int base = b->ty0 > 0 ? b->ty0 - 1 : 0;
    ctx.tile_mask = job->tile_mask, ctx.lifted = job->det->fine.pass == 2;
    b->n = job->tile_mask ? threshold_masked(&ctx, job->lw, job->lh, b->ty0, b->ty1, base)
                          : threshold_context(&ctx, NULL, job->lw, job->lh, job->factor, 0, job->shadow, b->ty0, b->ty1, base);
    if (k != 0 && b->n > 0) a->used += (size_t)b->n;
    else if (k == 0 && job->start_n > 0 && b->n > 0)
        for (int i = 0; i < b->n; i++) ctx.parent[i] += job->start_n;
}

static void band_place(void *arg, int k, int worker) {
    (void)worker;
    k++;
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
enum { RAKE_CHUNK = 32 };
enum { RAKE_PREFETCH_BYTES = 6 * 64 };

static void rake_rows(napa_detector *det, int lw, int y0, int y1) {
    for (int y = y0; y < y1; y++) {
        if (!(y & 7)) continue;
        uint8_t *row = det->level + (size_t)y * lw;
        if (GATHER_HINTS && det->rake_s == 2 && lw <= det->rake_width / 2) {
            const int nxt = ((y + 2) & 7) ? y + 2 : y + 3;
            const uint8_t *src = det->rake_img + (size_t)y * 2 * det->rake_stride;
            if (nxt < y1) gather2_pf(row, src, det->rake_img + (size_t)nxt * 2 * det->rake_stride, lw, det->avx2);
            else gather2(row, src, lw, det->avx2);
            if (det->rake_invert) invert_bytes(row, (size_t)lw);
            continue;
        }
        const int next = y + 2;
        if (GATHER_HINTS && next < y1 && (next & 7)) {
            const uint8_t *ahead = det->rake_img + (size_t)next * det->rake_s * det->rake_stride;
            int n = (lw - 1) * det->rake_s + 1;
            if (n > RAKE_PREFETCH_BYTES) n = RAKE_PREFETCH_BYTES;
            for (int x = 0; x < n; x += 64) NAPA_PREFETCH(ahead + x);
        }
        gather_image_row(row, det->rake_img + (size_t)y * det->rake_s * det->rake_stride, lw, det->rake_s, det->rake_width, det->ssse3, det->avx2);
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

static void finish_rake(napa_detector *det, int lw, int lh) {
    if (!det->rake_deferred) return;
    rake_rest_job j = {det, lw, lh, det->rake_next};
    pool_run(det->pool, rake_rest, &j, (lh + RAKE_CHUNK - 1) / RAKE_CHUNK - det->rake_next);
    det->rake_deferred = 0;
}

static int threshold_rows(napa_detector *det, int lw, int lh, int factor, int split, int shadow) {
    finish_rake(det, lw, lh);
    label_context ctx = label_context_for(det);
    label_contacts contacts = label_contacts_for(det);
    return threshold_context(&ctx, &contacts, lw, lh, factor, split, shadow, 0, (lh + TILE - 1) / TILE, 0);
}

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
    pool_await_timed(det->pool, det->rake_done, job->first[i - 1], job->need[i - 1], &job->wait_ns);
    band_label(arg, i - 1, worker);
}

enum { BANDS_PER_THREAD = 3, MIN_BAND_TILE_ROWS = 4, PARALLEL_PLACE_RUNS = 16384 };

static int threshold_fine_rows(napa_detector *det, int lw, int lh) {
    label_context ctx = label_context_for(det);
    ctx.tile_mask = det->fine.mask, ctx.lifted = det->fine.pass == 2;
    det->diag_n = det->neck_n = 0;
    return threshold_masked(&ctx, lw, lh, 0, (lh + TILE - 1) / TILE, 0);
}

static int threshold_banded_from(napa_detector *det, int lw, int lh, int factor, int shadow, const uint8_t *tile_mask,
                                 int start_ty, int start_n, int yielded) {
    const int tw = (lw + TILE - 1) / TILE, th = (lh + TILE - 1) / TILE;
    const int rem_th = th - start_ty;
    const int rem_lh = lh - start_ty * TILE;
    int active_t = det->threads;
    int rake_adapt = 0;
    const size_t ws_band = det->rake_deferred
        ? (size_t)det->rake_width * lh * (size_t)det->rake_s + (size_t)lw * lh
        : 2 * (size_t)lw * (rem_lh > 0 ? (size_t)rem_lh : 0);
    if (det->rake_deferred) {
        rake_adapt = det->threads > 2 && ws_band >= NAPA_BW_MIN_BYTES;
        if (rake_adapt && det->rake_cap >= 2 && det->rake_cap < det->threads) active_t = det->rake_cap;
    } else if (!tile_mask && !shadow && det->threads > 2 &&
               (yielded || ws_band >= NAPA_BW_MIN_BYTES) &&
               det->place_bw.state == 2 && det->place_bw.mem_bound &&
               det->place_bw.cap > 0 && det->place_bw.cap + 1 < det->threads) {
        active_t = det->place_bw.cap + 1;
    }
    int bands = active_t * (det->gather_src ? 2 : BANDS_PER_THREAD);
    if (bands > rem_th / MIN_BAND_TILE_ROWS) bands = rem_th / MIN_BAND_TILE_ROWS;
    if (bands < 2) {
        if (start_ty == 0)
            return tile_mask ? threshold_fine_rows(det, lw, lh) : threshold_rows(det, lw, lh, factor, 0, shadow);
        if (rem_th <= 0) return start_n;
        label_context ctx = label_context_for(det), band = ctx;
        band.runs += start_n, band.parent += start_n;
        const int added = threshold_context(&band, NULL, lw, lh, factor, 0, shadow, start_ty, th, start_ty - 1);
        if (added < 0) return -1;
        const int total = start_n + added;
        for (int i = start_n; i < total; i++) det->parent[i] += start_n;
        if (added > 0) {
            if (shadow) join_band_rows(&ctx, start_ty * TILE, start_n, total);
            else join_band_pairs(&ctx, lw, lh, factor, start_ty * TILE, start_n, total);
        }
        return total;
    }
    if (bands > det->band_count) {
        napa_band *p = (napa_band *)realloc(det->bands, (size_t)bands * sizeof(napa_band));
        if (p == NULL) return -1;
        memset(p + det->band_count, 0, (size_t)(bands - det->band_count) * sizeof(napa_band));
        det->bands = p, det->band_count = bands;
    }
    int edge[NAPA_MAX_THREADS * BANDS_PER_THREAD + 1];
    edge[0] = start_ty, edge[bands] = th;
    for (int k = 1; k < bands; k++) {
        const double before = 1.8 * k - 0.8 * k * (k - 1) / (bands - 1);
        edge[k] = start_ty + (int)(rem_th * before / bands + 0.5);
        if (edge[k] < edge[k - 1] + MIN_BAND_TILE_ROWS) edge[k] = edge[k - 1] + MIN_BAND_TILE_ROWS;
    }
    for (int k = bands - 1; k > 0; k--)
        if (edge[k] > edge[k + 1] - MIN_BAND_TILE_ROWS) edge[k] = edge[k + 1] - MIN_BAND_TILE_ROWS;
    for (int k = 0; k < bands; k++) {
        napa_band *b = &det->bands[k];
        b->ty0 = edge[k], b->ty1 = edge[k + 1];
    }
    for (int w = 0; w < active_t; w++) {
        det->band_arenas[w].used = 0;
        if (scratch_reserve(&det->band_arenas[w].scratch, (size_t)lw, (size_t)4 * tw) != 0) return -1;
    }
    band_job job = {det, lw, lh, factor, shadow, NULL, NULL, tile_mask, 0, start_n};
    if (det->rake_deferred) {
        const int chunks = (lh + RAKE_CHUNK - 1) / RAKE_CHUNK;
        int first[NAPA_MAX_THREADS * BANDS_PER_THREAD], need[NAPA_MAX_THREADS * BANDS_PER_THREAD];
        for (int k = 0; k < bands; k++) {
            const int r0 = (det->bands[k].ty0 - 1) * TILE, r1_ext = (det->bands[k].ty1 + 2) * TILE;
            const int dark_end = det->bands[k].ty1 * TILE - 1 +
                (int)(((((size_t)lw + 63) & ~(size_t)63) + (size_t)lw - 1) / (size_t)lw);
            const int r1 = dark_end > r1_ext ? dark_end : r1_ext;
            first[k] = r0 > 0 ? r0 / RAKE_CHUNK : 0;
            need[k] = r1 < lh ? (r1 + RAKE_CHUNK - 1) / RAKE_CHUNK : chunks;
        }
        job.first = first, job.need = need;
        const uint64_t t0 = rake_adapt ? napa_mono_ns() : 0;
        pool_run_max(det->pool, rake_band_job, &job, bands + 1, active_t);
        if (t0) {
            const uint64_t wall = napa_mono_ns() - t0;
            if (wall > 0) {
                if (active_t > 3 && job.wait_ns * 2 >= wall) {
                    det->rake_cap = active_t - 1, det->rake_cool = 0, det->rake_low = 0;
                } else if (active_t == 3 && job.wait_ns >= wall) {
                    if (++det->rake_low >= 2) det->rake_cap = 2, det->rake_cool = 0, det->rake_low = 0;
                } else {
                    det->rake_low = 0;
                    if (active_t < det->threads && job.wait_ns * 10 < wall) {
                        if (++det->rake_cool >= 8) det->rake_cap = active_t + 1, det->rake_cool = 0;
                    } else det->rake_cool = 0;
                }
            }
        }
        det->rake_deferred = 0;
    } else pool_run_max(det->pool, band_label, &job, bands, active_t);

    int n = start_n;
    det->diag_n = det->neck_n = 0;
    for (int k = 0; k < bands; k++) {
        if (det->bands[k].n < 0) return -1;
        det->bands[k].offset = n;
        n += det->bands[k].n;
    }
    const int par_place = (n - start_n) >= PARALLEL_PLACE_RUNS && det->pool != NULL;
    const int place_probe = !yielded && start_ty == 0 && par_place && det->threads > 2 && ws_band >= NAPA_BW_MIN_BYTES;
    int place_t = place_probe ? bw_pick_threads(det->threads, &det->place_bw, 2)
        : (par_place && det->place_bw.state == 2 && det->place_bw.mem_bound &&
           det->place_bw.cap > 0 && det->place_bw.cap < active_t ? det->place_bw.cap : active_t);
    const uint64_t pt0 = (place_probe && det->place_bw.state != 2) ? napa_mono_ns() : 0;
    pool_run_max(par_place ? det->pool : NULL, band_place, &job, bands - 1, place_t);
    /* 3/2 = 1.5 ns/run (~16 GB/s for 24 B/run): only mark mem_bound when genuinely bandwidth-limited. */
    if (pt0) bw_record(&det->place_bw, (uint64_t)(n - start_n - det->bands[0].n), napa_mono_ns() - pt0, 2, 3, 1.02, 2, 3);
    n = start_n;
    label_context ctx = label_context_for(det);
    for (int k = 0; k < bands; k++) {
        const napa_band *b = &det->bands[k];
        const int y = b->ty0 * TILE;
        if (b->ty0 > 0) {
            if (shadow) join_band_rows(&ctx, y, n, n + b->n);
            else join_band_pairs(&ctx, lw, lh, factor, y, n, n + b->n);
        }
        n += b->n;
    }
    return n;
}

static int threshold_banded(napa_detector *det, int lw, int lh, int factor, int shadow, const uint8_t *tile_mask) {
    return threshold_banded_from(det, lw, lh, factor, shadow, tile_mask, 0, 0, 0);
}

static int threshold_fine(napa_detector *det, int lw, int lh) {
    if (pool_for(det, (size_t)lw * lh)) return threshold_banded(det, lw, lh, 1, 0, det->fine.mask);
    return threshold_fine_rows(det, lw, lh);
}

static int threshold_level(napa_detector *det, int lw, int lh, int factor, int split, int shadow) {
    if (!split && pool_for(det, (size_t)lw * lh)) return threshold_banded(det, lw, lh, factor, shadow, NULL);
    return threshold_rows(det, lw, lh, factor, split, shadow);
}

enum { INITIAL_PROFILE_POINTS = 11, REFINEMENT_PROFILE_POINTS = 15 };

#if defined(NAPA_SSE2) || defined(NAPA_NEON64_LE)
#define NAPA_PROFILE_INLINE NAPA_FORCE_INLINE
#else
#define NAPA_PROFILE_INLINE
#endif

/* 16.16 coords -> 8.24 bilinear; prof must be padded to a multiple of 4 for SIMD stores. */
static NAPA_PROFILE_INLINE void profile_fixed(const uint8_t *img, int stride, int32_t fxp, int32_t fyp, int32_t ixp, int32_t iyp, int K,
                          uint32_t *prof) {
    uint32_t ux = (uint32_t)fxp, uy = (uint32_t)fyp;
    const uint32_t uix = (uint32_t)ixp, uiy = (uint32_t)iyp;
#ifdef NAPA_SSE2
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi32(4096), low15 = _mm_set1_epi32(0x7fff);
    __m128i px = _mm_add_epi32(_mm_set1_epi32(fxp), _mm_setr_epi32(0, ixp, (int32_t)(2u * uix), (int32_t)(3u * uix)));
    __m128i py = _mm_add_epi32(_mm_set1_epi32(fyp), _mm_setr_epi32(0, iyp, (int32_t)(2u * uiy), (int32_t)(3u * uiy)));
    const __m128i px4 = _mm_set1_epi32((int32_t)(4u * uix)), py4 = _mm_set1_epi32((int32_t)(4u * uiy));
    for (int g = 0; g < K; g += 4, px = _mm_add_epi32(px, px4), py = _mm_add_epi32(py, py4)) {
        uint64_t u = 0, d = 0;
        for (int k = 0; k < 4 && g + k < K; k++, ux += uix, uy += uiy) {
            const uint8_t *q = img + (size_t)(uy >> 16) * stride + (ux >> 16);
            uint16_t a, b;
            memcpy(&a, q, 2), memcpy(&b, q + stride, 2);
            u |= (uint64_t)a << (16 * k), d |= (uint64_t)b << (16 * k);
        }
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
        /* Split 20-bit top/bot into 15-bit non-negative halves for signed _mm_madd_epi16. */
        __m128i lo = _mm_or_si128(_mm_and_si128(top, low15), _mm_slli_epi32(_mm_and_si128(bot, low15), 16));
        __m128i hi = _mm_or_si128(_mm_srli_epi32(top, 15), _mm_slli_epi32(_mm_srli_epi32(bot, 15), 16));
        __m128i v = _mm_add_epi32(_mm_slli_epi32(_mm_madd_epi16(hi, wy), 15), _mm_madd_epi16(lo, wy));
        _mm_storeu_si128((__m128i *)(prof + g), v);
    }
#elif defined(NAPA_NEON64_LE)
    static const uint32_t lanes[4] = {0, 1, 2, 3};
    const uint32x4_t frac = vdupq_n_u32(4095);
    uint32x4_t px = vaddq_u32(vdupq_n_u32(ux), vmulq_u32(vdupq_n_u32(uix), vld1q_u32(lanes)));
    uint32x4_t py = vaddq_u32(vdupq_n_u32(uy), vmulq_u32(vdupq_n_u32(uiy), vld1q_u32(lanes)));
    const uint32x4_t px4 = vdupq_n_u32(4u * uix), py4 = vdupq_n_u32(4u * uiy);
    for (int j = 0; j < K; j += 4, px = vaddq_u32(px, px4), py = vaddq_u32(py, py4)) {
        uint16_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        if (j + 4 <= K) {
            const uint8_t *q0 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
            ux += uix, uy += uiy;
            const uint8_t *q1 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
            ux += uix, uy += uiy;
            const uint8_t *q2 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
            ux += uix, uy += uiy;
            const uint8_t *q3 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
            ux += uix, uy += uiy;
            memcpy(&a0, q0, 2), memcpy(&b0, q0 + stride, 2);
            memcpy(&a1, q1, 2), memcpy(&b1, q1 + stride, 2);
            memcpy(&a2, q2, 2), memcpy(&b2, q2 + stride, 2);
            memcpy(&a3, q3, 2), memcpy(&b3, q3 + stride, 2);
        } else {
            const uint8_t *q0 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
            ux += uix, uy += uiy;
            memcpy(&a0, q0, 2), memcpy(&b0, q0 + stride, 2);
            if (j + 1 < K) {
                const uint8_t *q1 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
                ux += uix, uy += uiy;
                memcpy(&a1, q1, 2), memcpy(&b1, q1 + stride, 2);
            }
            if (j + 2 < K) {
                const uint8_t *q2 = img + (size_t)(uy >> 16) * stride + (ux >> 16);
                ux += uix, uy += uiy;
                memcpy(&a2, q2, 2), memcpy(&b2, q2 + stride, 2);
            }
        }
        const uint64_t u = ((uint64_t)a0 | ((uint64_t)a1 << 16)) | (((uint64_t)a2 | ((uint64_t)a3 << 16)) << 32);
        const uint64_t d = ((uint64_t)b0 | ((uint64_t)b1 << 16)) | (((uint64_t)b2 | ((uint64_t)b3 << 16)) << 32);
        const uint8x8_t uv = vreinterpret_u8_u64(vcreate_u64(u));
        const uint8x8_t dv = vreinterpret_u8_u64(vcreate_u64(d));
        const uint8x8_t lo = vuzp1_u8(uv, dv), hi = vuzp2_u8(uv, dv);
        const int16x8_t base = vreinterpretq_s16_u16(vmovl_u8(lo));
        const int16x8_t dx = vreinterpretq_s16_u16(vsubl_u8(hi, lo));
        const int16x4_t fx = vreinterpret_s16_u16(vmovn_u32(vandq_u32(vshrq_n_u32(px, 4), frac)));
        const int32x4_t fy = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(py, 4), frac));
        const int32x4_t top = vmlal_s16(vshll_n_s16(vget_low_s16(base), 12), vget_low_s16(dx), fx);
        const int32x4_t bot = vmlal_s16(vshll_n_s16(vget_high_s16(base), 12), vget_high_s16(dx), fx);
        const int32x4_t diff = vsubq_s32(bot, top);
        vst1q_u32(prof + j, vreinterpretq_u32_s32(vmlaq_s32(vshlq_n_s32(top, 12), diff, fy)));
    }
#else
    for (int j = 0; j < K; j++, ux += uix, uy += uiy) {
        const uint32_t x0 = ux >> 16, y0 = uy >> 16;
        const int32_t fx = (int32_t)((ux >> 4) & 4095u), fy = (int32_t)((uy >> 4) & 4095u);
        const uint8_t *q = img + (size_t)y0 * stride + x0;
        const int32_t top = (q[0] << 12) + (q[1] - q[0]) * fx;
        const int32_t bot = (q[stride] << 12) + ((q + stride)[1] - q[stride]) * fx;
        prof[j] = ((uint32_t)top << 12) + (uint32_t)(bot - top) * (uint32_t)fy;
    }
#endif
}

#if defined(NAPA_SSE2) || defined(NAPA_NEON64_LE)
#ifdef NAPA_SSE41_DISPATCH
NAPA_TARGET("sse4.1")
static NAPA_FORCE_INLINE void profile_fixed_sse41_impl(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                       int32_t ixp, int32_t iyp, int K, uint32_t *prof) {
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi32(4096);
    const uint8_t *ptrs[16];
    uint32_t cx = (uint32_t)fxp, cy = (uint32_t)fyp;
    const uint32_t uix = (uint32_t)ixp, uiy = (uint32_t)iyp;
    for (int j = 0; j < K; j++, cx += uix, cy += uiy)
        ptrs[j] = img + (size_t)(cy >> 16) * stride + (cx >> 16);
    __m128i px = _mm_add_epi32(_mm_set1_epi32(fxp), _mm_setr_epi32(0, ixp, (int32_t)(2u * uix), (int32_t)(3u * uix)));
    __m128i py = _mm_add_epi32(_mm_set1_epi32(fyp), _mm_setr_epi32(0, iyp, (int32_t)(2u * uiy), (int32_t)(3u * uiy)));
    const __m128i px4 = _mm_set1_epi32((int32_t)(4u * uix)), py4 = _mm_set1_epi32((int32_t)(4u * uiy));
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
        __m128i v = _mm_add_epi32(_mm_slli_epi32(top, 12), _mm_mullo_epi32(_mm_sub_epi32(bot, top), fy));
        _mm_storeu_si128((__m128i *)(prof + g), v);
    }
}
NAPA_TARGET("sse4.1")
static NAPA_NOINLINE void profile_fixed_sse41(const uint8_t *img, int stride, int32_t x, int32_t y,
                                              int32_t dx, int32_t dy, int count, uint32_t *prof) {
    if (count == INITIAL_PROFILE_POINTS)
        profile_fixed_sse41_impl(img, stride, x, y, dx, dy, INITIAL_PROFILE_POINTS, prof);
    else profile_fixed_sse41_impl(img, stride, x, y, dx, dy, REFINEMENT_PROFILE_POINTS, prof);
}
#endif
#ifdef NAPA_AVX2_DISPATCH
NAPA_TARGET("avx2")
static NAPA_FORCE_INLINE __m256i profile8_avx2_eval(uint16_t a0, uint16_t a1, uint16_t a2, uint16_t a3,
                                                    uint16_t a4, uint16_t a5, uint16_t a6, uint16_t a7,
                                                    uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3,
                                                    uint16_t b4, uint16_t b5, uint16_t b6, uint16_t b7,
                                                    __m256i px, __m256i py) {
#if defined(__x86_64__) || defined(_M_X64)
    const uint64_t u0 = ((uint64_t)a0 | ((uint64_t)a1 << 16)) | (((uint64_t)a2 | ((uint64_t)a3 << 16)) << 32);
    const uint64_t u1 = ((uint64_t)a4 | ((uint64_t)a5 << 16)) | (((uint64_t)a6 | ((uint64_t)a7 << 16)) << 32);
    const uint64_t d0 = ((uint64_t)b0 | ((uint64_t)b1 << 16)) | (((uint64_t)b2 | ((uint64_t)b3 << 16)) << 32);
    const uint64_t d1 = ((uint64_t)b4 | ((uint64_t)b5 << 16)) | (((uint64_t)b6 | ((uint64_t)b7 << 16)) << 32);
    const __m128i u128 = _mm_unpacklo_epi64(_mm_cvtsi64_si128((int64_t)u0), _mm_cvtsi64_si128((int64_t)u1));
    const __m128i d128 = _mm_unpacklo_epi64(_mm_cvtsi64_si128((int64_t)d0), _mm_cvtsi64_si128((int64_t)d1));
#else
    const __m128i u128 = _mm_setr_epi16((short)a0, (short)a1, (short)a2, (short)a3, (short)a4, (short)a5, (short)a6, (short)a7);
    const __m128i d128 = _mm_setr_epi16((short)b0, (short)b1, (short)b2, (short)b3, (short)b4, (short)b5, (short)b6, (short)b7);
#endif
    const __m256i one = _mm256_set1_epi32(4096);
    const __m256i fx = _mm256_srli_epi32(_mm256_slli_epi32(px, 16), 20);
    const __m256i fy = _mm256_srli_epi32(_mm256_slli_epi32(py, 16), 20);
    const __m256i wx = _mm256_or_si256(_mm256_sub_epi32(one, fx), _mm256_slli_epi32(fx, 16));
    const __m256i top = _mm256_madd_epi16(_mm256_cvtepu8_epi16(u128), wx);
    const __m256i bot = _mm256_madd_epi16(_mm256_cvtepu8_epi16(d128), wx);
    return _mm256_add_epi32(_mm256_slli_epi32(top, 12), _mm256_mullo_epi32(_mm256_sub_epi32(bot, top), fy));
}

NAPA_TARGET("avx2")
static NAPA_FORCE_INLINE uint32_t profile_fixed_and_grad_avx2_impl(const uint8_t *img, int stride, int32_t fxp,
                                                                   int32_t fyp, int32_t ixp, int32_t iyp, int invert,
                                                                   const int K, uint32_t min_g, uint32_t *prof,
                                                                   uint32_t *g) {
    const uint8_t *ptrs[REFINEMENT_PROFILE_POINTS];
    uint32_t cx = (uint32_t)fxp, cy = (uint32_t)fyp, sx = (uint32_t)ixp, sy = (uint32_t)iyp;
    for (int j = 0; j < K; j++, cx += sx, cy += sy)
        ptrs[j] = img + (size_t)((int32_t)cy >> 16) * stride + ((int32_t)cx >> 16);
    const __m256i idx0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i px0 = _mm256_add_epi32(_mm256_set1_epi32(fxp), _mm256_mullo_epi32(_mm256_set1_epi32(ixp), idx0));
    const __m256i py0 = _mm256_add_epi32(_mm256_set1_epi32(fyp), _mm256_mullo_epi32(_mm256_set1_epi32(iyp), idx0));
    uint16_t a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7;
    memcpy(&a0, ptrs[0], 2), memcpy(&b0, ptrs[0] + stride, 2);
    memcpy(&a1, ptrs[1], 2), memcpy(&b1, ptrs[1] + stride, 2);
    memcpy(&a2, ptrs[2], 2), memcpy(&b2, ptrs[2] + stride, 2);
    memcpy(&a3, ptrs[3], 2), memcpy(&b3, ptrs[3] + stride, 2);
    memcpy(&a4, ptrs[4], 2), memcpy(&b4, ptrs[4] + stride, 2);
    memcpy(&a5, ptrs[5], 2), memcpy(&b5, ptrs[5] + stride, 2);
    memcpy(&a6, ptrs[6], 2), memcpy(&b6, ptrs[6] + stride, 2);
    memcpy(&a7, ptrs[7], 2), memcpy(&b7, ptrs[7] + stride, 2);
    __m256i p0 = profile8_avx2_eval(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7, px0, py0);
    __m256i p1;
    if (K == INITIAL_PROFILE_POINTS) {
        memcpy(&a0, ptrs[8], 2), memcpy(&b0, ptrs[8] + stride, 2);
        memcpy(&a1, ptrs[9], 2), memcpy(&b1, ptrs[9] + stride, 2);
        memcpy(&a2, ptrs[10], 2), memcpy(&b2, ptrs[10] + stride, 2);
#if defined(__x86_64__) || defined(_M_X64)
        const uint64_t u = (uint64_t)a0 | ((uint64_t)a1 << 16) | ((uint64_t)a2 << 32);
        const uint64_t d = (uint64_t)b0 | ((uint64_t)b1 << 16) | ((uint64_t)b2 << 32);
        const __m128i u128 = _mm_cvtsi64_si128((int64_t)u), d128 = _mm_cvtsi64_si128((int64_t)d);
#else
        const __m128i u128 = _mm_setr_epi16((short)a0, (short)a1, (short)a2, 0, 0, 0, 0, 0);
        const __m128i d128 = _mm_setr_epi16((short)b0, (short)b1, (short)b2, 0, 0, 0, 0, 0);
#endif
        const __m128i one = _mm_set1_epi32(4096);
        const __m128i px1 = _mm_add_epi32(_mm256_castsi256_si128(px0), _mm_set1_epi32((int)(sx * 8)));
        const __m128i py1 = _mm_add_epi32(_mm256_castsi256_si128(py0), _mm_set1_epi32((int)(sy * 8)));
        const __m128i fx = _mm_srli_epi32(_mm_slli_epi32(px1, 16), 20);
        const __m128i fy = _mm_srli_epi32(_mm_slli_epi32(py1, 16), 20);
        const __m128i wx = _mm_or_si128(_mm_sub_epi32(one, fx), _mm_slli_epi32(fx, 16));
        const __m128i top = _mm_madd_epi16(_mm_cvtepu8_epi16(u128), wx);
        const __m128i bot = _mm_madd_epi16(_mm_cvtepu8_epi16(d128), wx);
        const __m128i v1 = _mm_add_epi32(_mm_slli_epi32(top, 12), _mm_mullo_epi32(_mm_sub_epi32(bot, top), fy));
        p1 = _mm256_castsi128_si256(v1);
    } else {
        memcpy(&a0, ptrs[8], 2), memcpy(&b0, ptrs[8] + stride, 2);
        memcpy(&a1, ptrs[9], 2), memcpy(&b1, ptrs[9] + stride, 2);
        memcpy(&a2, ptrs[10], 2), memcpy(&b2, ptrs[10] + stride, 2);
        memcpy(&a3, ptrs[11], 2), memcpy(&b3, ptrs[11] + stride, 2);
        memcpy(&a4, ptrs[12], 2), memcpy(&b4, ptrs[12] + stride, 2);
        memcpy(&a5, ptrs[13], 2), memcpy(&b5, ptrs[13] + stride, 2);
        memcpy(&a6, ptrs[14], 2), memcpy(&b6, ptrs[14] + stride, 2);
        const __m256i px1 = _mm256_add_epi32(px0, _mm256_set1_epi32((int)(sx * 8)));
        const __m256i py1 = _mm256_add_epi32(py0, _mm256_set1_epi32((int)(sy * 8)));
        p1 = profile8_avx2_eval(a0, a1, a2, a3, a4, a5, a6, 0, b0, b1, b2, b3, b4, b5, b6, 0, px1, py1);
    }
    if (invert) {
        const __m256i c255 = _mm256_set1_epi32((int)(255u << 24));
        p0 = _mm256_sub_epi32(c255, p0);
        p1 = _mm256_sub_epi32(c255, p1);
    }
    const __m256i p01 = _mm256_permute2x128_si256(p0, p1, 0x21);
    const __m256i after0 = _mm256_alignr_epi8(p01, p0, 8);
    const __m256i g1_8 = _mm256_sub_epi32(_mm256_max_epu32(p0, after0), after0);
    if (K == INITIAL_PROFILE_POINTS) {
        const __m128i p1lo = _mm256_castsi256_si128(p1);
        const uint32_t v8 = (uint32_t)_mm_cvtsi128_si32(p1lo);
        const uint32_t v10 = (uint32_t)_mm_extract_epi32(p1lo, 2);
        const uint32_t g9 = v8 > v10 ? v8 - v10 : 0;
        __m128i m = _mm_max_epu32(_mm256_castsi256_si128(g1_8), _mm256_extracti128_si256(g1_8, 1));
        m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
        m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
        uint32_t best = (uint32_t)_mm_cvtsi128_si32(m);
        if (g9 > best) best = g9;
        if (best == 0 || best < min_g) {
            NAPA_AVX2_LEAVE();
            return 0;
        }
        _mm256_storeu_si256((__m256i *)prof, p0);
        _mm_storeu_si128((__m128i *)(prof + 8), p1lo);
        _mm256_storeu_si256((__m256i *)(g + 1), g1_8);
        g[9] = g9;
        NAPA_AVX2_LEAVE();
        return best;
    } else {
        const __m256i before1 = _mm256_alignr_epi8(p1, p01, 4);
        const __m256i after1 = _mm256_alignr_epi8(p1, p01, 12);
        const __m256i g6_13 = _mm256_sub_epi32(_mm256_max_epu32(before1, after1), after1);
        const __m256i mv = _mm256_max_epu32(g1_8, g6_13);
        __m128i m = _mm_max_epu32(_mm256_castsi256_si128(mv), _mm256_extracti128_si256(mv, 1));
        m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
        m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
        const uint32_t best = (uint32_t)_mm_cvtsi128_si32(m);
        if (best == 0 || best < min_g) {
            NAPA_AVX2_LEAVE();
            return 0;
        }
        _mm256_storeu_si256((__m256i *)prof, p0);
        _mm256_storeu_si256((__m256i *)(prof + 8), p1);
        _mm256_storeu_si256((__m256i *)(g + 6), g6_13);
        _mm256_storeu_si256((__m256i *)(g + 1), g1_8);
        NAPA_AVX2_LEAVE();
        return best;
    }
}

NAPA_TARGET("avx2")
static NAPA_NOINLINE uint32_t profile_fixed_and_grad_avx2(const uint8_t *img, int stride, int32_t x, int32_t y,
                                                          int32_t dx, int32_t dy, int invert, int count,
                                                          uint32_t min_g, uint32_t *prof, uint32_t *g) {
    if (count == INITIAL_PROFILE_POINTS)
        return profile_fixed_and_grad_avx2_impl(img, stride, x, y, dx, dy, invert, INITIAL_PROFILE_POINTS, min_g, prof, g);
    return profile_fixed_and_grad_avx2_impl(img, stride, x, y, dx, dy, invert, REFINEMENT_PROFILE_POINTS, min_g, prof, g);
}
#endif
#ifndef NAPA_NEON64_LE
static NAPA_NOINLINE void profile_fixed_at_edge(const uint8_t *img, int stride, int32_t x, int32_t y,
                                                int32_t dx, int32_t dy, int count, uint32_t *prof) {
    if (count == INITIAL_PROFILE_POINTS) profile_fixed(img, stride, x, y, dx, dy, INITIAL_PROFILE_POINTS, prof);
    else profile_fixed(img, stride, x, y, dx, dy, REFINEMENT_PROFILE_POINTS, prof);
}
#endif
#ifdef NAPA_NEON64_LE
static NAPA_FORCE_INLINE uint32x4_t profile4_neon64(uint16_t a0, uint16_t a1, uint16_t a2, uint16_t a3,
                                                    uint16_t b0, uint16_t b1, uint16_t b2, uint16_t b3,
                                                    uint32x4_t px, uint32x4_t py) {
    const uint32x4_t frac = vdupq_n_u32(4095);
    const uint64_t u = ((uint64_t)a0 | ((uint64_t)a1 << 16)) | (((uint64_t)a2 | ((uint64_t)a3 << 16)) << 32);
    const uint64_t d = ((uint64_t)b0 | ((uint64_t)b1 << 16)) | (((uint64_t)b2 | ((uint64_t)b3 << 16)) << 32);
    const uint8x8_t uv = vreinterpret_u8_u64(vcreate_u64(u));
    const uint8x8_t dv = vreinterpret_u8_u64(vcreate_u64(d));
    const uint8x8_t lo = vuzp1_u8(uv, dv), hi = vuzp2_u8(uv, dv);
    const int16x8_t base = vreinterpretq_s16_u16(vmovl_u8(lo));
    const int16x8_t dx = vreinterpretq_s16_u16(vsubl_u8(hi, lo));
    const int16x4_t fx = vreinterpret_s16_u16(vshr_n_u16(vmovn_u32(px), 4));
    const int32x4_t fy = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(py, 4), frac));
    const int32x4_t top = vmlal_s16(vshll_n_s16(vget_low_s16(base), 12), vget_low_s16(dx), fx);
    const int32x4_t bot = vmlal_s16(vshll_n_s16(vget_high_s16(base), 12), vget_high_s16(dx), fx);
    return vreinterpretq_u32_s32(vmlaq_s32(vshlq_n_s32(top, 12), vsubq_s32(bot, top), fy));
}

static NAPA_FORCE_INLINE uint32_t profile_grad11_neon64(
    const uint8_t *img, int stride, int32_t fxp, int32_t fyp, int32_t ixp, int32_t iyp, int invert,
    uint32x4_t *p0_out, uint32x4_t *p1_out, uint32x4_t *p2_out,
    uint32x4_t *g0_out, uint32x4_t *g1_out, uint32_t *g9_out) {
    static const uint32_t lanes[4] = {0, 1, 2, 3};
    const uint32_t uix = (uint32_t)ixp, uiy = (uint32_t)iyp;
    const uint32_t uix4 = 4u * uix, uiy4 = 4u * uiy;
    uint32_t x0 = (uint32_t)fxp, x1 = x0 + uix, x2 = x0 + 2u * uix, x3 = x0 + 3u * uix;
    uint32_t y0 = (uint32_t)fyp, y1 = y0 + uiy, y2 = y0 + 2u * uiy, y3 = y0 + 3u * uiy;
    const uint32x4_t px4 = vdupq_n_u32(uix4), py4 = vdupq_n_u32(uiy4);
    const uint32x4_t px0 = vaddq_u32(vdupq_n_u32(x0), vmulq_u32(vdupq_n_u32(uix), vld1q_u32(lanes)));
    const uint32x4_t py0 = vaddq_u32(vdupq_n_u32(y0), vmulq_u32(vdupq_n_u32(uiy), vld1q_u32(lanes)));
    const uint32x4_t px1 = vaddq_u32(px0, px4), py1 = vaddq_u32(py0, py4);
    const uint32x4_t px2 = vaddq_u32(px1, px4), py2 = vaddq_u32(py1, py4);
    const uint8_t *q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    const uint8_t *q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    const uint8_t *q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    const uint8_t *q3 = img + (size_t)(y3 >> 16) * stride + (x3 >> 16);
    x0 += uix4, x1 += uix4, x2 += uix4, x3 += uix4;
    y0 += uiy4, y1 += uiy4, y2 += uiy4, y3 += uiy4;
    uint16_t a0, a1, a2, a3, b0v, b1v, b2v, b3v;
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    memcpy(&a3, q3, 2), memcpy(&b3v, q3 + stride, 2);
    uint32x4_t p0 = profile4_neon64(a0, a1, a2, a3, b0v, b1v, b2v, b3v, px0, py0);
    q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    q3 = img + (size_t)(y3 >> 16) * stride + (x3 >> 16);
    x0 += uix4, x1 += uix4, x2 += uix4;
    y0 += uiy4, y1 += uiy4, y2 += uiy4;
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    memcpy(&a3, q3, 2), memcpy(&b3v, q3 + stride, 2);
    uint32x4_t p1 = profile4_neon64(a0, a1, a2, a3, b0v, b1v, b2v, b3v, px1, py1);
    q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    uint32x4_t p2 = profile4_neon64(a0, a1, a2, 0, b0v, b1v, b2v, 0, px2, py2);
    if (invert) {
        const uint32x4_t c255 = vdupq_n_u32(255u << 24);
        p0 = vsubq_u32(c255, p0), p1 = vsubq_u32(c255, p1), p2 = vsetq_lane_u32(0, vsubq_u32(c255, p2), 3);
    }
    const uint32x4_t g0 = vqsubq_u32(p0, vextq_u32(p0, p1, 2));
    const uint32x4_t g1 = vqsubq_u32(p1, vextq_u32(p1, p2, 2));
    const uint32_t v8 = vgetq_lane_u32(p2, 0), v10 = vgetq_lane_u32(p2, 2);
    const uint32_t g9 = v8 > v10 ? v8 - v10 : 0;
    *p0_out = p0, *p1_out = p1, *p2_out = p2;
    *g0_out = g0, *g1_out = g1, *g9_out = g9;
    const uint32_t best = vmaxvq_u32(vmaxq_u32(g0, g1));
    return g9 > best ? g9 : best;
}

static NAPA_FORCE_INLINE uint32_t finish_init11_neon64(
    uint32x4_t p0, uint32x4_t p1, uint32x4_t p2, uint32x4_t g0, uint32x4_t g1, uint32_t g9,
    double min_g, uint32_t min_g_ceil, int *jl_out, int *jr_out, uint64_t *sum_out, uint64_t *mom_out) {
    static const uint32_t b0[4] = {1u << 1, 1u << 2, 1u << 3, 1u << 4};
    static const uint32_t b1[4] = {1u << 5, 1u << 6, 1u << 7, 1u << 8};
    static const uint32_t idx0[4] = {1, 2, 3, 4};
    static const uint32_t idx1[4] = {5, 6, 7, 8};
    static const double prods[5] = {10.0, 18.0, 24.0, 28.0, 30.0};
    const int64_t total = (int64_t)(vaddlvq_u32(p0) + vaddlvq_u32(p1) + vaddlvq_u32(p2));
    uint32_t pv[12];
    vst1q_u32(pv, p0), vst1q_u32(pv + 4, p1), vst1q_u32(pv + 8, p2);
    int64_t left = 0, right = 0, dr[5];
    int at[5];
    for (int j = 1; j <= 5; j++) {
        left += pv[j - 1], right += pv[11 - j];
        const int64_t a = left * 11 - total * j, b = total * j - right * 11;
        at[j - 1] = a >= b ? j : 11 - j;
        dr[j - 1] = a >= b ? a : b;
    }
    const float64x2_t vd01 = vcvtq_f64_s64(vld1q_s64(dr));
    const float64x2_t vd23 = vcvtq_f64_s64(vld1q_s64(dr + 2));
    const float64x2_t vs01 = vdivq_f64(vmulq_f64(vd01, vd01), vld1q_f64(prods));
    const float64x2_t vs23 = vdivq_f64(vmulq_f64(vd23, vd23), vld1q_f64(prods + 2));
    const double d4 = (double)dr[4];
    const double sc[5] = {vgetq_lane_f64(vs01, 0), vgetq_lane_f64(vs01, 1),
                          vgetq_lane_f64(vs23, 0), vgetq_lane_f64(vs23, 1), d4 * d4 / 30.0};
    double best_score = 0;
    int split = -1;
    for (int idx = 0; idx < 5; idx++) {
        const double drop = (double)dr[idx];
        if (drop <= 0 || drop < min_g * prods[idx]) continue;
        if (sc[idx] > best_score || (sc[idx] == best_score && at[idx] < split)) {
            best_score = sc[idx];
            split = at[idx];
        }
    }
    if (split < 0) return 0;
    int peak = split - 1;
    if (peak < 1) peak = 1;
    if (split > 1 && peak < 9 &&
        (int64_t)pv[peak] - (int64_t)pv[peak + 2] > (int64_t)pv[peak - 1] - (int64_t)pv[peak + 1])
        peak++;
    const uint32_t pk_g = pv[peak - 1] > pv[peak + 1] ? pv[peak - 1] - pv[peak + 1] : 0;
    if (pk_g < min_g_ceil) return 0;
    const uint32_t floor_w = pk_g / 20u;
    const uint32x4_t fl = vdupq_n_u32(floor_w);
    const uint32x4_t mb0 = vld1q_u32(b0), mb1 = vld1q_u32(b1);
    const uint32x4_t m = vorrq_u32(vandq_u32(vcgtq_u32(g0, fl), mb0), vandq_u32(vcgtq_u32(g1, fl), mb1));
    const uint64_t above = (uint64_t)vaddvq_u32(m) | ((uint64_t)(g9 > floor_w) << 9);
    const uint64_t zeros = ~above;
    const int jl = 64 - napa_clz64(zeros & ((UINT64_C(1) << peak) - 1));
    const int jr = peak + napa_ctz64(zeros >> (peak + 1));
    const uint32x4_t vlobe = vdupq_n_u32((2u << jr) - (1u << jl));
    const uint32x4_t i0 = vld1q_u32(idx0), i1 = vld1q_u32(idx1);
    const uint32x4_t s0 = vandq_u32(g0, vtstq_u32(mb0, vlobe));
    const uint32x4_t s1 = vandq_u32(g1, vtstq_u32(mb1, vlobe));
    *sum_out = vaddlvq_u32(s0) + vaddlvq_u32(s1) + (jr == 9 ? (uint64_t)g9 : 0);
    const uint64x2_t m0 = vmlal_u32(vmull_u32(vget_low_u32(s0), vget_low_u32(i0)), vget_high_u32(s0), vget_high_u32(i0));
    const uint64x2_t m1 = vmlal_u32(vmull_u32(vget_low_u32(s1), vget_low_u32(i1)), vget_high_u32(s1), vget_high_u32(i1));
    *mom_out = vaddvq_u64(vaddq_u64(m0, m1)) + (jr == 9 ? (uint64_t)g9 * 9u : 0);
    *jl_out = jl, *jr_out = jr;
    return pk_g;
}

static NAPA_FORCE_INLINE uint32_t profile_fixed_init_neon64(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                            int32_t ixp, int32_t iyp, int invert, double min_g,
                                                            uint32_t min_g_ceil, int want_prof_always, double step,
                                                            double cross_limit, uint32_t *prof, int *jl_out,
                                                            int *jr_out, double *cj_out) {
    uint32x4_t p0, p1, p2, g0, g1;
    uint32_t g9;
    if (profile_grad11_neon64(img, stride, fxp, fyp, ixp, iyp, invert, &p0, &p1, &p2, &g0, &g1, &g9) < min_g_ceil)
        return 0;
    int jl, jr;
    uint64_t sum, moment;
    const uint32_t pk_g = finish_init11_neon64(p0, p1, p2, g0, g1, g9, min_g, min_g_ceil, &jl, &jr, &sum, &moment);
    if (pk_g == 0) return 0;
    *jl_out = jl, *jr_out = jr;
    *cj_out = (double)(int64_t)moment / (double)(int64_t)sum;
    if (want_prof_always || (jr - jl + 1) * step > cross_limit)
        vst1q_u32(prof, p0), vst1q_u32(prof + 4, p1), vst1q_u32(prof + 8, p2);
    return pk_g;
}

static NAPA_FORCE_INLINE void profile_fixed_init2_neon64(
    const uint8_t *img, int stride, int32_t fxp0, int32_t fyp0, int32_t fxp1, int32_t fyp1,
    int32_t ixp, int32_t iyp, int invert, double min_g, uint32_t min_g_ceil,
    uint32_t *best0_out, int *jl0_out, int *jr0_out, double *cj0_out,
    uint32_t *best1_out, int *jl1_out, int *jr1_out, double *cj1_out) {
    uint32x4_t pA0, pA1, pA2, gA0, gA1, pB0, pB1, pB2, gB0, gB1;
    uint32_t gA9, gB9;
    const uint32_t bA = profile_grad11_neon64(img, stride, fxp0, fyp0, ixp, iyp, invert, &pA0, &pA1, &pA2, &gA0, &gA1, &gA9);
    const uint32_t bB = profile_grad11_neon64(img, stride, fxp1, fyp1, ixp, iyp, invert, &pB0, &pB1, &pB2, &gB0, &gB1, &gB9);
    uint64_t sumA = 1, momA = 0, sumB = 1, momB = 0;
    const uint32_t pkA = bA >= min_g_ceil
        ? finish_init11_neon64(pA0, pA1, pA2, gA0, gA1, gA9, min_g, min_g_ceil, jl0_out, jr0_out, &sumA, &momA) : 0;
    const uint32_t pkB = bB >= min_g_ceil
        ? finish_init11_neon64(pB0, pB1, pB2, gB0, gB1, gB9, min_g, min_g_ceil, jl1_out, jr1_out, &sumB, &momB) : 0;
    *best0_out = pkA, *best1_out = pkB;
    if (pkA && pkB) {
        const int64x2_t vm = vcombine_s64(vdup_n_s64((int64_t)momA), vdup_n_s64((int64_t)momB));
        const int64x2_t vs = vcombine_s64(vdup_n_s64((int64_t)sumA), vdup_n_s64((int64_t)sumB));
        const float64x2_t vcj = vdivq_f64(vcvtq_f64_s64(vm), vcvtq_f64_s64(vs));
        *cj0_out = vgetq_lane_f64(vcj, 0), *cj1_out = vgetq_lane_f64(vcj, 1);
    } else if (pkA) {
        *cj0_out = (double)(int64_t)momA / (double)(int64_t)sumA;
    } else if (pkB) {
        *cj1_out = (double)(int64_t)momB / (double)(int64_t)sumB;
    }
}

static NAPA_FORCE_INLINE void profile_sample15_neon64(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                      int32_t ixp, int32_t iyp, int invert,
                                                      uint32x4_t *p0_out, uint32x4_t *p1_out,
                                                      uint32x4_t *p2_out, uint32x4_t *p3_out) {
    static const uint32_t lanes[4] = {0, 1, 2, 3};
    const uint32_t uix = (uint32_t)ixp, uiy = (uint32_t)iyp;
    const uint32_t uix4 = 4u * uix, uiy4 = 4u * uiy;
    uint32_t x0 = (uint32_t)fxp, x1 = x0 + uix, x2 = x0 + 2u * uix, x3 = x0 + 3u * uix;
    uint32_t y0 = (uint32_t)fyp, y1 = y0 + uiy, y2 = y0 + 2u * uiy, y3 = y0 + 3u * uiy;
    const uint32x4_t px4 = vdupq_n_u32(uix4), py4 = vdupq_n_u32(uiy4);
    const uint32x4_t px0 = vaddq_u32(vdupq_n_u32(x0), vmulq_u32(vdupq_n_u32(uix), vld1q_u32(lanes)));
    const uint32x4_t py0 = vaddq_u32(vdupq_n_u32(y0), vmulq_u32(vdupq_n_u32(uiy), vld1q_u32(lanes)));
    const uint32x4_t px1 = vaddq_u32(px0, px4), py1 = vaddq_u32(py0, py4);
    const uint32x4_t px2 = vaddq_u32(px1, px4), py2 = vaddq_u32(py1, py4);
    const uint32x4_t px3 = vaddq_u32(px2, px4), py3 = vaddq_u32(py2, py4);
    const uint8_t *q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    const uint8_t *q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    const uint8_t *q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    const uint8_t *q3 = img + (size_t)(y3 >> 16) * stride + (x3 >> 16);
    x0 += uix4, x1 += uix4, x2 += uix4, x3 += uix4;
    y0 += uiy4, y1 += uiy4, y2 += uiy4, y3 += uiy4;
    uint16_t a0, a1, a2, a3, b0v, b1v, b2v, b3v;
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    memcpy(&a3, q3, 2), memcpy(&b3v, q3 + stride, 2);
    uint32x4_t p0 = profile4_neon64(a0, a1, a2, a3, b0v, b1v, b2v, b3v, px0, py0);
    q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    q3 = img + (size_t)(y3 >> 16) * stride + (x3 >> 16);
    x0 += uix4, x1 += uix4, x2 += uix4, x3 += uix4;
    y0 += uiy4, y1 += uiy4, y2 += uiy4, y3 += uiy4;
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    memcpy(&a3, q3, 2), memcpy(&b3v, q3 + stride, 2);
    uint32x4_t p1 = profile4_neon64(a0, a1, a2, a3, b0v, b1v, b2v, b3v, px1, py1);
    q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    q3 = img + (size_t)(y3 >> 16) * stride + (x3 >> 16);
    x0 += uix4, x1 += uix4, x2 += uix4;
    y0 += uiy4, y1 += uiy4, y2 += uiy4;
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    memcpy(&a3, q3, 2), memcpy(&b3v, q3 + stride, 2);
    uint32x4_t p2 = profile4_neon64(a0, a1, a2, a3, b0v, b1v, b2v, b3v, px2, py2);
    q0 = img + (size_t)(y0 >> 16) * stride + (x0 >> 16);
    q1 = img + (size_t)(y1 >> 16) * stride + (x1 >> 16);
    q2 = img + (size_t)(y2 >> 16) * stride + (x2 >> 16);
    memcpy(&a0, q0, 2), memcpy(&b0v, q0 + stride, 2);
    memcpy(&a1, q1, 2), memcpy(&b1v, q1 + stride, 2);
    memcpy(&a2, q2, 2), memcpy(&b2v, q2 + stride, 2);
    uint32x4_t p3 = profile4_neon64(a0, a1, a2, 0, b0v, b1v, b2v, 0, px3, py3);
    if (invert) {
        const uint32x4_t c255 = vdupq_n_u32(255u << 24);
        p0 = vsubq_u32(c255, p0), p1 = vsubq_u32(c255, p1), p2 = vsubq_u32(c255, p2), p3 = vsubq_u32(c255, p3);
    }
    *p0_out = p0, *p1_out = p1, *p2_out = p2, *p3_out = p3;
}

static NAPA_FORCE_INLINE void profile_fixed_store15_neon64(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                           int32_t ixp, int32_t iyp, int invert, uint32_t *prof) {
    uint32x4_t p0, p1, p2, p3;
    profile_sample15_neon64(img, stride, fxp, fyp, ixp, iyp, invert, &p0, &p1, &p2, &p3);
    vst1q_u32(prof, p0), vst1q_u32(prof + 4, p1), vst1q_u32(prof + 8, p2), vst1q_u32(prof + 12, p3);
}

static NAPA_FORCE_INLINE uint32_t profile_grad15_neon64(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                        int32_t ixp, int32_t iyp, int invert,
                                                        uint32x4_t *g0_out, uint32x4_t *g1_out, uint32x4_t *g2_out,
                                                        uint32_t *g13_out) {
    uint32x4_t p0, p1, p2, p3;
    profile_sample15_neon64(img, stride, fxp, fyp, ixp, iyp, invert, &p0, &p1, &p2, &p3);
    const uint32x4_t g0 = vqsubq_u32(p0, vextq_u32(p0, p1, 2));
    const uint32x4_t g1 = vqsubq_u32(p1, vextq_u32(p1, p2, 2));
    const uint32x4_t g2 = vqsubq_u32(p2, vextq_u32(p2, p3, 2));
    const uint32_t v12 = vgetq_lane_u32(p3, 0), v14 = vgetq_lane_u32(p3, 2);
    const uint32_t g13 = v12 > v14 ? v12 - v14 : 0;
    *g0_out = g0, *g1_out = g1, *g2_out = g2, *g13_out = g13;
    uint32_t best = vmaxvq_u32(vmaxq_u32(vmaxq_u32(g0, g1), g2));
    return g13 > best ? g13 : best;
}

static NAPA_FORCE_INLINE void finish_lobe15_neon64(uint32x4_t g0, uint32x4_t g1, uint32x4_t g2, uint32_t g13,
                                                   uint32_t best, int *jl_out, int *jr_out,
                                                   uint64_t *sum_out, uint64_t *mom_out) {
    static const uint32_t b0[4] = {1u << 1, 1u << 2, 1u << 3, 1u << 4};
    static const uint32_t b1[4] = {1u << 5, 1u << 6, 1u << 7, 1u << 8};
    static const uint32_t b2[4] = {1u << 9, 1u << 10, 1u << 11, 1u << 12};
    static const uint32_t idx0[4] = {1, 2, 3, 4};
    static const uint32_t idx1[4] = {5, 6, 7, 8};
    static const uint32_t idx2[4] = {9, 10, 11, 12};
    const uint32_t floor_w = best / 20u;
    const uint32x4_t fl = vdupq_n_u32(floor_w);
    const uint32x4_t mb0 = vld1q_u32(b0), mb1 = vld1q_u32(b1), mb2 = vld1q_u32(b2);
    const uint32x4_t m = vorrq_u32(vorrq_u32(vandq_u32(vcgtq_u32(g0, fl), mb0),
                                             vandq_u32(vcgtq_u32(g1, fl), mb1)),
                                   vandq_u32(vcgtq_u32(g2, fl), mb2));
    const uint64_t above = (uint64_t)vaddvq_u32(m) | ((uint64_t)(g13 > floor_w) << 13);
    const uint64_t ends = above & ~(above >> 1);
    int jl, jr;
    if (!(ends & (ends - 1))) {
        jl = napa_ctz64(above);
        jr = 63 - napa_clz64(above);
    } else {
        const uint32x4_t pm = vdupq_n_u32(best - 1u);
        const uint32x4_t mp = vorrq_u32(vorrq_u32(vandq_u32(vcgtq_u32(g0, pm), mb0),
                                                  vandq_u32(vcgtq_u32(g1, pm), mb1)),
                                        vandq_u32(vcgtq_u32(g2, pm), mb2));
        const uint64_t peaks = (uint64_t)vaddvq_u32(mp) | ((uint64_t)(g13 > best - 1u) << 13);
        const int peak = napa_ctz64(peaks);
        jl = 64 - napa_clz64(~above & ((UINT64_C(1) << peak) - 1));
        jr = peak + napa_ctz64(~above >> (peak + 1));
    }
    const uint32x4_t vlobe = vdupq_n_u32((2u << jr) - (1u << jl));
    const uint32x4_t i0 = vld1q_u32(idx0), i1 = vld1q_u32(idx1), i2 = vld1q_u32(idx2);
    const uint32x4_t s0 = vandq_u32(g0, vtstq_u32(mb0, vlobe));
    const uint32x4_t s1 = vandq_u32(g1, vtstq_u32(mb1, vlobe));
    const uint32x4_t s2 = vandq_u32(g2, vtstq_u32(mb2, vlobe));
    *sum_out = (vaddlvq_u32(s0) + vaddlvq_u32(s1)) + (vaddlvq_u32(s2) + (jr == 13 ? (uint64_t)g13 : 0));
    const uint64x2_t m0 = vmlal_u32(vmull_u32(vget_low_u32(s0), vget_low_u32(i0)), vget_high_u32(s0), vget_high_u32(i0));
    const uint64x2_t m1 = vmlal_u32(vmull_u32(vget_low_u32(s1), vget_low_u32(i1)), vget_high_u32(s1), vget_high_u32(i1));
    const uint64x2_t m2 = vmlal_u32(vmull_u32(vget_low_u32(s2), vget_low_u32(i2)), vget_high_u32(s2), vget_high_u32(i2));
    *mom_out = vaddvq_u64(vaddq_u64(vaddq_u64(m0, m1), m2)) + (jr == 13 ? (uint64_t)g13 * 13u : 0);
    *jl_out = jl, *jr_out = jr;
}

static NAPA_FORCE_INLINE uint32_t profile_fixed_refine_neon64(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                              int32_t ixp, int32_t iyp, int invert, uint32_t min_g_ceil,
                                                              int want_prof_always, double step, double cross_limit,
                                                              uint32_t *prof, int *jl_out, int *jr_out, double *cj_out) {
    uint32x4_t g0, g1, g2;
    uint32_t g13;
    const uint32_t best = profile_grad15_neon64(img, stride, fxp, fyp, ixp, iyp, invert, &g0, &g1, &g2, &g13);
    if (best < min_g_ceil) return 0;
    int jl, jr;
    uint64_t sum, moment;
    finish_lobe15_neon64(g0, g1, g2, g13, best, &jl, &jr, &sum, &moment);
    *jl_out = jl, *jr_out = jr;
    *cj_out = (double)(int64_t)moment / (double)(int64_t)sum;
    if (want_prof_always || (jr - jl + 1) * step > cross_limit)
        profile_fixed_store15_neon64(img, stride, fxp, fyp, ixp, iyp, invert, prof);
    return best;
}

static NAPA_FORCE_INLINE void profile_fixed_refine2_neon64(
    const uint8_t *img, int stride, int32_t fxp0, int32_t fyp0, int32_t fxp1, int32_t fyp1,
    int32_t ixp, int32_t iyp, int invert, uint32_t min_g_ceil,
    uint32_t *best0_out, int *jl0_out, int *jr0_out, double *cj0_out,
    uint32_t *best1_out, int *jl1_out, int *jr1_out, double *cj1_out) {
    uint32x4_t gA0, gA1, gA2, gB0, gB1, gB2;
    uint32_t gA13, gB13;
    const uint32_t bA = profile_grad15_neon64(img, stride, fxp0, fyp0, ixp, iyp, invert, &gA0, &gA1, &gA2, &gA13);
    const uint32_t bB = profile_grad15_neon64(img, stride, fxp1, fyp1, ixp, iyp, invert, &gB0, &gB1, &gB2, &gB13);
    const int okA = bA >= min_g_ceil, okB = bB >= min_g_ceil;
    *best0_out = okA ? bA : 0;
    *best1_out = okB ? bB : 0;
    if (okA && okB) {
        uint64_t sumA, momA, sumB, momB;
        finish_lobe15_neon64(gA0, gA1, gA2, gA13, bA, jl0_out, jr0_out, &sumA, &momA);
        finish_lobe15_neon64(gB0, gB1, gB2, gB13, bB, jl1_out, jr1_out, &sumB, &momB);
        const int64x2_t vm = vcombine_s64(vdup_n_s64((int64_t)momA), vdup_n_s64((int64_t)momB));
        const int64x2_t vs = vcombine_s64(vdup_n_s64((int64_t)sumA), vdup_n_s64((int64_t)sumB));
        const float64x2_t vcj = vdivq_f64(vcvtq_f64_s64(vm), vcvtq_f64_s64(vs));
        *cj0_out = vgetq_lane_f64(vcj, 0);
        *cj1_out = vgetq_lane_f64(vcj, 1);
    } else if (okA) {
        uint64_t sumA, momA;
        finish_lobe15_neon64(gA0, gA1, gA2, gA13, bA, jl0_out, jr0_out, &sumA, &momA);
        *cj0_out = (double)(int64_t)momA / (double)(int64_t)sumA;
    } else if (okB) {
        uint64_t sumB, momB;
        finish_lobe15_neon64(gB0, gB1, gB2, gB13, bB, jl1_out, jr1_out, &sumB, &momB);
        *cj1_out = (double)(int64_t)momB / (double)(int64_t)sumB;
    }
}
#endif
#else
#define profile_fixed_at_edge profile_fixed
#endif

#undef NAPA_PROFILE_INLINE
