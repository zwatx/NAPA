/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

typedef struct pass_config {
    image_view view;
    const napa_params *params;
    const uint8_t *pimg;
    int pw, ph, pstride, base, lo, hi, split, watch, shadow, shaped;
    double sx, sy, offx, offy, smax;
    first_fit_memo *fits;
} pass_config;

typedef struct {
    napa_detection *out;
    int max_out, found, piece_found, shape_found;
    size_t fine_whole_count, fate_off, fates_kept;
    int necks, redone, touching;
} pass_outputs;

static int kept_found(const pass_outputs *o) { return o->found < o->max_out ? o->found : o->max_out; }

static double coverage_radius(double big_px) { return 0.3 * big_px + 2.0; }

static int bit_row_words(int lw) { return (lw + 63) / 64 + 1; }

typedef struct {
    const uint8_t *gray;
    size_t pitch;
    int lw;
    int floor_stride, contrast;
    int boxed;
    int pregathered_s;
} level_sampling;

typedef struct {
    int boxed_outlines;
    int s, lw, lh, last, redo;
    int nruns, ncand, npieces, fine, covered_prefix;
    int contours_deferred;
    int extremes_deferred;
} candidate_level;

static int frame_dim(const uint8_t *img, int w, int h, int stride) {
    int bright = 0;
    for (int y = 0; y < NAPA_DIM_GRID; y++) {
        const uint8_t *row = img + (size_t)((2 * y + 1) * h / (2 * NAPA_DIM_GRID)) * stride;
        for (int x = 0; x < NAPA_DIM_GRID; x++)
            if (row[(2 * x + 1) * w / (2 * NAPA_DIM_GRID)] > NAPA_DIM_LEVEL && ++bright > NAPA_DIM_BRIGHT) return 0;
    }
    return 1;
}

static int fine_collects(const napa_detector *det, const pass_config *config, int s) {
    return det->fine.on && !det->fine.pass && det->fam.piece_hamming >= 0 && !config->shadow && !config->shaped &&
        config->base == 2 && s == 2 && config->pw == config->view.w && config->ph == config->view.h;
}

typedef struct {
    napa_detector *det;
    const pass_config *config;
    int lw;
} fine_copy_job;

static void fine_copy(void *arg, int k, int worker) {
    (void)worker;
    const fine_copy_job *j = (const fine_copy_job *)arg;
    const pass_config *config = j->config;
    const fine_slot *s = &j->det->fine.placed[k];
    const int pw = config->pw, ph = config->ph;
    const int x0 = (s->tx0 - 1) * TILE, y0 = (s->ty0 - 1) * TILE;
    const int w = (s->tx1 - s->tx0 + 3) * TILE, h = (s->ty1 - s->ty0 + 3) * TILE;
    const int left = x0 < 0 ? -x0 : 0, right = x0 + w > pw ? x0 + w - pw : 0;
    for (int r = 0; r < h; r++) {
        const int y = y0 + r < 0 ? 0 : y0 + r >= ph ? ph - 1 : y0 + r;
        const uint8_t *src = config->pimg + (size_t)y * config->pstride;
        uint8_t *dst = j->det->level + (size_t)(s->ay * TILE + r) * j->lw + s->ax * TILE;
        if (left) memset(dst, src[0], (size_t)left);
        memcpy(dst + left, src + x0 + left, (size_t)(w - left - right));
        if (right) memset(dst + w - right, src[pw - 1], (size_t)right);
        if (config->view.invert) invert_bytes(dst, (size_t)w);
    }
}

static int fine_level(napa_detector *det, const pass_config *config, candidate_level *level) {
    const fine_search *f = &det->fine;
    const int lw = level->lw, lh = level->lh;
    const size_t pixels = (size_t)lw * lh;
    if (ensure_buffers(det, pixels, (size_t)f->aw * f->ah, (size_t)lw, pixels / 2 + (size_t)lh + 1) != 0) return -2;
    if (f->pass != 2) { /* the lifted round looks at the same pixels again */
        memset(det->level, 0, pixels);
        fine_copy_job job = {det, config, lw};
        pool_run(pool_for(det, pixels), fine_copy, &job, (int)f->slot_n);
    }
    const int finest = config->params->min_contrast * NAPA_FINEST_CONTRAST_NUM / NAPA_FINEST_CONTRAST_DEN;
    det->floors[0] = (uint8_t)config->params->min_contrast;
    det->floor_cols = det->floor_rows = det->floor_uniform = 1;
    det->level_contrast_min = (uint8_t)(finest > 255 ? 255 : finest);
    det->rescue_floor = 0, det->rescue_delta = 4, det->level_half = 0, det->contour_width = 0;
    det->level_view = NULL, det->boxed_source = NULL;
    det->level_extrema_in = f->pass == 2 ? f->extrema : NULL;
    det->level_extrema_out = f->pass == 2 ? NULL : f->extrema;
    det->rake_deferred = 0;
    level->boxed_outlines = 0;
    level->nruns = threshold_fine(det, lw, lh);
    det->level_extrema_in = NULL, det->level_extrema_out = NULL;
    return level->nruns < 0 ? -2 : 0;
}

#ifndef NAPA_YIELD_MIN_PIXELS
#define NAPA_YIELD_MIN_PIXELS 100000
#endif
#ifndef NAPA_YIELD_PAR_GATHER_PIXELS
#define NAPA_YIELD_PAR_GATHER_PIXELS 200000
#endif
enum {
    NEXT_NONE = 0,
    NEXT_GATHER = 1,
    NEXT_THRESH = 2,
    YIELD_MIN_PIXELS = NAPA_YIELD_MIN_PIXELS,
    YIELD_PAR_GATHER_PIXELS = NAPA_YIELD_PAR_GATHER_PIXELS
};

typedef struct next_level_job {
    napa_detector *det;
    const pass_config *config;
    const pass_outputs *outputs;
    level_sampling *sampling;
    candidate_level *level;
    int status, done;
    uint8_t *pixels;
    int early, assembled, memo_ready;
    const void *pool_ctx;
    memo_job coarse;
    uint8_t *coarse_dst;
    int yield_stage, yield_y, yield_ty, yield_n, yield_fused;
    int yield_gather_sw;
} next_level_job;

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    size_t pitch;
    int lw, lh, y0, hint, ssse3, avx2, chunks;
} next_gather_job;

static void next_gather_rows(void *arg, int k, int worker) {
    (void)worker;
    const next_gather_job *g = (const next_gather_job *)arg;
    const int rem = g->lh - g->y0;
    const int ys = g->y0 + (int)((long long)rem * k / g->chunks);
    const int ye = g->y0 + (int)((long long)rem * (k + 1) / g->chunks);
    for (int y = ys; y < ye; y++) {
        const uint8_t *src = g->src + (size_t)(2 * y) * g->pitch;
        uint8_t *dst = g->dst + (size_t)y * g->lw;
        if (g->hint && y + 2 < ye)
            gather2_pf(dst, src, src + 4 * g->pitch, g->lw, g->avx2);
        else
            gather_row(dst, src, g->lw, 2, g->ssse3, g->avx2);
    }
}

static int sample_threshold_tail(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                 level_sampling *sampling, candidate_level *level, int lazy_rows,
                                 gather_job *rake, next_level_job *yield_job, int start_ty, int start_n,
                                 int setup_done, int yielded) {
    const image_view view = config->view;
    const napa_params *params = config->params;
    const uint8_t *pimg = config->pimg;
    const int pw = config->pw, ph = config->ph, pstride = config->pstride;
    const int base = config->base, split = config->split, shadow = config->shadow;
    const size_t pixels = (size_t)level->lw * level->lh;
    const size_t tiles = (size_t)((level->lw + TILE - 1) / TILE) * ((level->lh + TILE - 1) / TILE);
    int streamed = 0;

    if (!setup_done) {
        sampling->lw = level->lw;
        if (level->s == base || (base == 1 && level->s == 2 && sampling->contrast > NAPA_NOISY_FLOOR)) {
            sampling->floor_stride = level->s;
            double sigmas = level->s == 1 && !level->last ? 7.0 : NAPA_FLOOR_SIGMAS;
            int cap = level->s == 1 && !level->last ? 255 : NAPA_FLOOR_CAP;
            sampling->contrast = contrast_floors_raked(det, sampling->gray, sampling->pitch, level->lw, level->lh, params->min_contrast, sigmas, cap,
                                                       lazy_rows == 2 ? rake : NULL);
            if (lazy_rows == 1 && !(sampling->contrast > NAPA_NOISY_FLOOR && level->s > 1 && level->s <= 16)) {
                streamed = base == 2 && !shadow && !split && !det->extrema_wanted && pixels >= 500000;
                if (!streamed) pool_run(NULL, gather_rest, rake, (level->lh + GATHER_ROWS - 1) / GATHER_ROWS);
            }
            if (sampling->contrast > NAPA_NOISY_FLOOR && level->s > 1 && level->s <= 16) {
                det->rake_deferred = 0;
                sampling->boxed = 1;
#if defined(NAPA_NEON) || defined(NAPA_SSE2)
                if (level->s == 2 && base != 1) {
                    box_rake2_job job = {det->level, pimg, level->lw, level->lh, pw, ph, pstride, det->avx2};
                    pool_run(pool_for(det, pixels), box_rake2_part, &job, (level->lh + BOX_RAKE_ROWS - 1) / BOX_RAKE_ROWS);
                } else
#endif
                {
                    if (2 * (size_t)pw > det->box_capacity) {
                        uint16_t *p = (uint16_t *)grown(det->box_rows, &det->box_capacity, 2 * (size_t)pw, sizeof(uint16_t));
                        if (p == NULL) return -2;
                        det->box_rows = p;
                    }
                    box_rake(det->level, level->lw, level->lh, pimg, pw, ph, pstride, level->s,
                             base == 1 && level->s == 2 ? 3 : level->s, det->box_rows, det->box_rows + pw);
                }
                if (view.invert) invert_bytes(det->level, pixels);
                double box_sigmas = base == 1 && level->s == 2 ? NAPA_BOX_SIGMAS * sqrt(1.5) : NAPA_BOX_SIGMAS;
                sampling->contrast = contrast_floors(det, det->level, level->lw, level->lh, params->min_contrast, box_sigmas, NAPA_BOXED_FLOOR_CAP);
            }
            if (sampling->contrast < 0) return -2;
        }
        det->level_contrast_min = 0;
        if (!shadow && (level->s == base || (base > 1 && level->s == 2 * base)) && !level->last) {
            const int dim = level->s == base && !view.invert && frame_dim(pimg, pw, ph, pstride);
            const int finest = params->min_contrast * (dim ? NAPA_DIM_CONTRAST_NUM : NAPA_FINEST_CONTRAST_NUM) / NAPA_FINEST_CONTRAST_DEN;
            det->level_contrast_min = (uint8_t)(finest > 255 ? 255 : finest);
        }
        det->rescue_floor = 0, det->rescue_delta = 4;
        if (sampling->boxed) {
            int rf = params->min_contrast > NAPA_FLOOR_CAP ? params->min_contrast : NAPA_FLOOR_CAP;
            det->rescue_floor = (uint8_t)(rf > 255 ? 255 : rf);
            det->rescue_delta = (uint8_t)(base == 1 ? (level->s == 2 ? 2 : 3) : 4);
        }
        det->level_half = !shadow && base == 2 && level->s == base;
        det->contour_width = 0;
        if (det->level_half && !sampling->boxed && !view.invert && !config->shaped &&
            pw == view.w && ph == view.h && !config->offx && !config->offy && eight_cell(&det->fam)) {
            det->contour_bit_stride = split ? 0 : bit_row_words(level->lw);
            if (split) {
                size_t caps = (size_t)((level->lh + 1) / 2) * half_row_bytes((size_t)level->lw);
                if (reserve_level_bits(det, (caps + 7) / 8) != 0) return -2;
            }
            if (tiles > det->contour_capacity) {
                uint8_t *p = (uint8_t *)grown(det->contour_tiles, &det->contour_capacity, tiles, 1);
                if (!p) return -2;
                det->contour_tiles = p;
            }
            det->contour_width = (level->lw + 3) / 4;
        }
    }

    det->level_view = sampling->gray == det->level ? NULL : sampling->gray;
    det->level_view_pitch = sampling->pitch;
    saved_extrema *saved = level->s < (int)(sizeof det->saved / sizeof det->saved[0]) ? &det->saved[level->s] : NULL;
    const int reuse = saved != NULL && saved->valid && (saved->base == base || (!saved->boxed && !sampling->boxed)) &&
        ((shadow && det->extrema_ready) || (!shadow && level->redo && det->extrema_wanted));
    det->level_extrema_in = reuse ? saved->tiles : NULL;
    det->level_extrema_out = NULL;
    if (det->extrema_wanted && !reuse && saved != NULL) {
        if (2 * tiles > saved->capacity) {
            uint8_t *p = (uint8_t *)grown(saved->tiles, &saved->capacity, 2 * tiles, 1);
            if (p == NULL) return -2;
            saved->tiles = p;
        }
        saved->base = base, saved->boxed = sampling->boxed, saved->valid = 0;
        det->level_extrema_out = saved->tiles;
    }
    image_view boxed_source = {pimg, pw, ph, pstride, 0, NULL, det->ssse3, det->sse41, det->avx2, 0, 0, 0, 0};
    det->boxed_source = sampling->boxed && det->level_half && sampling->contrast > det->rescue_floor ? &boxed_source : NULL;
    if (det->boxed_source && !det->floor_uniform) {
        for (int i = 0; i < det->floor_cols * det->floor_rows; i++)
            if (det->floors[i] <= det->rescue_floor) {
                det->boxed_source = NULL;
                break;
            }
    }
    level->boxed_outlines = det->boxed_source && det->quiet_budget > QUIET_BASE_BUDGET;
    const size_t yield_min = det->gather_src ? YIELD_MIN_PIXELS / 2 : YIELD_MIN_PIXELS;
    const napa_pool *ypool = yield_job && !streamed && !split && !shadow && pixels >= yield_min ? det->pool : NULL;
    int stopped_ty = 0;
    if (ypool != NULL) {
        const int th = (level->lh + TILE - 1) / TILE;
        const int min_rem_rows = (int)((yield_min + (size_t)level->lw - 1) / (size_t)level->lw);
        int min_rem_ty = (min_rem_rows + TILE - 1) / TILE;
        if (min_rem_ty < 2 * MIN_BAND_TILE_ROWS) min_rem_ty = 2 * MIN_BAND_TILE_ROWS;
        if (th >= min_rem_ty && pool_others_done(ypool)) {
            det->boxed_source = NULL, det->level_view = NULL;
            det->gather_src = NULL, det->gather_next = NULL;
            det->level_extrema_out = NULL, det->level_extrema_in = NULL;
            yield_job->yield_stage = NEXT_THRESH;
            yield_job->yield_ty = 0;
            yield_job->yield_n = 0;
            return 0;
        }
        label_context ctx = label_context_for(det);
        ctx.yield_pool = ypool;
        ctx.yield_limit = th - min_rem_ty;
        ctx.yield_ty = &stopped_ty;
        det->diag_n = det->neck_n = 0;
        level->nruns = threshold_context(&ctx, NULL, level->lw, level->lh, level->s / sampling->floor_stride, 0, 0, 0, th, 0);
    } else if (yielded) {
        level->nruns = threshold_banded_from(det, level->lw, level->lh, level->s / sampling->floor_stride, shadow, NULL,
                                             start_ty, start_n, 1);
    } else {
        level->nruns = streamed ? threshold_streamed(rake)
            : threshold_level(det, level->lw, level->lh, level->s / sampling->floor_stride, split ? 1 + outputs->necks : 0, shadow);
    }
    det->boxed_source = NULL;
    if (stopped_ty > 0) {
        det->level_view = NULL;
        det->gather_src = NULL, det->gather_next = NULL;
        det->level_extrema_out = NULL, det->level_extrema_in = NULL;
        if (level->nruns < 0) return -2;
        yield_job->yield_stage = NEXT_THRESH;
        yield_job->yield_ty = stopped_ty;
        yield_job->yield_n = level->nruns;
        return 0;
    }
    if (level->nruns >= 0 && det->level_extrema_out) saved->valid = 1;
    if (level->nruns >= 0 && det->gather_src) {
        if (det->gather_next) {
            sampling->gray = det->gather_next;
            sampling->pitch = (size_t)((level->lw + 1) / 2);
            sampling->pregathered_s = level->s * 2;
        } else {
            sampling->pregathered_s = 0;
        }
    }
    det->level_view = NULL;
    det->gather_src = NULL, det->gather_next = NULL;
    det->level_extrema_out = NULL, det->level_extrema_in = NULL;
    return level->nruns < 0 ? -2 : 0;
}

static int sample_threshold_level_yield(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                        level_sampling *sampling, candidate_level *level, uint8_t *coarse,
                                        next_level_job *yield_job) {
    if (det->fine.pass) return fine_level(det, config, level);
    const image_view view = config->view;
    const uint8_t *pimg = config->pimg;
    const int pw = config->pw, pstride = config->pstride;
    const int base = config->base;
    int lazy_rows = 0;
    gather_job rake = {det, pimg, pw, pstride, level->lw, level->lh, level->s, view.invert};
    det->rake_deferred = 0;
    det->gather_src = NULL, det->gather_next = NULL;

    size_t pixels = (size_t)level->lw * level->lh;
    size_t tiles = (size_t)((level->lw + TILE - 1) / TILE) * ((level->lh + TILE - 1) / TILE);
    if (ensure_buffers(det, pixels, tiles, (size_t)level->lw, pixels / 2 + (size_t)level->lh + 1) != 0) return -2;

    if (level->s == base) {
        sampling->pregathered_s = 0;
        if (level->s == 1 && !view.invert) sampling->gray = pimg, sampling->pitch = (size_t)pstride;
        else {
            lazy_rows = level->s > 1 && level->s <= 16;
            if (lazy_rows && pool_for(det, pixels) != NULL) lazy_rows = 2;
            else {
                const int step = lazy_rows ? 8 : 1;
                const int hint = level->s == 2 && level->lw <= pw / 2 && gather_pf_sized((size_t)pw * level->lh);
                for (int y = 0; y < level->lh; y += step) {
                    uint8_t *row = det->level + (size_t)y * level->lw;
                    const uint8_t *src = pimg + (size_t)y * level->s * pstride;
                    if (hint && y + step < level->lh)
                        gather2_pf(row, src, src + (size_t)step * 2 * pstride, level->lw, det->avx2);
                    else gather_image_row(row, src, level->lw, level->s, pw, det->ssse3, det->avx2);
                }
            }
            if (view.invert && !lazy_rows) invert_bytes(det->level, pixels);
            sampling->gray = det->level, sampling->pitch = (size_t)level->lw;
        }
    } else if (sampling->pregathered_s == level->s && (!coarse || coarse == sampling->gray)) {
        sampling->pregathered_s = 0;
    } else {
        sampling->pregathered_s = 0;
        if (!coarse) coarse = det->level;
        const int noisy_s2 = base == 1 && level->s == 2 && sampling->contrast > NAPA_NOISY_FLOOR;
        const int can_fuse = !noisy_s2 && !sampling->boxed && !config->split && !config->shadow &&
                             sampling->gray != (const uint8_t *)det->parent && /* the labels would overwrite it */
                             (level->last || (coarse == det->level && sampling->gray != det->level));
        if (can_fuse) {
            det->gather_src = sampling->gray;
            det->gather_pitch = sampling->pitch;
            det->gather_sw = sampling->lw;
            det->gather_next = level->last ? NULL : coarse;
            if (yield_job) {
                yield_job->coarse_dst = det->gather_next;
                yield_job->yield_fused = 1;
                yield_job->yield_gather_sw = sampling->lw;
            }
        } else {
            const int hint = level->lw <= sampling->lw / 2 && gather_pf_sized((size_t)sampling->lw * level->lh);
            const napa_pool *ypool = yield_job && pixels >= YIELD_MIN_PIXELS ? det->pool : NULL;
            const int can_par_gather = ypool != NULL && coarse != sampling->gray;
            for (int y = 0; y < level->lh; y++) {
                if (can_par_gather && y > 0 && (y & 31) == 0 && level->lh - y >= 64 && pool_others_done(ypool)) {
                    yield_job->coarse_dst = coarse;
                    yield_job->yield_stage = NEXT_GATHER;
                    yield_job->yield_y = y;
                    return 0;
                }
                const uint8_t *src = sampling->gray + (size_t)(2 * y) * sampling->pitch;
                if (sampling->gray == det->level) gather2(coarse + (size_t)y * level->lw, src, level->lw, det->avx2);
                else if (hint && y + 2 < level->lh)
                    gather2_pf(coarse + (size_t)y * level->lw, src, src + 4 * sampling->pitch, level->lw, det->avx2);
                /* Borrowed input lacks the spare trailing byte gather2 reads on odd widths. */
                else gather_row(coarse + (size_t)y * level->lw, src, level->lw, 2, det->ssse3, det->avx2);
            }
            if (ypool != NULL && pool_others_done(ypool)) {
                yield_job->coarse_dst = coarse;
                yield_job->yield_stage = NEXT_GATHER;
                yield_job->yield_y = level->lh;
                return 0;
            }
            sampling->gray = coarse, sampling->pitch = (size_t)level->lw;
        }
    }
    return sample_threshold_tail(det, config, outputs, sampling, level, lazy_rows, &rake, yield_job, 0, 0, 0, 0);
}

static int sample_threshold_level(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                  level_sampling *sampling, candidate_level *level, uint8_t *coarse) {
    return sample_threshold_level_yield(det, config, outputs, sampling, level, coarse, NULL);
}

static int finish_next_level(next_level_job *job) {
    napa_detector *det = job->det;
    candidate_level *level = job->level;
    level_sampling *sampling = job->sampling;
    const int stage = job->yield_stage;
    job->yield_stage = NEXT_NONE;
    if (stage == NEXT_GATHER) {
        if (job->yield_y < level->lh) {
            const int rem = level->lh - job->yield_y;
            const int hint = level->lw <= sampling->lw / 2 && gather_pf_sized((size_t)sampling->lw * level->lh);
            int max_t = det->threads;
            if (det->threads > 2 && det->place_bw.state == 2 && det->place_bw.mem_bound &&
                det->place_bw.cap > 0 && det->place_bw.cap < max_t)
                max_t = det->place_bw.cap;
            int chunks = (size_t)level->lw * (size_t)rem >= YIELD_PAR_GATHER_PIXELS && max_t > 1 ? max_t * 2 : 1;
            if (chunks > rem / 16) chunks = rem / 16;
            if (chunks < 1) chunks = 1;
            next_gather_job gj = {sampling->gray, job->coarse_dst, sampling->pitch, level->lw, level->lh,
                                  job->yield_y, hint, det->ssse3, det->avx2, chunks};
            pool_run_max(chunks > 1 ? det->pool : NULL, next_gather_rows, &gj, chunks, max_t);
        }
        sampling->gray = job->coarse_dst, sampling->pitch = (size_t)level->lw;
        return sample_threshold_tail(det, job->config, job->outputs, sampling, level, 0, NULL, NULL, 0, 0, 0, 1);
    }
    if (stage == NEXT_THRESH) {
        if (job->yield_fused) {
            det->gather_src = sampling->gray;
            det->gather_pitch = sampling->pitch;
            det->gather_sw = job->yield_gather_sw;
            det->gather_next = job->coarse_dst;
            job->yield_fused = 0;
        }
        return sample_threshold_tail(det, job->config, job->outputs, sampling, level, 0, NULL, NULL,
                                     job->yield_ty, job->yield_n, 1, 1);
    }
    return 0;
}

#define NAPA_SWAP(T, a, b) do { T t_ = a; a = b; b = t_; } while (0)

static void run_set_swap(napa_detector *det) {
    NAPA_SWAP(napa_run *, det->runs, det->spare.runs);
    NAPA_SWAP(int32_t *, det->parent, det->spare.parent);
    NAPA_SWAP(int32_t *, det->slot, det->spare.slot);
    NAPA_SWAP(blob_box *, det->boxes, det->spare.boxes);
    NAPA_SWAP(size_t, det->run_capacity, det->spare.run_capacity);
    NAPA_SWAP(uint64_t *, det->level_bits, det->spare.level_bits);
    NAPA_SWAP(size_t, det->level_bits_capacity, det->spare.level_bits_capacity);
    NAPA_SWAP(label_scratch, det->scratch, det->spare.scratch);
    det->runs_swapped = !det->runs_swapped;
}

static void cand_set_swap(napa_detector *det) {
    NAPA_SWAP(component *, det->cands, det->spare.cands);
    NAPA_SWAP(size_t, det->cand_capacity, det->spare.cand_capacity);
    NAPA_SWAP(cand_memo *, det->memo, det->spare.memo);
    NAPA_SWAP(int32_t *, det->memo_order, det->spare.memo_order);
    NAPA_SWAP(size_t, det->memo_capacity, det->spare.memo_capacity);
    NAPA_SWAP(int32_t *, det->cand_runs, det->spare.cand_runs);
    NAPA_SWAP(size_t, det->cand_runs_capacity, det->spare.cand_runs_capacity);
    det->cands_swapped = !det->cands_swapped;
}
#undef NAPA_SWAP

static int assemble_level_candidates(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                     candidate_level *level);

static int box_covered(const napa_detector *det, const pass_config *config, const pass_outputs *outputs, int s,
                       int minx, int maxx, int miny, int maxy) {
    const int found = kept_found(outputs);
    const double sx = config->sx, sy = config->sy;
    const int bw = maxx - minx + 1, bh = maxy - miny + 1;
    return covered_footprint(outputs->out, det->out_centers, found, 0.5 * (minx + maxx) * s * sx + config->offx,
                             0.5 * (miny + maxy) * s * sy + config->offy,
                             0.3 * s * (bw * sx > bh * sy ? bw * sx : bh * sy) + 2.0);
}

static memo_job memo_job_for(napa_detector *det, const pass_config *config, const candidate_level *level, int n,
                             const pass_outputs *known) {
    memo_job j = {0};
    if (known) {
        j.known_out = known->out, j.known_centers = det->out_centers;
        j.known_count = kept_found(known), j.coverage_start = level->covered_prefix;
    }
    j.det = det, j.view = &config->view, j.params = config->params, j.config = config, j.fits = config->fits;
    j.s = level->s, j.base = config->base, j.lo = config->lo, j.last = level->last;
    j.shadow = config->shadow, j.shaped = config->shaped;
    j.sx = config->sx, j.sy = config->sy, j.offx = config->offx, j.offy = config->offy, j.smax = config->smax;
    j.cells = det->fam.cells, j.n = n;
    if (level->contours_deferred) j.contour = contour_level_for(det);
    j.cands = det->cands, j.memo = det->memo, j.cand_runs = det->cand_runs;
    return j;
}

static int level_budget(const napa_detector *det, const pass_config *config, const candidate_level *level) {
    return det->fam.is_tag36h11 && !config->shadow && !config->split && !config->shaped && !level->redo &&
        !det->fine.pass && !det->has_camera_gamma ?
        det->work_budget : 0;
}

static void order_largest_first(napa_detector *det, int ncand) {
    int at[33] = {0};
    for (int ci = 0; ci < ncand; ci++) at[area_rank(&det->cands[ci]) + 1]++;
    for (int b = 0; b < 32; b++) at[b + 1] += at[b];
    if (ncand < 256) {
        for (int ci = 0; ci < ncand; ci++) det->memo_order[at[area_rank(&det->cands[ci])]++] = ci;
        return;
    }
    const int requested = 2 * det->threads;
    const int priority = ncand < requested ? ncand : requested;
    int raster = priority;
    for (int ci = 0; ci < ncand; ci++) {
        const int rank = at[area_rank(&det->cands[ci])]++;
        det->memo_order[rank < priority ? rank : raster++] = ci;
    }
}

static void sample_next_level(next_level_job *job, int worker) {
    job->status = sample_threshold_level_yield(job->det, job->config, job->outputs, job->sampling, job->level, job->pixels,
                                               job->early ? NULL : job);
    if (job->status == 0 && job->early) {
        napa_detector *det = job->det;
        const pass_config *config = job->config;
        candidate_level *level = job->level;
        job->status = assemble_level_candidates(det, config, job->outputs, level);
        job->assembled = job->status == 0;
        const int ncand = level->ncand;
        if (job->assembled && ncand > 0 && memo_reserve(det, ncand)) {
            order_largest_first(det, ncand);
            memo_job *c = &job->coarse;
            *c = memo_job_for(det, config, level, ncand, NULL);
            c->order = det->memo_order, c->fit_only = 1, c->ordinary_jobs = ncand;
            c->scored = level_budget(det, config, level) > 0;
            if (level->extremes_deferred) c->runs = det->runs;
            c->bits = det->level_bits, c->bit_stride = bit_row_words(level->lw);
            job->memo_ready = 1;
            if (!pool_extend(det->pool, job->pool_ctx, ncand))
                for (int k = 0; k < ncand; k++) memo_candidates(&job->coarse, k, worker);
        }
    }
    job->done = 1;
}

typedef struct {
    memo_job job;
    const int32_t *list;
} kept_decode_job;

static void decode_kept(void *ctx, int index, int worker) {
    const kept_decode_job *k = (const kept_decode_job *)ctx;
    const memo_job *j = &k->job;
    napa_detector *det = j->det;
    const int ci = k->list[index];
    cand_memo *m = &j->memo[ci];
    const component *comp = &j->cands[ci];
    const int bw = comp->maxx - comp->minx + 1, bh = comp->maxy - comp->miny + 1;
    vec2 rough[4];
    rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
    decode_ahead(j, thread_detector(det, worker), m, comp, bw, bh, m->area, m->perimeter, rough);
}

static void keep_uncovered(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                           candidate_level *level, int memo) {
    int n = 0;
    for (int ci = 0; ci < level->ncand; ci++) {
        const component *c = &det->cands[ci];
        if (box_covered(det, config, outputs, level->s, c->minx, c->maxx, c->miny, c->maxy)) continue;
        if (n != ci) {
            det->cands[n] = det->cands[ci];
            if (memo) det->memo[n] = det->memo[ci];
        }
        n++;
    }
    level->ncand = n;
    level->covered_prefix = kept_found(outputs);
    level->extremes_deferred = 0;
    int nk = 0;
    if (memo && can_decode_ahead(det)) {
        const int limit = level_budget(det, config, level);
        const int entrants = limit > 0 ? rank_entrants(det->memo, n, det->memo_order) : 0;
        if (limit > 0 && budget_can_stop(entrants, limit)) {
            budget_walk walk = walk_for(det, n, limit);
            walk.n = walk.slots = entrants, walk.ready = 1;
            memo_job job = memo_job_for(det, config, level, n, NULL);
            job.walk = &walk;
            prepare_workers(det);
            pool_run(det->pool, memo_candidates, &job, entrants);
            walk_cut(&job, &walk);
            return;
        }
        for (int ci = 0; ci < n; ci++) {
            cand_memo *m = &det->memo[ci];
            if (m->fit > 0) {
                m->failed = (signed char)failed_before(det, m->fine, level->s);
                if (!m->failed) nk++;
            }
        }
    }
    if (nk >= 2) {
        int32_t *list = det->memo_order;
        nk = 0;
        for (int ci = 0; ci < n; ci++) if (det->memo[ci].fit > 0 && !det->memo[ci].failed) list[nk++] = ci;
        kept_decode_job kj;
        kj.job = memo_job_for(det, config, level, n, NULL);
        kj.job.ahead = 1;
        kj.list = list;
        prepare_workers(det);
        pool_run(det->pool, decode_kept, &kj, nk);
    }
}

static int level_pre_pass_possible(const napa_detector *det, const candidate_level *level) {
    return det->pool != NULL && !level->redo;
}
static int level_pre_pass(const napa_detector *det, const candidate_level *level) {
    return level_pre_pass_possible(det, level) && level->ncand >= 2 * MEMO_CHUNK;
}

static int reserve_run_lists(napa_detector *det, int nruns) {
    if ((size_t)nruns > det->cand_runs_capacity) {
        int32_t *p = (int32_t *)grown(det->cand_runs, &det->cand_runs_capacity, (size_t)nruns, sizeof(int32_t));
        if (p == NULL) return 0;
        det->cand_runs = p;
    }
    return 1;
}

static int solid_word_box(const uint64_t *bits, int stride, int x, int y, int bw, int bh) {
    const int shift = x & 63;
    if (bw >= 64 || shift + bw > 64) return 0;
    const uint64_t mask = ((UINT64_C(1) << bw) - 1) << shift;
    const uint64_t *row = bits + (size_t)y * stride + x / 64;
    for (int dy = 0; dy < bh; dy++) {
        if ((row[(size_t)dy * stride] & mask) != mask) return 0;
    }
    return 1;
}

typedef char napa_box_pack_check[(sizeof(blob_box) == 12 && offsetof(blob_box, minx) == 4 && offsetof(blob_box, maxx) == 6 &&
                                  offsetof(blob_box, miny) == 8 && offsetof(blob_box, maxy) == 10) ? 1 : -1];

typedef struct { uint16_t minx, maxx, miny, maxy; } pair_box;
typedef char napa_pair_box_check[(sizeof(pair_box) == 8 && sizeof(pair_box) <= sizeof(blob_box)) ? 1 : -1];

#if defined(NAPA_NEON64)
enum { BOX_LANES = 8 };
static NAPA_FORCE_INLINE int skip_unsized_boxes(const pair_box *boxes, int i, int n, int min_m1, int check_max,
                                                uint16_t max_m1, unsigned *mask_out) {
    const uint16x8_t v_min_m1 = vdupq_n_u16((uint16_t)min_m1);
    const uint16x8_t v_max_m1 = vdupq_n_u16(max_m1);
    const uint16x8_t v_one = vdupq_n_u16(1);
    for (; n - i >= BOX_LANES; i += BOX_LANES) {
        const uint16x8x4_t b = vld4q_u16(&boxes[i].minx);
        const uint16x8_t bw_m1 = vaddq_u16(vaddq_u16(b.val[1], b.val[0]), v_one);
        const uint16x8_t bh_m1 = vsubq_u16(b.val[3], b.val[2]);
        uint16x8_t ok = vcgeq_u16(vminq_u16(bw_m1, bh_m1), v_min_m1);
        if (check_max) ok = vandq_u16(ok, vcleq_u16(vmaxq_u16(bw_m1, bh_m1), v_max_m1));
#ifdef NAPA_NEON64_LE
        const uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(ok, 4)), 0);
        if (m != 0) {
            *mask_out = (unsigned)(((m & UINT64_C(0x0101010101010101)) * UINT64_C(0x0102040810204080)) >> 56);
            return i;
        }
#else
        if (vmaxvq_u16(ok) != 0) {
            *mask_out = 0xffu;
            return i;
        }
#endif
    }
    *mask_out = 0;
    return i;
}
#elif defined(NAPA_SSE2)
enum { BOX_LANES = 4 };
static NAPA_FORCE_INLINE int skip_unsized_boxes(const pair_box *boxes, int i, int n, int min_m1, int check_max,
                                                uint16_t max_m1, unsigned *mask_out) {
    const __m128i flip_y = _mm_setr_epi16(0, 0, -1, 0, 0, 0, -1, 0);
    const __m128i v_one = _mm_set1_epi16(1);
    const __m128i v_min_m2 = _mm_set1_epi16((short)(min_m1 - 1));
    const int check_max_s16 = check_max && max_m1 <= 32766;
    const __m128i v_max_m1 = _mm_set1_epi16((short)max_m1);
    const __m128i lane04 = _mm_setr_epi16(-1, 0, 0, 0, -1, 0, 0, 0);
    for (; n - i >= BOX_LANES; i += BOX_LANES) {
        __m128i a = _mm_xor_si128(_mm_loadu_si128((const __m128i *)&boxes[i]), flip_y);
        __m128i b = _mm_xor_si128(_mm_loadu_si128((const __m128i *)&boxes[i + 2]), flip_y);
        __m128i sa = _mm_add_epi16(_mm_add_epi16(a, _mm_srli_epi32(a, 16)), v_one);
        __m128i sb = _mm_add_epi16(_mm_add_epi16(b, _mm_srli_epi32(b, 16)), v_one);
        __m128i oa = _mm_cmpgt_epi16(sa, v_min_m2);
        __m128i ob = _mm_cmpgt_epi16(sb, v_min_m2);
        if (check_max_s16) {
            oa = _mm_andnot_si128(_mm_cmpgt_epi16(sa, v_max_m1), oa);
            ob = _mm_andnot_si128(_mm_cmpgt_epi16(sb, v_max_m1), ob);
        }
        oa = _mm_and_si128(oa, _mm_srli_epi64(oa, 32));
        ob = _mm_and_si128(ob, _mm_srli_epi64(ob, 32));
        if (_mm_movemask_epi8(_mm_and_si128(_mm_or_si128(oa, ob), lane04)) != 0) {
            const int ma = _mm_movemask_epi8(oa), mb = _mm_movemask_epi8(ob);
            *mask_out = (unsigned)((ma & 1) | ((ma >> 7) & 2) | ((mb & 1) << 2) | ((mb >> 5) & 8));
            return i;
        }
    }
    *mask_out = 0;
    return i;
}
#endif

static NAPA_FORCE_INLINE void box_add_run(blob_box *b, const napa_run *r, uint16_t maxy) {
#if defined(NAPA_NEON64_LE) && defined(NAPA_LINUX_AARCH64)
    static const uint16_t first[4] = {0xffff, 0, 0, 0}, xs[4] = {0xffff, 0xffff, 0, 0}, last[4] = {0, 0, 0, 0xffff};
    const uint16x4_t v = vbsl_u16(vld1_u16(xs), vld1_u16(&r->x0), vand_u16(vdup_n_u16(maxy), vld1_u16(last)));
    const uint16x4_t cur = vld1_u16(&b->minx);
    vst1_u16(&b->minx, vbsl_u16(vld1_u16(first), vmin_u16(cur, v), vmax_u16(cur, v)));
#else
    b->minx = r->x0 < b->minx ? r->x0 : b->minx;
    b->maxx = r->x1 > b->maxx ? r->x1 : b->maxx;
    b->maxy = maxy > b->maxy ? maxy : b->maxy;
#endif
}

static NAPA_FORCE_INLINE void pair_box_init(pair_box *pb, const napa_run *r) {
    const uint16_t y = r->y, rows = r->rows;
    const uint16_t miny = (uint16_t)(y + !(rows & 1)), maxy = (uint16_t)(y + (rows >> 1));
#ifdef NAPA_SSE2
    pb->minx = (uint16_t)(r->x0 ^ 0x7fff), pb->maxx = (uint16_t)(r->x1 ^ 0x8000);
    pb->miny = (uint16_t)(miny ^ 0x8000), pb->maxy = (uint16_t)(maxy ^ 0x8000);
#elif defined(NAPA_NEON64_LE)
    const uint64_t b64 = (uint64_t)(uint16_t)(r->x0 ^ 0xffff) | ((uint64_t)r->x1 << 16) |
                         ((uint64_t)miny << 32) | ((uint64_t)maxy << 48);
    memcpy(pb, &b64, 8);
#elif defined(NAPA_NEON)
    pb->minx = (uint16_t)(r->x0 ^ 0xffff), pb->maxx = r->x1, pb->miny = miny, pb->maxy = maxy;
#else
    pb->minx = r->x0, pb->maxx = r->x1, pb->miny = miny, pb->maxy = maxy;
#endif
}

static NAPA_FORCE_INLINE void pair_box_add(pair_box *pb, const napa_run *r) {
#ifdef NAPA_SSE2
    const __m128i bias = _mm_setr_epi16(0x7fff, -32768, -32768, -32768, 0, 0, 0, 0);
    const __m128i mask01 = _mm_setr_epi16(-1, -1, 0, 0, 0, 0, 0, 0);
    const __m128i mask3 = _mm_setr_epi16(0, 0, 0, -1, 0, 0, 0, 0);
    __m128i rv = _mm_loadl_epi64((const __m128i *)r);
    __m128i maxy_v = _mm_add_epi16(_mm_slli_si128(rv, 2), _mm_srli_epi16(rv, 1));
    __m128i v = _mm_xor_si128(_mm_or_si128(_mm_and_si128(rv, mask01), _mm_and_si128(maxy_v, mask3)), bias);
    __m128i cur = _mm_loadl_epi64((const __m128i *)pb);
    _mm_storel_epi64((__m128i *)pb, _mm_max_epi16(cur, v));
#elif defined(NAPA_NEON)
    static const uint16_t inv0_arr[4] = {0xffff, 0, 0, 0};
    static const uint16_t mask01_arr[4] = {0xffff, 0xffff, 0, 0};
    static const uint16_t mask3_arr[4] = {0, 0, 0, 0xffff};
    const uint16x4_t rv = vld1_u16(&r->x0);
    const uint16x4_t maxy_v = vadd_u16(vext_u16(rv, rv, 3), vshr_n_u16(rv, 1));
    const uint16x4_t v = veor_u16(vbsl_u16(vld1_u16(mask01_arr), rv, vand_u16(maxy_v, vld1_u16(mask3_arr))),
                                  vld1_u16(inv0_arr));
    vst1_u16(&pb->minx, vmax_u16(vld1_u16(&pb->minx), v));
#else
    const uint16_t maxy = (uint16_t)(r->y + (r->rows >> 1));
    pb->minx = r->x0 < pb->minx ? r->x0 : pb->minx;
    pb->maxx = r->x1 > pb->maxx ? r->x1 : pb->maxx;
    pb->maxy = maxy > pb->maxy ? maxy : pb->maxy;
#endif
}

static int assemble_level_candidates(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                     candidate_level *level) {
    level->contours_deferred = level->extremes_deferred = 0;
    const int base = config->base, lo = config->lo, hi = config->hi, split = config->split, shadow = config->shadow;
    const int W = det->fam.width;
    const int s = level->s;
    napa_run *R = det->runs;
    int32_t *P = det->parent;
    blob_box *B = det->boxes;
    int32_t nroots = 0;
    const int nruns = level->nruns;
    const int paired = !split && !shadow;
    const int listed = paired && nruns >= 256 && level_pre_pass_possible(det, level) &&
        reserve_run_lists(det, nruns);
    const int compact_paired = paired && !listed;
    pair_box *PB = (pair_box *)(void *)B;
    int32_t *next_run = det->cand_runs;
    /* Pack 8-byte pair_box and 4-byte run-list tail inside the 12-byte-per-run boxes buffer. */
    int32_t *tail = (int32_t *)((uint8_t *)(void *)B + (size_t)nruns * sizeof(pair_box));
    if (listed) {
        for (int i = 0; i < nruns; i++) {
            const int32_t pi = P[i];
            int32_t r;
            if (pi == i) {
                r = nroots++;
                tail[r] = i, det->slot[r] = i;
                pair_box_init(&PB[r], &R[i]);
            } else {
                r = P[pi];
                next_run[tail[r]] = i, tail[r] = i;
                pair_box_add(&PB[r], &R[i]);
            }
            P[i] = r;
        }
    } else if (compact_paired) {
#ifdef NAPA_SSE2
        /* XOR 0x7fff inverts minx and 0x8000 sign-biases maxx/miny/maxy so one pmaxsw updates minx/maxx/maxy. */
        const __m128i bias = _mm_setr_epi16(0x7fff, -32768, -32768, -32768, 0, 0, 0, 0);
        const __m128i mask01 = _mm_setr_epi16(-1, -1, 0, 0, 0, 0, 0, 0);
        const __m128i mask3 = _mm_setr_epi16(0, 0, 0, -1, 0, 0, 0, 0);
        for (int i = 0; i < nruns; i++) {
            const int32_t pi = P[i];
            int32_t r;
            if (pi == i) {
                const uint16_t y = R[i].y, rows = R[i].rows;
                const uint16_t miny = (uint16_t)(y + !(rows & 1)), maxy = (uint16_t)(y + (rows >> 1));
                r = nroots++;
                __m128i v = _mm_xor_si128(_mm_setr_epi16((short)R[i].x0, (short)R[i].x1, (short)miny, (short)maxy, 0, 0, 0, 0), bias);
                _mm_storel_epi64((__m128i *)&PB[r], v);
            } else {
                r = P[pi];
                __m128i rv = _mm_loadl_epi64((const __m128i *)&R[i]);
                __m128i maxy_v = _mm_add_epi16(_mm_slli_si128(rv, 2), _mm_srli_epi16(rv, 1));
                __m128i v = _mm_xor_si128(_mm_or_si128(_mm_and_si128(rv, mask01), _mm_and_si128(maxy_v, mask3)), bias);
                __m128i cur = _mm_loadl_epi64((const __m128i *)&PB[r]);
                _mm_storel_epi64((__m128i *)&PB[r], _mm_max_epi16(cur, v));
            }
            P[i] = r;
        }
#elif defined(NAPA_NEON)
        static const uint16_t inv0_arr[4] = {0xffff, 0, 0, 0};
        static const uint16_t mask01_arr[4] = {0xffff, 0xffff, 0, 0};
        static const uint16_t mask3_arr[4] = {0, 0, 0, 0xffff};
        const uint16x4_t inv0 = vld1_u16(inv0_arr);
        const uint16x4_t mask01 = vld1_u16(mask01_arr);
        const uint16x4_t mask3 = vld1_u16(mask3_arr);
        for (int i = 0; i < nruns; i++) {
            const int32_t pi = P[i];
            int32_t r;
            if (pi == i) {
                const uint16_t y = R[i].y, rows = R[i].rows;
                r = nroots++;
#ifdef NAPA_NEON64_LE
                const uint64_t b64 = (uint64_t)(uint16_t)(R[i].x0 ^ 0xffff) | ((uint64_t)R[i].x1 << 16) |
                                     ((uint64_t)(uint16_t)(y + !(rows & 1)) << 32) |
                                     ((uint64_t)(uint16_t)(y + (rows >> 1)) << 48);
                memcpy(&PB[r], &b64, 8);
#else
                PB[r].minx = (uint16_t)(R[i].x0 ^ 0xffff), PB[r].maxx = R[i].x1;
                PB[r].miny = (uint16_t)(y + !(rows & 1)), PB[r].maxy = (uint16_t)(y + (rows >> 1));
#endif
            } else {
                r = P[pi];
                const uint16x4_t rv = vld1_u16(&R[i].x0);
                const uint16x4_t maxy_v = vadd_u16(vext_u16(rv, rv, 3), vshr_n_u16(rv, 1));
                const uint16x4_t v = veor_u16(vbsl_u16(mask01, rv, vand_u16(maxy_v, mask3)), inv0);
                vst1_u16(&PB[r].minx, vmax_u16(vld1_u16(&PB[r].minx), v));
            }
            P[i] = r;
        }
#else
        for (int i = 0; i < nruns; i++) {
            const uint16_t y = R[i].y, rows = R[i].rows;
            const uint16_t maxy = (uint16_t)(y + (rows >> 1));
            const int32_t pi = P[i];
            int32_t r;
            if (pi == i) {
                r = nroots++;
                PB[r].minx = R[i].x0, PB[r].maxx = R[i].x1;
                PB[r].miny = (uint16_t)(y + !(rows & 1)), PB[r].maxy = maxy;
            } else {
                r = P[pi];
                PB[r].minx = R[i].x0 < PB[r].minx ? R[i].x0 : PB[r].minx;
                PB[r].maxx = R[i].x1 > PB[r].maxx ? R[i].x1 : PB[r].maxx;
                PB[r].maxy = maxy > PB[r].maxy ? maxy : PB[r].maxy;
            }
            P[i] = r;
        }
#endif
    } else for (int i = 0; i < nruns; i++) {
        int32_t r;
        if (P[i] == i) {
            r = nroots++;
            B[r].count = R[i].x1 - R[i].x0 + 1;
            B[r].minx = R[i].x0, B[r].maxx = R[i].x1;
            B[r].miny = B[r].maxy = R[i].y;
        } else {
            r = -P[P[i]] - 1;
            B[r].count += R[i].x1 - R[i].x0 + 1;
            B[r].minx = R[i].x0 < B[r].minx ? R[i].x0 : B[r].minx;
            B[r].maxx = R[i].x1 > B[r].maxx ? R[i].x1 : B[r].maxx;
            B[r].maxy = R[i].y;
        }
        P[i] = -r - 1;
    }
    const int min_size = base > 1 && s == base ? (5 * W + 4) / 8 : lo;
    const int max_size = level->last ? 1 << 30 : hi;
    level->npieces = 0; level->fine = 0;
    if (det->diag_n || det->neck_n) {
        level->npieces = split_pieces(det, det->split_from_necks ? lo : min_size, max_size,
                                      !level->last && base == 1 && s <= 2, &level->fine);
        if (level->npieces < 0) return -2;
    }
    level->ncand = 0;
    level->covered_prefix = !split && !det->fine.pass ? kept_found(outputs) : 0;
    const int check_solid = paired && nroots > level->lw && det->fam.fill_limit < 1.0;
    const int fine = fine_collects(det, config, s);
    if (fine && fine_begin(det, config->view.w, config->view.h) != 0) return -2;
    const int use_slot16 = compact_paired && nroots <= INT16_MAX;
    int16_t *slot16 = (int16_t *)(void *)det->slot;
    const int slender_ok = compact_search(config->params) && eight_cell(&det->fam) && s == 1 && !shadow;
    const int min_screen0 = (slender_ok && W - 2 < min_size) ? W - 2 : min_size;
    const int min_screen = (fine && NAPA_FINE_MIN_SAMPLES < min_screen0) ? NAPA_FINE_MIN_SAMPLES : min_screen0;
    const int min_m1 = min_screen > 1 ? min_screen - 1 : 0;
    const int check_max = !slender_ok && max_size <= 65535 && (!fine || max_size >= NAPA_FINE_MAX_PX / 2);
    const uint16_t max_m1 = check_max ? (uint16_t)(max_size - 1) : 65535;
    (void)min_m1; (void)check_max; (void)max_m1;
    for (int i = 0; i < nroots;) {
        int block_end = nroots;
        unsigned block_mask = 0;
#if defined(NAPA_NEON64) || defined(NAPA_SSE2)
        if (paired) {
            i = skip_unsized_boxes(PB, i, nroots, min_m1, check_max, max_m1, &block_mask);
            if (i >= nroots) break;
            if (block_mask) block_end = i + BOX_LANES;
        }
#endif
        const int block_base = i;
        const int masked = block_mask != 0;
        for (; masked ? block_mask != 0 : i < block_end; i += !masked) {
            if (masked) {
                i = block_base + napa_ctz64((uint64_t)block_mask);
                block_mask &= block_mask - 1;
            }
            int t_minx, t_maxx, t_miny, t_maxy;
            if (paired) {
#ifdef NAPA_SSE2
                t_minx = PB[i].minx ^ 0x7fff, t_maxx = PB[i].maxx ^ 0x8000;
                t_miny = PB[i].miny ^ 0x8000, t_maxy = PB[i].maxy ^ 0x8000;
#elif defined(NAPA_NEON)
                t_minx = PB[i].minx ^ 0xffff, t_maxx = PB[i].maxx;
                t_miny = PB[i].miny, t_maxy = PB[i].maxy;
#else
                t_minx = PB[i].minx, t_maxx = PB[i].maxx, t_miny = PB[i].miny, t_maxy = PB[i].maxy;
#endif
            } else {
                det->slot[i] = -1;
                if (B[i].count < 0) continue;
                t_minx = B[i].minx, t_maxx = B[i].maxx, t_miny = B[i].miny, t_maxy = B[i].maxy;
            }
            int bw = t_maxx - t_minx + 1, bh = t_maxy - t_miny + 1;
            int big = bw > bh ? bw : bh, small = bw < bh ? bw : bh;
            int slender = slender_ok && small >= W - 2 && big >= 2 * small;
            int outside_band = slender ? (big > max_size && small > hi) || big > 16 * small
                                       : !ordinary_box_in_band(small, big, min_size, max_size);
            if (outside_band) {
                if (fine && small >= NAPA_FINE_MIN_SAMPLES && small < min_size && 2 * big <= NAPA_FINE_MAX_PX && big <= 8 * small)
                    fine_note(det, config->view.w, config->view.h, t_minx, t_maxx, t_miny, t_maxy);
                continue;
            }
            if (check_solid && solid_word_box(det->level_bits, bit_row_words(level->lw),
                                              t_minx, t_miny, bw, bh)) continue;
            if ((shadow || !split) && !det->fine.pass &&
                box_covered(det, config, outputs, s, t_minx, t_maxx, t_miny, t_maxy)) continue;
            if ((size_t)level->ncand >= det->cand_capacity) {
                size_t cap = det->cand_capacity ? 2 * det->cand_capacity : 256;
                component *c = (component *)grown(det->cands, &det->cand_capacity, cap, sizeof(component));
                if (c == NULL) return -2;
                det->cands = c;
            }
            component *c = &det->cands[level->ncand];
            c->boxed_outline = level->boxed_outlines;
            c->count = 0;
            c->has_extrema = 0;
            c->work.rows.aspect = 0;
            if (compact_search(config->params) && eight_cell(&det->fam) && !shadow && big >= NAPA_SLENDER_ASPECT * small) {
                int interior = t_minx > 0 && t_miny > 0 && t_maxx < level->lw - 1 && t_maxy < level->lh - 1;
                if (det->fine.pass) {
                    int dx, dy;
                    fine_shift(&det->fine, t_minx, t_miny, &dx, &dy);
                    interior = t_minx + dx > 0 && t_miny + dy > 0 && t_maxx + dx < config->pw - 1 && t_maxy + dy < config->ph - 1;
                }
                if (!interior || big > 8 * small) {
                    int slope = interior ? big / small : NAPA_SLENDER_ASPECT;
                    c->work.rows.aspect = bh > bw ? slope : -slope;
                }
            }
            c->work.rows.y = c->work.rows.pair_y = -1;
            c->minx = t_minx, c->maxx = t_maxx, c->miny = t_miny, c->maxy = t_maxy;
            if (listed) {
                next_run[tail[i]] = tail[i];
                c->work.rows.x0 = det->slot[i];
                level->ncand++;
                continue;
            }
            if (compact_paired && level->ncand == 0) {
                if (use_slot16) memset(slot16, -1, (size_t)nroots * sizeof(int16_t));
                else memset(det->slot, -1, (size_t)nroots * sizeof(int32_t));
            }
            if (use_slot16) slot16[i] = (int16_t)level->ncand++;
            else det->slot[i] = level->ncand++;
        }
        if (masked) i = block_end;
    }
    if (!level->ncand && !level->npieces) return 0;
    if (det->diag_n || det->neck_n) {
        /* Order matters: snapshot piece_cand, chain coarse pieces into slot, propagate to necks, then chain fine pieces. */
        for (int k = 0; k < level->npieces; k++) {
            int32_t root = joined_root(B, det->piece_root[k]);
            const blob_box *box = &B[root];
            int candidate = det->slot[root];
            int bw = box->maxx - box->minx + 1, bh = box->maxy - box->miny + 1;
            if (candidate >= 0 && (!ordinary_box_in_band(bw < bh ? bw : bh, bw > bh ? bw : bh, min_size, max_size) ||
                box_is_sparse(box->count, bw, bh) || dense_whole_needs_deferral(base, s, level->last, bw, bh)))
                candidate = -1;
            det->piece_cand[k] = candidate;
        }
        for (size_t e = 0; e < det->diag_n; e++) {
            int32_t r = det->diag[e];
            if (B[r].count < 0) det->slot[r] = det->slot[joined_root(B, r)];
        }
        for (int k = level->fine; k < level->npieces; k++) {
            det->piece_next[k] = det->slot[det->piece_root[k]];
            if (s > 1 || det->piece_cand[k] < 0) det->slot[det->piece_root[k]] = level->ncand + k;
        }
        for (size_t e = 0; e < det->neck_n; e++)
            if (det->neck_root[e] != det->neck[e]) det->slot[det->neck[e]] = det->slot[det->neck_root[e]];
        for (int k = 0; k < level->fine; k++) {
            det->piece_next[k] = det->slot[det->piece_root[k]];
            if (s > 1 || det->piece_cand[k] < 0) det->slot[det->piece_root[k]] = level->ncand + k;
        }
    }
    level->extremes_deferred = listed && level->npieces == 0 && level_pre_pass(det, level) &&
        memo_reserve(det, level->ncand);
    if (paired && !level->extremes_deferred) {
        const uint64_t *bits = det->level_bits;
        const int stride = bit_row_words(level->lw);
        if (listed) {
            for (int ci = 0; ci < level->ncand; ci++)
                finish_candidate_extrema(&det->cands[ci], R, next_run, det->cands[ci].work.rows.x0, bits, stride);
        } else {
#ifdef NAPA_NEON64
            /* Pack 8-byte napa_run out[] and 4-byte cand_idx[] inside the 12-byte-per-run boxes buffer,
             * and compact run_idx[] in-place in dead P[] (nl <= j always). Avoids extra heap allocation. */
            napa_run *out = (napa_run *)(void *)B;
            int32_t *cand_idx = (int32_t *)((uint8_t *)(void *)B + (size_t)nruns * sizeof(napa_run));
            int32_t *run_idx = P;
            int nl = 0;
            if (use_slot16) {
                for (int j = 0; j < nruns; j++) {
                    const int32_t c = slot16[P[j]];
                    run_idx[nl] = j;
                    cand_idx[nl] = c;
                    nl += c >= 0;
                }
            } else {
                for (int j = 0; j < nruns; j++) {
                    const int32_t c = det->slot[P[j]];
                    run_idx[nl] = j;
                    cand_idx[nl] = c;
                    nl += c >= 0;
                }
            }
            if (level->ncand == 1) {
                for (int k = 0; k < nl; k++) out[k] = R[run_idx[k]];
                finish_candidate_extrema_slice(&det->cands[0], out, nl, bits, stride);
            } else {
                int32_t cnt_buf[512];
                int32_t *cnt = level->ncand <= 512 ? cnt_buf : det->slot;
                memset(cnt, 0, (size_t)level->ncand * sizeof(int32_t));
                for (int k = 0; k < nl; k++) cnt[cand_idx[k]]++;
                int total = 0;
                for (int ci = 0; ci < level->ncand; ci++) {
                    const int n = cnt[ci];
                    det->cands[ci].work.rows.x0 = total;
                    cnt[ci] = total;
                    total += n;
                    det->cands[ci].work.rows.x1 = total;
                }
                for (int k = 0; k < nl; k++) out[cnt[cand_idx[k]]++] = R[run_idx[k]];
                for (int ci = 0; ci < level->ncand; ci++) {
                    component *c = &det->cands[ci];
                    finish_candidate_extrema_slice(c, out + c->work.rows.x0, c->work.rows.x1 - c->work.rows.x0, bits, stride);
                }
            }
#else
            int32_t *list = (int32_t *)(void *)B;
            int nl = 0;
            if (use_slot16) {
                for (int j = 0; j < nruns; j++) {
                    const int32_t c = slot16[P[j]];
                    list[2 * nl] = j, list[2 * nl + 1] = c;
                    nl += c >= 0;
                }
            } else {
                for (int j = 0; j < nruns; j++) {
                    const int32_t c = det->slot[P[j]];
                    list[2 * nl] = j, list[2 * nl + 1] = c;
                    nl += c >= 0;
                }
            }
#ifdef NAPA_AVX2_DISPATCH
            if (det->avx2 && (det->popcnt & 2)) {
                comp_add_pair_runs_avx2(det->cands, level->ncand, R, list, nl, bits, stride);
            } else
#endif
            {
#ifdef NAPA_SSSE3_DISPATCH
                if (det->popcnt) {
#ifndef NAPA_MSVC
                    if (det->popcnt & 2) comp_add_pair_runs_bmi2(det->cands, R, list, nl, bits, stride);
                    else
#endif
                        comp_add_pair_runs_popcnt(det->cands, R, list, nl, bits, stride);
                } else
#endif
                for (int k = 0; k < nl; k++) comp_add_pair_run(&det->cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride);
                for (int ci = 0; ci < level->ncand; ci++) comp_flush_pair(&det->cands[ci], bits, stride);
            }
#endif
        }
    } else if (!paired && level->npieces == 0) {
        for (int i = 0; i < nruns; i++) {
            int32_t c = det->slot[-P[i] - 1];
            if (c >= 0) comp_add_run(&det->cands[c], &R[i]);
        }
    } else if (!paired) {
        for (int i = 0; i < nruns; i++) {
            int32_t c = det->slot[-P[i] - 1];
            for (; c >= level->ncand; c = det->piece_next[c - level->ncand]) comp_add_run(&det->pieces[c - level->ncand], &R[i]);
            if (c >= 0) comp_add_run(&det->cands[c], &R[i]);
        }
        for (int k = 0; k < level->npieces; k++)
            if (det->pieces[k].work.rows.y >= 0) comp_flush_row(&det->pieces[k]);
    }
    if (!paired) for (int ci = 0; ci < level->ncand; ci++) comp_flush_row(&det->cands[ci]);
    if (det->fine.pass) for (int ci = 0; ci < level->ncand; ci++) {
        component *c = &det->cands[ci];
        int dx, dy;
        if (level->extremes_deferred) fine_run_shift(&det->fine, &R[c->work.rows.x0], &dx, &dy);
        else fine_shift(&det->fine, c->minx, c->miny, &dx, &dy), fine_to_frame(c, dx, dy, 0, config->pw, config->ph);
        fine_to_frame(c, dx, dy, 1, config->pw, config->ph);
    }
    level->contours_deferred = det->contour_width && level->extremes_deferred && !config->view.lens;
    if (det->contour_width && !level->contours_deferred) {
        contour_job job = { det, &config->view, level->ncand, config->params->min_contrast,
                            bit_row_words(level->lw), level->extremes_deferred, contour_level_for(det) };
        /* Lens memo is shared and unsynchronized; force serial execution when a lens is active. */
        pool_run(config->view.lens || level->ncand < 32 ? NULL : det->pool, choose_contours, &job,
                 (level->ncand + 7) / 8);
    } else if (!level->extremes_deferred) for (int ci = 0; ci < level->ncand; ci++) {
        det->cands[ci].work.candidate.fate = CANDIDATE_UNTRIED;
        det->cands[ci].work.candidate.piece_count = 0;
    }
    for (int k = 0; k < level->npieces; k++) {
        det->pieces[k].work.candidate.fate = CANDIDATE_UNTRIED;
        if (det->piece_cand[k] >= 0) det->cands[det->piece_cand[k]].work.candidate.piece_count++;
    }
    if (level->redo && outputs->fate_off + (size_t)level->ncand + (size_t)(level->npieces - level->fine) <= outputs->fates_kept) {
        for (int ci = 0; ci < level->ncand; ci++) det->cands[ci].work.candidate.fate = det->fates[outputs->fate_off + ci];
        for (int k = level->fine; k < level->npieces; k++) det->pieces[k].work.candidate.fate = det->fates[outputs->fate_off + level->ncand + k - level->fine];
    }
    return 0;
}

static int regrow_and_fit(napa_detector *det, const image_view *view, const napa_params *params,
                          const vec2 rough[4], double extent, vec2 fitted[4], double *edge_width) {
    component grown;
    int ox = 0, oy = 0;
    int status = regrow_small(det, view, rough, extent, params->min_contrast, &grown, &ox, &oy);
    if (status <= 0) return status;
    if (grown.maxx - grown.minx + 1 < 8 || grown.maxy - grown.miny + 1 < 8) return 0;
    int pick[4][2];
    vec2 quad[4];
    rough_pick(&grown, 0, view->ssse3, pick);
    for (int k = 0; k < 4; k++) quad[k].x = pick[k][0] + ox, quad[k].y = pick[k][1] + oy;
    *edge_width = 0;
    return fit_initial_sides(view, quad, fitted, 2.5, 1.5, params->min_contrast, edge_width,
                             det->fam.cells, NULL, 0, 0);
}

static int ordinary_limit(const napa_detector *det, const napa_params *decode_params) {
    return decode_params->max_hamming > det->fam.soft_hamming ? decode_params->max_hamming : det->fam.soft_hamming;
}

static int decode_initial_candidate(napa_detector *det, const image_view *view, const decode_policy *policy,
                                    candidate_fit *fit, const vec2 rough[4], double regrow_extent) {
    const napa_params *params = policy->params, *decode_params = policy->decode_params;
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    vec2 finer[4], probe[4];
    fit->lv.weak_small_border = 0; fit->lv.black = 255; fit->lv.white = 0; fit->lv.has_model = 0; fit->lv.model_pending = 0;
    memcpy(probe, fit->fine, sizeof probe);
    const int ordinary = ordinary_limit(det, decode_params);
    const int internal = ordinary < det->fam.recommended_hamming &&
        (policy->bit_limit >= 0 || params->max_hamming >= det->fam.recommended_hamming);
    const int lookahead = !internal && !policy->piece && !policy->shadow && policy->bit_limit < 0 &&
        ordinary < det->fam.recommended_hamming && fabs(signed_area(probe)) >= 4.0 * W * W &&
        (!compact_search(params) || (!det->has_camera_gamma && !lens_bends(view, probe)));
    const sampled_allowance rough_allowance = internal ? SAMPLE_INTERNAL_ROUGH : SAMPLE_CALLER_LIMIT;
    candidate_fit reserve;
    int reserved = decode_sampled_quad(det, view, probe, decode_params, 2, &fit->early, NULL,
                                       &fit->lv, &fit->early_code, NULL, NULL, SAMPLE_NORMAL,
                                       lookahead ? SAMPLE_PROVISIONAL_REPAIR : rough_allowance, 0, NULL);
    if (fit->lv.final_raster) return reserved;
    if (reserved) {
        if (!lookahead || fit->early.hamming <= ordinary + 2) return 1;
        reserve = *fit;
    }
    if (regrow_extent > 0) {
        double grown_width;
        int regrown = regrow_and_fit(det, view, params, rough, regrow_extent, finer, &grown_width);
        if (regrown < 0) return -2;
        if (regrown) {
            memcpy(probe, finer, sizeof probe);
            if (decode_sampled_quad(det, view, probe, decode_params, 2, &fit->early, NULL, &fit->lv,
                                    &fit->early_code, NULL, NULL, SAMPLE_NORMAL, rough_allowance, 0, NULL)) {
                memcpy(fit->fine, finer, sizeof fit->fine);
                fit->edge_w = grown_width, fit->reach = 2.0, fit->frame_sides = 0;
                return 1;
            }
            if (fit->lv.final_raster) return 0;
        }
    }
    int rescue_sides = 0;
    double perim = 0;
    for (int k = 0; k < 4; k++) perim += vec_length(fit->fine[(k + 1) & 3].x - fit->fine[k].x, fit->fine[(k + 1) & 3].y - fit->fine[k].y);
    double r = 0.45 * perim / (4.0 * (W + 2));
    if (r >= 1.5) {
        double Hq[9];
        square_to_quad(fit->fine, Hq);
        double m0 = 1.0 / (W + 2), m1 = (W + 1.0) / (W + 2);
        vec2 inner[4] = {project(Hq, m0, m0), project(Hq, m1, m0), project(Hq, m1, m1), project(Hq, m0, m1)};
        double Hin[9], igrid[256], iborder[64], iring[4 * 16 + 4], iblk = 0, iwht = 0;
        square_to_quad(inner, Hin);
        const int dark = read_border(&det->fam, view, Hin, params->min_contrast / 2, igrid, iborder, &iblk, &iwht, iring);
        if (dark >= 0 && dark >= min_border(&det->fam, params->min_border_cells) - 6 && W > 2) {
            const int outer = det->fam.outer, grid = det->fam.grid;
            double rside[4] = {0, 0, 0, 0}, bside[4] = {0, 0, 0, 0};
            for (int k = 1; k <= W; k++) {
                rside[0] += iring[2 * k];
                rside[2] += iring[2 * k + 1];
                rside[3] += iring[2 * (W + 2) + 2 * (k - 1)];
                rside[1] += iring[2 * (W + 2) + 2 * (k - 1) + 1];
            }
            for (int k = 1; k < W - 1; k++) {
                bside[0] += igrid[outer * grid + k + outer];
                bside[1] += igrid[(k + outer) * grid + W - 1 + outer];
                bside[2] += igrid[(W - 1 + outer) * grid + k + outer];
                bside[3] += igrid[(k + outer) * grid + outer];
            }
            const double mid_bw = 0.5 * (iblk + iwht);
            int keep[4], kept = 0;
            for (int k = 0; k < 4; k++) {
                const double rm = rside[k] / W, bm = bside[k] / (W - 2);
                keep[k] = rm < mid_bw && bm > rm;
                kept += keep[k];
            }
            if (kept > 0 && kept < 4) {
                double u0 = keep[3] ? 0.0 : m0, u1 = keep[1] ? 1.0 : m1;
                double v0 = keep[0] ? 0.0 : m0, v1 = keep[2] ? 1.0 : m1;
                inner[0] = project(Hq, u0, v0);
                inner[1] = project(Hq, u1, v0);
                inner[2] = project(Hq, u1, v1);
                inner[3] = project(Hq, u0, v1);
            }
            const double r_out = kept > 0 && kept < 4 ? 1.5 * r : r;
            if (fit_sides(view, inner, finer, r_out, r, params->min_contrast, 8, &fit->edge_w, NULL, cells, &rescue_sides)) {
                memcpy(probe, finer, sizeof probe);
                if (decode_sampled_quad(det, view, probe, decode_params, 2, &fit->early, NULL, &fit->lv,
                                        &fit->early_code, NULL, NULL, SAMPLE_NORMAL, rough_allowance, 0, NULL)) {
                    memcpy(fit->fine, finer, sizeof fit->fine);
                    fit->reach = r_out;
                    fit->frame_sides = rescue_sides;
                    return 1;
                }
            }
        }
    }
    if (reserved) *fit = reserve;
    return reserved;
}

static int decode_and_refine(napa_detector *det, const image_view *view, const decode_policy *policy, candidate_fit *fit,
                             const vec2 rough[4], double regrow_extent, candidate_outcome *out) {
    out->view = *view;
    out->weighed = 0, out->kept_early = 0, out->touching = -1, out->placed.id = -1;
    out->decoded = decode_initial_candidate(det, view, policy, fit, rough, regrow_extent);
    if (out->decoded < 0) return -2;
    if (!out->decoded) return 0;
    if (fit->lv.final_raster) {
        out->refined = REFINE_ACCEPTED;
        out->confirmed_one_bit = small_tag_one_bit(det, policy->params, &fit->early);
        out->d = fit->early;
        return 0;
    }
    const int keep_early = compact_search(policy->params) && eight_cell(&det->fam) && !det->has_camera_gamma &&
        policy->bit_limit < 0 && !policy->shadow && fit->lv.compact_grid == COMPACT_GRID_SHARED &&
        fit->lv.all_border_dark && fit->early.hamming <= 1 &&
        fit->early.hamming <= policy->decode_params->max_hamming &&
        redecode_within_limits(det, policy, fit->early.hamming);
    candidate_fit early_fit;
    if (keep_early) early_fit = *fit;
    const size_t edge_before = det->edge_spec_n;
    out->refined = refine_decoded_candidate(det, view, policy, fit, &out->d, &out->view, &out->weighed, &out->placed);
    if (out->refined == REFINE_NO_MEMORY) return -2;
    if (out->refined == REFINE_ACCEPTED && det->has_camera_gamma && out->view.p == det->linear_frame) {
        out->touching = corners_touch(&out->view, &out->d, det->fam.cells);
        out->view = *view;
    }
    if (keep_early && (out->refined == REFINE_DECODE_FAILED || out->refined == REFINE_FIT_FAILED)) {
        *fit = early_fit;
        out->d = fit->early, out->placed.id = -1;
        out->view = *view;
        out->refined = REFINE_ACCEPTED;
        out->kept_early = 1;
    }
    const int ordinary = ordinary_limit(det, policy->decode_params);
    if (out->refined == REFINE_ACCEPTED && policy->bit_limit < 0 && !policy->piece && !policy->shadow &&
        fit->early.hamming > ordinary + 2 && !fit->lv.all_border_dark &&
        !compact_search(policy->params) && policy->decode_params->max_hamming < det->fam.recommended_hamming &&
        (out->d.hamming > policy->decode_params->max_hamming || out->d.id != fit->early.id))
        out->refined = REFINE_DECODE_FAILED, det->edge_spec_n = edge_before;
    out->confirmed_one_bit = out->refined == REFINE_ACCEPTED &&
        small_tag_one_bit(det, policy->params, &fit->early) && out->d.id == fit->early.id;
    return 0;
}

static int first_fit_stage(napa_detector *det, const image_view *view_in, const pass_config *config, const component *comp,
                           int pick[4][2], int s, int last, int piece, int undersized_whole, int extended_shape,
                           const cand_memo *mm, vec2 rough[4], candidate_fit *out, int *regrown_out) {
    const image_view view = *view_in;
    const napa_params *params = config->params;
    const int base = config->base, shaped = config->shaped, shadow = config->shadow;
    const double sx = config->sx, sy = config->sy, offx = config->offx, offy = config->offy, smax = config->smax;
    const double cells = det->fam.cells;
    const int bw = comp->maxx - comp->minx + 1, bh = comp->maxy - comp->miny + 1;
    const double big_px = s * (bw * sx > bh * sy ? bw * sx : bh * sy);
    recovery_fit fit = {0};
    fit.frame_sides = out->frame_sides;
    rough_corners(pick, s, sx, sy, offx, offy, rough);
    const int screen_mode = rough_screen_mode(s, last, shadow, piece, undersized_whole, params->min_border_cells);
    if (screen_mode != QUIET_ZONE_SKIP) {
        const int pass = mm && mm->screen >= 0 ? mm->screen
            : quiet_zone_passes(&view, rough, 0.5 * s * smax, cells, params->min_contrast,
                                screen_mode == QUIET_ZONE_STRICT, shadow);
        if (!pass) return 0;
    }
    fit.reach = first_fit_reach(s, smax);
    fit.edge_w = 0;
    int first_fit;
    if (mm && mm->fit >= 0) {
        first_fit = mm->fit;
        fit.frame_sides = mm->frame_sides;
        if (first_fit) {
            memcpy(fit.fine, mm->fine, sizeof fit.fine);
            fit.edge_w = mm->edge_w;
        }
    } else {
        first_fit = fit_initial_memo(config->fits, &view, rough, fit.fine, s, smax,
            params->min_contrast, &fit.edge_w, cells, &fit.frame_sides, compact_search(params) && eight_cell(&det->fam),
            first_fit_coarse(base, &det->fam, piece, shadow));
    }
    if (!first_fit && !piece && !shadow && !extended_shape && !(mm && mm->restored < 0)) {
        int supported_pick[4][2];
        memcpy(supported_pick, pick, sizeof supported_pick);
        double supported_area, supported_perimeter;
        if (restore_rough_corner(comp, supported_pick, s * sx, s * sy,
                                 first_fit_outer(s, smax), corner_reach(fit.reach)) &&
            !rough_quad_too_full(&det->fam, comp, supported_pick, &supported_area, &supported_perimeter) &&
            supported_area >= 0.3 * bw * bh) {
            vec2 supported[4];
            rough_corners(supported_pick, s, sx, sy, offx, offy, supported);
            if (quiet_zone_passes(&view, supported, 0.5 * s * smax, cells, params->min_contrast, 1, 0)) {
                fit.edge_w = 0, fit.frame_sides = 0;
                first_fit = fit_initial_memo(config->fits, &view, supported, fit.fine, s, smax,
                    params->min_contrast, &fit.edge_w, cells, &fit.frame_sides, compact_search(params) && eight_cell(&det->fam),
                    first_fit_coarse(base, &det->fam, 0, 0));
                if (first_fit) memcpy(rough, supported, sizeof supported);
            }
        }
    }
    int regrown = 0;
    if (!first_fit && !shadow && !piece && (base >= 2 || shaped) && s == base && big_px + s <= NAPA_REGROW_MAX_PX) {
        regrown = regrow_and_fit(det, &view, params, rough, big_px + s, fit.fine, &fit.edge_w);
        if (regrown < 0) return -2;
        if (regrown) first_fit = 1, fit.reach = 2.0, fit.frame_sides = 0;
    }
    load_fit_geometry(out, &fit), *regrown_out = regrown;
    return first_fit;
}

static void decode_shape_ahead(const memo_job *j, napa_detector *wd, const component *comp, int s, int last,
                               delayed_memo *dm) {
    const pass_config *config = j->config;
    const int base = config->base, shadow = config->shadow;
    const int bw = comp->maxx - comp->minx + 1, bh = comp->maxy - comp->miny + 1;
    const int undersized_whole = base > 1 && (bw < config->lo || bh < config->lo);
    dm->stage = -1, dm->ahead = 0;
    if (memo_covered(j, comp, s, 0)) return;
    int pick[4][2];
    rough_pick(comp, undersized_whole, j->det->ssse3, pick);
    double best_area, perim_q;
    if (rough_quad_too_full(&wd->fam, comp, pick, &best_area, &perim_q)) return;
    const int extended_shape = whole_is_extended(base, s, last, undersized_whole, comp, bw, bh, best_area);
    if (extended_shape && extended_shape_rejected(comp, pick, best_area, perim_q, compact_search(config->params) && eight_cell(&wd->fam))) return;
    napa_params strict_border;
    const napa_params *decode_params = candidate_decode_params(wd, config->params, extended_shape, undersized_whole,
                                                               &strict_border);
    candidate_fit fit;
    fit.frame_sides = 0;
    int regrown = 0;
    const int stage = first_fit_stage(wd, j->view, config, comp, pick, s, last, 0, undersized_whole, extended_shape, NULL,
                                      dm->rough, &fit, &regrown);
    if (stage < 0) return;
    dm->stage = (signed char)stage, dm->regrown = (signed char)regrown;
    save_fit_geometry(&dm->fit, &fit);
    if (!stage) return;
    const double big_px = s * (bw * config->sx > bh * config->sy ? bw * config->sx : bh * config->sy);
    const decode_policy policy = {config->params, decode_params, shadow, 0, undersized_whole ? 0 : -1};
    const double regrow_extent = regrow_extent_for(regrown, shadow, 0, base, config->shaped, s, big_px);
    dm->ahead = decode_lens_ahead(j->det, wd, j->fits, j->view, &policy, &fit, dm->rough, regrow_extent,
                                  &dm->outcome, &wd->lens_wholes, &dm->replay) == 0;
}

enum { PIECE_MIN = 48, PIECE_COVERED = -3, PIECE_BAD_OUTLINE = -2 };

typedef struct {
    memo_job prep;
    int npieces, ncand, fine, redo, piece_found, chunk;
} piece_memo_job;

static void memo_pieces(void *ctx, int index, int worker) {
    (void)worker;
    const piece_memo_job *job = (const piece_memo_job *)ctx;
    const memo_job *j = &job->prep;
    napa_detector *det = j->det;
    const int chunk = job->chunk;
    const int end = (index + 1) * chunk < job->npieces ? (index + 1) * chunk : job->npieces;
    for (int k = index * chunk; k < end; ++k) {
        cand_memo *m = &j->memo[k];
        const component *p = &det->pieces[k];
        const int parent = det->piece_cand[k];
        m->fit = m->screen = -1;
        m->ahead = 0;
        m->restored = 0;
        m->failed = -1;
        if (job->redo && (k >= job->fine && p->work.candidate.fate != CANDIDATE_WAITING_FOR_NECKS)) continue;
        if (parent >= 0 && (j->s == 1 ||
            (det->piece_next[k] < job->ncand && suppresses_pieces(det->cands[parent].work.candidate.fate)))) continue;
        if (memo_covered(j, p, j->s, j->coverage_start)) { m->fit = PIECE_COVERED; continue; }
        const int bw = p->maxx - p->minx + 1, bh = p->maxy - p->miny + 1;
        const double px = 0.5 * (p->minx + p->maxx) * j->s * j->sx + j->offx;
        const double py = 0.5 * (p->miny + p->maxy) * j->s * j->sy + j->offy;
        const double big = j->s * (bw * j->sx > bh * j->sy ? bw * j->sx : bh * j->sy);
        if (covered_footprint(det->piece_out, det->piece_centers, job->piece_found, px, py, coverage_radius(big))) {
            m->fit = PIECE_COVERED;
            continue;
        }
        rough_pick(p, 0, det->ssse3, m->pick);
        double area, perimeter;
        if (rough_quad_too_full(&det->fam, p, m->pick, &area, &perimeter) || area < 0.3 * bw * bh) {
            m->fit = PIECE_BAD_OUTLINE;
            continue;
        }
        vec2 rough[4];
        rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
        memo_first_fit(j, m, rough, 1, 0);
    }
}

static int reserve_dmemo(napa_detector *det, size_t n) {
    if (n > det->dmemo_capacity) {
        delayed_memo *p = (delayed_memo *)grown(det->dmemo, &det->dmemo_capacity, n, sizeof(delayed_memo));
        if (p != NULL) det->dmemo = p;
    }
    return n <= det->dmemo_capacity;
}

static int append_extra(napa_detection **list, size_t *capacity, vec2 **centers, size_t *center_capacity, int *count,
                        const napa_detection *d) {
    if ((size_t)*count == *capacity) {
        size_t cap = *capacity ? 2 * *capacity : 64;
        if (cap < *capacity) return 0;
        napa_detection *p = (napa_detection *)grown(*list, capacity, cap, sizeof(napa_detection));
        if (p == NULL) return 0;
        *list = p;
    }
    if (!save_center(centers, center_capacity, *count, d)) return 0;
    (*list)[(*count)++] = *d;
    return 1;
}

static int note_placed(napa_detector *det, const candidate_outcome *o, double noise_px) {
    if (o->placed.id < 0) return 1;
    if (det->placed_n == det->placed_capacity) {
        placed_read *p = (placed_read *)grown(det->placed, &det->placed_capacity,
                                              det->placed_capacity ? 2 * det->placed_capacity : 64, sizeof *p);
        if (p == NULL) return 0;
        det->placed = p;
    }
    det->placed[det->placed_n++] = (placed_read){o->d, o->placed, noise_px};
    return 1;
}

static const placed_read *find_placed(const napa_detector *det, const napa_detection *d) {
    for (size_t i = 0; i < det->placed_n; i++)
        if (det->placed[i].from.id == d->id && det->placed[i].from.hamming == d->hamming &&
            !memcmp(det->placed[i].from.corners, d->corners, sizeof d->corners))
            return &det->placed[i];
    return NULL;
}

static void substitute_placed(const napa_detector *det, napa_detection *out, int n) {
    for (int k = 0; k < n; k++) {
        const placed_read *p = find_placed(det, &out[k]);
        if (p != NULL) out[k] = p->to;
    }
}

static int process_level_candidates(napa_detector *det, const pass_config *config, pass_outputs *outputs,
                                    const candidate_level *level, next_level_job *next,
                                    int memo_ready) {
    const image_view view = config->view;
    const napa_params *params = config->params;
    const int base = config->base, lo = config->lo, shadow = config->shadow, shaped = config->shaped;
    const double sx = config->sx, sy = config->sy, offx = config->offx, offy = config->offy;
    const double cells = det->fam.cells;
    const int level_stride = level->s, terminal_level = level->last, redo = level->redo;
    const int ncand = level->ncand, npieces = level->npieces, fine = level->fine, covered_prefix = level->covered_prefix;
    const int ordinary_count = ncand + npieces;
    int memo_level = 0;
    det->dmemo_n = terminal_level ? det->dmemo_ready : 0;
    const size_t pending = terminal_level ? outputs->fine_whole_count : 0;
    const int allowance = memo_ready ? 0 : level_budget(det, config, level);
    const int bounded = allowance > 0 && budget_can_stop(ncand, allowance) && can_decode_ahead(det);
    if (memo_ready) {
        memo_level = 1;
    } else if (bounded || level->extremes_deferred || level_pre_pass(det, level) ||
        (det->pool != NULL && !redo && ((next != NULL && ncand >= 1) || pending > 0))) {
        if (memo_reserve(det, ncand)) {
            int ahead = can_decode_ahead(det);
            if (ahead && view.lens) reset_lens_replays(det, 0);
            if (ahead && det->pool != NULL && pending > 0 && pending <= (size_t)INT32_MAX / 2 && reserve_dmemo(det, pending))
                det->dmemo_n = (int)pending;
            int wholes_now = 0, wholes_all = 0;
            const int ready = det->dmemo_ready;
            if (ahead && next != NULL && outputs->fine_whole_count == (size_t)ready && ready <= INT32_MAX - ncand) {
                if ((size_t)ncand > det->whole_index_capacity) {
                    int32_t *p = (int32_t *)grown(det->whole_index, &det->whole_index_capacity, (size_t)ncand, sizeof(int32_t));
                    if (p != NULL) det->whole_index = p;
                }
                int count = 0;
                if ((size_t)ncand <= det->whole_index_capacity) {
                    for (int ci = 0; ci < ncand; ci++) {
                        const component *c = &det->cands[ci];
                        const int bw = c->maxx - c->minx + 1, bh = c->maxy - c->miny + 1;
                        det->whole_index[ci] = whole_set_aside(base, lo, level_stride, terminal_level, bw, bh) ? ready + count++ : -1;
                    }
                    const size_t total = (size_t)ready + (size_t)count;
                    if (total <= (size_t)INT32_MAX / 2) reserve_dmemo(det, total);
                    wholes_now = count > 0 && total <= det->dmemo_capacity;
                    wholes_all = count == 0 || wholes_now;
                }
                if (wholes_now) det->dmemo_ready = ready + count;
            }
            memo_job job = memo_job_for(det, config, level, ncand, outputs);
            if (ahead) prepare_workers(det);
            if (level->extremes_deferred) job.runs = det->runs;
            job.bits = det->level_bits, job.bit_stride = bit_row_words(level->lw);
            job.wholes_now = wholes_now, job.whole_base = det->dmemo_ready;
            budget_walk walk = {0};
            if (bounded) {
                walk = walk_for(det, ncand, allowance);
                walk.chunks = walk.prefit_left = (ncand + MEMO_CHUNK - 1) / MEMO_CHUNK, walk.slots = ncand;
                job.scored = 1, job.walk = &walk, job.ordinary_jobs = walk.chunks;
            } else {
                if (ahead) {
                    order_largest_first(det, ncand);
                    job.ahead = 1, job.order = det->memo_order;
                }
                job.ordinary_jobs = ahead ? ncand : (ncand + MEMO_CHUNK - 1) / MEMO_CHUNK;
            }
            job.next = next;
            const int jobs = (next != NULL) + job.ordinary_jobs + walk.slots +
                (terminal_level ? det->dmemo_n - job.whole_base : 0);
            const int early = next != NULL && ahead && wholes_all && next->level->last && view.lens == NULL;
            if (early) next->early = 1, next->pool_ctx = &job, job.coarse = &next->coarse, job.coarse_from = jobs;
            /* Fine workers no longer read det->parent; lend it as next's coarse raster and swap spare sets for concurrent assembly. */
            if (next != NULL && level->contours_deferred) next->pixels = (uint8_t *)det->parent;
            if (next != NULL) run_set_swap(det);
            if (early) cand_set_swap(det);
            pool_run(det->pool, memo_candidates, &job, jobs);
            if (early) cand_set_swap(det);
            if (bounded) walk_cut(&job, &walk);
            if (level->contours_deferred && wholes_now) {
                int kept = ready;
                for (int ci = 0; ci < ncand; ci++) {
                    int at = det->whole_index[ci];
                    if (at < 0) continue;
                    const component *c = &det->cands[ci];
                    if (!whole_set_aside(base, lo, level_stride, terminal_level, c->maxx - c->minx + 1, c->maxy - c->miny + 1)) continue;
                    if (kept != at) det->dmemo[kept] = det->dmemo[at];
                    kept++;
                }
                det->dmemo_ready = kept;
            }
            memo_level = 1;
        }
    }
    if (terminal_level && outputs->fine_whole_count > (size_t)(INT32_MAX - ordinary_count)) return -2;
    int candidate_count = ordinary_count + (terminal_level ? (int)outputs->fine_whole_count : 0);

    int pieces_prepared = 0, prior_piece_count = 0;
    for (int ci = 0; ci < candidate_count; ci++) {
        if (ci == ncand && npieces >= PIECE_MIN && det->pool && memo_reserve(det, npieces)) {
            piece_memo_job job = {0};
            job.prep = memo_job_for(det, config, level, npieces, outputs);
            job.npieces = npieces, job.ncand = ncand, job.fine = fine;
            job.redo = redo, job.piece_found = prior_piece_count = outputs->piece_found;
            job.chunk = npieces >= 256 ? 12 : 4;
            pool_run(det->pool, memo_pieces, &job, (npieces - 1) / job.chunk + 1);
            pieces_prepared = 1;
        }
        const int delayed = ci >= ordinary_count;
        const size_t pending_index = delayed ? (size_t)(ci - ordinary_count) : 0;
        const int piece = !delayed && ci >= ncand;
        const int s = delayed ? det->fine_wholes[pending_index].stride : level_stride;
        const int last = delayed ? det->fine_wholes[pending_index].terminal : terminal_level;
        const int coverage_start = delayed ? 0 : covered_prefix;
        int k = piece ? (ci - ncand < npieces - fine ? fine + ci - ncand : ci - ncand - (npieces - fine)) : 0;
        if (!delayed && redo && (!piece || (k >= fine && det->pieces[k].work.candidate.fate != CANDIDATE_WAITING_FOR_NECKS))) continue;
        if (delayed && redo) continue;
        vec2 rough[4];
        candidate_fit fit;
        fit.frame_sides = 0;
        component *self = delayed ? &det->fine_wholes[pending_index].shape
                          : piece ? &det->pieces[k] : &det->cands[ci];
        int *candidate_fate = &self->work.candidate.fate;
        const int undersized_whole = !piece && base > 1 &&
            (self->maxx - self->minx + 1 < lo || self->maxy - self->miny + 1 < lo);
        const int bit_limit = undersized_whole ? 0 : -1;
        if (!delayed && !piece && whole_set_aside(base, lo, s, last, self->maxx - self->minx + 1, self->maxy - self->miny + 1)) {
            if (!remember_fine_whole(det, outputs->fine_whole_count, self, s, last)) return -2;
            outputs->fine_whole_count++;
            if (terminal_level) {
                if (outputs->fine_whole_count > (size_t)(INT32_MAX - ordinary_count)) return -2;
                candidate_count = ordinary_count + (int)outputs->fine_whole_count;
            }
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        *candidate_fate = CANDIDATE_SKIPPED;
        if (piece) {
            int parent_idx = det->piece_next[k];
            const component *whole = parent_idx >= ncand ? &det->pieces[parent_idx - ncand]
                                     : det->piece_cand[k] >= 0 ? &det->cands[det->piece_cand[k]] : NULL;
            int fate = whole ? whole->work.candidate.fate : CANDIDATE_UNTRIED;
            if (det->piece_cand[k] >= 0 && s == 1) continue;
            const component *blob = det->piece_cand[k] >= 0 ? &det->cands[det->piece_cand[k]] : NULL;
            if (!outputs->necks && blob && fate == CANDIDATE_FIT_FAILED && blob->work.candidate.piece_count == 1 &&
                5 * (self->maxx - self->minx + 1) * (self->maxy - self->miny + 1) >=
                    4 * (blob->maxx - blob->minx + 1) * (blob->maxy - blob->miny + 1)) {
                *candidate_fate = CANDIDATE_WAITING_FOR_NECKS;
                continue;
            }
            if (suppresses_pieces(fate)) {
                *candidate_fate = whole->work.candidate.fate;
                continue;
            }
        }
        const int bw = self->maxx - self->minx + 1, bh = self->maxy - self->miny + 1;
        double ccx = 0.5 * (self->minx + self->maxx) * s * sx + offx, ccy = 0.5 * (self->miny + self->maxy) * s * sy + offy;
        const double big_px = s * (bw * sx > bh * sy ? bw * sx : bh * sy);
        int covered_count = kept_found(outputs);
        const cand_memo *pm = piece && pieces_prepared ? &det->memo[k] : NULL;
        const int piece_ready = pm && (pm->fit != -1 || pm->screen >= 0);
        const int pstart = piece_ready ? prior_piece_count : 0;
        const int covered = piece_ready ? pm->fit == PIECE_COVERED :
            covered_count > coverage_start &&
            covered_footprint(outputs->out + coverage_start, det->out_centers + coverage_start,
                              covered_count - coverage_start, ccx, ccy, coverage_radius(big_px));
        if (covered || (piece && outputs->piece_found > pstart &&
            covered_footprint(det->piece_out + pstart, det->piece_centers + pstart,
                              outputs->piece_found - pstart, ccx, ccy, coverage_radius(big_px)))) {
            *candidate_fate = CANDIDATE_SKIPPED;
            continue;
        }
        const cand_memo *mm = memo_level && !piece && !delayed ? &det->memo[ci] : NULL;
        if (piece_ready) mm = pm;
        const delayed_memo *dm = delayed && pending_index < (size_t)det->dmemo_n ? &det->dmemo[pending_index] : NULL;
        int pick[4][2];
        if (mm) memcpy(pick, mm->pick, sizeof pick);
        else rough_pick(self, undersized_whole, det->ssse3, pick);
        double best_area = 0, perim_q = 0;
        const int measured = !piece && mm && mm->outline;
        if (measured) best_area = mm->area, perim_q = mm->perimeter;
        if (piece_ready ? pm->fit == PIECE_BAD_OUTLINE : measured ? mm->outline < 0 :
            rough_quad_too_full(&det->fam, self, pick, &best_area, &perim_q)) {
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        int low_box_fill = !piece_ready && best_area < 0.3 * bw * bh;
        const int extended_shape = !piece && whole_is_extended(base, s, last, undersized_whole, self, bw, bh, best_area);
        if ((piece && low_box_fill) || (extended_shape && extended_shape_rejected(self, pick, best_area, perim_q, compact_search(params) && eight_cell(&det->fam)))) {
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        if (extended_shape) {
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            if (covered_footprint(det->shape_out, det->shape_centers, outputs->shape_found,
                                  ccx, ccy, coverage_radius(big_px))) continue;
        }
        napa_params strict_border;
        const napa_params *decode_params = candidate_decode_params(det, params, extended_shape, undersized_whole,
                                                                   &strict_border);
        if (mm && !piece && mm->budget == BUDGET_CUT) {
            det->budget_cut++;
            continue;
        }
        int regrown = 0, fitted;
        if (dm && dm->stage >= 0) {
            fitted = dm->stage, regrown = dm->regrown;
            load_fit_geometry(&fit, &dm->fit);
            memcpy(rough, dm->rough, sizeof rough);
        } else {
            fitted = first_fit_stage(det, &view, config, self, pick, s, last, piece, undersized_whole, extended_shape, mm,
                                     rough, &fit, &regrown);
            if (fitted < 0) return -2;
        }
        if (!fitted) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_FIT_FAILED;
            continue;
        }
        const int prev_fail = mm && !piece && !delayed && mm->failed >= 0 ? mm->failed
                                                                          : failed_before(det, fit.fine, s);
        if (prev_fail) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODE_FAILED;
            continue;
        }
        decode_policy policy = {params, decode_params, shadow, piece, bit_limit};
        const int retry = det->recovery_capture && !det->recovery_failed && undersized_whole && !shadow;
        recovery_fit initial;
        save_fit_geometry(&initial, &fit);
        candidate_outcome computed;
        const candidate_outcome *outcome = &computed;
        if (mm && mm->ahead < 0) return -2;
        if (mm && mm->ahead && (view.lens == NULL || take_lens_replay(det, mm->replay, 0))) {
            outcome = &mm->outcome;
        } else if (dm && dm->ahead && (view.lens == NULL || take_lens_replay(det, dm->replay, 1))) {
            outcome = &dm->outcome;
        } else if (decode_and_refine_memo(config->fits, det, &view, &policy, &fit, rough,
                                          regrow_extent_for(regrown, shadow, piece, base, shaped, s, big_px),
                                          &computed) < 0) {
            return -2;
        }
        if (retry && (!outcome->decoded || outcome->refined != REFINE_ACCEPTED))
            remember_recovery_fit(det, &initial);
        if (!outcome->decoded) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODE_FAILED;
            if (!piece && !extended_shape && decode_params == params) remember_failure(det, fit.fine, s);
            continue;
        }
        const refinement_result rejected = outcome->refined;
        if (rejected) {
            int fate = rejected == REFINE_FIT_FAILED ? CANDIDATE_REFINE_FIT_FAILED : CANDIDATE_REFINE_DECODE_FAILED;
            if (rejected != REFINE_CUT_FAILED) *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : fate;
            if (rejected != REFINE_CUT_FAILED && !shadow && !extended_shape && !view.invert &&
                !remember_blurred_fit(det, &initial, piece)) return -2;
            continue;
        }
        if (!note_placed(det, outcome, NAPA_NOISE_ORDINARY_PX)) return -2;
        napa_detection d = outcome->d;
        const int limit = bit_limit == 0 && outcome->confirmed_one_bit ? 1 : bit_limit;
        if ((shadow && d.hamming != 0) || (limit >= 0 && d.hamming > limit && !outcome->weighed)) continue;
        if (piece) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODED;
            if (d.hamming > det->fam.piece_hamming || already_found_footprint(det->piece_out, det->piece_centers, outputs->piece_found, &d)) continue;
            if (!outputs->necks && !outputs->touching)
                outputs->touching = outcome->touching >= 0 ? outcome->touching : corners_touch(&outcome->view, &d, cells);
            if (!append_extra(&det->piece_out, &det->piece_out_capacity, &det->piece_centers, &det->piece_center_capacity,
                              &outputs->piece_found, &d)) return -2;
            continue;
        }
        if (already_found_footprint(outputs->out, det->out_centers, kept_found(outputs), &d)) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DUPLICATE;
            continue;
        }
        if (extended_shape) {
            if (already_found_footprint(det->shape_out, det->shape_centers, outputs->shape_found, &d)) continue;
            if (!append_extra(&det->shape_out, &det->shape_out_capacity, &det->shape_centers, &det->shape_center_capacity,
                              &outputs->shape_found, &d)) return -2;
            continue;
        }
        *candidate_fate = CANDIDATE_DECODED;
        if ((config->split || config->watch) && !outputs->necks && !outputs->touching)
            outputs->touching = outcome->touching >= 0 ? outcome->touching : corners_touch(&outcome->view, &d, cells);
        if (outputs->found < outputs->max_out) {
            if (!save_center(&det->out_centers, &det->out_center_capacity, outputs->found, &d)) return -2;
            outputs->out[outputs->found] = d;
            if (outcome->kept_early && det->soft_capturing && !keep_soft_replaceable(det, &d)) return -2;
        }
        outputs->found++;
    }
    if (terminal_level) {
        det->dmemo_ready = 0;
        if (view.lens) reset_lens_replays(det, 1);
    }
    return 0;
}

static int save_level_fates(napa_detector *det, pass_outputs *outputs, const candidate_level *level) {
    size_t n = (size_t)level->ncand + (size_t)level->npieces;
    if (outputs->fate_off + n > det->fate_capacity) {
        size_t cap = det->fate_capacity ? 2 * det->fate_capacity : 4096;
        while (cap < outputs->fate_off + n) cap *= 2;
        uint8_t *f = (uint8_t *)grown(det->fates, &det->fate_capacity, cap, 1);
        if (f == NULL) return -2;
        det->fates = f;
    }
    for (int ci = 0; ci < level->ncand; ci++) det->fates[outputs->fate_off + ci] = (uint8_t)det->cands[ci].work.candidate.fate;
    for (int k = 0; k < level->npieces; k++) det->fates[outputs->fate_off + level->ncand + k] = (uint8_t)det->pieces[k].work.candidate.fate;
    outputs->fates_kept = outputs->fate_off + n;
    return 0;
}

static int append_deferred_outputs(napa_detector *det, pass_outputs *outputs) {
    const napa_detection *lists[2] = {det->shape_out, det->piece_out};
    const int counts[2] = {outputs->shape_found, outputs->piece_found};
    for (int l = 0; l < 2; l++) {
        for (int k = 0; k < counts[l] && outputs->found < outputs->max_out; k++) {
            const napa_detection *d = &lists[l][k];
            if (already_found_footprint(outputs->out, det->out_centers, outputs->found, d)) continue;
            if (!save_center(&det->out_centers, &det->out_center_capacity, outputs->found, d)) return -2;
            outputs->out[outputs->found++] = *d;
        }
    }
    return kept_found(outputs);
}

static int lens_guide_bounds(const uint8_t *img, int width, int height, int stride, int contrast,
                             int *left, int *top, int *right, int *bottom) {
    enum { step_x = 8, step_y = 16, block = 2 * NAPA_REGION };
    int x0 = width, y0 = height, x1 = 0, y1 = 0;
    for (int y = 0; y < height; y += step_y) {
        const uint8_t *row = img + (size_t)y * stride;
        for (int x = 0; x + step_x < width; x += step_x) {
            if (abs(row[x] - row[x + step_x]) < contrast) continue;
            if (x < x0) x0 = x;
            if (x + step_x > x1) x1 = x + step_x;
            if (y < y0) y0 = y;
            y1 = y;
        }
    }
    if (x0 == width) return 0;
    *left = x0 >= block ? (x0 / block - 1) * block : 0;
    *top = y0 >= block ? (y0 / block - 1) * block : 0;
    *right = (x1 / block + 2) * block;
    *bottom = (y1 / block + 2) * block;
    if (*right > width) *right = width;
    if (*bottom > height) *bottom = height;
    return 1;
}

static void level_at(candidate_level *level, int s, int pw, int ph, int W, int redone) {
    level->s = s;
    level->lw = (pw + s - 1) / s;
    level->lh = (ph + s - 1) / s;
    level->last = level->lw < NAPA_LAST * W / 8 || level->lh < NAPA_LAST * W / 8;
    level->redo = s <= redone;
}

static int detect_args_valid(const napa_detector *det, const uint8_t *img, int width, int height, int stride,
                             const napa_params *params, const napa_detection *out, int max_out) {
    return det != NULL && img != NULL && max_out >= 0 && (max_out == 0 || out != NULL) && width >= 1 && height >= 1 &&
        width <= NAPA_MAX_SIDE && height <= NAPA_MAX_SIDE && stride >= width && params_valid(params);
}

static int detect_pass(napa_detector *det, const uint8_t *img, int width, int height, int stride, const napa_params *params,
                napa_detection *out, int max_out, int found, int shadow) {
    det->touching_seen = 0;
    if (!shadow && !det->fine.pass) {
        det->blurred_count = 0, det->placed_n = 0;
        if (!det->split_from_necks) {
            det->edge_spec_n = 0;
            for (int w = 0; w < det->worker_count; w++) det->workers[w].edge_spec_n = 0;
        }
    }
    if (width < 16 || height < 16) return found;
    const int split = params->split_touching == 1 && det->fam.piece_hamming >= 0;
    const int watch = params->split_touching == 2 && !shadow && det->fam.piece_hamming >= 0;
    const int W = det->fam.width;
    const image_view view = {img, width, height, stride, det->fam.f->reversed, det->lens.model ? &det->lens : NULL,
                             det->ssse3, det->sse41, det->avx2, 0, 0, 0, 0};
    int base = params->min_tag_px * 3 / (4 * W);
    if (base < 1) base = 1;
    const int shaped = !shadow && det->tag_shape != 0;
    const double sx = shaped && det->tag_shape == NAPA_TAG_SHAPE_WIDE ? 2.0 : 1.0;
    const double sy = shaped && det->tag_shape == NAPA_TAG_SHAPE_TALL ? 2.0 : 1.0;
    const double smax = sx > sy ? sx : sy;
    double offx = 0.5 * (sx - 1.0), offy = 0.5 * (sy - 1.0);
    const uint8_t *pimg = img;
    int pw = width, ph = height, pstride = stride;
    if (shaped) {
        if (halve_frame(det, img, width, height, stride, sx > 1.0, &pw, &ph) != 0) return -2;
        pimg = det->shrunk, pstride = pw;
    }
    if (det->fast_lens_guide && base == 2 && !shaped && !shadow &&
        (size_t)pw * ph >= 2000000) {
        det->extrema_wanted = 0;
        int x0, y0, x1, y1;
        if (!lens_guide_bounds(img, pw, ph, stride, params->min_contrast, &x0, &y0, &x1, &y1)) return found;
        pimg += (size_t)y0 * stride + x0;
        pw = x1 - x0, ph = y1 - y0;
        offx = x0, offy = y0;
    }
    pass_outputs outputs = {0};
    outputs.out = out; outputs.max_out = max_out; outputs.found = found;
    outputs.necks = split && det->split_from_necks;
    outputs.touching = outputs.necks;
    det->failed_n = 0;
    det->failed_min_s = INT32_MAX;
    det->regrow_left = det->regrow_small_tags && !det->fine.pass ? NAPA_REGROW_BUDGET : 0;
    det->regrow_screens = det->regrow_left;
    const int lo = (7 * W + 4) / 8, hi = (det->fine.pass ? NAPA_FINE_BAND_PX : NAPA_HI) * W / 8;

    const pass_config config = {view, params, pimg, pw, ph, pstride, base, lo, hi,
                                split, watch, shadow, shaped, sx, sy, offx, offy, smax,
                                det->first_fits.mode != FIRST_FIT_OFF ? &det->first_fits : NULL};
    if (det->runs_swapped) run_set_swap(det);
    if (det->cands_swapped) cand_set_swap(det);
    det->dmemo_ready = 0;
    if (view.lens) reset_lens_replays(det, 1);
    const int overlap = det->pool != NULL && !split && !shadow && !det->fine.pass;
start:;
    outputs.fate_off = 0;
    level_sampling sampling = {NULL, 0, 0, base, params->min_contrast, 0, 0};
    candidate_level ahead;
    int sampled_ahead = 0, assembled_ahead = 0, memo_ahead = 0;
    for (int s = base;; s *= 2) {
        candidate_level level;
        if (sampled_ahead) {
            level = ahead, sampled_ahead = 0;
        } else {
            level_at(&level, s, pw, ph, W, outputs.redone);
            if (det->fine.pass) level.lw = det->fine.aw * TILE, level.lh = det->fine.ah * TILE, level.last = 0;
            if (sample_threshold_level(det, &config, &outputs, &sampling, &level, NULL) != 0) return -2;
        }
        int memo_ready = 0;
        if (assembled_ahead) {
            cand_set_swap(det);
            keep_uncovered(det, &config, &outputs, &level, memo_ahead);
            memo_ready = memo_ahead, assembled_ahead = memo_ahead = 0;
        } else if (assemble_level_candidates(det, &config, &outputs, &level) != 0) return -2;
        next_level_job next = {0};
        next.det = det, next.config = &config, next.outputs = &outputs, next.sampling = &sampling, next.level = &ahead;
        if (overlap && !level.last) level_at(&ahead, s * 2, pw, ph, W, outputs.redone);
        if (process_level_candidates(det, &config, &outputs, &level,
                                     overlap && !level.last ? &next : NULL, memo_ready) != 0) return -2;
        if (fine_collects(det, &config, s)) for (int ci = 0; ci < level.ncand; ci++) {
            const component *c = &det->cands[ci];
            const int fate = c->work.candidate.fate, bw = c->maxx - c->minx + 1, bh = c->maxy - c->miny + 1;
            if (((fate == CANDIDATE_ROUGH_REJECTED && (bw < lo || bh < lo)) || fate == CANDIDATE_FIT_FAILED ||
                 fate == CANDIDATE_DECODE_FAILED || fate == CANDIDATE_REFINE_FIT_FAILED ||
                 fate == CANDIDATE_REFINE_DECODE_FAILED) && 2 * (bw > bh ? bw : bh) <= NAPA_FINE_MAX_PX)
                fine_note(det, width, height, c->minx, c->maxx, c->miny, c->maxy);
        }
        if (next.done) {
            if (next.status != 0) return -2;
            sampled_ahead = 1, assembled_ahead = next.assembled, memo_ahead = next.memo_ready;
        }
        if (split && !outputs.necks && save_level_fates(det, &outputs, &level) != 0) return -2;
        outputs.fate_off += (size_t)level.ncand + (size_t)(level.npieces - level.fine);
        if (split && !outputs.necks && outputs.touching) {
            outputs.necks = 1;
            outputs.redone = s;
            goto start;
        }
        if (watch && outputs.touching && !det->recovery_capture && !det->soft_capturing && !view.lens) break;
        if (level.last || det->fine.pass) break;
        if (next.yield_stage != NEXT_NONE && finish_next_level(&next) != 0) return -2;
    }
    det->touching_seen = watch && outputs.touching;
    return append_deferred_outputs(det, &outputs);
}

static int lattice_recover(napa_detector *det, const image_view *view, const napa_params *params,
                           napa_detection *out, int n, int max_out, int soft, int generalized);

static int fine_search_pass(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                            const napa_params *params, napa_detection *out, int max_out, int found, int centred) {
    if (!det->fine.notes || found < 0 || found >= max_out) return found;
    det->fine.notes = 0;
    for (int k = centred; k < found; k++)
        if (!save_center(&det->out_centers, &det->out_center_capacity, k, &out[k])) return -2;
    if (fine_layout(det, out, found) != 0) return -2;
    if (!det->fine.slot_n) return found;
    napa_params fine = *params;
    fine.min_tag_px = NAPA_FINE_TAG_PX, fine.split_touching = 0;
    const int touching = det->touching_seen, wanted = det->extrema_wanted;
    det->fine.pass = 1, det->extrema_wanted = 0;
    found = detect_pass(det, img, width, height, stride, &fine, out, max_out, found, 0);
    /* Blur and bloom lift a thin border past the halfway threshold: look at the same windows again with a higher one. */
    if (found >= 0 && found < max_out) {
        det->fine.pass = 2;
        found = detect_pass(det, img, width, height, stride, &fine, out, max_out, found, 0);
    }
    det->fine.pass = 0, det->touching_seen = touching, det->extrema_wanted = wanted;
    return found;
}

static int gamma_fallback_pass(napa_detector *det, const image_view *view, const napa_params *params,
                               napa_detection *out, int n, int max_out);

static int finish_detect(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                         const napa_params *params, napa_detection *out, int max_out, int n) {
    n = fine_search_pass(det, img, width, height, stride, params, out, max_out, n, n);
    substitute_placed(det, out, n);
    return n;
}

int napa_detect(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                const napa_params *params, napa_detection *out, int max_out) {
    if (!detect_args_valid(det, img, width, height, stride, params, out, max_out)) return -1;
    det->fine.notes = 0;
    first_fit_memo *fits = &det->first_fits;
    fits->mode = fits->split_before && params->split_touching == 2 && det->fam.piece_hamming >= 0 ?
        FIRST_FIT_RECORD : FIRST_FIT_OFF;
    if (fits->mode && fits->entries == NULL)
        fits->entries = (first_fit_entry *)malloc(FIRST_FIT_MEMO_CAP * sizeof *fits->entries);
    if (fits->mode && fits->decodes == NULL)
        fits->decodes = (decode_entry *)malloc(DECODE_MEMO_CAP * sizeof *fits->decodes);
    if (fits->entries == NULL) fits->mode = FIRST_FIT_OFF;
    fits->frame = img, fits->pool = det->pool, fits->n = 0, fits->decode_n = 0;
    det->budget_cut = 0;
    int n = detect_pass(det, img, width, height, stride, params, out, max_out, 0, 0);
    fits->split_before = 0;
    const int auto_split = n >= 0 && params->split_touching == 2 && det->touching_seen;
    if (auto_split) {
        napa_params split = *params;
        split.split_touching = 1;
        det->split_from_necks = 1;
        if (fits->decodes != NULL && !(fits->mode == FIRST_FIT_RECORD && decode_index(fits))) fits->decode_n = 0;
        fits->mode = fits->mode == FIRST_FIT_RECORD && first_fit_index(fits) ? FIRST_FIT_REPLAY : FIRST_FIT_OFF;
        fits->split_before = 1;
        det->budget_cut = 0;
        n = detect_pass(det, img, width, height, stride, &split, out, max_out, 0, 0);
        det->split_from_necks = 0;
    }
    fits->mode = FIRST_FIT_OFF;
    const int generalized_lattice = params->split_touching != 0;
    if (n >= 3 && n < max_out && eight_cell(&det->fam) && !det->tag_shape &&
        !det->has_camera_gamma && (compact_search(params) || generalized_lattice)) {
        const image_view view = {img, width, height, stride, det->fam.f->reversed, det->lens.model ? &det->lens : NULL,
                                 det->ssse3, det->sse41, det->avx2, 0, 0, 0, 0};
        const int soft = det->soft_capturing;
        det->soft_capturing = 0;
        n = lattice_recover(det, &view, params, out, n, max_out, soft, generalized_lattice);
        det->soft_capturing = soft;
    }
    if (det->recovery_capture && n >= 0) det->recovery_support_count = n;
    if (det->blurred_count) {
        const image_view view = {img, width, height, stride, det->fam.f->reversed, det->lens.model ? &det->lens : NULL,
                                 det->ssse3, det->sse41, det->avx2, 0, 0, 0, 0};
        n = gamma_fallback_pass(det, &view, params, out, n, max_out);
    }
    return det->fine.defer ? n : finish_detect(det, img, width, height, stride, params, out, max_out, n);
}

int napa_detect_shadows_configured(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out, int shadow_min_tag_px) {
    if (!detect_args_valid(det, img, width, height, stride, params, out, max_out) ||
        (shadow_min_tag_px != 0 && (shadow_min_tag_px < params->min_tag_px ||
                                    shadow_min_tag_px < 8 || shadow_min_tag_px > NAPA_MAX_SIDE)))
        return -1;
    for (size_t i = 0; i < sizeof det->saved / sizeof det->saved[0]; i++) det->saved[i].valid = 0;
    det->extrema_ready = 0;
    det->extrema_wanted = det->fam.piece_hamming >= 0;
    const int defer = det->fine.defer;
    det->fine.defer = 1;
    int n = napa_detect(det, img, width, height, stride, params, out, max_out);
    det->extrema_ready = det->extrema_wanted && !det->tag_shape, det->extrema_wanted = 0;
    if (n >= 0 && n < max_out && width >= 16 && height >= 16 && det->fam.piece_hamming >= 0) {
        napa_params recovery = *params;
        if (shadow_min_tag_px) recovery.min_tag_px = shadow_min_tag_px;
        recovery.max_hamming = 0;
        recovery.split_touching = 0;
        n = detect_pass(det, img, width, height, stride, &recovery, out, max_out, n, 1);
    }
    det->fine.defer = defer;
    return defer ? n : finish_detect(det, img, width, height, stride, params, out, max_out, n);
}

int napa_detect_shadows(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out) {
    return napa_detect_shadows_configured(det, img, width, height, stride, params, out, max_out, 0);
}
