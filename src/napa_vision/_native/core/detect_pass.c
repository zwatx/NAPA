/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * one detection pass over the levels (detect_pass) and the napa_detect entry points. */

typedef struct pass_config {
    image_view view;
    const napa_params *params;
    const uint8_t *pimg;
    int pw, ph, pstride, base, lo, hi, split, watch, shadow, shaped;
    double sx, sy, offx, offy, smax;
    first_fit_memo *fits; /* NULL unless napa_detect records or replays initial fits */
} pass_config;

/* Counts and restart state persist while each level's scratch is reused. */
typedef struct {
    napa_detection *out;
    int max_out, found, piece_found, shape_found;
    size_t fine_whole_count, fate_off, fates_kept;
    int necks, redone, touching;
} pass_outputs;

/* The detections written to out so far: found keeps counting past max_out. */
static int kept_found(const pass_outputs *o) { return o->found < o->max_out ? o->found : o->max_out; }

/* A detection whose centre lies within this L1 distance (px) of a candidate's centre is tested for covering it:
 * 0.3 of the candidate's larger box side, plus 2 px. */
static double coverage_radius(double big_px) { return 0.3 * big_px + 2.0; }

/* Words in one row of a level's dark bits: one per 64 samples, plus one. */
static int bit_row_words(int lw) { return (lw + 63) / 64 + 1; }

typedef struct {
    const uint8_t *gray;
    int prev_lw, floor_stride, contrast;
    int boxed; /* some level so far was replaced by box averages, so every later one samples them */
} level_sampling;

typedef struct {
    int boxed_outlines;
    int s, lw, lh, last, redo;
    int nruns, ncand, npieces, fine, covered_prefix;
    int contours_deferred;
    int extremes_deferred; /* threads: the candidates' extremes are left to the pre-pass (memo_candidates) */
} candidate_level;

static int sample_threshold_level(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                  level_sampling *sampling, candidate_level *level, uint8_t *coarse) {
    const image_view view = config->view;
    const napa_params *params = config->params;
    const uint8_t *pimg = config->pimg;
    const int pw = config->pw, ph = config->ph, pstride = config->pstride;
    const int base = config->base, split = config->split, shadow = config->shadow;
    int lazy_rows = 0, streamed = 0;
    gather_job rake = {det, pimg, pw, pstride, level->lw, level->lh, level->s, view.invert};
    det->rake_deferred = 0;

    size_t pixels = (size_t)level->lw * level->lh;
    size_t tiles = (size_t)((level->lw + TILE - 1) / TILE) * ((level->lh + TILE - 1) / TILE);
    if (ensure_buffers(det, pixels, tiles, (size_t)level->lw, pixels / 2 + (size_t)level->lh + 1) != 0) return -2;

    /* Contiguous, non-inverted stride-one gray can be read directly. Coarser
     * samples always go into owned scratch; later levels keep the in-place rake. */
    if (level->s == base) {
        if (level->s == 1 && pstride == pw && !view.invert) sampling->gray = pimg;
        else {
            /* The noise floors read every 8th row. Sample only those first: a noisy frame re-rakes
             * every sample with block averages, and the rest would be thrown away. */
            lazy_rows = level->s > 1 && level->s <= 16;
            /* With threads, the floors' pool run rakes the every-8th rows and starts on the rest, which the
             * threshold's raker finishes (contrast_floors_raked, threshold_banded). */
            if (lazy_rows && pool_for(det, pixels) != NULL) lazy_rows = 2;
            else for (int y = 0; y < level->lh; y += lazy_rows ? 8 : 1)
                gather_image_row(det->level + (size_t)y * level->lw, pimg + (size_t)y * level->s * pstride,
                                 level->lw, level->s, pw, det->ssse3);
            if (view.invert && !lazy_rows) invert_bytes(det->level, pixels);
            sampling->gray = det->level;
        }
    } else {
        if (!coarse) coarse = det->level;
        /* Each level doubles the previous level's stride. */
        for (int y = 0; y < level->lh; y++) {
            const uint8_t *src = sampling->gray + (size_t)(2 * y) * sampling->prev_lw;
            if (sampling->gray == det->level) gather2(coarse + (size_t)y * level->lw, src, level->lw);
            /* Unlike owned scratch, an odd borrowed final row has no spare byte. */
            else gather_row(coarse + (size_t)y * level->lw, src, level->lw, 2, det->ssse3);
        }
        sampling->gray = coarse;
    }
    sampling->prev_lw = level->lw;
    if (level->s == base || (base == 1 && level->s == 2 && sampling->contrast > NAPA_NOISY_FLOOR)) {
        /* Do not blur stride-one proposals: a tiny border can be just one pixel wide. Its
         * higher floor suppresses raw noise; the next averaged level restores low contrast.
         * A terminal level has no recovery pass, so keep its original contrast floor. */
        sampling->floor_stride = level->s;
        double sigmas = level->s == 1 && !level->last ? 7.0 : NAPA_FLOOR_SIGMAS;
        int cap = level->s == 1 && !level->last ? 255 : NAPA_FLOOR_CAP;
        sampling->contrast = contrast_floors_raked(det, sampling->gray, level->lw, level->lh, params->min_contrast, sigmas, cap,
                                                   lazy_rows == 2 ? &rake : NULL);
        if (lazy_rows == 1 && !(sampling->contrast > NAPA_NOISY_FLOOR && level->s > 1 && level->s <= 16)) {
            streamed = base == 2 && !shadow && !split && !det->extrema_wanted && pixels >= 500000;
            if (!streamed) pool_run(NULL, gather_rest, &rake, (level->lh + GATHER_ROWS - 1) / GATHER_ROWS);
        }
        /* A noisy frame: rake again, averaging each sample's block, and re-measure the noise. */
        if (sampling->contrast > NAPA_NOISY_FLOOR && level->s > 1 && level->s <= 16) {
            det->rake_deferred = 0; /* the box rake replaces every row */
            sampling->boxed = 1;
#if defined(NAPA_LINUX_AARCH64) && defined(NAPA_NEON)
            if (level->s == 2 && base != 1) {
                box_rake2_job job = {det->level, pimg, level->lw, level->lh, pw, ph, pstride};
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
            /* Stride-two 3x3 means share one column: their difference measures sqrt(2/3)
             * times their noise sigma. Disjoint averaging blocks need no correction. */
            double box_sigmas = base == 1 && level->s == 2 ? NAPA_BOX_SIGMAS * sqrt(1.5) : NAPA_BOX_SIGMAS;
            sampling->contrast = contrast_floors(det, det->level, level->lw, level->lh, params->min_contrast, box_sigmas, NAPA_BOXED_FLOOR_CAP);
        }
        if (sampling->contrast < 0) return -2;
    }
    const int finest = params->min_contrast * NAPA_FINEST_CONTRAST_NUM / NAPA_FINEST_CONTRAST_DEN;
    det->level_contrast_min = !shadow && (level->s == base || (base > 1 && level->s == 2 * base)) && !level->last
        ? (uint8_t)(finest > 255 ? 255 : finest) : 0;
    det->rescue_floor = 0, det->rescue_delta = 4;
    if (sampling->boxed) {
        int rf = params->min_contrast > NAPA_FLOOR_CAP ? params->min_contrast : NAPA_FLOOR_CAP;
        det->rescue_floor = (uint8_t)(rf > 255 ? 255 : rf);
        /* Calibrated to 2x2 disjoint boxes (delta 4); base-1 3x3 means have ~0.54x pair SD at s=2 and ~0.67x at s>=4. */
        det->rescue_delta = (uint8_t)(base == 1 ? (level->s == 2 ? 2 : 3) : 4);
    }
    /* Cap thresholds by their half-tile neighbourhood on the stride-two finest level. */
    det->level_half = !shadow && base == 2 && level->s == base;
    det->contour_width = 0;
    if (det->level_half && !sampling->boxed && !view.invert && !config->shaped &&
        pw == view.w && ph == view.h && !config->offx && !config->offy && eight_cell(&det->fam)) {
        det->contour_bit_stride = split ? 0 : bit_row_words(level->lw);
        /* Split labelling stores inline runs and leaves the paired-row bitmap
         * idle. Its bytes hold the split contours' half-tile thresholds. */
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

    det->level_view = sampling->gray == det->level ? NULL : sampling->gray;
    /* Keyed by sampling step: the passes can start from different steps. On one frame, with one contrast setting, a
     * step holds the same samples in two passes that started from the same step (every boxing decision repeats), or
     * in two that never box-averaged (both took every s-th pixel). Otherwise one may hold averages the other doesn't. */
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
    image_view boxed_source = {pimg, pw, ph, pstride, 0, NULL};
    det->boxed_source = sampling->boxed && det->level_half && sampling->contrast > det->rescue_floor ? &boxed_source : NULL;
    /* The native samples serve only frames where every region's floor is above the rescue floor. */
    if (det->boxed_source && !det->floor_uniform) {
        for (int i = 0; i < det->floor_cols * det->floor_rows; i++)
            if (det->floors[i] <= det->rescue_floor) {
                det->boxed_source = NULL;
                break;
            }
    }
    level->boxed_outlines = det->boxed_source && det->quiet_budget > QUIET_BASE_BUDGET;
    level->nruns = streamed ? threshold_streamed(&rake) : threshold_level(det, level->lw, level->lh, level->s / sampling->floor_stride, split ? 1 + outputs->necks : 0, shadow);
    det->boxed_source = NULL;
    if (level->nruns >= 0 && det->level_extrema_out) saved->valid = 1;
    det->level_view = NULL; /* clear even on threshold allocation failure */
    det->level_extrema_out = NULL, det->level_extrema_in = NULL;
    return level->nruns < 0 ? -2 : 0;
}

#define NAPA_SWAP(T, a, b) do { T t_ = a; a = b; b = t_; } while (0)

/* Exchange the level buffers (runs, parents, slots, boxes, dark bits, labelling scratch) with the spare set. */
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

/* Exchange the candidate buffers (candidates, pre-pass results and order, run lists) with the spare set. */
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

/* threads: the next level of an ordinary pass, sampled and labelled alongside this level's pre-pass. It depends on
 * nothing this level's candidates decide: sampling reads the frame, the previous level's samples and settings fixed for
 * the pass. The pre-pass reads this level's runs and dark bits through its job, and the next level gets the spare set. */
typedef struct next_level_job {
    napa_detector *det;
    const pass_config *config;
    const pass_outputs *outputs;
    level_sampling *sampling;
    candidate_level *level;
    int status, done;
    uint8_t *pixels; /* coarse scratch borrowed from the preceding level, when contours need its gray pixels */
    /* early: the next level is the terminal one, and its candidates (the spare candidate set) are assembled here too,
     * before this level's detections are known; its pre-pass joins this level's pool (pool_ctx) as job coarse. */
    int early, assembled, memo_ready;
    const void *pool_ctx;
    memo_job coarse;
} next_level_job;

static int assemble_level_candidates(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                     candidate_level *level);

/* Whether a detection so far covers the centre of a candidate's box on a level of stride s (levels run fine to coarse,
 * so a coarser blob there is the same tag). Assembly and keep_uncovered must drop the same candidates. */
static int box_covered(const napa_detector *det, const pass_config *config, const pass_outputs *outputs, int s,
                       int minx, int maxx, int miny, int maxy) {
    const int found = kept_found(outputs);
    const double sx = config->sx, sy = config->sy;
    const int bw = maxx - minx + 1, bh = maxy - miny + 1;
    return covered_footprint(outputs->out, det->out_centers, found, 0.5 * (minx + maxx) * s * sx + config->offx,
                             0.5 * (miny + maxy) * s * sy + config->offy,
                             0.3 * s * (bw * sx > bh * sy ? bw * sx : bh * sy) + 2.0);
}

/* A pre-pass job over the level's first n candidates (det->cands), with the pass's geometry and settings. It only works
 * out rough quads, screens and first fits; callers turn on the rest. With known, it skips candidates the detections
 * stored so far cover. */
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

/* det->memo_order: the level's ncand candidates by box area, largest first (by power of two, in candidate order within
 * one), the order the pre-pass takes them in when decoding ahead. */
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
    job->status = sample_threshold_level(job->det, job->config, job->outputs, job->sampling, job->level, job->pixels);
    if (job->status == 0 && job->early) {
        /* The outputs are this level's starting ones until its loop: assembly drops what they cover now, and
         * keep_uncovered what this level's loop adds. */
        napa_detector *det = job->det;
        const pass_config *config = job->config;
        candidate_level *level = job->level;
        job->status = assemble_level_candidates(det, config, job->outputs, level);
        job->assembled = job->status == 0;
        const int ncand = level->ncand;
        if (job->assembled && ncand > 0 && memo_reserve(det, ncand)) {
            order_largest_first(det, ncand); /* as process_level_candidates orders them */
            memo_job *c = &job->coarse;
            *c = memo_job_for(det, config, level, ncand, NULL);
            c->order = det->memo_order, c->fit_only = 1, c->ordinary_jobs = ncand;
            if (level->extremes_deferred) c->runs = det->runs;
            c->bits = det->level_bits, c->bit_stride = bit_row_words(level->lw);
            job->memo_ready = 1;
            if (!pool_extend(det->pool, job->pool_ctx, ncand))
                for (int k = 0; k < ncand; k++) memo_candidates(&job->coarse, k, worker);
        }
    }
    job->done = 1;
}

/* The terminal level's kept candidates with a first fit (sample_next_level's fit_only pre-pass), decoded and refined
 * ahead on the pool, one per index, as memo_candidates would have. */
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

/* The terminal level assembled early (sample_next_level): drop the candidates the previous level's detections cover,
 * as assembly would have, keeping the rest and their pre-pass results in order. */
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
    level->extremes_deferred = 0; /* complete: the pre-pass added them */
    /* Two or more left to decode: decode them ahead on the pool, as the pre-pass would have. */
    int nk = 0;
    if (memo && can_decode_ahead(det))
        for (int ci = 0; ci < n; ci++) nk += det->memo[ci].fit > 0;
    if (nk >= 2) {
        int32_t *list = det->memo_order; /* free: the pre-pass is done */
        nk = 0;
        for (int ci = 0; ci < n; ci++) if (det->memo[ci].fit > 0) list[nk++] = ci;
        kept_decode_job kj;
        kj.job = memo_job_for(det, config, level, n, NULL);
        kj.job.ahead = 1;
        kj.list = list;
        prepare_workers(det);
        pool_run(det->pool, decode_kept, &kj, nk);
    }
}

/* Whether a level's ordinary candidates get the threaded pre-pass (memo_candidates). */
static int level_pre_pass_possible(const napa_detector *det, const candidate_level *level) {
    return det->pool != NULL && !level->redo;
}
static int level_pre_pass(const napa_detector *det, const candidate_level *level) {
    return level_pre_pass_possible(det, level) && level->ncand >= 2 * MEMO_CHUNK;
}

/* One forward link per run. Each retained tail links to itself. */
static int reserve_run_lists(napa_detector *det, int nruns) {
    if ((size_t)nruns > det->cand_runs_capacity) {
        int32_t *p = (int32_t *)grown(det->cand_runs, &det->cand_runs_capacity, (size_t)nruns, sizeof(int32_t));
        if (p == NULL) return 0;
        det->cand_runs = p;
    }
    return 1;
}

/* Orthogonally adjacent dark samples share a component. If the entire box is
 * dark, its rough rectangle has grown area bw * bh and the same dark count,
 * so the fill test must reject it whenever fill_limit < 1. Limit this probe to
 * small boxes on crowded unsplit levels, where building their extrema is costly. */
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

static int assemble_level_candidates(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                     candidate_level *level) {
    level->contours_deferred = level->extremes_deferred = 0;
    const int base = config->base, lo = config->lo, hi = config->hi, split = config->split, shadow = config->shadow;
    const int W = det->fam.width;
    const int s = level->s;
    /* Resolve runs into packed components, preserving root raster order. */
    napa_run *R = det->runs;
    int32_t *P = det->parent;
    blob_box *B = det->boxes;
    int32_t nroots = 0;
    const int paired = !split && !shadow; /* row-pair runs (label_row_pair) */
    /* With threads, the candidates' extremes may be left to the pre-pass: thread each component's runs into a
     * forward list in raster order. Store the first run by root and append at the tail in the box's count.
     * Candidate selection consumes each head before replacing its slot with the candidate index. A short level adds
     * the extrema as it scans, without building and following run lists. */
    const int listed = paired && level->nruns >= 256 && level_pre_pass_possible(det, level) &&
        reserve_run_lists(det, level->nruns);
    int32_t *next_run = det->cand_runs;
    if (listed) {
        for (int i = 0; i < level->nruns; i++) {
            const uint16_t miny = (uint16_t)(R[i].y + !(R[i].rows & 1)), maxy = (uint16_t)(R[i].y + (R[i].rows >> 1));
            int32_t r;
            if (P[i] == i) {
                r = nroots++;
                B[r].count = i, det->slot[r] = i;
                B[r].minx = R[i].x0, B[r].maxx = R[i].x1;
                B[r].miny = miny, B[r].maxy = maxy;
            } else {
                r = -P[P[i]] - 1;
                const int32_t tail = B[r].count;
                next_run[tail] = i, B[r].count = i;
                B[r].minx = R[i].x0 < B[r].minx ? R[i].x0 : B[r].minx;
                B[r].maxx = R[i].x1 > B[r].maxx ? R[i].x1 : B[r].maxx;
                B[r].maxy = maxy > B[r].maxy ? maxy : B[r].maxy;
            }
            P[i] = -r - 1;
        }
    } else if (paired) {
        /* Row-pair runs: the same, with each run's rows giving its first and last row. A blob's
         * first run holds its top row; later runs can end above earlier ones. Splitting alone
         * reads blob counts. */
#ifdef NAPA_SSE2
        /* Store minx negated-biased (x ^ 0x7fff) and maxx/miny/maxy sign-biased (x ^ 0x8000) so
         * signed pmaxsw updates minx, maxx and maxy in one instruction while leaving miny intact. */
        typedef char napa_box_layout_check[(offsetof(blob_box, maxx) == offsetof(blob_box, minx) + 2 &&
                                            offsetof(blob_box, miny) == offsetof(blob_box, minx) + 4 &&
                                            offsetof(blob_box, maxy) == offsetof(blob_box, minx) + 6) ? 1 : -1];
        (void)sizeof(napa_box_layout_check);
        const __m128i bias = _mm_setr_epi16(0x7fff, -32768, -32768, -32768, 0, 0, 0, 0);
        const __m128i mask01 = _mm_setr_epi16(-1, -1, 0, 0, 0, 0, 0, 0);
        const __m128i mask3 = _mm_setr_epi16(0, 0, 0, -1, 0, 0, 0, 0);
        for (int i = 0; i < level->nruns; i++) {
            const int32_t pi = P[i];
            int32_t r;
            if (pi == i) {
                const uint16_t y = R[i].y, rows = R[i].rows;
                const uint16_t miny = (uint16_t)(y + !(rows & 1)), maxy = (uint16_t)(y + (rows >> 1));
                r = nroots++;
                B[r].count = 0;
                __m128i v = _mm_xor_si128(_mm_setr_epi16((short)R[i].x0, (short)R[i].x1, (short)miny, (short)maxy, 0, 0, 0, 0), bias);
                _mm_storel_epi64((__m128i *)&B[r].minx, v);
            } else {
                r = -P[pi] - 1;
                __m128i rv = _mm_loadl_epi64((const __m128i *)&R[i]);
                __m128i maxy_v = _mm_add_epi16(_mm_slli_si128(rv, 2), _mm_srli_epi16(rv, 1));
                __m128i v = _mm_xor_si128(_mm_or_si128(_mm_and_si128(rv, mask01), _mm_and_si128(maxy_v, mask3)), bias);
                __m128i cur = _mm_loadl_epi64((const __m128i *)&B[r].minx);
                _mm_storel_epi64((__m128i *)&B[r].minx, _mm_max_epi16(cur, v));
            }
            P[i] = -r - 1;
        }
        for (int r = 0; r < nroots; r++) {
            __m128i v = _mm_xor_si128(_mm_loadl_epi64((const __m128i *)&B[r].minx), bias);
            _mm_storel_epi64((__m128i *)&B[r].minx, v);
        }
#else
        for (int i = 0; i < level->nruns; i++) {
            const uint16_t miny = (uint16_t)(R[i].y + !(R[i].rows & 1)), maxy = (uint16_t)(R[i].y + (R[i].rows >> 1));
            int32_t r;
            if (P[i] == i) {
                r = nroots++;
                B[r].count = 0;
                B[r].minx = R[i].x0, B[r].maxx = R[i].x1;
                B[r].miny = miny, B[r].maxy = maxy;
            } else {
                r = -P[P[i]] - 1;
                B[r].minx = R[i].x0 < B[r].minx ? R[i].x0 : B[r].minx;
                B[r].maxx = R[i].x1 > B[r].maxx ? R[i].x1 : B[r].maxx;
                B[r].maxy = maxy > B[r].maxy ? maxy : B[r].maxy;
            }
            P[i] = -r - 1;
        }
#endif
    } else for (int i = 0; i < level->nruns; i++) {
        int32_t r;
        if (P[i] == i) {
            r = nroots++;
            B[r].count = R[i].x1 - R[i].x0 + 1;
            B[r].minx = R[i].x0, B[r].maxx = R[i].x1;
            B[r].miny = B[r].maxy = R[i].y;
        } else {
            /* Union always points to an earlier run. That run already carries its dense
             * component index, encoded negatively to distinguish it from a run index. */
            r = -P[P[i]] - 1;
            B[r].count += R[i].x1 - R[i].x0 + 1;
            B[r].minx = R[i].x0 < B[r].minx ? R[i].x0 : B[r].minx;
            B[r].maxx = R[i].x1 > B[r].maxx ? R[i].x1 : B[r].maxx;
            B[r].maxy = R[i].y;
        }
        P[i] = -r - 1;
    }
    level->npieces = 0; level->fine = 0;
    if (det->diag_n || det->neck_n) {
        level->npieces = split_pieces(det, lo, level->last ? 1 << 30 : hi, !level->last && base == 1 && s <= 2, &level->fine);
        if (level->npieces < 0) return -2;
    }
    /* Keep tag-sized, tag-shaped blobs as candidates, in raster order of their first sample. A tag
     * tilted by t looks about 1 / cos(t) times longer than it is wide, more with perspective: an 8:1
     * box admits tilts to about 80 degrees. Clean tags stay readable past 75 degrees whenever their
     * narrow side is still min_tag_px or more, and decoding rejects thin blobs that aren't tags. Only the finest
     * grid tries smaller wholes (from 5/8 of a sample per cell, where the band starts at 7/8); coarser bands already
     * overlap the finer levels' candidates. */
    int min_size = base > 1 && s == base ? (5 * W + 4) / 8 : lo;
    /* Size bands overlap so a tilted tag falls in at least one. */
    int max_size = level->last ? 1 << 30 : hi;
    level->ncand = 0;
    /* Unsplit candidate boxes are checked against this stable prefix before extrema. */
    level->covered_prefix = !split ? kept_found(outputs) : 0;
    const int check_solid = paired && nroots > level->lw && det->fam.fill_limit < 1.0;
    for (int i = 0; i < nroots; i++) {
        int first_run = listed ? det->slot[i] : 0;
        det->slot[i] = -1;
        if (B[i].count < 0) continue; /* a piece joined into an earlier one */
        int t_minx = B[i].minx, t_maxx = B[i].maxx, t_miny = B[i].miny, t_maxy = B[i].maxy;
        int bw = t_maxx - t_minx + 1, bh = t_maxy - t_miny + 1;
        int big = bw > bh ? bw : bh, small = bw < bh ? bw : bh;
        /* At native resolution the short dimension can still carry one sample
         * per cell when the long side is well outside this scale band. */
        int slender = compact_search(config->params) && eight_cell(&det->fam) && s == 1 && !shadow &&
                      small >= W - 2 && big >= 2 * small;
        int outside_band = slender ? (big > max_size && small > hi) || big > 16 * small
                                   : !ordinary_box_in_band(small, big, min_size, max_size);
        if (outside_band) continue;
        if (check_solid && solid_word_box(det->level_bits, bit_row_words(level->lw),
                                          t_minx, t_miny, bw, bh)) continue;
        /* Without split-piece dependencies, a candidate covered by an earlier level
         * will still be covered when decoded outputs grow later in this level. */
        if ((shadow || !split) && box_covered(det, config, outputs, s, t_minx, t_maxx, t_miny, t_maxy)) continue;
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
            /* A truncated box cannot measure the tag's aspect. Keep the
             * directions for the least elongated qualifying outline at an edge. */
            int interior = t_minx > 0 && t_miny > 0 && t_maxx < level->lw - 1 && t_maxy < level->lh - 1;
            /* The ordinary angular directions already support the 8:1 box band.
             * Stretch them only beyond that band or when the frame clips a tip. */
            if (!interior || big > 8 * small) {
                int slope = interior ? big / small : NAPA_SLENDER_ASPECT;
                c->work.rows.aspect = bh > bw ? slope : -slope;
            }
        }
        c->work.rows.y = c->work.rows.pair_y = -1;
        c->minx = t_minx, c->maxx = t_maxx, c->miny = t_miny, c->maxy = t_maxy;
        if (listed) {
            next_run[B[i].count] = B[i].count;
            c->work.rows.x0 = first_run; /* no accumulated row yet: keep the list head here */
        }
        det->slot[i] = level->ncand++;
    }
    if (!level->ncand && !level->npieces) return 0;
    if (listed) for (int i = 0; i < nroots; i++) B[i].count = 0;
    /* Extreme points only for the candidates: one more pass over the runs. */
    if (det->diag_n || det->neck_n) {
        /* Runs carry their piece. A joined piece takes the slot of what joined it: its blob's
         * candidate, or the corner-stage piece holding it. A proposed piece takes ncand + its index,
         * and passes its runs on to that slot next. Blobs' candidates are read before any changes. */
        for (int k = 0; k < level->npieces; k++) {
            int32_t root = joined_root(B, det->piece_root[k]);
            const blob_box *box = &B[root];
            int candidate = det->slot[root];
            int bw = box->maxx - box->minx + 1, bh = box->maxy - box->miny + 1;
            /* A parent admitted only as an elongated whole can also be a chain of
             * touching tags. Keep accumulating its outline, but let each split
             * piece supply its own geometry just as it would outside the size band. */
            if (candidate >= 0 && (!ordinary_box_in_band(bw < bh ? bw : bh, bw > bh ? bw : bh, min_size, max_size) ||
                box_is_sparse(box->count, bw, bh) || dense_whole_needs_deferral(base, s, level->last, bw, bh)))
                candidate = -1;
            det->piece_cand[k] = candidate;
        }
        for (size_t e = 0; e < det->diag_n; e++) {
            int32_t r = det->diag[e];
            if (B[r].count < 0) det->slot[r] = det->slot[joined_root(B, r)];
        }
        /* At stride one, pieces of candidate blobs are never decoded (below): their runs skip them. */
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
    /* With threads, each candidate's pre-pass job adds its own runs instead (memo_candidates). */
    level->extremes_deferred = listed && level->npieces == 0 && level_pre_pass(det, level) &&
        memo_reserve(det, level->ncand);
    if (paired && !level->extremes_deferred) {
        const uint64_t *bits = det->level_bits;
        const int stride = bit_row_words(level->lw);
        /* The candidates' runs, gathered without a branch per run into the blob boxes' storage (unread from here
         * without splitting), then added in the same order. */
        int32_t *list = (int32_t *)(void *)B;
        int nl = 0;
        for (int i = 0; i < level->nruns; i++) {
            const int32_t c = det->slot[-P[i] - 1];
            list[2 * nl] = i, list[2 * nl + 1] = c;
            nl += c >= 0;
        }
#ifdef NAPA_SSSE3_DISPATCH
        if (det->popcnt) {
#if !defined(_MSC_VER)
            if (det->popcnt & 2) comp_add_pair_runs_bmi2(det->cands, R, list, nl, bits, stride);
            else
#endif
                comp_add_pair_runs_popcnt(det->cands, R, list, nl, bits, stride);
        } else
#endif
        for (int k = 0; k < nl; k++) comp_add_pair_run(&det->cands[list[2 * k + 1]], &R[list[2 * k]], bits, stride);
        for (int ci = 0; ci < level->ncand; ci++) comp_flush_pair(&det->cands[ci], bits, stride);
    } else if (!paired && level->npieces == 0) {
        for (int i = 0; i < level->nruns; i++) {
            int32_t c = det->slot[-P[i] - 1];
            if (c >= 0) comp_add_run(&det->cands[c], &R[i]);
        }
    } else if (!paired) {
        for (int i = 0; i < level->nruns; i++) {
            int32_t c = det->slot[-P[i] - 1];
            for (; c >= level->ncand; c = det->piece_next[c - level->ncand]) comp_add_run(&det->pieces[c - level->ncand], &R[i]);
            if (c >= 0) comp_add_run(&det->cands[c], &R[i]);
        }
        for (int k = 0; k < level->npieces; k++)
            if (det->pieces[k].work.rows.y >= 0) comp_flush_row(&det->pieces[k]); /* no row without runs */
    }
    if (!paired) for (int ci = 0; ci < level->ncand; ci++) comp_flush_row(&det->cands[ci]);
    level->contours_deferred = det->contour_width && level->extremes_deferred && !config->view.lens;
    if (det->contour_width && !level->contours_deferred) {
        contour_job job = { det, &config->view, level->ncand, config->params->min_contrast,
                            bit_row_words(level->lw), level->extremes_deferred, contour_level_for(det) };
        /* The lens memo is shared: with a lens, contours are chosen serially, in raster order. */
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
        /* The first pass's fates: the corner-stage pieces are the same pieces, in the same order. */
        for (int ci = 0; ci < level->ncand; ci++) det->cands[ci].work.candidate.fate = det->fates[outputs->fate_off + ci];
        for (int k = level->fine; k < level->npieces; k++) det->pieces[k].work.candidate.fate = det->fates[outputs->fate_off + level->ncand + k - level->fine];
    }
    return 0;
}

/* Regrowth uses full-resolution extrema and its own fixed fit window. */
static int regrow_and_fit(napa_detector *det, const image_view *view, const napa_params *params,
                          const vec2 rough[4], double extent, vec2 fitted[4], double *edge_width) {
    component grown;
    int ox = 0, oy = 0;
    int status = regrow_small(det, view, rough, extent, params->min_contrast, &grown, &ox, &oy);
    if (status <= 0) return status;
    if (grown.maxx - grown.minx + 1 < 8 || grown.maxy - grown.miny + 1 < 8) return 0;
    int pick[4][2];
    vec2 quad[4];
    rough_pick(&grown, 0, pick);
    for (int k = 0; k < 4; k++) quad[k].x = pick[k][0] + ox, quad[k].y = pick[k][1] + oy;
    *edge_width = 0;
    return fit_initial_sides(view, quad, fitted, 2.5, 1.5, params->min_contrast, edge_width,
                             det->fam.cells, NULL, 0, 0);
}

/* The bit errors a preliminary read may carry: the caller's limit, or the family's soft-decision limit if higher. */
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
    /* Preserve the ordinary geometry selection before considering a provisional rough fit. */
    int reserved = decode_sampled_quad(det, view, probe, decode_params, 2, &fit->early, NULL,
                                       &fit->lv, &fit->early_code, NULL, NULL, SAMPLE_NORMAL,
                                       lookahead ? SAMPLE_PROVISIONAL_REPAIR : rough_allowance, NULL);
    if (fit->lv.final_raster) return reserved;
    if (reserved) {
        if (!lookahead || fit->early.hamming <= ordinary + 2) return 1;
        reserve = *fit;
    }
    /* A small candidate may be a fragment of a tag sampled every other pixel (or row): regrow it at full
     * resolution, fit that, and read again. */
    if (regrow_extent > 0) {
        double grown_width;
        int regrown = regrow_and_fit(det, view, params, rough, regrow_extent, finer, &grown_width);
        if (regrown < 0) return -2;
        if (regrown) {
            memcpy(probe, finer, sizeof probe);
            if (decode_sampled_quad(det, view, probe, decode_params, 2, &fit->early, NULL, &fit->lv,
                                    &fit->early_code, NULL, NULL, SAMPLE_NORMAL, rough_allowance, NULL)) {
                memcpy(fit->fine, finer, sizeof fit->fine);
                fit->edge_w = grown_width, fit->reach = 2.0, fit->frame_sides = 0;
                return 1;
            }
            if (fit->lv.final_raster) return 0;
        }
    }
    /* The blob can include the white quiet zone when that margin is darker than the
     * background around it (a grey card on a bright wall): then this quad is the margin's
     * outline and the black square is its inner 8/10. Refit there and decode once more. */
    int rescue_sides = 0;
    double perim = 0;
    for (int k = 0; k < 4; k++) perim += vec_length(fit->fine[(k + 1) & 3].x - fit->fine[k].x, fit->fine[(k + 1) & 3].y - fit->fine[k].y);
    double r = 0.45 * perim / (4.0 * (W + 2)); /* 0.45 of a cell, if the quad spans W + 2 cells */
    if (r >= 1.5) {
        double Hq[9];
        square_to_quad(fit->fine, Hq);
        double m0 = 1.0 / (W + 2), m1 = (W + 1.0) / (W + 2);
        vec2 inner[4] = {project(Hq, m0, m0), project(Hq, m1, m0), project(Hq, m1, m1), project(Hq, m0, m1)};
        /* Most failed decodes aren't tags at all. Refit only if the unfitted inner square already
         * shows a dark border inside a lighter margin, with loose limits (half the contrast, six
         * more light border cells): this skips 86% of these refits and kept every rescue tested. */
        double Hin[9], igrid[256], iborder[64], iring[4 * 16 + 4], iblk = 0, iwht = 0;
        square_to_quad(inner, Hin);
        const int dark = read_border(&det->fam, view, Hin, params->min_contrast / 2, igrid, iborder, &iblk, &iwht, iring);
        if (dark >= 0 && dark >= min_border(&det->fam, params->min_border_cells) - 6 && W > 2) {
            /* Sides of fit->fine already on the black border put inner's outer ring onto that dark border
             * and inner's border into the brighter payload. Leave those sides unstepped using the samples
             * already read above, so one fit_sides pass lands on all four border edges. */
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
                                        &fit->early_code, NULL, NULL, SAMPLE_NORMAL, rough_allowance, NULL)) {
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

/* decode_initial_candidate, then refine_decoded_candidate if it decoded, updating *fit as they do. Returns -2 when out
 * of memory. */
static int decode_and_refine(napa_detector *det, const image_view *view, const decode_policy *policy, candidate_fit *fit,
                             const vec2 rough[4], double regrow_extent, candidate_outcome *out) {
    out->view = *view;
    out->decoded = decode_initial_candidate(det, view, policy, fit, rough, regrow_extent);
    if (out->decoded < 0) return -2;
    if (!out->decoded) return 0;
    /* These four borders and all payload transitions were located on the
     * native lattice. The word and corners already passed final validation. */
    if (fit->lv.final_raster) {
        out->refined = REFINE_ACCEPTED;
        out->confirmed_one_bit = small_tag_one_bit(det, policy->params, &fit->early);
        out->d = fit->early;
        return 0;
    }
    out->refined = refine_decoded_candidate(det, view, policy, fit, &out->d, &out->view);
    /* A preliminary read past the ordinary limit plus slack was admitted provisionally: only the same ID confirmed
     * within the requested limit escapes. An ordinary rough read may still resolve to another ID after refinement.
     * Compact search confirms such reads in refine_decoded_candidate (chosen.provisional) instead. */
    const int ordinary = ordinary_limit(det, policy->decode_params);
    if (out->refined == REFINE_ACCEPTED && policy->bit_limit < 0 && !policy->piece && !policy->shadow &&
        fit->early.hamming > ordinary + 2 && !fit->lv.all_border_dark &&
        !compact_search(policy->params) && policy->decode_params->max_hamming < det->fam.recommended_hamming &&
        (out->d.hamming > policy->decode_params->max_hamming || out->d.id != fit->early.id))
        out->refined = REFINE_DECODE_FAILED;
    out->confirmed_one_bit = out->refined == REFINE_ACCEPTED &&
        small_tag_one_bit(det, policy->params, &fit->early) && out->d.id == fit->early.id;
    return out->refined == REFINE_NO_MEMORY ? -2 : 0;
}

/* A whole candidate's or a piece's way from its rough corners (pick) to a first fit of its sides, as the candidate loop
 * takes it: the quiet-zone screen, the first fit, and for a whole that fails it, a restored corner or a regrown blob.
 * mm, when not NULL, holds the pre-pass's screen and first fit. Returns 1 with rough, *fit and *regrown set, 0 when the
 * candidate goes no further, -2 when out of memory. */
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
    /* Sparse paired border samples reject noise before the expensive edge profiles.
     * Permit one weak side and leave terminal proposals unscreened: their ring can have
     * local clutter that a later level would normally resolve. */
    const int screen_mode = rough_screen_mode(s, last, shadow, piece, undersized_whole, params->min_border_cells);
    if (screen_mode != QUIET_ZONE_SKIP) {
        /* A tag's quiet zone is brighter than its border all the way round; the interior
         * fragments and clutter that dominate proposals average near zero. */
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
    if (!first_fit && !piece && !shadow && !extended_shape) {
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
    /* The same for a small candidate whose first fit fails: a fragment's quad may not fit at all. */
    int regrown = 0;
    if (!first_fit && !shadow && !piece && (base >= 2 || shaped) && s == base && big_px + s <= NAPA_REGROW_MAX_PX) {
        regrown = regrow_and_fit(det, &view, params, rough, big_px + s, fit.fine, &fit.edge_w);
        if (regrown < 0) return -2;
        if (regrown) first_fit = 1, fit.reach = 2.0, fit.frame_sides = 0;
    }
    load_fit_geometry(out, &fit), *regrown_out = regrown;
    return first_fit;
}

/* The candidate loop's work on a deferred fine whole at the terminal level, up to its refinement, worked out ahead on
 * this thread's detector wd with the same steps the loop takes (see process_level_candidates). The loop's checks
 * against other candidates still decide, in order, whether it gets that far. */
static void decode_shape_ahead(const memo_job *j, napa_detector *wd, const component *comp, int s, int last,
                               delayed_memo *dm) {
    const pass_config *config = j->config;
    const int base = config->base, shadow = config->shadow;
    const int bw = comp->maxx - comp->minx + 1, bh = comp->maxy - comp->miny + 1;
    const int undersized_whole = base > 1 && (bw < config->lo || bh < config->lo);
    dm->stage = -1, dm->ahead = 0;
    if (memo_covered(j, comp, s, 0)) return;
    int pick[4][2];
    rough_pick(comp, undersized_whole, pick);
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
    dm->ahead = decode_lens_ahead(j->det, wd, j->view, &policy, &fit, dm->rough, regrow_extent,
                                  &dm->outcome, &wd->lens_wholes, &dm->replay) == 0;
}

/* PIECE_MIN: the fewest split pieces worth a threaded pre-pass. The other two are first-fit results memo_pieces
 * records for pieces it rejects. */
enum { PIECE_MIN = 48, PIECE_COVERED = -3, PIECE_BAD_OUTLINE = -2 };

typedef struct {
    memo_job prep;
    int npieces, ncand, fine, redo, piece_found, chunk;
} piece_memo_job;

/* Ordinary fates and the accepted prefixes are final at dispatch. Piece fates stay ordered. */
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
        rough_pick(p, 0, m->pick);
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

/* Whether det->dmemo holds n entries, growing it if needed. */
static int reserve_dmemo(napa_detector *det, size_t n) {
    if (n > det->dmemo_capacity) {
        delayed_memo *p = (delayed_memo *)grown(det->dmemo, &det->dmemo_capacity, n, sizeof(delayed_memo));
        if (p != NULL) det->dmemo = p;
    }
    return n <= det->dmemo_capacity;
}

/* Appends d to a list of extra detections (pieces or extended shapes) and its centre to theirs. */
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
    /* With threads, work out every candidate's rough quad, screen and first fit in parallel first, and where it can,
     * its decode and refinement too; the loop below takes them in order as it would have computed them. */
    int memo_level = 0;
    det->dmemo_n = terminal_level ? det->dmemo_ready : 0;
    /* A level with a next level to label alongside, or the terminal level with deferred wholes to work out ahead, runs
     * the pre-pass for any candidates at all. */
    const size_t pending = terminal_level ? outputs->fine_whole_count : 0;
    if (memo_ready) {
        memo_level = 1; /* the previous level's pool worked it out (sample_next_level) */
    } else if (level->extremes_deferred || level_pre_pass(det, level) ||
        (det->pool != NULL && !redo && ((next != NULL && ncand >= 1) || pending > 0))) {
        if (memo_reserve(det, ncand)) { /* always, when the extremes were deferred: assemble_level_candidates reserved it */
            int ahead = can_decode_ahead(det);
            if (ahead && view.lens) reset_lens_replays(det, 0);
            if (ahead && pending > 0 && pending <= (size_t)INT32_MAX / 2 && reserve_dmemo(det, pending))
                det->dmemo_n = (int)pending;
            /* A level of an ordinary pass with a next level works out the wholes it sets aside in its own pre-pass,
             * when every earlier level's were. */
            int wholes_now = 0, wholes_all = 0; /* wholes_all: none are left for the terminal level's pre-pass */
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
            if (ahead) {
                prepare_workers(det);
                /* Largest boxes first: the few candidates that go on to refine are among them, and a refinement
                 * started last would finish last. Which thread takes a candidate never changes its outcome. */
                order_largest_first(det, ncand);
                job.ahead = 1, job.order = det->memo_order;
            }
            if (level->extremes_deferred) job.runs = det->runs;
            job.bits = det->level_bits, job.bit_stride = bit_row_words(level->lw);
            job.next = next, job.wholes_now = wholes_now, job.whole_base = det->dmemo_ready;
            job.ordinary_jobs = ahead ? ncand : (ncand + MEMO_CHUNK - 1) / MEMO_CHUNK;
            const int jobs = (next != NULL) + job.ordinary_jobs + (terminal_level ? det->dmemo_n - job.whole_base : 0);
            /* The terminal level next, with nothing deferred to its pre-pass: assemble it and work out its pre-pass
             * in this pool too (sample_next_level), in the spare candidate set. */
            const int early = next != NULL && ahead && wholes_all && next->level->last && view.lens == NULL;
            if (early) next->early = 1, next->pool_ctx = &job, job.coarse = &next->coarse, job.coarse_from = jobs;
            /* After assembly, the fine workers read runs and dark bits but no
             * longer need their parent links. That array has a 32-bit entry per
             * possible run, ample for the quarter-size coarse raster. The next
             * gather consumes the raster before labelling reuses the parents. */
            if (next != NULL && level->contours_deferred) next->pixels = (uint8_t *)det->parent;
            if (next != NULL) run_set_swap(det); /* the job holds this level's buffers; the next level takes the others */
            if (early) cand_set_swap(det);
            pool_run(det->pool, memo_candidates, &job, jobs);
            if (early) cand_set_swap(det);
            if (level->contours_deferred && wholes_now) {
                /* Wider bounds can promote an undersized whole into the
                 * ordinary pass. Keep the deferred results in raster order. */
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
            /* Small queues need enough ranges for all workers. Large queues save dispatch work. */
            job.chunk = npieces >= 256 ? 12 : 4;
            pool_run(det->pool, memo_pieces, &job, (npieces - 1) / job.chunk + 1);
            pieces_prepared = 1;
        }
        const int delayed = ci >= ordinary_count;
        const size_t pending_index = delayed ? (size_t)(ci - ordinary_count) : 0;
        const int piece = !delayed && ci >= ncand;
        /* A saved outline keeps the sampling step and terminal flag it was found with. */
        const int s = delayed ? det->fine_wholes[pending_index].stride : level_stride;
        const int last = delayed ? det->fine_wholes[pending_index].terminal : terminal_level;
        const int coverage_start = delayed ? 0 : covered_prefix;
        /* Corner-stage pieces first: a tag kept whole there is found as without necks. */
        int k = piece ? (ci - ncand < npieces - fine ? fine + ci - ncand : ci - ncand - (npieces - fine)) : 0;
        /* Redone levels decode only the pieces deferred until neck splitting. */
        if (!delayed && redo && (!piece || (k >= fine && det->pieces[k].work.candidate.fate != CANDIDATE_WAITING_FOR_NECKS))) continue;
        /* A redone terminal level was processed in full before the restart, saved outlines included. */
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
        /* Wholes below the size band wait for the terminal level, where they are held to stricter decodes (an exact
         * payload, or one bit under small_tag_one_bit). */
        if (!delayed && !piece && whole_set_aside(base, lo, s, last, self->maxx - self->minx + 1, self->maxy - self->miny + 1)) {
            if (!remember_fine_whole(det, outputs->fine_whole_count, self, s, last)) return -2;
            outputs->fine_whole_count++;
            /* Terminal entries join the replay after all normal candidates, including
             * entries discovered in this same terminal candidate loop. */
            if (terminal_level) {
                if (outputs->fine_whole_count > (size_t)(INT32_MAX - ordinary_count)) return -2;
                candidate_count = ordinary_count + (int)outputs->fine_whole_count;
            }
            *candidate_fate = CANDIDATE_ROUGH_REJECTED; /* deferred wholes must not control split-piece eligibility */
            continue;
        }
        *candidate_fate = CANDIDATE_SKIPPED;
        if (piece) {
            /* A blob or larger piece that failed its rough quad or its refinement, or decoded, never
             * held another tag in its pieces; at stride one, nor did any candidate blob (only tiny
             * tags in large blobs are new there). */
            int parent_idx = det->piece_next[k];
            const component *whole = parent_idx >= ncand ? &det->pieces[parent_idx - ncand]
                                     : det->piece_cand[k] >= 0 ? &det->cands[det->piece_cand[k]] : NULL;
            int fate = whole ? whole->work.candidate.fate : CANDIDATE_UNTRIED;
            if (det->piece_cand[k] >= 0 && s == 1) continue;
            /* Until tags are seen touching, a piece that is nearly all of its blob, and its blob's only
             * piece, waits when the blob failed its first fit: it fails the same way. (A tag touching a
             * bar or a board is a small part of its blob.) Untried, it is decoded if the level is redone. */
            const component *blob = det->piece_cand[k] >= 0 ? &det->cands[det->piece_cand[k]] : NULL;
            if (!outputs->necks && blob && fate == CANDIDATE_FIT_FAILED && blob->work.candidate.piece_count == 1 &&
                5 * (self->maxx - self->minx + 1) * (self->maxy - self->miny + 1) >=
                    4 * (blob->maxx - blob->minx + 1) * (blob->maxy - blob->miny + 1)) {
                *candidate_fate = CANDIDATE_WAITING_FOR_NECKS;
                continue;
            }
            if (suppresses_pieces(fate)) {
                *candidate_fate = whole->work.candidate.fate; /* its own pieces share the fate */
                continue;
            }
        }
        const int bw = self->maxx - self->minx + 1, bh = self->maxy - self->miny + 1;
        /* Levels run fine to coarse; skip a blob whose centre a finer level already decoded. */
        double ccx = 0.5 * (self->minx + self->maxx) * s * sx + offx, ccy = 0.5 * (self->miny + self->maxy) * s * sy + offy;
        const double big_px = s * (bw * sx > bh * sy ? bw * sx : bh * sy);
        /* Detections found before this level were checked when its candidates were collected; test the newer ones. */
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
        else rough_pick(self, undersized_whole, pick);
        double best_area = 0, perim_q = 0;
        const int measured = !piece && mm && mm->outline;
        if (measured) best_area = mm->area, perim_q = mm->perimeter;
        /* Every tag36h11 code has at least 10 white payload cells, so at most 54/64 of a tag's
         * square is dark (0.85 measured, against the quad grown by the half sample its corner
         * samples sit inside). Solid strokes and filled shapes run well past that. */
        if (piece_ready ? pm->fit == PIECE_BAD_OUTLINE : measured ? mm->outline < 0 :
            rough_quad_too_full(&det->fam, self, pick, &best_area, &perim_q)) {
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        /* The axis-aligned box grows when a thin tag rotates. Sparse or slender whole
         * proposals use quad-relative fill and compactness; pieces use box-relative area. */
        int low_box_fill = !piece_ready && best_area < 0.3 * bw * bh;
        const int extended_shape = !piece && whole_is_extended(base, s, last, undersized_whole, self, bw, bh, best_area);
        if ((piece && low_box_fill) || (extended_shape && extended_shape_rejected(self, pick, best_area, perim_q, compact_search(params) && eight_cell(&det->fam)))) {
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        if (extended_shape) {
            /* Still rough-rejected as far as split pieces are concerned, whatever the extra fit finds. */
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            if (covered_footprint(det->shape_out, det->shape_centers, outputs->shape_found,
                                  ccx, ccy, coverage_radius(big_px))) continue;
        }
        napa_params strict_border;
        const napa_params *decode_params = candidate_decode_params(det, params, extended_shape, undersized_whole,
                                                                   &strict_border);
        int regrown = 0, fitted;
        if (dm && dm->stage >= 0) { /* decode_shape_ahead's */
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
        /* Levels overlap, so a blob that failed to decode at a finer level often comes back at this one.
         * Cached early failures use the caller's thresholds: a fitted quad within 0.3 px fails
         * again, including when the new proposal requires a stricter border. (The rough quads can match while the
         * fits differ: the window grows with s.) */
        if (failed_before(det, fit.fine, s)) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODE_FAILED;
            continue;
        }
        /* The first fit is already within a fraction of a cell: decode now, with two bits of
         * slack, and spend the refinement passes only on quads that are tags. A random quad
         * passes this only about 1.5% of the time. */
        decode_policy policy = {params, decode_params, shadow, piece, bit_limit};
        /* Capture in the ordered loop, including worker-prepared candidates,
         * after the ordinary coverage and failure-cache checks. */
        const int retry = det->recovery_capture && !det->recovery_failed && undersized_whole && !shadow;
        candidate_fit initial;
        if (retry) memcpy(&initial, &fit, sizeof initial);
        candidate_outcome computed;
        const candidate_outcome *outcome = &computed;
        if (mm && mm->ahead && (view.lens == NULL || take_lens_replay(det, mm->replay, 0))) {
            outcome = &mm->outcome; /* decode_ahead's, from the same first fit (mm->fit == 1) */
        } else if (dm && dm->ahead && (view.lens == NULL || take_lens_replay(det, dm->replay, 1))) {
            outcome = &dm->outcome; /* decode_shape_ahead's, from the same first fit */
        } else if (decode_and_refine(det, &view, &policy, &fit, rough,
                                     regrow_extent_for(regrown, shadow, piece, base, shaped, s, big_px), &computed) < 0) {
            return -2;
        }
        if (retry && (!outcome->decoded || outcome->refined != REFINE_ACCEPTED))
            remember_recovery_fit(det, &initial);
        if (!outcome->decoded) {
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODE_FAILED;
            /* A failed initial decode leaves the first-fit corners intact. Pieces only read the list. A stricter
             * border failure also cannot prove that an ordinary proposal at another level will fail the caller's
             * check. */
            if (!piece && !extended_shape && decode_params == params) remember_failure(det, fit.fine, s);
            continue;
        }
        const refinement_result rejected = outcome->refined;
        if (rejected) {
            int fate = rejected == REFINE_FIT_FAILED ? CANDIDATE_REFINE_FIT_FAILED : CANDIDATE_REFINE_DECODE_FAILED;
            if (rejected != REFINE_CUT_FAILED) *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : fate;
            continue;
        }
        napa_detection d = outcome->d;
        /* An undersized tag's limit as refine_decoded_candidate applied it: one bit under small_tag_one_bit. */
        const int limit = bit_limit == 0 && outcome->confirmed_one_bit ? 1 : bit_limit;
        if ((shadow && d.hamming != 0) || (limit >= 0 && d.hamming > limit)) continue;
        if (piece) {
            /* Pieces are many and mostly not tags: correct fewer bits (in tag36h11, three admitted
             * chance matches from random-payload grids), and keep them apart until the end. */
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODED;
            if (d.hamming > det->fam.piece_hamming || already_found_footprint(det->piece_out, det->piece_centers, outputs->piece_found, &d)) continue;
            if (!outputs->necks && !outputs->touching) outputs->touching = corners_touch(&outcome->view, &d, cells);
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
            outputs->touching = corners_touch(&outcome->view, &d, cells);
        if (outputs->found < outputs->max_out) {
            if (!save_center(&det->out_centers, &det->out_center_capacity, outputs->found, &d)) return -2;
            outputs->out[outputs->found] = d;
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
    /* Keep this level's fates, in case the frame is redone with necks. */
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
    /* Append extended shapes after ordinary wholes and before optional pieces,
     * keeping the unsplit detection prefix stable. Pieces come last, so the other detections are unchanged by
     * split_touching. */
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

/* Bound the proposal pyramid on large stride-two frames. Compare adjacent samples along
 * each guide row: slow illumination gradients need no proposals. An edge between rows,
 * or a narrow mark between columns, can be missed. Fitting still reads the whole image. */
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
    /* Keep a full block around the observed edges for quiet zones and neighbouring tiles.
     * Start at a block boundary to preserve the phase of the finer pyramid levels. */
    *left = x0 >= block ? (x0 / block - 1) * block : 0;
    *top = y0 >= block ? (y0 / block - 1) * block : 0;
    *right = (x1 / block + 2) * block;
    *bottom = (y1 / block + 2) * block;
    if (*right > width) *right = width;
    if (*bottom > height) *bottom = height;
    return 1;
}

/* The level sampling a pw x ph frame every s px. It is the last when under NAPA_LAST samples across, for an 8-cell
 * tag, and redone when s is at most redone, a level a neck-splitting restart already processed. */
static void level_at(candidate_level *level, int s, int pw, int ph, int W, int redone) {
    level->s = s;
    level->lw = (pw + s - 1) / s;
    level->lh = (ph + s - 1) / s;
    level->last = level->lw < NAPA_LAST * W / 8 || level->lh < NAPA_LAST * W / 8;
    level->redo = s <= redone;
}

static int detect_pass(napa_detector *det, const uint8_t *img, int width, int height, int stride, const napa_params *params,
                napa_detection *out, int max_out, int found, int shadow) {
    if (det == NULL || img == NULL || max_out < 0 || (max_out > 0 && out == NULL)) return -1;
    if (width < 1 || height < 1 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE || stride < width) return -1;
    if (!params_valid(params)) return -1;
    det->touching_seen = 0;
    if (width < 16 || height < 16) return found;
    const int split = params->split_touching == 1 && det->fam.piece_hamming >= 0;
    /* split_touching 2: an ordinary pass that notes whether a decoded tag touches dark shapes at its corners. */
    const int watch = params->split_touching == 2 && !shadow && det->fam.piece_hamming >= 0;
    const int W = det->fam.width;
    /* Reversed families print the square light in a dark frame: read inverted, they look like every other
     * family, a dark square in a light quiet ring. The raked levels are inverted as they're made, and
     * full-resolution reads sample by sample (image_view). */
    const image_view view = {img, width, height, stride, det->fam.f->reversed, det->lens.model ? &det->lens : NULL};
    /* A tag cell is min_tag_px / W wide, but blur turns its edges grey, so only its core is
     * reliably dark. Sampling every 3/4 cell guarantees a sample inside that core. */
    int base = params->min_tag_px * 3 / (4 * W);
    if (base < 1) base = 1;
    /* tag_shape: the ordinary pass samples a copy of the frame halved down (tall) or across (wide), so its levels are
     * twice as coarse that way, while fitting and decoding read the frame itself. A tag turned about the vertical axis
     * is narrow and tall: it keeps its height, so sampling it every other row loses little. Level sample (i, j) covers
     * pixels [i sx, (i + 1) sx) x [j sy, (j + 1) sy), centred (sx - 1) / 2 and (sy - 1) / 2 past the corner. */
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
        /* Recovery samples the full frame, including regions outside this crop. */
        det->extrema_wanted = 0;
        int x0, y0, x1, y1;
        if (!lens_guide_bounds(img, pw, ph, stride, params->min_contrast, &x0, &y0, &x1, &y1)) return 0;
        pimg += (size_t)y0 * stride + x0;
        pw = x1 - x0, ph = y1 - y0;
        offx = x0, offy = y0;
    }
    pass_outputs outputs = {0};
    outputs.out = out; outputs.max_out = max_out; outputs.found = found;
    /* split_touching splits at corners only until it finds a tag that touches dark shapes at its corners:
     * one-sample necks (anti-aliased corners) cost far more and only pay where tags do touch. Then the frame
     * starts over splitting necks too, and the levels already done (to redone) decode only their new pieces. */
    outputs.necks = split && det->split_from_necks;
    outputs.touching = outputs.necks;
    det->failed_n = 0;
    det->regrow_left = det->regrow_small_tags ? NAPA_REGROW_BUDGET : 0;
    det->regrow_screens = det->regrow_left;
    /* Size band in level samples. Adjacent levels overlap (7-24 here is 14-48 one level finer),
     * because a blob's measured extent varies by a sample or two with phase, blur and rotation. */
    const int lo = (7 * W + 4) / 8, hi = NAPA_HI * W / 8;

    const pass_config config = {view, params, pimg, pw, ph, pstride, base, lo, hi,
                                split, watch, shadow, shaped, sx, sy, offx, offy, smax,
                                det->first_fits.mode != FIRST_FIT_OFF ? &det->first_fits : NULL};
    if (det->runs_swapped) run_set_swap(det); /* the finest level always gets the same set, so the spare stays small */
    if (det->cands_swapped) cand_set_swap(det);
    det->dmemo_ready = 0;
    if (view.lens) reset_lens_replays(det, 1);
    /* With threads, an ordinary pass labels each next level alongside this level's pre-pass (next_level_job). */
    const int overlap = det->pool != NULL && !split && !shadow;
start:;
    outputs.fate_off = 0;
    level_sampling sampling = {NULL, 0, base, params->min_contrast, 0};
    candidate_level ahead; /* the next level, once sampled alongside this one */
    int sampled_ahead = 0, assembled_ahead = 0, memo_ahead = 0; /* and assembled, and its pre-pass worked out */
    for (int s = base;; s *= 2) {
        candidate_level level;
        if (sampled_ahead) {
            level = ahead, sampled_ahead = 0;
        } else {
            level_at(&level, s, pw, ph, W, outputs.redone);
            if (sample_threshold_level(det, &config, &outputs, &sampling, &level, NULL) != 0) return -2;
        }
        int memo_ready = 0;
        if (assembled_ahead) {
            cand_set_swap(det); /* the terminal level's candidates, in the spare set */
            keep_uncovered(det, &config, &outputs, &level, memo_ahead);
            memo_ready = memo_ahead, assembled_ahead = memo_ahead = 0;
        } else if (assemble_level_candidates(det, &config, &outputs, &level) != 0) return -2;
        next_level_job next = {0};
        next.det = det, next.config = &config, next.outputs = &outputs, next.sampling = &sampling, next.level = &ahead;
        if (overlap && !level.last) level_at(&ahead, s * 2, pw, ph, W, outputs.redone);
        if (process_level_candidates(det, &config, &outputs, &level,
                                     overlap && !level.last ? &next : NULL, memo_ready) != 0) return -2;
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
        if (level.last) break;
    }
    det->touching_seen = watch && outputs.touching;
    return append_deferred_outputs(det, &outputs);
}

/* split_touching 2: frames where an ordinary pass finds tags touching dark shapes at their corners (AprilGrid boards,
 * tag mosaics) are detected again with split_touching, splitting necks from the start; other frames pay only the
 * corner checks on the tags they decode. */
int napa_detect(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                const napa_params *params, napa_detection *out, int max_out) {
    first_fit_memo *fits = &det->first_fits;
    fits->mode = fits->split_before && params->split_touching == 2 && det->fam.piece_hamming >= 0 ?
        FIRST_FIT_RECORD : FIRST_FIT_OFF;
    if (fits->mode && fits->entries == NULL)
        fits->entries = (first_fit_entry *)malloc(FIRST_FIT_MEMO_CAP * sizeof *fits->entries);
    if (fits->entries == NULL) fits->mode = FIRST_FIT_OFF;
    fits->frame = img, fits->pool = det->pool, fits->n = 0;
    int n = detect_pass(det, img, width, height, stride, params, out, max_out, 0, 0);
    fits->split_before = 0;
    if (n >= 0 && params->split_touching == 2 && det->touching_seen) {
        napa_params split = *params;
        split.split_touching = 1;
        det->split_from_necks = 1;
        fits->mode = fits->mode == FIRST_FIT_RECORD && first_fit_index(fits) ? FIRST_FIT_REPLAY : FIRST_FIT_OFF;
        fits->split_before = 1;
        n = detect_pass(det, img, width, height, stride, &split, out, max_out, 0, 0);
        det->split_from_necks = 0;
    }
    fits->mode = FIRST_FIT_OFF;
    if (det->recovery_capture && n >= 0) det->recovery_support_count = n;
    return n;
}

/* Keep ordinary results first and untouched; recovery shares their coverage/duplicate checks.
 * Each pass resets its failed-quad cache: a failure under one threshold is not evidence for the other. */
int napa_detect_shadows_configured(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out, int shadow_min_tag_px) {
    if (det == NULL || params == NULL || (max_out > 0 && out == NULL) ||
        (shadow_min_tag_px != 0 && (shadow_min_tag_px < params->min_tag_px ||
                                    shadow_min_tag_px < 8 || shadow_min_tag_px > NAPA_MAX_SIDE)))
        return -1;
    /* Recovery reuses the ordinary pass's tile extrema at each step whose samples match (sample_threshold_level). */
    for (size_t i = 0; i < sizeof det->saved / sizeof det->saved[0]; i++) det->saved[i].valid = 0;
    det->extrema_ready = 0;
    det->extrema_wanted = det->fam.piece_hamming >= 0;
    int n = napa_detect(det, img, width, height, stride, params, out, max_out);
    /* A shaped ordinary pass sampled other positions than the recovery levels will: none of its extrema are reused. */
    det->extrema_ready = det->extrema_wanted && !det->tag_shape, det->extrema_wanted = 0;
    if (n < 0 || n == max_out || width < 16 || height < 16) return n;
    /* Extra proposals must decode exactly. Families whose exact-code chance-match rate exceeds
     * the split recovery budget do not get an additional search. */
    if (det->fam.piece_hamming < 0) return n;
    napa_params recovery = *params;
    if (shadow_min_tag_px) recovery.min_tag_px = shadow_min_tag_px;
    recovery.max_hamming = 0;
    recovery.split_touching = 0;
    return detect_pass(det, img, width, height, stride, &recovery, out, max_out, n, 1);
}

int napa_detect_shadows(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out) {
    return napa_detect_shadows_configured(det, img, width, height, stride, params, out, max_out, 0);
}
