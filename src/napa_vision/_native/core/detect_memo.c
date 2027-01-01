/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

typedef struct {
    vec2 fine[4];
    double reach, edge_w;
    edge_levels lv;
    int frame_sides;
    napa_detection early;
    uint64_t early_code;
} candidate_fit;

typedef struct recovery_fit {
    vec2 fine[4];
    double reach, edge_w;
    int frame_sides;
} recovery_fit;

static void save_fit_geometry(recovery_fit *saved, const candidate_fit *fit) {
    memcpy(saved->fine, fit->fine, sizeof saved->fine);
    saved->reach = fit->reach, saved->edge_w = fit->edge_w, saved->frame_sides = fit->frame_sides;
}

static void load_fit_geometry(candidate_fit *fit, const recovery_fit *saved) {
    memcpy(fit->fine, saved->fine, sizeof fit->fine);
    fit->reach = saved->reach, fit->edge_w = saved->edge_w, fit->frame_sides = saved->frame_sides;
}

static void remember_recovery_fit(napa_detector *det, const recovery_fit *fit) {
    if (det->recovery_count == det->recovery_capacity) {
        size_t cap = det->recovery_capacity ? 2 * det->recovery_capacity : 128;
        recovery_fit *next = cap < det->recovery_capacity ? NULL
            : (recovery_fit *)grown(det->recovery_fits, &det->recovery_capacity, cap, sizeof *next);
        if (next == NULL) {
            det->recovery_failed = 1;
            return;
        }
        det->recovery_fits = next;
    }
    det->recovery_fits[det->recovery_count++] = *fit;
}

typedef struct blurred_fit {
    recovery_fit fit;
    int piece;
} blurred_fit;

static int remember_blurred_fit(napa_detector *det, const recovery_fit *fit, int piece) {
    if (fit->frame_sides || det->has_camera_gamma || det->fine.pass ||
        det->fam.nbits < NAPA_GAMMA_FALLBACK_MIN_NBITS) return 1;
    if (det->blurred_count == det->blurred_capacity) {
        blurred_fit *next = (blurred_fit *)grown(det->blurred_fits, &det->blurred_capacity,
                                                 det->blurred_capacity ? 2 * det->blurred_capacity : 16, sizeof *next);
        if (next == NULL) return 0;
        det->blurred_fits = next;
    }
    det->blurred_fits[det->blurred_count++] = (blurred_fit){*fit, piece};
    return 1;
}

typedef struct {
    const napa_params *params, *decode_params;
    int shadow, piece;
    int bit_limit;
} decode_policy;

static int within_bit_limit(const decode_policy *p, int hamming) { return p->bit_limit < 0 || hamming <= p->bit_limit; }

static int weighs_final_reads(const napa_detector *det, const decode_policy *p) {
    return det->fam.is_tag36h11 && det->recovery_support == NULL && !p->piece && !p->shadow &&
        p->params->max_hamming >= det->fam.recommended_hamming;
}

static int small_tag_one_bit(const napa_detector *det, const napa_params *params, const napa_detection *early) {
    return early->hamming <= 1 && params->max_hamming >= 1 && det->fam.max_hamming >= 1 && det->fam.piece_hamming >= 0;
}

static int redecode_within_limits(const napa_detector *det, const decode_policy *p, int hamming) {
    return within_bit_limit(p, hamming) && (!p->piece || hamming <= det->fam.piece_hamming);
}

static int same_tag_no_worse(const napa_detection *now, const napa_detection *d) {
    return d->id == now->id && d->hamming <= now->hamming;
}

typedef enum {
    REFINE_NO_MEMORY = -2,
    REFINE_ACCEPTED = 0,
    REFINE_FIT_FAILED,
    REFINE_DECODE_FAILED,
    REFINE_CUT_FAILED
} refinement_result;

typedef struct {
    int confirmed_one_bit;
    int weighed;
    int decoded;
    int kept_early;
    int touching;
    refinement_result refined;
    napa_detection d;
    napa_detection placed;
    image_view view;
} candidate_outcome;

static int decode_and_refine(napa_detector *det, const image_view *view, const decode_policy *policy, candidate_fit *fit,
                             const vec2 rough[4], double regrow_extent, candidate_outcome *out);

typedef struct decode_entry {
    int whole[18];
    double value[19];
    candidate_outcome outcome;
} decode_entry;

static void decode_key(decode_entry *e, const image_view *view, const decode_policy *policy, const candidate_fit *fit,
                       const vec2 rough[4], double regrow_extent) {
    const napa_params *p = policy->params, *q = policy->decode_params;
    const int whole[18] = {view->w, view->h, view->stride, view->invert, policy->shadow, policy->piece,
                           policy->bit_limit, fit->frame_sides, p->min_tag_px, p->max_hamming, p->min_contrast,
                           p->min_border_cells, p->sharpening_x100, q->min_tag_px, q->max_hamming, q->min_contrast,
                           q->min_border_cells, q->sharpening_x100};
    memcpy(e->whole, whole, sizeof whole);
    for (int k = 0; k < 4; k++) {
        e->value[2 * k] = fit->fine[k].x, e->value[2 * k + 1] = fit->fine[k].y;
        e->value[8 + 2 * k] = rough[k].x, e->value[9 + 2 * k] = rough[k].y;
    }
    e->value[16] = fit->reach, e->value[17] = fit->edge_w, e->value[18] = regrow_extent;
}

static uint64_t decode_hash(const decode_entry *e) {
    uint64_t h = (uint64_t)(uint32_t)e->whole[5] << 32 | (uint32_t)e->whole[7];
    for (int i = 0; i < 8; i++) {
        uint64_t bits;
        memcpy(&bits, &e->value[i], sizeof bits);
        h = (h ^ bits) * UINT64_C(0x9e3779b97f4a7c15);
        h ^= h >> 29;
    }
    return h;
}

static int decode_index(first_fit_memo *memo) {
    if (memo->decode_n > DECODE_MEMO_CAP) memo->decode_n = DECODE_MEMO_CAP;
    if (memo->decode_n == 0) return 0;
    size_t need = 64;
    while (need < 2 * memo->decode_n) need *= 2;
    if (need > memo->decode_slot_capacity) {
        uint32_t *slots = (uint32_t *)grown(memo->decode_slots, &memo->decode_slot_capacity, need, sizeof *slots);
        if (slots == NULL) return 0;
        memo->decode_slots = slots;
    }
    memset(memo->decode_slots, 0, need * sizeof *memo->decode_slots);
    memo->decode_slot_mask = need - 1;
    for (size_t i = 0; i < memo->decode_n; i++) {
        size_t at = decode_hash(&memo->decodes[i]) & memo->decode_slot_mask;
        while (memo->decode_slots[at]) at = (at + 1) & memo->decode_slot_mask;
        memo->decode_slots[at] = (uint32_t)(i + 1);
    }
    return 1;
}

static size_t decode_claim(first_fit_memo *memo) {
    if (memo->pool == NULL) return memo->decode_n++;
#ifdef NAPA_ATOMIC_POOL
    return __atomic_fetch_add(&memo->decode_n, 1, __ATOMIC_RELAXED);
#else
    napa_mutex_lock(&memo->pool->lock);
    const size_t at = memo->decode_n++;
    napa_mutex_unlock(&memo->pool->lock);
    return at;
#endif
}

static int decode_and_refine_memo(first_fit_memo *memo, napa_detector *det, const image_view *view,
                                  const decode_policy *policy, candidate_fit *fit, const vec2 rough[4],
                                  double regrow_extent, candidate_outcome *out) {
    if (memo == NULL || memo->decodes == NULL || view->p != memo->frame || view->lens != NULL ||
        det->has_camera_gamma || det->regrow_left > 0 || det->soft_capturing || det->grid_probe != NULL ||
        !tone_prepare(det))
        return decode_and_refine(det, view, policy, fit, rough, regrow_extent, out);
    decode_entry spare;
    decode_entry *e = &spare;
    if (memo->mode == FIRST_FIT_RECORD) {
        const size_t at = decode_claim(memo);
        if (at < DECODE_MEMO_CAP) e = &memo->decodes[at];
    }
    decode_key(e, view, policy, fit, rough, regrow_extent);
    if (memo->mode == FIRST_FIT_REPLAY) {
        for (size_t at = decode_hash(e) & memo->decode_slot_mask; memo->decode_n && memo->decode_slots[at];
             at = (at + 1) & memo->decode_slot_mask) {
            const decode_entry *r = &memo->decodes[memo->decode_slots[at] - 1];
            if (memcmp(r->whole, e->whole, sizeof e->whole) == 0 && memcmp(r->value, e->value, sizeof e->value) == 0) {
                *out = r->outcome;
                return 0;
            }
        }
        return decode_and_refine(det, view, policy, fit, rough, regrow_extent, out);
    }
    const int status = decode_and_refine(det, view, policy, fit, rough, regrow_extent, out);
    if (status < 0) e->whole[0] = -1;
    e->outcome = *out;
    return status;
}

static int whole_is_extended(int base, int s, int last, int undersized_whole, const component *comp, int bw, int bh,
                             double best_area) {
    return undersized_whole || dense_whole_needs_deferral(base, s, last, bw, bh) || box_is_sparse(comp->count, bw, bh) ||
        best_area < 0.3 * bw * bh;
}

static int extended_shape_rejected(const component *comp, int pick[4][2], double best_area, double perim_q, int slender) {
    if (perim_q < 0) perim_q = rough_perimeter(pick);
    double compactness = slender ? 289.0 * best_area - 4.0 * perim_q * perim_q
                                 : 81.0 * best_area - 2.0 * perim_q * perim_q;
    return compactness < 0 || comp->count < 0.2 * best_area;
}

static const napa_params *candidate_decode_params(const napa_detector *det, const napa_params *params, int extended_shape,
                                                  int undersized_whole, napa_params *strict) {
    if (!extended_shape || !((det->fam.piece_hamming < 0 && params->min_border_cells < NAPA_BORDER_CELLS) ||
                             (undersized_whole && params->max_hamming != 0))) return params;
    *strict = *params;
    if (det->fam.piece_hamming < 0) strict->min_border_cells = NAPA_BORDER_CELLS;
    if (undersized_whole) strict->max_hamming = 0;
    return strict;
}

static double regrow_extent_for(int regrown, int shadow, int piece, int base, int shaped, int s, double big_px) {
    return !regrown && !shadow && !piece && (base >= 2 || shaped) && s == base && big_px + s <= NAPA_REGROW_MAX_PX ?
        big_px + s : 0;
}

enum { BUDGET_ENTRANT = 1, BUDGET_VERIFIED, BUDGET_CUT, BUDGET_KEPT };

typedef struct cand_memo {
    int pick[4][2];
    signed char screen, fit, ahead, outline, budget, score, restored, failed;
    uint8_t middle; /* grey between the dark and the light side of the border */
    double area, perimeter;
    int frame_sides;
    vec2 fine[4];
    double edge_w;
    candidate_outcome outcome;
    uint32_t replay;
} cand_memo;

typedef struct delayed_memo {
    signed char stage, regrown, ahead;
    uint32_t replay;
    vec2 rough[4];
    recovery_fit fit;
    candidate_outcome outcome;
} delayed_memo;

enum { MEMO_CHUNK = 4 };

enum { SCORE_MIN = -38, SCORE_MAX = 14 };

/* No read below this score or side: of 470 labelled tags past a limit of 16, reads found 451 and these bounds lose 4. */
enum { READ_SCORE = -16, READ_SIDE = 10 };

static int score_bin(double x, const double *edges, int n) {
    int b = 0;
    while (b < n && x >= edges[b]) b++;
    return b;
}

static int tag_score(const double sides[4], int count, double area, double perimeter) {
    static const double sum_edges[10] = {91, 109, 125, 150, 185, 235, 304, 703, 1058, 1489};
    static const signed char sum_w[11] = {-14, -12, -10, -8, -7, -5, -3, -2, 0, 3, 5};
    static const double min_edges[7] = {9, 20, 32, 54, 94, 168, 350};
    static const signed char min_w[8] = {-8, -7, -6, -3, -1, 1, 3, 5};
    static const double fill_edges[5] = {0.866, 0.940, 1.023, 1.076, 1.154};
    static const signed char fill_w[6] = {0, -1, -2, -3, -4, -8};
    static const double compact_edges[9] = {16.027, 16.125, 16.83, 17.63, 18.10, 21.61, 23.71, 27.42, 35.17};
    static const signed char compact_w[10] = {4, 2, 0, -1, -2, -3, -4, -5, -6, -8};
    double total = 0, least = sides[0];
    for (int k = 0; k < 4; k++) {
        total += sides[k];
        if (sides[k] < least) least = sides[k];
    }
    const double inside = area > 1.0 ? area : 1.0;
    return sum_w[score_bin(total, sum_edges, 10)] + min_w[score_bin(least, min_edges, 7)] +
        fill_w[score_bin(count / (area + 1.0), fill_edges, 5)] +
        compact_w[score_bin(perimeter * perimeter / inside, compact_edges, 9)];
}

#define NAPA_BUDGET_REFILL 16

typedef struct budget_walk {
    napa_pool *pool;
    struct cand_memo *memo;
    int32_t *order;
    int ncand, limit;
    int chunks, slots;
    int prefit_left, ready;
    int n;
    int scan, fails, accepted, busy;
    int failed;
    int stop;
} budget_walk;

typedef struct memo_job {
    napa_detector *det;
    const image_view *view;
    const napa_params *params;
    int s, base, lo, last, shadow, shaped;
    double sx, sy, offx, offy, smax, cells;
    int n;
    int ahead;
    const int32_t *order;
    const napa_run *runs;
    const uint64_t *bits;
    int bit_stride;
    struct next_level_job *next;
    const struct pass_config *config;
    int ordinary_jobs;
    int whole_base;
    int wholes_now;
    component *cands;
    struct cand_memo *memo;
    const int32_t *cand_runs;
    struct memo_job *coarse;
    int coarse_from;
    const napa_detection *known_out;
    const vec2 *known_centers;
    int known_count, coverage_start;
    contour_level contour;
    int fit_only;
    first_fit_memo *fits;
    int scored;
    budget_walk *walk;
} memo_job;

struct next_level_job;
static void sample_next_level(struct next_level_job *job, int worker);
static void decode_shape_ahead(const memo_job *j, napa_detector *wd, const component *comp, int s, int last,
                               struct delayed_memo *dm);

static int memo_covered(const memo_job *j, const component *c, int s, int from) {
    if (j->known_count <= from) return 0;
    const double x = 0.5 * (c->minx + c->maxx) * s * j->sx + j->offx;
    const double y = 0.5 * (c->miny + c->maxy) * s * j->sy + j->offy;
    const double w = (c->maxx - c->minx + 1) * j->sx, h = (c->maxy - c->miny + 1) * j->sy;
    const double big_px = s * (w > h ? w : h);
    return covered_footprint(j->known_out + from, j->known_centers + from, j->known_count - from,
                             x, y, 0.3 * big_px + 2.0);
}

static int push_lens_replay(replay_arena *arena, const lens_query *query, const lens_memo *memo) {
    if (arena->count == arena->capacity) {
        const size_t n = arena->capacity ? arena->capacity * 2 : 8;
        if (n > UINT32_MAX / NAPA_MAX_THREADS) return 0;
        lens_replay *p = (lens_replay *)grown(arena->entries, &arena->capacity, n, sizeof *p);
        if (p == NULL) return 0;
        arena->entries = p;
    }
    arena->entries[arena->count++] = (lens_replay){*query, *memo};
    return 1;
}

static void reset_lens_replays(napa_detector *det, int whole) {
    for (int w = 0; w <= det->worker_count; w++) {
        napa_detector *wd = thread_detector(det, w);
        wd->lens_candidates.count = 0;
        if (whole) wd->lens_wholes.count = 0;
    }
}

static int decode_lens_ahead(napa_detector *det, napa_detector *wd, first_fit_memo *fits, const image_view *view,
                             const decode_policy *policy, candidate_fit *fit, const vec2 rough[4],
                             double regrow_extent, candidate_outcome *out,
                             replay_arena *arena, uint32_t *handle) {
    if (view->lens == NULL)
        return decode_and_refine_memo(fits, wd, view, policy, fit, rough, regrow_extent, out);
    lens_memo memo = {0};
    lens_query query;
    query.queried = 0;
    napa_lens lens = *view->lens;
    lens.memo = &memo, lens.replay = &query;
    image_view local = *view;
    local.lens = &lens;
    const int result = decode_and_refine(wd, &local, policy, fit, rough, regrow_extent, out);
    out->view.lens = view->lens;
    *handle = 0;
    if (result == 0 && query.queried) {
        memo.f.L = view->lens;
        if (!push_lens_replay(arena, &query, &memo)) return -2;
        const size_t worker = wd == det ? 0 : (size_t)(wd - det->workers) + 1;
        *handle = (uint32_t)(arena->count * NAPA_MAX_THREADS + worker);
    }
    return result;
}

static int take_lens_replay(napa_detector *det, uint32_t handle, int whole) {
    if (!handle) return 1;
    const napa_detector *wd = thread_detector(det, handle % NAPA_MAX_THREADS);
    const replay_arena *arena = whole ? &wd->lens_wholes : &wd->lens_candidates;
    const lens_replay *result = &arena->entries[handle / NAPA_MAX_THREADS - 1];
    lens_memo *m = &det->lens_cache;
    if (m->valid) {
        if (same_corners(result->query.first, m->key)) return 0;
        if (m->chained && same_corners(result->query.first, m->next)) return 0;
        if (lens_memo_near(m, result->query.first, result->query.straight)) return 0;
    }
    *m = result->after;
    return 1;
}

static void decode_ahead(const memo_job *j, napa_detector *wd, cand_memo *m, const component *comp, int bw, int bh,
                         double best_area, double perim_q, const vec2 rough[4]) {
    const int s = j->s;
    const int extended_shape = whole_is_extended(j->base, s, j->last, 0, comp, bw, bh, best_area);
    if (extended_shape && extended_shape_rejected(comp, m->pick, best_area, perim_q, compact_search(j->params) && eight_cell(&j->det->fam))) return;
    napa_params strict_border;
    const napa_params *decode_params = candidate_decode_params(wd, j->params, extended_shape, 0, &strict_border);
    candidate_fit fit;
    fit.reach = first_fit_reach(s, j->smax);
    fit.edge_w = m->edge_w, fit.frame_sides = m->frame_sides;
    memcpy(fit.fine, m->fine, sizeof fit.fine);
    const double big_px = s * (bw * j->sx > bh * j->sy ? bw * j->sx : bh * j->sy);
    const decode_policy policy = {j->params, decode_params, j->shadow, 0, -1};
    const double regrow_extent = regrow_extent_for(0, j->shadow, 0, j->base, j->shaped, s, big_px);
    const int status = decode_lens_ahead(j->det, wd, j->fits, j->view, &policy, &fit, rough, regrow_extent,
                                         &m->outcome, &wd->lens_candidates, &m->replay);
    m->ahead = status < 0 ? -1 : status == 0;
}

static void memo_fit(const memo_job *j, cand_memo *m, const vec2 rough[4], int piece) {
    m->frame_sides = 0;
    m->edge_w = 0;
    m->fit = (signed char)fit_initial_memo(j->fits, j->view, rough, m->fine, j->s, j->smax,
                                           j->params->min_contrast, &m->edge_w, j->cells, &m->frame_sides,
                                           compact_search(j->params) && eight_cell(&j->det->fam),
                                           first_fit_coarse(j->base, &j->det->fam, piece, j->shadow));
}

static void memo_first_fit(const memo_job *j, cand_memo *m, const vec2 rough[4],
                           int piece, int undersized_whole) {
    const int screen = rough_screen_mode(j->s, j->last, j->shadow, piece, undersized_whole, j->params->min_border_cells);
    if (screen != QUIET_ZONE_SKIP) {
        m->screen = (signed char)quiet_zone_passes(j->view, rough, 0.5 * j->s * j->smax, j->cells,
                                                   j->params->min_contrast, screen == QUIET_ZONE_STRICT, j->shadow);
        if (!m->screen) return;
    }
    memo_fit(j, m, rough, piece);
}

static void memo_restore_fit(const memo_job *j, cand_memo *m, const component *comp, int bw, int bh, vec2 rough[4]) {
    int supported_pick[4][2];
    memcpy(supported_pick, m->pick, sizeof supported_pick);
    double supported_area, supported_perimeter;
    const double reach = first_fit_reach(j->s, j->smax);
    if (restore_rough_corner(comp, supported_pick, j->s * j->sx, j->s * j->sy,
                             first_fit_outer(j->s, j->smax), corner_reach(reach)) &&
        !rough_quad_too_full(&j->det->fam, comp, supported_pick, &supported_area, &supported_perimeter) &&
        supported_area >= 0.3 * bw * bh) {
        vec2 supported[4];
        rough_corners(supported_pick, j->s, j->sx, j->sy, j->offx, j->offy, supported);
        if (quiet_zone_passes(j->view, supported, 0.5 * j->s * j->smax, j->cells, j->params->min_contrast, 1, 0)) {
            memo_fit(j, m, supported, 0);
            if (m->fit > 0) {
                memcpy(m->pick, supported_pick, sizeof supported_pick);
                memcpy(rough, supported, sizeof supported);
                m->restored = 1;
                return;
            }
        }
    }
    m->restored = -1;
}

static int memo_scored_screen(const memo_job *j, cand_memo *m, const component *comp, const vec2 rough[4],
                              int undersized_whole) {
    const int screen = rough_screen_mode(j->s, j->last, j->shadow, 0, undersized_whole, j->params->min_border_cells);
    vec2 q[4];
    double H[9], sides[4], middle;
    grow_quad(rough, 0.5 * j->s * j->smax, q);
    square_to_quad(q, H);
    quiet_sides8(j->view, H, sides, &middle);
    if (screen != QUIET_ZONE_SKIP) {
        m->screen = (signed char)quiet_sides8_pass(sides, j->params->min_contrast, screen == QUIET_ZONE_STRICT, j->shadow);
        if (!m->screen) return 0;
    }
    m->score = (signed char)tag_score(sides, comp->count, m->area,
                                      m->perimeter < 0 ? rough_perimeter(m->pick) : m->perimeter);
    m->middle = (uint8_t)(middle > 0 ? middle : 0);
    m->budget = BUDGET_ENTRANT;
    return 1;
}

static int rank_entrants(const cand_memo *memo, int ncand, int32_t *order) {
    int at[SCORE_MAX - SCORE_MIN + 2] = {0}, n = 0;
    for (int ci = 0; ci < ncand; ci++)
        if (memo[ci].budget) at[SCORE_MAX - memo[ci].score + 1]++, n++;
    for (int b = 0; b < SCORE_MAX - SCORE_MIN; b++) at[b + 1] += at[b];
    for (int ci = 0; ci < ncand; ci++)
        if (memo[ci].budget) order[at[SCORE_MAX - memo[ci].score]++] = ci;
    return n;
}

static budget_walk walk_for(napa_detector *det, int ncand, int limit) {
    budget_walk w = {0};
    w.pool = det->pool, w.memo = det->memo, w.order = det->memo_order;
    w.ncand = ncand, w.limit = limit, w.stop = INT32_MAX;
    return w;
}

static int walk_stop(budget_walk *w) {
#ifdef NAPA_ATOMIC_POOL
    return __atomic_load_n(&w->stop, __ATOMIC_RELAXED);
#else
    if (w->pool == NULL) return w->stop;
    napa_mutex_lock(&w->pool->lock);
    const int stop = w->stop;
    napa_mutex_unlock(&w->pool->lock);
    return stop;
#endif
}

/* Ranking makes the workers wait for each other, so a level this small is always read to the end. The count must be of
 * entrants wherever it decides a result: the number of candidates before the screens depends on the thread count. */
enum { BUDGET_MIN_LEVEL = 128 };

static int budget_can_stop(int entrants, int limit) { return entrants >= BUDGET_MIN_LEVEL && 2 * entrants >= limit; }

static void walk_prefit_done(budget_walk *w) {
#ifdef NAPA_ATOMIC_POOL
    if (__atomic_sub_fetch(&w->prefit_left, 1, __ATOMIC_SEQ_CST) != 0) return;
#else
    if (w->pool != NULL) napa_mutex_lock(&w->pool->lock);
    const int left = --w->prefit_left;
    if (w->pool != NULL) napa_mutex_unlock(&w->pool->lock);
    if (left != 0) return;
#endif
    const int entrants = rank_entrants(w->memo, w->ncand, w->order);
    const int can_stop = budget_can_stop(entrants, w->limit);
    w->n = w->pool != NULL || can_stop ? entrants : 0;
    if (!can_stop) w->limit = INT32_MAX / 2;
    if (w->pool != NULL) napa_mutex_lock(&w->pool->lock);
#ifdef NAPA_ATOMIC_POOL
    __atomic_store_n(&w->ready, 1, __ATOMIC_RELEASE);
#else
    w->ready = 1;
#endif
    if (w->pool != NULL) {
        napa_cond_broadcast(&w->pool->progress);
        napa_mutex_unlock(&w->pool->lock);
    }
}

static void walk_await(budget_walk *w) {
#ifdef NAPA_ATOMIC_POOL
    for (int spin = 0; spin < 4096; spin++)
        if (__atomic_load_n(&w->ready, __ATOMIC_ACQUIRE)) return;
#endif
    pool_await(w->pool, &w->ready, 0, 1);
}

static void walk_extend(budget_walk *w) {
    while (w->scan < w->n && w->scan < w->stop) {
        const cand_memo *m = &w->memo[w->order[w->scan]];
#ifdef NAPA_ATOMIC_POOL
        if (__atomic_load_n(&m->budget, __ATOMIC_SEQ_CST) != BUDGET_VERIFIED) break;
#else
        if (m->budget != BUDGET_VERIFIED) break;
#endif
        w->scan++;
        if (m->ahead < 0) w->failed = 1;
        else if (m->ahead && m->outcome.decoded && m->outcome.refined == REFINE_ACCEPTED) w->accepted++, w->fails = 0;
        else w->fails += 1 + (m->fit > 0);
        if (!w->failed && w->fails >= w->limit + NAPA_BUDGET_REFILL * w->accepted) {
#ifdef NAPA_ATOMIC_POOL
            __atomic_store_n(&w->stop, w->scan, __ATOMIC_RELAXED);
#else
            w->stop = w->scan;
#endif
        }
    }
}

static void walk_report(budget_walk *w, cand_memo *done) {
#ifdef NAPA_ATOMIC_POOL
    __atomic_store_n(&done->budget, BUDGET_VERIFIED, __ATOMIC_SEQ_CST);
    while (!__atomic_exchange_n(&w->busy, 1, __ATOMIC_SEQ_CST)) {
        walk_extend(w);
        const cand_memo *next = w->scan < w->n && w->scan < w->stop ? &w->memo[w->order[w->scan]] : NULL;
        __atomic_store_n(&w->busy, 0, __ATOMIC_SEQ_CST);
        /* A worker that finished next while the walk was busy left it for this one to advance. */
        if (next == NULL || __atomic_load_n(&next->budget, __ATOMIC_SEQ_CST) != BUDGET_VERIFIED) break;
    }
#else
    if (w->pool != NULL) napa_mutex_lock(&w->pool->lock);
    done->budget = BUDGET_VERIFIED;
    walk_extend(w);
    if (w->pool != NULL) napa_mutex_unlock(&w->pool->lock);
#endif
}

/* Gives up a candidate past the limit, unless its payload already reads like a tag. */
static void give_up(const memo_job *j, cand_memo *m) {
    m->budget = BUDGET_CUT;
    if (m->score < READ_SCORE || m->area * j->s * j->s < READ_SIDE * READ_SIDE) return;
    vec2 rough[4], q[4];
    rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
    grow_quad(rough, 0.5 * j->s * j->smax, q);
    if (reads_like_tag(j->det, j->view, q, m->middle)) m->budget = BUDGET_KEPT;
}

/* The slots past the limit gave up their candidates, except those already verified when the walk stopped. */
static void walk_cut(const memo_job *j, budget_walk *w) {
    walk_extend(w);
    for (int k = w->stop; k < w->n; k++) {
        cand_memo *m = &w->memo[w->order[k]];
        if (m->budget != BUDGET_CUT && m->budget != BUDGET_KEPT) give_up(j, m);
    }
}

static void finish_candidate_extrema(component *c, const napa_run *runs, const int32_t *next_run, int head,
                                     const uint64_t *bits, int stride) {
#ifdef NAPA_NEON64
    if (!c->work.rows.aspect && c->maxx - c->minx < 8192 && c->maxy - c->miny < 8192) {
        neon_extrema_acc st;
        neon_extrema_init(&st, c);
        for (int e = head;;) {
            const int next = next_run[e];
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&next_run[next], 0, 3);
            __builtin_prefetch(&runs[next], 0, 3);
#endif
            neon_extrema_add_run(&st, &runs[e], bits, stride);
            if (e == next) break;
            e = next;
        }
        neon_extrema_store(&st, c, bits, stride);
        return;
    }
#endif
    for (int e = head;;) {
        const int next = next_run[e];
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        __builtin_prefetch(&next_run[next], 0, 3);
        __builtin_prefetch(&runs[next], 0, 3);
#endif
        comp_add_pair_run(c, &runs[e], bits, stride);
        if (e == next) break;
        e = next;
    }
    comp_flush_pair(c, bits, stride);
}

static void verify_ranked(const memo_job *j, budget_walk *w, int rank, int worker) {
    walk_await(w);
    if (rank >= w->n) return;
    const int ci = w->order[rank];
    cand_memo *m = &j->memo[ci];
    if (rank >= walk_stop(w)) {
        give_up(j, m);
        return;
    }
    const component *comp = &j->cands[ci];
    vec2 rough[4];
    rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
    if (m->fit < 0) memo_fit(j, m, rough, 0);
    if (m->fit > 0)
        decode_ahead(j, thread_detector(j->det, worker), m, comp, comp->maxx - comp->minx + 1,
                     comp->maxy - comp->miny + 1, m->area, m->perimeter, rough);
    walk_report(w, m);
}

static void memo_candidates(void *ctx, int index, int worker) {
    const memo_job *j = (const memo_job *)ctx;
    napa_detector *det = j->det;
    if (j->coarse != NULL && index >= j->coarse_from) {
        memo_candidates(j->coarse, index - j->coarse_from, worker);
        return;
    }
    if (j->next != NULL && index-- == 0) {
        sample_next_level(j->next, worker);
        return;
    }
    if (j->walk != NULL && index >= j->walk->chunks) {
        if (index < j->walk->chunks + j->walk->slots) {
            verify_ranked(j, j->walk, index - j->walk->chunks, worker);
            return;
        }
        index -= j->walk->slots;
    }
    if (index >= j->ordinary_jobs) {
        const int w = j->whole_base + index - j->ordinary_jobs;
        const fine_whole *whole = &det->fine_wholes[w];
        decode_shape_ahead(j, thread_detector(det, worker), &whole->shape, whole->stride, whole->terminal, &det->dmemo[w]);
        return;
    }
    const int chunk = j->ahead || j->fit_only ? 1 : MEMO_CHUNK;
    const int end = (index + 1) * chunk < j->n ? (index + 1) * chunk : j->n;
    for (int k = index * chunk; k < end; k++) {
        const int ci = j->order ? j->order[k] : k;
        cand_memo *m = &j->memo[ci];
        if (j->runs != NULL && !j->cands[ci].count) {
            component *c = &j->cands[ci];
            const int head = c->work.rows.x0;
            finish_candidate_extrema(c, j->runs, j->cand_runs, head, j->bits, j->bit_stride);
            if (det->fine.pass) {
                int dx, dy;
                fine_run_shift(&det->fine, &j->runs[head], &dx, &dy);
                fine_to_frame(c, dx, dy, 0, j->view->w, j->view->h);
            }
            if (j->contour.contour_width)
                choose_contour(&j->contour, j->view, c, j->params->min_contrast, NULL, 0, j->bit_stride);
            c->work.candidate.fate = CANDIDATE_UNTRIED, c->work.candidate.piece_count = 0;
        }
        const component *comp = &j->cands[ci];
        m->outline = 0;
        m->screen = m->fit = -1;
        m->ahead = 0;
        m->budget = 0;
        m->restored = 0;
        m->failed = -1;
        m->frame_sides = 0;
        const int bw = comp->maxx - comp->minx + 1, bh = comp->maxy - comp->miny + 1;
        if (whole_set_aside(j->base, j->lo, j->s, j->last, bw, bh)) {
            if (j->wholes_now)
                decode_shape_ahead(j, thread_detector(det, worker), comp, j->s, j->last, &det->dmemo[det->whole_index[ci]]);
            continue;
        }
        rough_pick(comp, 0, det->ssse3, m->pick);
        if (memo_covered(j, comp, j->s, j->coverage_start)) continue;
        double best_area, perim_q;
        m->outline = rough_quad_too_full(&det->fam, comp, m->pick, &best_area, &perim_q) ? -1 : 1;
        m->area = best_area, m->perimeter = perim_q;
        if (m->outline < 0) continue;
        const int extended = whole_is_extended(j->base, j->s, j->last, 0, comp, bw, bh, best_area);
        if (extended && extended_shape_rejected(comp, m->pick, best_area, perim_q, compact_search(j->params) && eight_cell(&j->det->fam))) continue;
        vec2 rough[4];
        rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
        if (j->scored) {
            if (!memo_scored_screen(j, m, comp, rough, 0) || j->walk != NULL) continue;
            memo_fit(j, m, rough, 0);
        } else {
            memo_first_fit(j, m, rough, 0, 0);
            if (m->fit == 0 && !j->shadow && !extended)
                memo_restore_fit(j, m, comp, bw, bh, rough);
        }
        if (m->fit > 0 && !j->fit_only && j->walk == NULL) {
            m->failed = (signed char)failed_before(det, m->fine, j->s);
            if (j->ahead && !m->failed)
                decode_ahead(j, thread_detector(det, worker), m, comp, bw, bh, best_area, perim_q, rough);
        }
    }
    if (j->walk != NULL) walk_prefit_done(j->walk);
}

static int can_decode_ahead(napa_detector *det) {
    return det->worker_count == det->threads - 1 && det->regrow_left <= 0 &&
        !det->soft_capturing && det->grid_probe == NULL && tone_prepare(det);
}

static void prepare_workers(napa_detector *det) {
    for (int w = 0; w < det->worker_count; w++) {
        napa_detector *wd = &det->workers[w];
        wd->align_corners = det->align_corners, wd->fit_tag_edges = det->fit_tag_edges, wd->tone_blur = det->tone_blur;
        wd->has_camera_gamma = det->has_camera_gamma;
        if (det->has_camera_gamma) memcpy(wd->linearize, det->linearize, sizeof wd->linearize);
    }
}

static int memo_reserve(napa_detector *det, int ncand) {
    if ((size_t)ncand > det->memo_capacity) {
        size_t room;
        cand_memo *m = (cand_memo *)grown(det->memo, &room, (size_t)ncand, sizeof(cand_memo));
        if (m != NULL) det->memo = m;
        int32_t *o = m != NULL ? (int32_t *)grown(det->memo_order, &det->memo_capacity, (size_t)ncand, sizeof(int32_t)) : NULL;
        if (o != NULL) det->memo_order = o;
    }
    return (size_t)ncand <= det->memo_capacity;
}

static int area_rank(const component *c) {
    unsigned a = (unsigned)(c->maxx - c->minx + 1) * (unsigned)(c->maxy - c->miny + 1);
    return napa_clz64((uint64_t)a | 1) - 32;
}

static int params_valid(const napa_params *params) {
    return params != NULL && params->min_tag_px >= 8 && params->min_tag_px <= NAPA_MAX_SIDE &&
        params->max_hamming >= 0 && params->max_hamming <= 3 &&
        params->min_contrast >= 1 && params->min_contrast <= 255 &&
        params->min_border_cells >= 0 && params->min_border_cells <= NAPA_BORDER_CELLS &&
        params->sharpening_x100 >= 0 && params->sharpening_x100 <= 100 &&
        params->split_touching >= 0 && params->split_touching <= 2;
}
