/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * candidate fits, the decode policy, and the decode-ahead memo for worker threads. */

/* Geometry passed from the early decode into final fitting. */
typedef struct {
    vec2 fine[4];
    double reach, edge_w;
    edge_levels lv;
    int frame_sides;
    napa_detection early;
    uint64_t early_code;
} candidate_fit;

/* The parts set by the first fit: all that a second read or a deferred
 * candidate needs. Levels and the early read come from the decode that follows. */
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

static void remember_recovery_fit(napa_detector *det, const candidate_fit *fit) {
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
    save_fit_geometry(&det->recovery_fits[det->recovery_count++], fit);
}

typedef struct {
    const napa_params *params, *decode_params;
    int shadow, piece;
    /* An undersized tag's limit on the bits each of its decodes may correct: 0 exact, 1 one bit (to its first fit's ID
     * only, see small_tag_one_bit). -1 for other candidates, which only the decode parameters limit. */
    int bit_limit;
} decode_policy;

static int within_bit_limit(const decode_policy *p, int hamming) { return p->bit_limit < 0 || hamming <= p->bit_limit; }

/* On cells of a pixel or two, moving a side by a tenth of a pixel can flip one bit, so the refined corners can miss a
 * bit the first fit read. An undersized tag whose first fit read its code with at most one wrong bit may then correct
 * one bit, only to that same ID, and only where the caller and the family allow corrections at all. Families whose
 * codes are too short for pieces to decode (piece_hamming < 0) stay exact, since a chance match within one bit is not
 * rare enough there. */
static int small_tag_one_bit(const napa_detector *det, const napa_params *params, const napa_detection *early) {
    return early->hamming <= 1 && params->max_hamming >= 1 && det->fam.max_hamming >= 1 && det->fam.piece_hamming >= 0;
}

/* Whether a re-decode of an accepted tag (an alternative fit or a repair) corrects few enough bits to replace it: within
 * policy p, and the piece limit for a piece. The decode itself already keeps to the caller's and the family's limits,
 * which allow none in shadow recovery. */
static int redecode_within_limits(const napa_detector *det, const decode_policy *p, int hamming) {
    return within_bit_limit(p, hamming) && (!p->piece || hamming <= det->fam.piece_hamming);
}

/* Whether re-decode d reads the same tag as now with no more corrected bits. */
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

/* What decoding and refining a fitted candidate came to (decode_and_refine). */
typedef struct {
    int confirmed_one_bit;     /* accepted undersized read confirmed by the early ID */
    int decoded;               /* decode_initial_candidate: 1 decoded, 0 not */
    refinement_result refined; /* refine_decoded_candidate, when decoded */
    napa_detection d;
    image_view view;           /* the view d was refined in */
} candidate_outcome;

static int decode_and_refine(napa_detector *det, const image_view *view, const decode_policy *policy, candidate_fit *fit,
                             const vec2 rough[4], double regrow_extent, candidate_outcome *out);

/* Whether a whole candidate is an extended shape (set aside as undersized or deferred, sparse, or filling under 0.3
 * of its box), which gets stricter tests in process_level_candidates. */
static int whole_is_extended(int base, int s, int last, int undersized_whole, const component *comp, int bw, int bh,
                             double best_area) {
    return undersized_whole || dense_whole_needs_deferral(base, s, last, bw, bh) || box_is_sparse(comp->count, bw, bh) ||
        best_area < 0.3 * bw * bh;
}

/* An extended shape is kept only if it is compact and filled enough to be a tag. A rectangle of aspect eight has
 * area/perimeter^2 = 2/81. */
static int extended_shape_rejected(const component *comp, int pick[4][2], double best_area, double perim_q, int slender) {
    if (perim_q < 0) perim_q = rough_perimeter(pick);
    /* For a rectangle with aspect 16, area / perimeter squared is 4/289. */
    double compactness = slender ? 289.0 * best_area - 4.0 * perim_q * perim_q
                                 : 81.0 * best_area - 2.0 * perim_q * perim_q;
    return compactness < 0 || comp->count < 0.2 * best_area;
}

/* The decode thresholds for a whole candidate: *params, or *strict filled in from it. Short-code families match
 * clutter more often even without bit correction, so an extended shape in those families needs a complete dark
 * border, using the same samples as decoding; an undersized one needs an exact code. */
static const napa_params *candidate_decode_params(const napa_detector *det, const napa_params *params, int extended_shape,
                                                  int undersized_whole, napa_params *strict) {
    if (!extended_shape || !((det->fam.piece_hamming < 0 && params->min_border_cells < NAPA_BORDER_CELLS) ||
                             (undersized_whole && params->max_hamming != 0))) return params;
    *strict = *params;
    if (det->fam.piece_hamming < 0) strict->min_border_cells = NAPA_BORDER_CELLS;
    if (undersized_whole) strict->max_hamming = 0;
    return strict;
}

/* How far a small candidate's early decode may regrow its blob (0: not at all). */
static double regrow_extent_for(int regrown, int shadow, int piece, int base, int shaped, int s, double big_px) {
    return !regrown && !shadow && !piece && (base >= 2 || shaped) && s == base && big_px + s <= NAPA_REGROW_MAX_PX ?
        big_px + s : 0;
}

/* threads: a candidate's rough quad, screen and first fit, for the candidate loop. screen and fit are -1 where the
 * pre-pass didn't get that far (the loop then works them out itself, if it gets there). When decoding ahead, ahead
 * says whether outcome holds what the loop's decode_and_refine would make of that first fit.
 * Piece fits may also hold the distinct PIECE_COVERED and PIECE_BAD_OUTLINE rejections. */
typedef struct cand_memo {
    int pick[4][2];
    signed char screen, fit, ahead, outline; /* 0 unmeasured, 1 usable, -1 too full */
    double area, perimeter;
    int frame_sides;
    vec2 fine[4];
    double edge_w;
    candidate_outcome outcome;
    uint32_t replay;
} cand_memo;

/* threads, terminal level: a deferred fine whole's first-fit stage (stage: first_fit_stage's 1 or 0, with rough, fit and
 * regrown; -1 where the pre-pass stopped before it) and, when ahead is set, its decode and refinement. */
typedef struct delayed_memo {
    signed char stage, regrown, ahead;
    uint32_t replay;
    vec2 rough[4];
    recovery_fit fit;
    candidate_outcome outcome;
} delayed_memo;

enum { MEMO_CHUNK = 4 };

typedef struct memo_job {
    napa_detector *det;
    const image_view *view;
    const napa_params *params;
    int s, base, lo, last, shadow, shaped;
    double sx, sy, offx, offy, smax, cells;
    int n;
    int ahead;            /* also decode and refine, one candidate per index, on each thread's own detector */
    const int32_t *order; /* when decoding ahead: index k takes candidate order[k] */
    const napa_run *runs; /* deferred extremes: the level's runs and dark bits, else NULL */
    const uint64_t *bits;
    int bit_stride;
    struct next_level_job *next; /* index 0 samples and labels the next level instead (sample_next_level), else NULL */
    const struct pass_config *config;
    int ordinary_jobs; /* the indices after these (and after next) each take a deferred fine whole (decode_shape_ahead) */
    int whole_base;    /* first deferred fine whole the terminal job still needs */
    int wholes_now;    /* set-aside candidates are worked out now, into dmemo[det->whole_index[ci]] */
    component *cands;  /* the level's candidate set (cand_set_swap) */
    struct cand_memo *memo;
    const int32_t *cand_runs;
    struct memo_job *coarse; /* indices from coarse_from on are the terminal level's (sample_next_level), else NULL */
    int coarse_from;
    const napa_detection *known_out; /* stored detections at pre-pass dispatch */
    const vec2 *known_centers;
    int known_count, coverage_start;
    contour_level contour;
    int fit_only; /* one candidate per index, but no decoding ahead (the terminal level assembled early) */
    first_fit_memo *fits; /* the pass's (pass_config) */
} memo_job;

struct next_level_job;
static void sample_next_level(struct next_level_job *job, int worker);
static void decode_shape_ahead(const memo_job *j, napa_detector *wd, const component *comp, int s, int last,
                               struct delayed_memo *dm);

/* During a level's worker pass the accepted prefix is stable. The ordered consumer still
 * checks newly accepted detections and retains every candidate's original fate. */
static int memo_covered(const memo_job *j, const component *c, int s, int from) {
    if (j->known_count <= from) return 0;
    const double x = 0.5 * (c->minx + c->maxx) * s * j->sx + j->offx;
    const double y = 0.5 * (c->miny + c->maxy) * s * j->sy + j->offy;
    const double w = (c->maxx - c->minx + 1) * j->sx, h = (c->maxy - c->miny + 1) * j->sy;
    const double big_px = s * (w > h ? w : h);
    return covered_footprint(j->known_out + from, j->known_centers + from, j->known_count - from,
                             x, y, 0.3 * big_px + 2.0);
}

/* Individual threads own these arrays while the jobs run. The serial consumer holds
 * integer handles, so growing the owner array never invalidates an earlier result. */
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

static int decode_lens_ahead(napa_detector *det, napa_detector *wd, const image_view *view,
                             const decode_policy *policy, candidate_fit *fit, const vec2 rough[4],
                             double regrow_extent, candidate_outcome *out,
                             replay_arena *arena, uint32_t *handle) {
    if (view->lens == NULL)
        return decode_and_refine(wd, view, policy, fit, rough, regrow_extent, out);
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
        if (!push_lens_replay(arena, &query, &memo)) return -2; /* the serial loop then decodes it itself */
        const size_t worker = wd == det ? 0 : (size_t)(wd - det->workers) + 1;
        *handle = (uint32_t)(arena->count * NAPA_MAX_THREADS + worker);
    }
    return result;
}

/* Called only at the serial decode boundary, after coverage and failed-quad checks. Even a
 * failed decode has changed the memo. A skipped candidate must leave it alone. */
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

/* The loop's decode_and_refine for a candidate whose first fit the pre-pass made, worked out ahead on this thread's
 * detector wd, with the same rough quad, fit, thresholds and regrowth extent the loop would use. Whether the loop
 * gets that far (coverage, failed quads, duplicates) is still decided there, in candidate order. */
static void decode_ahead(const memo_job *j, napa_detector *wd, cand_memo *m, const component *comp, int bw, int bh,
                         double best_area, double perim_q, const vec2 rough[4]) {
    const int s = j->s;
    const int extended_shape = whole_is_extended(j->base, s, j->last, 0, comp, bw, bh, best_area);
    if (extended_shape && extended_shape_rejected(comp, m->pick, best_area, perim_q, compact_search(j->params) && eight_cell(&j->det->fam))) return; /* the loop stops before decoding */
    napa_params strict_border;
    const napa_params *decode_params = candidate_decode_params(wd, j->params, extended_shape, 0, &strict_border);
    candidate_fit fit;
    fit.reach = first_fit_reach(s, j->smax);
    fit.edge_w = m->edge_w, fit.frame_sides = m->frame_sides;
    memcpy(fit.fine, m->fine, sizeof fit.fine);
    const double big_px = s * (bw * j->sx > bh * j->sy ? bw * j->sx : bh * j->sy);
    const decode_policy policy = {j->params, decode_params, j->shadow, 0, -1};
    const double regrow_extent = regrow_extent_for(0, j->shadow, 0, j->base, j->shaped, s, big_px);
    m->ahead = decode_lens_ahead(j->det, wd, j->view, &policy, &fit, rough, regrow_extent,
                                 &m->outcome, &wd->lens_candidates, &m->replay) == 0;
}

/* The candidate loop's quiet-zone screen and first fit for one candidate, recorded in m. */
static void memo_first_fit(const memo_job *j, cand_memo *m, const vec2 rough[4],
                           int piece, int undersized_whole) {
    const int screen = rough_screen_mode(j->s, j->last, j->shadow, piece, undersized_whole, j->params->min_border_cells);
    if (screen != QUIET_ZONE_SKIP) {
        m->screen = (signed char)quiet_zone_passes(j->view, rough, 0.5 * j->s * j->smax, j->cells,
                                                   j->params->min_contrast, screen == QUIET_ZONE_STRICT, j->shadow);
        if (!m->screen) return;
    }
    m->frame_sides = 0;
    m->edge_w = 0;
    m->fit = (signed char)fit_initial_memo(j->fits, j->view, rough, m->fine, j->s, j->smax,
                                           j->params->min_contrast, &m->edge_w, j->cells, &m->frame_sides,
                                           compact_search(j->params) && eight_cell(&j->det->fam),
                                           first_fit_coarse(j->base, &j->det->fam, piece, j->shadow));
}

static void finish_candidate_extrema(component *c, const napa_run *runs, const int32_t *next_run, int head,
                                     const uint64_t *bits, int stride) {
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

/* One index of the pre-pass, for the ordinary candidates (det->cands), as the candidate loop treats them: MEMO_CHUNK
 * candidates, or one when decoding ahead. */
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
    if (index >= j->ordinary_jobs) { /* decoding ahead implies a detector per pool thread (can_decode_ahead) */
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
            finish_candidate_extrema(c, j->runs, j->cand_runs, c->work.rows.x0, j->bits, j->bit_stride);
            if (j->contour.contour_width)
                choose_contour(&j->contour, j->view, c, j->params->min_contrast, NULL, 0, j->bit_stride);
            c->work.candidate.fate = CANDIDATE_UNTRIED, c->work.candidate.piece_count = 0;
        }
        const component *comp = &j->cands[ci];
        m->outline = 0;
        m->screen = m->fit = -1;
        m->ahead = 0;
        m->frame_sides = 0;
        const int bw = comp->maxx - comp->minx + 1, bh = comp->maxy - comp->miny + 1;
        const int undersized_whole = j->base > 1 && (bw < j->lo || bh < j->lo);
        if (whole_set_aside(j->base, j->lo, j->s, j->last, bw, bh)) { /* by the loop, for the terminal replay */
            if (j->wholes_now)
                decode_shape_ahead(j, thread_detector(det, worker), comp, j->s, j->last, &det->dmemo[det->whole_index[ci]]);
            continue;
        }
        rough_pick(comp, undersized_whole, m->pick);
        if (memo_covered(j, comp, j->s, j->coverage_start)) continue;
        double best_area, perim_q;
        m->outline = rough_quad_too_full(&det->fam, comp, m->pick, &best_area, &perim_q) ? -1 : 1;
        m->area = best_area, m->perimeter = perim_q;
        if (m->outline < 0) continue;
        if (whole_is_extended(j->base, j->s, j->last, 0, comp, bw, bh, best_area) &&
            extended_shape_rejected(comp, m->pick, best_area, perim_q, compact_search(j->params) && eight_cell(&j->det->fam))) continue;
        vec2 rough[4];
        rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
        memo_first_fit(j, m, rough, 0, undersized_whole);
        if (j->ahead && m->fit > 0)
            decode_ahead(j, thread_detector(det, worker), m, comp, bw, bh, best_area, perim_q, rough);
    }
}

/* Decoding ahead on the pool's threads needs every path decoding and refining can take to leave the detector alone:
 * no camera gamma (its linear frame), small-tag regrowth budget, soft capture or grid probe, and the tone tables built
 * first. Those paths, and the code stamps, are all the shared state that decoding and refining write. */
static int can_decode_ahead(napa_detector *det) {
    return det->worker_count == det->threads - 1 && !det->has_camera_gamma && det->regrow_left <= 0 &&
        !det->soft_capturing && det->grid_probe == NULL && tone_prepare(det);
}

/* Copy the per-frame settings decode-ahead reads (align_corners, the tone tables) into each worker. */
static void prepare_workers(napa_detector *det) {
    for (int w = 0; w < det->worker_count; w++) {
        napa_detector *wd = &det->workers[w];
        wd->align_corners = det->align_corners, wd->tone_blur = det->tone_blur;
    }
}

/* Room for the pre-pass's results for ncand candidates. */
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

/* log2 of a candidate's box area, largest first. */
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
