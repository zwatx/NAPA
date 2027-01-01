/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

typedef struct {
    uint8_t *p;
    size_t capacity;
} byte_buffer;

typedef struct {
    uint16_t x0, x1, y, rows;
} napa_run;

typedef struct {
    int32_t count;
    uint16_t minx, maxx, miny, maxy;
} blob_box;

enum {
    CANDIDATE_UNTRIED = 0,
    CANDIDATE_WAITING_FOR_NECKS,
    CANDIDATE_SKIPPED,
    CANDIDATE_ROUGH_REJECTED,
    CANDIDATE_FIT_FAILED,
    CANDIDATE_DECODE_FAILED,
    CANDIDATE_REFINE_FIT_FAILED,
    CANDIDATE_REFINE_DECODE_FAILED,
    CANDIDATE_DUPLICATE,
    CANDIDATE_DECODED
};

static int suppresses_pieces(int fate) {
    return fate == CANDIDATE_ROUGH_REJECTED || fate == CANDIDATE_REFINE_FIT_FAILED ||
           fate == CANDIDATE_REFINE_DECODE_FAILED || fate == CANDIDATE_DUPLICATE || fate == CANDIDATE_DECODED;
}

typedef struct {
    int count;
    int boxed_outline;
    int minx, maxx, miny, maxy;
    uint16_t ext[16][2];
    int has_extrema;
    union {
        struct {
            int y, x0, x1; /* x0 == -1 marks empty; x1 < 0 is an unresolved union end encoded as -x1 - 1. */
            int top_x0, top_x1, bot_x0, bot_x1;
            int16_t pair_y;
            int16_t aspect;
        } rows;
        struct {
            int fate;
            int piece_count;
        } candidate;
    } work;
} component;

typedef struct fine_whole fine_whole;

typedef struct {
    uint16_t tx0, tx1, ty0, ty1, ax, ay;
} fine_slot;

typedef struct {
    uint16_t x0, x1, y;
    int32_t link;
} fine_run;

typedef struct {
    int on, pass, defer;
    size_t notes;
    uint8_t *tiles;
    uint64_t *rows;
    size_t tile_capacity, row_capacity;
    int tw, th;
    fine_run *runs;
    size_t run_capacity;
    fine_slot *slots, *placed;
    size_t slot_n, slot_capacity;
    uint8_t *mask, *extrema; /* extrema: each atlas tile's darkest, then brightest pixel, kept for the lifted round */
    uint16_t *owner;
    size_t atlas_capacity;
    int aw, ah;
} fine_search;

typedef struct {
    float xy[8];
    float sumx, sumy;
    int s;
} failed_quad;

typedef struct {
    int blocks;
    int probe, expanded;
    int shift[6], bits[6];
    uint32_t *start[6];
    uint32_t *list[6];
} code_index;

/* For each 9-bit block of a 36-bit code: the other 27 bits of every codeword with the same block, in groups of four. */
typedef struct {
    uint16_t *start; /* 4 blocks of 513 numbers of groups past the first eight */
    uint32_t *rest;
} codeword_groups;

enum { READ_CELLS = 36, READ_BORDER = 16 };

/* Places in the unit square: the payload cells, lowest bit of the code first, and pairs across the border of a tag whose
 * light margin of one cell is part of the quad. */
typedef struct {
    float u[READ_CELLS + READ_BORDER], v[READ_CELLS + READ_BORDER];
} read_places;

enum { BORDER_PROFILE_SAMPLES = 33 };

typedef struct {
    const napa_family *f;
    int width, outer, grid, nbits, ncodes, nrot, max_hamming;
    int hard_hamming;
    int soft_hamming;
    int recommended_hamming;
    int piece_hamming;
    int is_tag36h11;
    double cells;
    double border_depth[2][BORDER_PROFILE_SAMPLES];
    double fill_limit;
    double bias_slack;
    uint8_t cell[64];
    int8_t is_data[256];
    uint64_t near[64];
    uint64_t mask;
    uint64_t *codes;
    int32_t *ids;
    int8_t *rotations;
    code_index index3, index5;
    codeword_groups groups; /* this and places: tag36h11 only */
    read_places places;
    uint32_t *stamp;
    uint32_t stamp_now;
    double cell_center[18];
} family_layout;

static inline int eight_cell(const family_layout *L) { return L->width == 8 && L->grid == 8; }

typedef struct {
    double x, y;
} vec2;

/* Avoid libm hypot(): last-bit rounding differs across platforms; assumes -ffp-contract=off. */
static inline double vec_length(double x, double y) { return sqrt(x * x + y * y); }

typedef struct lens_memo lens_memo;
typedef struct {
    vec2 first[4];
    double straight;
    int queried;
} lens_query;
typedef struct lens_replay lens_replay;
typedef struct {
    int model;
    double fx, fy, cx, cy, skew;
    double k[12];
    int rational, prism;
    lens_memo *memo;
    lens_query *replay;
} napa_lens;

typedef struct {
    const napa_lens *L;
    double e[3][3];
    double scale, inv_scale;
} lens_frame;

struct lens_memo {
    int valid, chained;
    vec2 key[4], plane[4], next[4], next_plane[4];
    double bow, departure;
    lens_frame f;
};

struct lens_replay {
    lens_query query;
    lens_memo after;
};

typedef struct {
    lens_replay *entries;
    size_t count, capacity;
} replay_arena;

typedef struct {
    uint16_t x0, x1;
    int32_t parent;
} row_link;

typedef struct {
    uint8_t *row_min, *row_max, *row_thr;
    uint8_t *nb_lo, *nb_hi, *nb_t, *nb_f;
    uint64_t *row_bits;
    uint16_t *row_edges;
    row_link *pair_rank;
    size_t row_capacity;
    uint8_t *tile_min, *tile_max;
    size_t tile_capacity;
    uint8_t *half;
    uint8_t *calm;
} label_scratch;

typedef struct {
    const uint8_t *level, *floors, *level_extrema_in;
    size_t borrowed; /* a borrowed level's row pitch; 0: the owned level, pitch lw */
    const uint8_t *gather_src;
    size_t gather_pitch;
    int gather_sw;
    uint8_t *gather_next;
    int floor_cols, floor_rows, floor_uniform;
    uint8_t level_contrast_min, rescue_floor, rescue_delta, quiet_budget;
    const struct image_view *boxed_source;
    uint8_t level_half, limit_half_cap;
    uint8_t *contour_tiles;
    uint8_t *level_extrema_out;
    napa_run *runs;
    int32_t *parent; /* >= 0 is a union-find link; < 0 is -component_index - 1 after aggregation. */
    const label_scratch *scratch;
    uint64_t *level_bits;
    int ssse3, popcnt, avx2;
    const uint8_t *tile_mask; /* for threshold_masked: 0xff keeps a tile's threshold, 0 clears it */
    int lifted;               /* for threshold_masked: threshold nearer the brightest pixel than halfway */
    const napa_pool *yield_pool;
    int yield_limit;
    int *yield_ty;
} label_context;

typedef struct {
    int32_t **diag, **neck, **neck_root;
    size_t *diag_n, *neck_n, *diag_capacity, *neck_capacity;
} label_contacts;

typedef struct {
    float quad[8], black, white, grid[64];
    int order;
} soft_candidate;

typedef struct soft_tables soft_tables;

typedef struct {
    napa_run *runs;
    int32_t *parent; /* >= 0 is a union-find link; < 0 is -component_index - 1 after aggregation. */
    size_t run_capacity, used;
    label_scratch scratch;
} band_arena;

typedef struct {
    uint8_t *tiles;
    size_t capacity;
    int base;
    int boxed;
    int valid;
} saved_extrema;

typedef struct {
    float weights[30][10];
    uint8_t first[30], end[30];
} tone_kernel;

enum { FIRST_FIT_OFF, FIRST_FIT_RECORD, FIRST_FIT_REPLAY };
enum { FIRST_FIT_MEMO_CAP = 16384, DECODE_MEMO_CAP = 4096 };
typedef struct {
    const uint8_t *p;
    int whole[8];
    double value[10];
} first_fit_key;
typedef struct {
    first_fit_key key;
    vec2 fine[4];
    double width;
    int fit, frame_sides, written;
} first_fit_entry;
typedef struct {
    int mode;
    int split_before;
    const uint8_t *frame;
    napa_pool *pool;
    first_fit_entry *entries;
    size_t n;
    uint32_t *slots;
    size_t slot_capacity, slot_mask;
    struct decode_entry *decodes;
    size_t decode_n;
    uint32_t *decode_slots;
    size_t decode_slot_capacity, decode_slot_mask;
} first_fit_memo;

typedef struct {
    napa_detection from, to;
    double noise_px; /* of to's corners, as napa_corner_noise reports it */
} placed_read;

typedef struct {
    napa_detection from;
    double start_corners[8];
    double black, white, side_width;
    napa_params decode_params;
    int min_contrast, lin_box[4];
    uint8_t curved, linear;
} edge_fit_spec;

typedef struct {
    int cap, state, step, wins, slow, mem_bound;
    uint64_t hi_work, hi_ns;
} napa_bw_probe;

struct napa_detector {
    family_layout fam;
    int threads;
    int rake_cap, rake_cool, rake_low;
    napa_bw_probe gray_bw, place_bw;
    napa_pool *pool;
    struct napa_band *bands;
    uint32_t (*floor_hist)[64];
    size_t floor_hist_rows;
    int band_count;
    band_arena band_arenas[NAPA_MAX_THREADS];
    int tag_shape;
    int32_t *regrow_stack;
    uint16_t *regrow_mark;
    uint16_t regrow_stamp;
    int regrow_screens;
    int regrow_left;
    int fast_lens_guide;
    int regrow_small_tags;
    int work_budget, budget_cut;
    fine_search fine;
    uint8_t *shrunk;
    size_t shrunk_capacity;
    int has_camera_gamma;
    napa_lens lens;
    lens_memo lens_cache;
    replay_arena lens_candidates, lens_wholes;
    uint8_t linearize[256];
    uint8_t *linear_frame;
    size_t linear_capacity;
    byte_buffer edge_tile;
    soft_tables *soft;
    int align_corners;
    int fit_tag_edges;
    int touching_seen;
    int split_from_necks;
    soft_candidate *blocked_candidates, *grid_probe;
    size_t blocked_count, blocked_capacity;
    uint64_t *blocked_codes;
    tone_kernel *tone_blur;
    soft_candidate *soft_candidates;
    size_t soft_count, soft_capacity;
    int soft_capturing, soft_failed;
    napa_detection *kept_early;
    size_t kept_early_count, kept_early_capacity;
    struct recovery_fit *recovery_fits;
    size_t recovery_count, recovery_capacity;
    int recovery_capture, recovery_failed;
    struct blurred_fit *blurred_fits;
    size_t blurred_count, blurred_capacity;
    const napa_detection *recovery_support;
    int recovery_support_count;
    int ssse3, sse41, popcnt, avx2;

    uint8_t *level;
    const uint8_t *level_view;
    size_t level_view_pitch;
    const uint8_t *gather_src;
    size_t gather_pitch;
    int gather_sw;
    uint8_t *gather_next;
    uint8_t *contour_tiles;
    size_t contour_capacity;
    int contour_width, contour_bit_stride;
    saved_extrema saved[32];
    uint8_t *level_extrema_out;
    const uint8_t *level_extrema_in;
    int extrema_wanted, extrema_ready;
    uint8_t level_contrast_min, rescue_floor, rescue_delta, quiet_budget;
    const struct image_view *boxed_source;
    uint8_t level_half;
    uint8_t limit_half_cap;
    label_scratch scratch;
    napa_run *runs;
    int32_t *parent; /* >= 0 is a union-find link; < 0 is -component_index - 1 after aggregation. */
    blob_box *boxes;
    int32_t *slot;
    component *cands;
    size_t cand_capacity;
    uint64_t *level_bits;
    size_t level_bits_capacity;
    size_t run_capacity;
    size_t level_capacity;
    uint8_t *floors;
    size_t floor_alloc;
    int floor_cols, floor_rows, floor_uniform;
    uint16_t *box_rows;
    size_t box_capacity;
    failed_quad *failed;
    struct cand_memo *memo;
    int32_t *memo_order;
    size_t memo_capacity;
    int32_t *cand_runs;
    size_t cand_runs_capacity;
    struct {
        napa_run *runs;
        int32_t *parent, *slot;
        blob_box *boxes;
        size_t run_capacity, level_bits_capacity;
        uint64_t *level_bits;
        label_scratch scratch;
        component *cands;
        size_t cand_capacity;
        struct cand_memo *memo;
        int32_t *memo_order;
        size_t memo_capacity;
        int32_t *cand_runs;
        size_t cand_runs_capacity;
    } spare;
    int runs_swapped;
    const uint8_t *rake_img;
    int rake_width, rake_stride, rake_s, rake_invert, rake_deferred;
    int *rake_done;
    int rake_next, rake_floors_left;
    size_t rake_done_capacity;
    int cands_swapped;
    struct delayed_memo *dmemo;
    size_t dmemo_capacity;
    int dmemo_n;
    int dmemo_ready;
    int32_t *whole_index;
    size_t whole_index_capacity;
    struct napa_detector *workers;
    int worker_count;
    size_t failed_n, failed_capacity;
    int failed_min_s;
    int32_t *diag, *neck, *neck_root;
    size_t diag_n, neck_n, diag_capacity, neck_capacity;
    component *pieces;
    int32_t *piece_root, *piece_cand, *piece_next;
    size_t piece_capacity;
    napa_detection *piece_out;
    size_t piece_out_capacity;
    napa_detection *shape_out;
    vec2 *shape_centers;
    size_t shape_out_capacity, shape_center_capacity;
    fine_whole *fine_wholes;
    size_t fine_whole_capacity;
    vec2 *out_centers, *piece_centers;
    size_t out_center_capacity, piece_center_capacity;
    placed_read *placed;
    size_t placed_n, placed_capacity;
    edge_fit_spec *edge_specs;
    size_t edge_spec_n, edge_spec_capacity;
    double *corner_noise; /* px, per detection of the last call with tag edge fits */
    size_t corner_noise_n, corner_noise_capacity;
    uint8_t *fates;
    size_t fate_capacity;
    first_fit_memo first_fits;
};

#ifdef NAPA_LINUX_AARCH64
#define NAPA_THREAD_MIN_SAMPLES (48 * 1024)
#else
#define NAPA_THREAD_MIN_SAMPLES (96 * 1024)
#endif

static napa_pool *pool_for(const napa_detector *det, size_t samples) {
    return samples >= NAPA_THREAD_MIN_SAMPLES && !pool_busy(det->pool) ? det->pool : NULL;
}

/* Working sets above 2 MiB spill small shared caches; probe whether fewer threads hold wall time. */
#define NAPA_BW_MIN_BYTES ((size_t)2u << 20)
/* Uses of a choice (a frame can make several) before it is measured again: one made while other programs were busy
 * must not last. */
#define NAPA_BW_KEEP_USES 256

static int bw_pick_threads(int threads, napa_bw_probe *p, int min_cap) {
    if (threads <= min_cap) return threads;
    if (p->cap <= 0 || p->cap > threads || (p->state == 2 && ++p->step > NAPA_BW_KEEP_USES)) {
        memset(p, 0, sizeof *p);
        p->cap = threads;
    }
    if (p->state == 1 && (p->step & 1) && p->cap > min_cap) return p->cap - 1;
    return p->cap;
}

/* Interleaved per-pair median probe: immune to single-frame OS preemptions.
 * When slow_ns_per_2w > 0, sets p->mem_bound only if both samples ran >= 80 us at >= slow_ns_per_2w/2 ns/work,
 * separating genuine DRAM saturation from short wake-up-dominated copies on high-bandwidth CPUs. */
static void bw_record(napa_bw_probe *p, uint64_t work, uint64_t elapsed_ns,
                      int warmup, int pairs, double tol, int min_cap, uint64_t slow_ns_per_2w) {
    if (p->state == 2 || work == 0 || elapsed_ns == 0) return;
    if (p->state == 0) {
        if (++p->step >= warmup) p->state = 1, p->step = 0;
        return;
    }
    if ((p->step & 1) == 0) {
        p->hi_work = work, p->hi_ns = elapsed_ns;
        p->step++;
        return;
    }
    const double lo_rate = (double)elapsed_ns * (double)p->hi_work;
    const double hi_rate = (double)p->hi_ns * (double)work * tol;
    if (lo_rate <= hi_rate) p->wins++;
    if (slow_ns_per_2w && p->hi_ns >= 80000ULL && elapsed_ns >= 80000ULL &&
        p->hi_ns * 2 >= p->hi_work * slow_ns_per_2w && elapsed_ns * 2 >= work * slow_ns_per_2w)
        p->slow++;
    if (++p->step < pairs * 2) return;
    const int won = p->wins * 2 >= pairs;
    const int was_slow = p->slow * 2 >= pairs;
    p->wins = p->slow = p->step = 0;
    if (won && p->cap > min_cap) {
        p->cap--;
        if (was_slow) p->mem_bound = 1;
        if (p->cap <= min_cap) p->state = 2;
    } else {
        p->state = 2;
    }
}
