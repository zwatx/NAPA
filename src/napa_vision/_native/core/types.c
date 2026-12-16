/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

typedef struct {
    uint16_t x0, x1, y, rows; /* rows: bit 0 row y, bit 1 row y + 1 (row-pair mode) */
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
            int y, x0, x1;
            /* x0 == -1: empty; x1 < 0: unresolved union end encoded as -x1 - 1 */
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

/* Fine search. A window of frame tiles given a second look, and the atlas tile of its apron's corner. */
typedef struct {
    uint16_t tx0, tx1, ty0, ty1, ax, ay;
} fine_slot;

/* A run of marked frame tiles; link is its union-find parent, then the window it landed in. */
typedef struct {
    uint16_t x0, x1, y;
    int32_t link;
} fine_run;

typedef struct {
    int on, pass, defer; /* defer: an outer call runs the second look after its own passes */
    size_t notes;
    uint8_t *tiles;  /* per frame tile: 0xff marked */
    uint64_t *rows;  /* per tile row: which 64ths of the row hold a mark */
    size_t tile_capacity, row_capacity;
    int tw, th;
    fine_run *runs;
    size_t run_capacity;
    fine_slot *slots, *placed;
    size_t slot_n, slot_capacity;
    uint8_t *mask;   /* per atlas tile: 0xff marked */
    uint16_t *owner; /* per atlas tile: its window */
    size_t atlas_capacity;
    int aw, ah;
} fine_search;

typedef struct {
    float xy[8];
    int s;
} failed_quad;

typedef struct {
    int blocks;
    int probe, expanded;
    int shift[6], bits[6];
    uint32_t *start[6];
    uint32_t *list[6];
} code_index;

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
/* OpenCV conventions (pixel centers at integers); k: [k1,k2,p1,p2,k3,k4,k5,k6,s1..s4] or fisheye [k1..k4]. */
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
    int floor_cols, floor_rows, floor_uniform;
    uint8_t level_contrast_min, rescue_floor, rescue_delta, quiet_budget;
    const struct image_view *boxed_source;
    uint8_t level_half, limit_half_cap;
    uint8_t *contour_tiles;
    uint8_t *level_extrema_out;
    napa_run *runs;
    int32_t *parent;
    const label_scratch *scratch;
    uint64_t *level_bits;
    int popcnt, avx2;
    const uint8_t *tile_mask; /* for threshold_masked: 0xff keeps a tile's threshold, 0 clears it */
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
    int32_t *parent;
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
} placed_read;

struct napa_detector {
    family_layout fam;
    int threads;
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
    napa_detection *kept_early; /* outputs keep_early read while soft capturing: the soft pass may replace them */
    size_t kept_early_count, kept_early_capacity;
    struct recovery_fit *recovery_fits;
    size_t recovery_count, recovery_capacity;
    int recovery_capture, recovery_failed;
    struct blurred_fit *blurred_fits; /* decoded but not refined, for gamma_fallback_pass */
    size_t blurred_count, blurred_capacity;
    const napa_detection *recovery_support;
    int recovery_support_count;
    int ssse3, sse41, popcnt, avx2;

    uint8_t *level;
    const uint8_t *level_view;
    size_t level_view_pitch;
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
    int32_t *parent; /* >= 0: union-find link; < 0: -component_index - 1 after aggregation */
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
    placed_read *placed; /* reads with better corners than the passes decide by (note_placed) */
    size_t placed_n, placed_capacity;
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
    return samples >= NAPA_THREAD_MIN_SAMPLES ? det->pool : NULL;
}
