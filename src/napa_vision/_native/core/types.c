/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * the detector's shared types (runs, components, family layouts, lens state, struct napa_detector) and pool_for. */

/* A horizontal run of dark samples in one level row, and a blob's sample count and bounding box.
 * Ordinary labelling (no split, no shadow) stores row-pair runs instead (see label_row_pair): samples
 * x0..x1 where row y or row y + 1 is dark, and rows says which: bit 0 row y, bit 1 row y + 1. Split and
 * shadow labelling leave rows unset. */
typedef struct {
    uint16_t x0, x1, y, rows;
} napa_run;

typedef struct {
    int32_t count;
    uint16_t minx, maxx, miny, maxy;
} blob_box;

/* What happened to a candidate in the current pass. */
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
    int boxed_outline; /* noisy boxed samples can protrude beyond the four rough corners */
    int minx, maxx, miny, maxy;
    uint16_t ext[16][2]; /* extreme points in angular order, bounded by NAPA_MAX_SIDE */
    int has_extrema; /* the first sample initializes all sixteen directions */
    /* Row accumulation ends before candidate processing; the two phases share storage. */
    union {
        struct {
            int y, x0, x1;
            /* Row pairs: x0 = -1 means empty; a negative x1 encodes the union run's end
             * as -x1 - 1 until the last dark sample in that row is resolved. */
            int top_x0, top_x1, bot_x0, bot_x1;
            int16_t pair_y; /* the largest accepted image side fits in a signed 16-bit row */
            int16_t aspect; /* signed box ratio for normalized extrema, zero for ordinary directions */
        } rows;
        struct {
            int fate; /* candidate stage, retained when the level is redone with neck splitting */
            int piece_count;
        } candidate;
    } work;
} component;

typedef struct fine_whole fine_whole;

/* The fitted quad, in pixels, of a candidate that failed its early decode, and its level's stride. */
typedef struct {
    float xy[8];
    int s;
} failed_quad;

/* Multi-index hashing: a code within H bits of another matches at least one of H + 1 disjoint blocks
 * of bits exactly, so only codes sharing a block are compared. Lists are stored compressed by bucket. */
typedef struct {
    int blocks;
    int probe; /* 1: also look up every one-bit change of each block (multi-probe), so fewer, larger blocks work */
    int shift[6], bits[6];
    uint32_t *start[6]; /* (1 << bits) + 1 offsets per block */
    uint32_t *list[6];  /* rotated-code indices, by bucket */
} code_index;

enum { BORDER_PROFILE_SAMPLES = 33 };

/* The family a detector reads, laid out for decoding. Cells are in grid coordinates: the square's
 * top-left cell is (outer, outer), and the grid spans `grid` cells, the square plus any data rings
 * outside its quiet ring. */
typedef struct {
    const napa_family *f;
    int width, outer, grid, nbits, ncodes, nrot, max_hamming;
    int hard_hamming;        /* the most bits corrected outright: chance matches at most 1e-4 per candidate */
    int soft_hamming;        /* families with close codes: the most bits, least certain ones only, or 0 */
    int recommended_hamming; /* the default max_hamming: soft_hamming if the family has one, else hard_hamming */
    int piece_hamming; /* split_touching: the most bits a piece may correct, or -1 if pieces aren't decoded */
    int is_tag36h11;   /* the family the tone model is calibrated for */
    double cells;      /* width as a double */
    double border_depth[2][BORDER_PROFILE_SAMPLES]; /* profile positions measured from either side */
    double fill_limit; /* largest dark fraction a blob may have of its grown quad */
    double bias_slack; /* border_bias's side-agreement tolerance, relative to tag36h11's */
    uint8_t cell[64];  /* each bit's grid index, most significant first */
    int8_t is_data[256];
    uint64_t near[64]; /* bits whose cells touch each bit's cell (8-connected), for errors_connected */
    uint64_t mask;     /* the low nbits bits */
    uint64_t *codes;   /* nrot codes: every code in 4 rotations, as observed (complemented if reversed) */
    int32_t *ids;
    int8_t *rotations;
    code_index index3, index5; /* for up to 3 and up to 5 wrong bits */
    uint32_t *stamp;
    uint32_t stamp_now;
    double cell_center[18]; /* normalized grid coordinates plus one extra cell at each end */
} family_layout;

/* tag36h11 and tag36h10: eight cells across, with no data outside the border. */
static inline int eight_cell(const family_layout *L) { return L->width == 8 && L->grid == 8; }

typedef struct {
    double x, y;
} vec2;

/* A vector's length. Not libm's hypot: its last bit differs between C libraries (glibc on x86-64 and on ARM disagree),
 * which made detections differ between machines. A correctly rounded square root gives the same bits everywhere, as
 * long as x * x + y * y isn't fused into one multiply-add: the builds turn that off (-ffp-contract=off). Every length
 * here is far from overflow. */
static inline double vec_length(double x, double y) { return sqrt(x * x + y * y); }

/* A calibrated camera's lens (napa_set_lens), OpenCV's conventions: pixel centres at integers, normalized coordinates
 * x = X/Z, y = Y/Z. Brown-Conrady k: k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4; fisheye (Kannala-Brandt) k: k1 k2 k3 k4. */
typedef struct lens_memo lens_memo;
typedef struct {
    vec2 first[4];
    double straight;
    int queried;
} lens_query;
typedef struct lens_replay lens_replay;
typedef struct {
    int model; /* NAPA_LENS_* */
    double fx, fy, cx, cy, skew;
    double k[12];
    int rational, prism; /* Brown-Conrady: whether k4-k6 or s1-s4 are in use */
    lens_memo *memo;     /* the detector's cache of the view it last worked out for a tag, updated even through a
                          * const napa_lens */
    lens_query *replay; /* first query, only on a speculative lens copy */
} napa_lens;

/* One tag's view through the lens: the plane square to the ray through the tag's middle, where every straight edge of the
 * tag is a straight line, scaled to about one unit per pixel there. Plane x follows the image's x. */
typedef struct {
    const napa_lens *L;
    double e[3][3]; /* plane x, plane y, view axis */
    double scale, inv_scale;
} lens_frame;

/* A candidate's fits and bias readings each start from the corners the step before returned, so the detector keeps the
 * last tag view it worked out: the corners it was asked for (key), where they lie in the plane, and how far the lens bows
 * the sides between them. A lens fit leaves its own result as `next`, already in the same plane. */
struct lens_memo {
    int valid, chained;
    vec2 key[4], plane[4], next[4], next_plane[4];
    double bow, departure; /* departure: quad_map_init's, -1 until asked */
    lens_frame f;
};

/* A lens decode worked out ahead on a worker, which starts from an empty memo: its first memo query and the memo it
 * left. The serial pass adopts `after` only if its own memo would also have missed that query; from then on both
 * histories are the same. */
struct lens_replay {
    lens_query query;
    lens_memo after;
};

typedef struct {
    lens_replay *entries;
    size_t count, capacity;
} replay_arena;

/* What labelling a level (threshold_rows) writes besides its runs and the level's dark bits: row and tile
 * scratch. The detector has one, and one per pool thread for banded labelling (band_arena). */
typedef struct {
    uint16_t x0, x1;
    int32_t parent;
} row_link;

typedef struct {
    uint8_t *row_min, *row_max, *row_thr; /* one level row's tile extrema and thresholds, expanded to samples */
    uint8_t *nb_lo, *nb_hi, *nb_t, *nb_f; /* one tile row's neighbourhood min, max, threshold and floor */
    uint64_t *row_bits; /* one row's dark bits, or row-pair labelling's boundary windows */
    uint16_t *row_edges; /* row-pair labelling: a pair's run edges, in order */
    row_link *pair_rank;  /* row-pair labelling: two pairs' touchable runs in left-to-right order */
    size_t row_capacity;
    uint8_t *tile_min, *tile_max; /* rolling tile extrema, four rows per plane */
    size_t tile_capacity;
    /* a level of half tiles (level_half): HALF_ROWS rows of half_row_bytes(row), see threshold_index_impl */
    uint8_t *half;
    uint8_t *calm; /* extreme-noise tile calm/pair-count rings: 8 rows of (row + TILE - 1) / TILE + 1 bytes, see rescue_calm_tiles */
} label_scratch;

/* Bounded access for thresholding and run labelling; no detector, pool or candidate state. */
typedef struct {
    const uint8_t *level, *floors, *level_extrema_in;
    int borrowed, floor_cols, floor_rows, floor_uniform;
    uint8_t level_contrast_min, rescue_floor, rescue_delta, quiet_budget;
    const struct image_view *boxed_source; /* native samples behind a noisy stride-two level */
    uint8_t level_half, limit_half_cap;
    uint8_t *contour_tiles;
    uint8_t *level_extrema_out;
    napa_run *runs;
    int32_t *parent;
    const label_scratch *scratch;
    uint64_t *level_bits;
    int popcnt; /* x86 label kernels: bit 0 the CPU has POPCNT (threshold_index_popcnt), bit 1 BMI2 as well (label_row_pair_x86_bmi2) */
} label_context;

/* Only serial split labelling can grow and append these deferred contacts. */
typedef struct {
    int32_t **diag, **neck, **neck_root;
    size_t *diag_n, *neck_n, *diag_capacity, *neck_capacity;
} label_contacts;

/* A decode attempt worth a second look by the soft decoder. `order` keeps the first of exact duplicates. */
typedef struct {
    float quad[8], black, white, grid[64];
    int order;
} soft_candidate;

typedef struct soft_tables soft_tables;

/* Banded labelling's buffers for one pool thread (worker index): the runs and parents of the bands it labels, one band
 * after another from the start of each level, and its labelling scratch. A thread's buffers stay warm across its bands
 * and frames; buffers of a band's own would come back from memory every frame. */
typedef struct {
    napa_run *runs;
    int32_t *parent;
    size_t run_capacity, used; /* used: runs of this level's bands so far */
    label_scratch scratch;
} band_arena;

/* One sampling step's tile extrema from the ordinary pass, and what its samples were made from. */
typedef struct {
    uint8_t *tiles; /* the tile minima, then the maxima */
    size_t capacity;
    int base;  /* the pass's first sampling step */
    int boxed; /* this level, or a finer one it was sampled from, was replaced by box averages */
    int valid; /* written during this frame, not merely allocated */
} saved_extrema;

typedef struct {
    float weights[30][10];
    uint8_t first[30], end[30];
} tone_kernel;

/* split_touching 2 detects a frame again, splitting necks, when its ordinary pass found touching tags. That pass fits
 * many of the same rough quads again. The ordinary pass records its initial fits (fit_initial_memo) and the split pass
 * replays them bit for bit: the key holds every input of fit_initial_from_level, compared bit for bit. Such frames
 * come in runs (a board in view), and recording costs every fit, so a frame records only after one that split. */
enum { FIRST_FIT_OFF, FIRST_FIT_RECORD, FIRST_FIT_REPLAY };
enum { FIRST_FIT_MEMO_CAP = 16384 };
typedef struct {
    const uint8_t *p;
    int whole[8];     /* view w, h, stride, invert; s, min_contrast, allow_clipped, coarse */
    double value[10]; /* scale, cells, then the rough corners */
} first_fit_key;
typedef struct {
    first_fit_key key;
    vec2 fine[4];
    double width;
    int fit, frame_sides, written; /* written: bit k, fine[k]; bit 4, the width (the fit can stop before either) */
} first_fit_entry;
typedef struct {
    int mode;               /* FIRST_FIT_* */
    int split_before;       /* the previous frame needed the split pass */
    const uint8_t *frame;   /* only fits of this frame's view are kept */
    napa_pool *pool;        /* with threads, each fit claims its entry atomically (or under the pool's lock) */
    first_fit_entry *entries; /* FIRST_FIT_MEMO_CAP, made when recording first starts */
    size_t n;               /* entries claimed, which can pass the cap; those past it aren't kept */
    uint32_t *slots;        /* replay: entry index + 1, by key hash, open addressing */
    size_t slot_capacity, slot_mask;
} first_fit_memo;

struct napa_detector {
    family_layout fam;
    int threads;      /* napa_set_threads: 1 (the default) runs on the calling thread only */
    napa_pool *pool;  /* threads - 1 workers, started when threads > 1 */
    struct napa_band *bands; /* banded labelling buffers, one set per band */
    uint32_t (*floor_hist)[64]; /* contrast_floors: each region row's histogram */
    size_t floor_hist_rows;
    int band_count;
    band_arena band_arenas[NAPA_MAX_THREADS]; /* banded labelling's buffers, one per pool thread (worker index) */
    int tag_shape;        /* NAPA_TAG_SHAPE_*: the ordinary pass samples twice as far apart down (tall) or across (wide) */
    int32_t *regrow_stack; /* regrow_small's fill stack and marks, NAPA_REGROW_WINDOW squared each, made on first use */
    uint16_t *regrow_mark; /* a window pixel is marked when it holds regrow_stamp */
    uint16_t regrow_stamp;
    int regrow_screens;    /* remaining straight-path exclusions for this pass */
    int regrow_left;       /* regrowths this pass may still make (NAPA_REGROW_BUDGET) */
    int fast_lens_guide;
    int regrow_small_tags; /* napa_set_regrow_small_tags: 0 (the default) never regrows */
    uint8_t *shrunk;      /* the frame halved that way, area-averaged */
    size_t shrunk_capacity;
    int has_camera_gamma;
    napa_lens lens; /* model NAPA_LENS_NONE unless napa_set_lens gave one */
    lens_memo lens_cache; /* lens.memo points here */
    replay_arena lens_candidates, lens_wholes;
    uint8_t linearize[256]; /* undoes the camera's tone curve; used only while refining a tag */
    uint8_t *linear_frame;  /* frame-sized so a tag keeps its coordinates; only each tag's own rectangle is ever filled */
    size_t linear_capacity;
    soft_tables *soft;
    int align_corners; /* during napa_detect_options: pull corners onto each blurred tag's own picture */
    int touching_seen; /* split_touching 2: the last ordinary pass decoded a tag touching dark shapes at its corners */
    int split_from_necks; /* split_touching 2's second pass: tags are known to touch, so split necks from the start */
    soft_candidate *blocked_candidates, *grid_probe; /* probe: where a decode attempt copies its samples */
    size_t blocked_count, blocked_capacity;
    uint64_t *blocked_codes; /* every rotated code as a 6x6 bitboard, row by row */
    tone_kernel *tone_blur; /* blur tables for measuring blur and tone curve on a decoded tag; built on first use */
    soft_candidate *soft_candidates;
    size_t soft_count, soft_capacity;
    int soft_capturing, soft_failed;
    struct recovery_fit *recovery_fits;
    size_t recovery_count, recovery_capacity;
    int recovery_capture, recovery_failed;
    const napa_detection *recovery_support;
    int recovery_support_count; /* ordinary results only, before shadow and soft reads */
    int ssse3, popcnt; /* x86 only, read once at creation: SSSE3; POPCNT in bit 0, BMI2 with it in bit 1 */

    uint8_t *level; /* owned scratch, even when the finest gray pixels are borrowed */
    const uint8_t *level_view; /* non-owning, only during threshold_level; NULL uses owned scratch */
    uint8_t *contour_tiles;
    size_t contour_capacity;
    int contour_width, contour_bit_stride;
    saved_extrema saved[32]; /* by sampling step, for recovery to reuse where its samples are the same */
    uint8_t *level_extrema_out; /* where this level's extrema go, or NULL */
    const uint8_t *level_extrema_in; /* the saved extrema to reuse, or NULL */
    int extrema_wanted, extrema_ready;
    uint8_t level_contrast_min, rescue_floor, rescue_delta, quiet_budget;
    const struct image_view *boxed_source; /* native samples behind a noisy stride-two level */
    uint8_t level_half; /* use the half-tile neighbourhood on the finest stride-two level */
    uint8_t limit_half_cap; /* dense structure narrows where the half-tile cap may apply */
    label_scratch scratch;
    napa_run *runs;
    int32_t *parent; /* backward union links, then -dense component index - 1 after aggregation */
    blob_box *boxes; /* packed components, in first-run raster order */
    int32_t *slot;   /* dense component -> candidate index, or -1 */
    component *cands;
    size_t cand_capacity;
    /* row-pair labelling: every labelled row's dark bits, (lw + 63) / 64 + 1 words a row; in split labelling with
     * contour tiles, the half-tile thresholds instead (threshold_index_impl, read by the contour pass) */
    uint64_t *level_bits;
    size_t level_bits_capacity;
    size_t run_capacity;
    size_t level_capacity;
    uint8_t *floors; /* tile contrast floor of each noise region, row-major */
    size_t floor_alloc;
    int floor_cols, floor_rows, floor_uniform; /* uniform: every region has the same floor */
    uint16_t *box_rows; /* the averaging rake's two scratch rows */
    size_t box_capacity;
    failed_quad *failed; /* this frame's failed candidates, for skipping the same blob at a coarser level */
    struct cand_memo *memo; /* threads: each candidate's rough quad, screen and first fit, worked out in parallel per level */
    int32_t *memo_order;    /* memo_capacity entries: the order the pre-pass takes candidates in when decoding ahead */
    size_t memo_capacity;
    int32_t *cand_runs; /* deferred extrema: next run in each candidate list */
    size_t cand_runs_capacity;
    /* threads: a second set of level buffers, so the next level can be labelled while this one's pre-pass reads its own
     * (run_set_swap). runs_swapped: the sets are exchanged; each pass starts by swapping them back. */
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
    /* contrast_floors_raked left the finest level's other rows to rake (rake_rows), alongside the threshold bands */
    const uint8_t *rake_img;
    int rake_width, rake_stride, rake_s, rake_invert, rake_deferred;
    int *rake_done; /* per chunk, set once raked */
    int rake_next, rake_floors_left; /* the next chunk to rake; floor jobs not yet done */
    size_t rake_done_capacity;
    int cands_swapped; /* threads: the candidate sets are exchanged (cand_set_swap); each pass starts by swapping them back */
    struct delayed_memo *dmemo; /* threads, terminal level: the first dmemo_n deferred fine wholes, worked out ahead */
    size_t dmemo_capacity;
    int dmemo_n;
    int dmemo_ready; /* threads: the first deferred fine wholes, already worked out by the levels that set them aside */
    int32_t *whole_index; /* threads: each of the level's set-aside candidates' index among the deferred wholes, else -1 */
    size_t whole_index_capacity;
    /* threads: the pool threads' own detectors for decoding and refining candidates ahead of the loop. Each holds only
     * what that reads (prepare_workers) and its own code stamps; worker_count is 0 if they couldn't be made. */
    struct napa_detector *workers;
    int worker_count;
    size_t failed_n, failed_capacity;
    /* split_touching: run pairs of this level that touch only at a corner, or through a one-sample neck
     * (then their pieces); each neck pair's pieces' roots once the necks are joined; and each piece
     * proposed on its own: its component, its root, its blob's candidate, and the next candidate its runs
     * belong to (the larger piece holding it, or its blob's candidate). */
    int32_t *diag, *neck, *neck_root;
    size_t diag_n, neck_n, diag_capacity, neck_capacity;
    component *pieces;
    int32_t *piece_root, *piece_cand, *piece_next;
    size_t piece_capacity;
    napa_detection *piece_out; /* decoded pieces, appended after the other detections */
    size_t piece_out_capacity;
    /* Extended-shape detections wait until ordinary whole detections are complete. */
    napa_detection *shape_out;
    vec2 *shape_centers;
    size_t shape_out_capacity, shape_center_capacity;
    fine_whole *fine_wholes; /* deferred whole outlines, replayed after proposals */
    size_t fine_whole_capacity;
    vec2 *out_centers, *piece_centers; /* accepted detections, in output order */
    size_t out_center_capacity, piece_center_capacity;
    uint8_t *fates; /* before necks are split: each level's candidates' and pieces' fates, for redoing it */
    size_t fate_capacity;
    first_fit_memo first_fits; /* split_touching 2: the ordinary pass's initial fits, replayed by the split pass */
};

/* The fewest samples a level (or frame) must have before its labelling, noise floors, row gathering or colour
 * conversion is split across threads: below it, handing work to the threads costs more than it saves. */
#ifdef NAPA_LINUX_AARCH64
#define NAPA_THREAD_MIN_SAMPLES (48 * 1024)
#else
#define NAPA_THREAD_MIN_SAMPLES (96 * 1024)
#endif

/* The detector's thread pool for work over `samples` samples, or NULL to run it on the calling thread. */
static napa_pool *pool_for(const napa_detector *det, size_t samples) {
    return samples >= NAPA_THREAD_MIN_SAMPLES ? det->pool : NULL;
}
